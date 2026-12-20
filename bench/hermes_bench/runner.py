from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import time
import uuid
from typing import Any

from bench.hermes_bench.hermes_runner import (
    EphemeralLociraServer,
    cleanup_containers_by_prefix,
    clone_brain,
    configure_locira_sleep_toml,
    count_brain_items,
    import_ctxpack_into_brain,
    init_empty_brain,
    resolve_hermes_bin,
    resolve_locira_bin,
    resolve_locira_plugin_dir,
    resolve_models_dir,
    resolve_warm_brain_home,
    run_hermes_task,
    run_locira_cli,
)
from bench.hermes_bench.metering_proxy import MeteringProxyServer
from bench.hermes_bench.models import BenchTask, RunAggregate, TaskRunResult
from bench.hermes_bench.report import aggregate_run, write_reports
from bench.hermes_bench.suites import get_suite_adapter
from callosa.config import CallosaConfig


_PRESETS_DIR = pathlib.Path(__file__).resolve().parent.parent / "presets"


def load_benchmark_preset(preset_spec: str) -> dict[str, Any]:
    """Load a benchmark preset JSON by path or name (e.g. 'tb2-20-domain-study')."""
    raw = (preset_spec or "").strip()
    if not raw:
        raise ValueError("Empty preset specification")
    p = pathlib.Path(raw).expanduser()
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    for cand_name in (raw, raw.replace("-", "_"), raw.replace("_", "-")):
        stem = cand_name if cand_name.endswith(".json") else f"{cand_name}.json"
        cand = _PRESETS_DIR / stem
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Benchmark preset '{preset_spec}' not found as file or under {_PRESETS_DIR}")


def _load_checkpoint(ckpt_path: pathlib.Path) -> dict[str, dict[str, TaskRunResult]]:
    if not ckpt_path.is_file():
        return {}
    try:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        out: dict[str, dict[str, TaskRunResult]] = {}
        for run_name, tmap in (raw.get("completed") or {}).items():
            out[run_name] = {tid: TaskRunResult.model_validate(tdata) for tid, tdata in tmap.items()}
        return out
    except Exception:
        return {}


def _save_checkpoint(
    ckpt_path: pathlib.Path,
    completed: dict[str, dict[str, TaskRunResult]],
    brain_counts: dict[str, tuple[int, int]],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "completed": {
            rn: {tid: tr.model_dump() for tid, tr in tmap.items()}
            for rn, tmap in completed.items()
        },
        "brain_counts": {rn: list(vals) for rn, vals in brain_counts.items()},
    }
    ckpt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_aggregates(
    run_defs: list[tuple[int, str, str, int]],
    tasks: list[BenchTask],
    completed: dict[str, dict[str, TaskRunResult]],
    brain_counts: dict[str, tuple[int, int]],
) -> list[RunAggregate]:
    aggs: list[RunAggregate] = []
    for _run_num, run_name, arm_label, arm in run_defs:
        tmap = completed.get(run_name, {})
        ordered = [tmap[t.task_id] for t in tasks if t.task_id in tmap]
        if not ordered:
            continue
        b_before, b_after = brain_counts.get(run_name, (0, 0))
        aggs.append(
            aggregate_run(
                run_name=run_name,
                arm_label=arm_label,
                arm=arm,
                tasks=ordered,
                brain_items_before=b_before,
                brain_items_after=b_after,
            )
        )
    return aggs


def run_hermes_benchmark(
    *,
    suite_name: str = "terminal-bench-2",
    limit: int = 10,
    task_ids: list[str] | None = None,
    list_tasks_only: bool = False,
    model: str = "Qwen4-35B-A3B-Unbound",
    endpoint: str = "http://127.0.0.1:8000/v1",
    reasoning: str = "medium",
    max_turns: int = 40,
    run_budget: int = 300,
    callosa_arm: int = 3,
    runs: list[int] | None = None,
    chain_brain: bool = False,
    seed_brain: str | None = None,
    warm_brain: str | None = None,
    cache_dir: str | pathlib.Path = ".bench_cache",
    output_dir: str | pathlib.Path | None = None,
    config_path: str | pathlib.Path | None = None,
    callosa_config_path: str | pathlib.Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    suite = get_suite_adapter(suite_name)
    cache_path = pathlib.Path(cache_dir).resolve()
    tasks = suite.load_tasks(limit=limit, task_ids=task_ids, cache_dir=cache_path)

    if list_tasks_only:
        return {"tasks": tasks, "suite": suite.name}

    if not tasks:
        raise RuntimeError(f"No benchmark tasks selected for suite '{suite.name}'")

    ts_slug = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    out_path = pathlib.Path(output_dir or f"bench_results/hermes_suite_{ts_slug}").resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    hermes_bin = resolve_hermes_bin()
    locira_bin = resolve_locira_bin()
    plugin_src_dir = resolve_locira_plugin_dir()
    models_dir = resolve_models_dir()

    explicit_cfg_path = pathlib.Path(callosa_config_path).expanduser().resolve() if callosa_config_path else None
    base_cfg = CallosaConfig.load(explicit_cfg_path or config_path)
    base_cfg.transport.mode = "universal_api"
    base_cfg.transport.submode = "b1"
    base_cfg.transport.endpoint = endpoint
    base_cfg.transport.model = model
    if explicit_cfg_path is None:
        base_cfg.proxy.enable_upfront_in_proxy = False
        base_cfg.proxy.hide_injected_xml_downstream = True
        base_cfg.proxy.injection_style = "inner_voice"
        base_cfg.proxy.echo_inner_voice_downstream = False
    base_cfg.proxy.cache_prompt = True
    bench_session_prefix = f"b_{ts_slug}_{uuid.uuid4().hex[:6]}_"

    selected_runs = runs or [1, 2, 3]
    run_defs = [
        (1, "run1_cold_locira", "Run 1: Stock Hermes + Cold Locira", 0),
        (2, "run2_warm_locira", "Run 2: Stock Hermes + Warm Locira", 0),
        (3, "run3_callosa_locira", f"Run 3: Hermes + Callosa (Arm {callosa_arm}) + Locira", callosa_arm),
    ]
    active_run_defs = [rd for rd in run_defs if rd[0] in selected_runs]

    print(f"[callosa-bench] Pre-preparing Docker images for {len(tasks)} tasks in {suite.name}...")
    for t in tasks:
        img = suite.prepare_task_image(t)
        print(f"  - {t.task_id}: image={img} workdir={t.workdir} difficulty={t.difficulty} category={t.category}")

    meta = {
        "suite": suite.name,
        "model": model,
        "endpoint": endpoint,
        "reasoning": reasoning,
        "max_turns": max_turns,
        "run_budget": run_budget if run_budget > 0 else "official_per_task",
        "callosa_arm": callosa_arm,
        "chain_brain": chain_brain,
        "warm_brain": warm_brain or "",
        "callosa_config": str(explicit_cfg_path or ""),
        "callosa_settings": {
            "monitor": base_cfg.monitor.model_dump(),
            "gate": base_cfg.gate.model_dump(),
            "verbs": base_cfg.verbs.model_dump(),
            "proxy": base_cfg.proxy.model_dump(),
            "subconscious_top_k": base_cfg.locira.subconscious_top_k,
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    ckpt_path = out_path / "checkpoint.json"
    completed = _load_checkpoint(ckpt_path) if resume else {}
    brain_counts: dict[str, tuple[int, int]] = {}

    snap_locira_home = out_path / "brain_after_run1" / "locira_home"
    snap_project_dir = out_path / "brain_after_run1" / "project"
    run2_locira_home = out_path / "run2_warm_locira" / "locira_home"
    run2_project_dir = out_path / "run2_warm_locira" / "project"
    warm_brain_home = resolve_warm_brain_home(warm_brain, locira_bin=locira_bin) if warm_brain else None
    warm_is_ctxpack = warm_brain_home is not None and warm_brain_home.is_file() and warm_brain_home.suffix == ".ctxpack"

    if warm_brain_home is not None and 1 not in selected_runs and not snap_locira_home.is_dir():
        if warm_is_ctxpack:
            import_ctxpack_into_brain(
                warm_brain_home,
                snap_locira_home,
                snap_project_dir,
                locira_bin=locira_bin,
                models_dir=models_dir,
                llm_endpoint=endpoint,
                model=model,
            )
        else:
            clone_brain(warm_brain_home, None, snap_locira_home, snap_project_dir)
            init_empty_brain(
                snap_locira_home,
                snap_project_dir,
                locira_bin=locira_bin,
                models_dir=models_dir,
                llm_endpoint=endpoint,
                model=model,
            )

    for run_num, run_name, arm_label, arm in active_run_defs:
        run_dir = out_path / run_name
        run_locira_home = run_dir / "locira_home"
        run_project_dir = run_dir / "project"
        run_completed = completed.setdefault(run_name, {})

        if run_num == 1:
            if not (resume and (run_locira_home / "config.toml").exists()):
                if seed_brain:
                    seed_p = pathlib.Path(seed_brain).expanduser().resolve()
                    seed_home = seed_p / "locira_home" if (seed_p / "locira_home").is_dir() else seed_p
                    seed_proj = seed_p / "project" if (seed_p / "project").is_dir() else seed_p.parent
                    clone_brain(seed_home, seed_proj, run_locira_home, run_project_dir)
                else:
                    init_empty_brain(
                        run_locira_home,
                        run_project_dir,
                        locira_bin=locira_bin,
                        models_dir=models_dir,
                        llm_endpoint=endpoint,
                        model=model,
                    )
        elif run_num == 2:
            if not (resume and (run_locira_home / "config.toml").exists()):
                if snap_locira_home.is_dir():
                    clone_brain(snap_locira_home, snap_project_dir, run_locira_home, run_project_dir)
                else:
                    init_empty_brain(
                        run_locira_home,
                        run_project_dir,
                        locira_bin=locira_bin,
                        models_dir=models_dir,
                        llm_endpoint=endpoint,
                        model=model,
                    )
        elif run_num == 3:
            if not (resume and (run_locira_home / "config.toml").exists()):
                if chain_brain and run2_locira_home.is_dir():
                    clone_brain(run2_locira_home, run2_project_dir, run_locira_home, run_project_dir)
                elif snap_locira_home.is_dir():
                    clone_brain(snap_locira_home, snap_project_dir, run_locira_home, run_project_dir)
                else:
                    init_empty_brain(
                        run_locira_home,
                        run_project_dir,
                        locira_bin=locira_bin,
                        models_dir=models_dir,
                        llm_endpoint=endpoint,
                        model=model,
                    )

        b_before = count_brain_items(run_locira_home, run_project_dir, locira_bin=locira_bin, models_dir=models_dir)
        print(f"\n[callosa-bench] === {arm_label} (start brain items: {b_before}) ===")

        run_cfg = base_cfg.model_copy(deep=True)

        @contextlib.contextmanager
        def _maybe_locira_server():
            if arm > 0:
                with EphemeralLociraServer(
                    locira_bin=locira_bin,
                    locira_home=run_locira_home,
                    project_dir=run_project_dir,
                    models_dir=models_dir,
                ) as srv:
                    run_cfg.locira.backend = "http"
                    run_cfg.locira.server_url = srv.base_url
                    run_cfg.locira.enable_telemetry = True
                    perm_db = run_locira_home / "permanent" / "brain.db"
                    if perm_db.is_file():
                        run_cfg.locira.permanent_db_path = str(perm_db)
                    for proj_name in ("memory.db", "brain.db"):
                        proj_db = run_project_dir / ".locira" / proj_name
                        if proj_db.is_file():
                            run_cfg.locira.project_db_path = str(proj_db)
                            break
                    yield
            else:
                yield

        with _maybe_locira_server():
            mounted = ["permanent", "project"] if arm > 0 else []
            try:
                with MeteringProxyServer(
                    config=run_cfg,
                    arm=arm,
                    upstream_endpoint=endpoint,
                    mounted_brains=mounted,
                    traces_dir=run_dir / "traces",
                    metrics_jsonl_path=run_dir / "proxy_metrics.jsonl",
                    max_completion_tokens=24576,
                ) as proxy:
                    for idx, task in enumerate(tasks, 1):
                        if resume and task.task_id in run_completed:
                            tr_prev = run_completed[task.task_id]
                            print(f"  [{idx}/{len(tasks)}] {task.task_id}: RESUMED ({'PASS' if tr_prev.passed else 'FAIL'})")
                            continue

                        eff_budget = run_budget if run_budget > 0 else task.agent_timeout_s
                        print(f"  [{idx}/{len(tasks)}] Running {task.task_id} ({task.difficulty} / {task.category}, budget={eff_budget}s)...")
                        tr = run_hermes_task(
                            task=task,
                            run_name=run_name,
                            arm_label=arm_label,
                            suite=suite,
                            proxy=proxy,
                            locira_home=run_locira_home,
                            project_dir=run_project_dir,
                            run_artifacts_dir=run_dir,
                            hermes_bin=hermes_bin,
                            locira_bin=locira_bin,
                            plugin_src_dir=plugin_src_dir,
                            models_dir=models_dir,
                            model=model,
                            reasoning=reasoning,
                            max_turns=max_turns,
                            run_budget=run_budget,
                            record_run1_memory=(run_num == 1),
                            session_prefix=bench_session_prefix,
                        )
                        run_completed[task.task_id] = tr
                        status = "PASS" if tr.passed else ("TIMEOUT" if tr.timed_out else "FAIL")
                        print(
                            f"    -> {status} | tok={tr.total_tokens:,} (cache={tr.cache_rate_pct:.1f}%) "
                            f"| time={tr.elapsed_s:.1f}s | tools={tr.tool_calls} | callosa(S/I/V)={tr.callosa_scans}/{tr.callosa_intuitions}/{tr.callosa_verbs}"
                        )

                        b_now = count_brain_items(run_locira_home, run_project_dir, locira_bin=locira_bin, models_dir=models_dir)
                        brain_counts[run_name] = (b_before, b_now)
                        _save_checkpoint(ckpt_path, completed, brain_counts)
                        write_reports(out_path, meta, _build_aggregates(active_run_defs, tasks, completed, brain_counts), tasks)
            finally:
                cleanup_containers_by_prefix(bench_session_prefix)

        if run_num == 1:
            print("[callosa-bench] Running `locira sleep` to consolidate Run 1 memories before snapshotting...")
            try:
                run_locira_cli(
                    locira_bin,
                    run_locira_home,
                    run_project_dir,
                    ["sleep"],
                    models_dir=models_dir,
                    use_project=True,
                    timeout=320,
                )
            except Exception as exc:
                print(f"[callosa-bench] Warning: locira sleep finished with non-fatal note: {exc}")
            if warm_brain_home is not None:
                if warm_is_ctxpack:
                    print(f"[callosa-bench] Merging .ctxpack '{warm_brain}' ({warm_brain_home}) into Run 2/3 snapshot...")
                    clone_brain(run_locira_home, run_project_dir, snap_locira_home, snap_project_dir)
                    import_ctxpack_into_brain(
                        warm_brain_home,
                        snap_locira_home,
                        snap_project_dir,
                        locira_bin=locira_bin,
                        models_dir=models_dir,
                        llm_endpoint=endpoint,
                        model=model,
                    )
                else:
                    print(f"[callosa-bench] Merging warm brain '{warm_brain}' ({warm_brain_home}) into Run 2/3 snapshot...")
                    clone_brain(warm_brain_home, run_project_dir, snap_locira_home, snap_project_dir)
                    init_empty_brain(
                        snap_locira_home,
                        snap_project_dir,
                        locira_bin=locira_bin,
                        models_dir=models_dir,
                        llm_endpoint=endpoint,
                        model=model,
                    )
            else:
                clone_brain(run_locira_home, run_project_dir, snap_locira_home, snap_project_dir)

        b_after = count_brain_items(run_locira_home, run_project_dir, locira_bin=locira_bin, models_dir=models_dir)
        brain_counts[run_name] = (b_before, b_after)
        _save_checkpoint(ckpt_path, completed, brain_counts)

    aggregates = _build_aggregates(active_run_defs, tasks, completed, brain_counts)
    paths = write_reports(out_path, meta, aggregates, tasks)
    return {
        "output_dir": str(out_path),
        "paths": {k: str(v) for k, v in paths.items()},
        "aggregates": aggregates,
        "summary_md": (out_path / "SUMMARY.md").read_text(encoding="utf-8"),
    }


def add_hermes_bench_subparser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = subparsers.add_parser(
        "hermes-bench",
        help="Run 3-arm Hermes + Locira + Callosa benchmark on Terminal-Bench 2.0 or SWE-bench Verified Mini",
    )
    p.add_argument("--preset", default="", help="Optional benchmark preset name or JSON path (e.g. tb2-20-domain-study)")
    p.add_argument(
        "--suite",
        default="terminal-bench-2",
        choices=["terminal-bench-2", "swebench-verified-mini"],
        help="Public benchmark suite (default: terminal-bench-2)",
    )
    p.add_argument("--limit", type=int, default=10, help="Number of tasks to run (default: 10)")
    p.add_argument("--tasks", default="", help="Optional comma-separated task IDs to run")
    p.add_argument("--list-tasks", action="store_true", help="List selected tasks and exit")
    p.add_argument("--model", default="Qwen4-35B-A3B-Unbound", help="Model name served by endpoint")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1", help="Upstream OpenAI-compatible base URL")
    p.add_argument("--reasoning", default=None, help="Hermes reasoning effort (default: medium or preset default)")
    p.add_argument("--max-turns", type=int, default=None, help="Max agent turns per task (default: 40 or preset default)")
    p.add_argument(
        "--run-budget",
        type=int,
        default=None,
        help="Wall-clock budget per task in seconds; pass 0 to use each task's official benchmark timeout (default: 300 or preset default)",
    )
    p.add_argument("--callosa-arm", type=int, default=3, choices=[2, 3, 4], help="Callosa arm for Run 3 (default: 3)")
    p.add_argument("--runs", default="1,2,3", help="Comma-separated run numbers to execute (default: 1,2,3)")
    p.add_argument("--chain-brain", action="store_true", help="Have Run 3 inherit Run 2's brain instead of Run 1 snapshot")
    p.add_argument("--seed-brain", default="", help="Optional existing Locira home/project path to seed Run 1")
    p.add_argument("--warm-brain", default="", help="Locira brain name (e.g. coding-core-v1), directory path, or .ctxpack file to load into Run 2 & Run 3")
    p.add_argument("--cache-dir", default=".bench_cache", help="Cache directory for cloned/downloaded datasets")
    p.add_argument("--output-dir", default="", help="Output directory for reports, traces, and brain snapshots")
    p.add_argument(
        "--callosa-config",
        default="",
        help="Optional Callosa TOML config file (disables hardcoded benchmark auto-tuning overrides)",
    )
    p.add_argument("--resume", action="store_true", help="Resume an existing output-dir from checkpoint.json")
    return p


def cli_main(args: argparse.Namespace) -> None:
    suite_name = args.suite
    task_ids = [t.strip() for t in (args.tasks or "").split(",") if t.strip()] or None
    reasoning = args.reasoning
    max_turns = args.max_turns
    run_budget = args.run_budget
    if getattr(args, "preset", ""):
        preset = load_benchmark_preset(args.preset)
        if preset.get("suite"):
            suite_name = str(preset["suite"])
        if task_ids is None and preset.get("tasks"):
            task_ids = [str(t) for t in preset["tasks"]]
        defs = preset.get("default_settings") or {}
        if reasoning is None and defs.get("reasoning"):
            reasoning = str(defs["reasoning"])
        if max_turns is None and defs.get("max_turns") is not None:
            max_turns = int(defs["max_turns"])
        if run_budget is None and defs.get("run_budget") is not None:
            run_budget = int(defs["run_budget"])
    reasoning = reasoning or "medium"
    max_turns = 40 if max_turns is None else max_turns
    run_budget = 300 if run_budget is None else run_budget
    runs = [int(r.strip()) for r in (args.runs or "1,2,3").split(",") if r.strip()]
    out = run_hermes_benchmark(
        suite_name=suite_name,
        limit=args.limit,
        task_ids=task_ids,
        list_tasks_only=bool(args.list_tasks),
        model=args.model,
        endpoint=args.endpoint,
        reasoning=reasoning,
        max_turns=max_turns,
        run_budget=run_budget,
        callosa_arm=args.callosa_arm,
        runs=runs,
        chain_brain=bool(args.chain_brain),
        seed_brain=args.seed_brain or None,
        warm_brain=args.warm_brain or None,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir or None,
        config_path=getattr(args, "config", None),
        callosa_config_path=getattr(args, "callosa_config", None) or None,
        resume=bool(args.resume),
    )
    if args.list_tasks:
        print(f"Suite: {out['suite']} ({len(out['tasks'])} tasks)")
        for i, t in enumerate(out["tasks"], 1):
            print(f"  {i:2d}. {t.task_id} | difficulty={t.difficulty} | category={t.category} | image={t.docker_image}")
        return
    print("\n" + out["summary_md"])
    print(f"Reports saved to: {out['output_dir']}")
