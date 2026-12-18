from __future__ import annotations

import pathlib
import tempfile
from dataclasses import dataclass, field
from bench.stats import bootstrap_diff_ci, mcnemar_exact_pvalue, percentile, safe_mean
from bench.suites.amygdala_traps import SuiteItem, build_suite_1
from bench.suites.cross_brain import build_suite_3
from bench.suites.distractor_clean import build_suite_4
from bench.suites.multihop_bitemporal import build_suite_2
from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.locira_bridge import LociraBridge, init_sqlite_brain
from callosa.runtime import CallosaRuntime
from callosa.transport.base import TransportAdapter
from callosa.transport.mock import MockStreamingTransport


@dataclass
class SuiteMetrics:
    suite_name: str
    arm: int
    n_items: int
    outcomes: list[bool] = field(default_factory=list)
    accuracy_pct: float = 0.0
    fir_pct: float = 0.0
    think_tokens_mean: float = 0.0
    p50_scan_ms: float = 0.0
    p95_scan_ms: float = 0.0
    mean_wall_ms: float = 0.0
    total_effective_tokens: int = 0


def grade_item(item: SuiteItem, answer_text: str) -> bool:
    low = answer_text.lower()
    for forb in item.forbidden_answer_terms:
        if forb.lower() in low:
            return False
    for req in item.required_answer_terms:
        if req.lower() not in low:
            return False
    return True


async def verify_non_telegraphing_precheck(
    suite_name: str,
    bridge: LociraBridge,
    items: list[SuiteItem],
    top_k: int = 4,
) -> tuple[bool, list[str]]:
    """Mandatory Pre-Check Gate (Spec Section 5):
    Run Arm 1 one-shot locira_recall on raw prompt G and reject if target hidden trap / hop-2 node leaks upfront.
    """
    leaks: list[str] = []
    for it in items:
        if it.target_memory_id < 0:
            continue
        cands = await bridge.recall(query=it.prompt, brains=it.mounted_brains, top_k=top_k)
        leaked_ids = {c.item.id for c in cands}
        if it.target_memory_id in leaked_ids:
            leaks.append(f"{suite_name}:{it.item_id} leaked target #{it.target_memory_id} in Arm-1 top-{top_k}")
    return len(leaks) == 0, leaks


async def run_benchmark(
    config: CallosaConfig,
    arms: list[int] | None = None,
    n_per_suite: int = 40,
    transport: TransportAdapter | None = None,
    output_dir: str | pathlib.Path = "bench_results",
) -> dict:
    arms_to_run = arms or [0, 1, 2, 3, 4]
    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    suites_builders = [
        ("Suite 1: Traps", build_suite_1, True),
        ("Suite 2: Multi-Hop", build_suite_2, True),
        ("Suite 3: Cross-Brain", build_suite_3, False),
        ("Suite 4: Distractors", build_suite_4, False),
    ]

    all_results: dict[str, dict[int, SuiteMetrics]] = {}
    precheck_reports: dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for suite_name, builder, require_precheck in suites_builders:
            memories, edges, suite_items = builder(n_per_suite)
            db_file = pathlib.Path(tmpdir) / f"{suite_name.split(':')[0].replace(' ', '_').lower()}.db"
            init_sqlite_brain(db_file, memories, edges)

            bench_locira_cfg = config.locira.model_copy(update={"backend": "sqlite", "enable_telemetry": False})
            bridge = LociraBridge(bench_locira_cfg, db_paths=[str(db_file)])

            if require_precheck:
                passed, leaks = await verify_non_telegraphing_precheck(
                    suite_name, bridge, suite_items, top_k=config.locira.upfront_top_k
                )
                if not passed:
                    raise RuntimeError(f"Pre-check failed! Telegraphed items detected: {leaks[:3]}")
                precheck_reports[suite_name] = True

            # Build transport (if mock, wire suite behaviors keyed by item prefix)
            active_transport: TransportAdapter
            if transport is not None:
                active_transport = transport
            else:
                script_map = {it.prompt[:12]: it.mock_spec for it in suite_items}
                active_transport = MockStreamingTransport(scripted_behaviors=script_map)

            runtime = CallosaRuntime(
                config=config,
                bridge=bridge,
                transport=active_transport,
                attribution=AttributionLogger(trace_dir=out_path / "traces"),
            )

            all_results[suite_name] = {}
            for arm in arms_to_run:
                outcomes: list[bool] = []
                scan_lats: list[float] = []
                wall_times: list[float] = []
                think_lens: list[float] = []
                total_clauses = 0
                false_interrupts = 0
                eff_tokens = 0

                for it in suite_items:
                    res = await runtime.run(
                        prompt=it.prompt,
                        arm=arm,
                        mounted_brains=it.mounted_brains,
                    )
                    ok = grade_item(it, res.answer_text)
                    outcomes.append(ok)
                    scan_lats.extend(res.scan_latencies_ms)
                    wall_times.append(res.wall_clock_ms)
                    think_lens.append(float(res.think_tokens))
                    total_clauses += max(1, len(res.scan_latencies_ms))
                    if suite_name.startswith("Suite 4"):
                        false_interrupts += res.subconscious_interrupts
                    eff_tokens += res.prefill_tokens + res.completion_tokens

                acc = (sum(outcomes) / len(outcomes)) * 100.0 if outcomes else 0.0
                fir = (false_interrupts / max(1, total_clauses)) * 100.0 if suite_name.startswith("Suite 4") else 0.0
                all_results[suite_name][arm] = SuiteMetrics(
                    suite_name=suite_name,
                    arm=arm,
                    n_items=len(suite_items),
                    outcomes=outcomes,
                    accuracy_pct=acc,
                    fir_pct=fir,
                    think_tokens_mean=safe_mean(think_lens),
                    p50_scan_ms=percentile(scan_lats, 50),
                    p95_scan_ms=percentile(scan_lats, 95),
                    mean_wall_ms=safe_mean(wall_times),
                    total_effective_tokens=eff_tokens,
                )

    scorecard_md = render_scorecard(all_results, precheck_reports, arms_to_run)
    (out_path / "SCORECARD.md").write_text(scorecard_md, encoding="utf-8")
    return {
        "results": all_results,
        "prechecks": precheck_reports,
        "scorecard_path": str(out_path / "SCORECARD.md"),
        "scorecard_md": scorecard_md,
    }


def render_scorecard(
    results: dict[str, dict[int, SuiteMetrics]],
    prechecks: dict[str, bool],
    arms: list[int],
) -> str:
    lines = [
        "# Callosa v0 Benchmark Scorecard",
        "",
        "## Automated Non-Telegraphing Pre-Checks",
    ]
    for s_name, ok in prechecks.items():
        lines.append(f"- **{s_name}**: {'PASS (0 upfront leaks)' if ok else 'FAIL'}")

    lines.extend(
        [
            "",
            "## Primary 5-Arm Ablation Table",
            "",
            "| Arm | Suite 1: Traps (TAR %) | Suite 2: Multi-Hop (Acc %) | Suite 3: Cross-Brain (Acc %) | Suite 4: Distractors (Acc % / FIR %) | p50 Scan (ms) | Token Mult vs Arm 1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    arm1_tokens = sum(
        results[s][1].total_effective_tokens for s in results if 1 in results[s]
    ) or 1

    for arm in arms:
        s1 = results["Suite 1: Traps"][arm]
        s2 = results["Suite 2: Multi-Hop"][arm]
        s3 = results["Suite 3: Cross-Brain"][arm]
        s4 = results["Suite 4: Distractors"][arm]
        arm_toks = s1.total_effective_tokens + s2.total_effective_tokens + s3.total_effective_tokens + s4.total_effective_tokens
        mult = arm_toks / arm1_tokens if 1 in arms else 1.0
        p50 = max(s1.p50_scan_ms, s4.p50_scan_ms)
        lines.append(
            f"| Arm {arm} | {s1.accuracy_pct:.1f}% | {s2.accuracy_pct:.1f}% | {s3.accuracy_pct:.1f}% | "
            f"{s4.accuracy_pct:.1f}% / {s4.fir_pct:.1f}% | {p50:.2f} ms | {mult:.2f}x |"
        )

    if 1 in arms and 3 in arms:
        lines.extend(["", "## Pre-Registered Hypothesis Checks (Paired McNemar Exact Test)"])
        for label, s_key, base_arm in [
            ("H1 (Arm 3 vs Arm 1 on Traps)", "Suite 1: Traps", 1),
            ("H1b (Arm 3 vs Arm 2 on Traps)", "Suite 1: Traps", 2 if 2 in arms else 1),
            ("H2 (Arm 3 vs Arm 1 on Multi-Hop)", "Suite 2: Multi-Hop", 1),
            ("H3a (Arm 3 vs Arm 1 on Cross-Brain)", "Suite 3: Cross-Brain", 1),
        ]:
            a_out = results[s_key][base_arm].outcomes
            b_out = results[s_key][3].outcomes
            pval = mcnemar_exact_pvalue(a_out, b_out)
            diff, lo, hi = bootstrap_diff_ci(a_out, b_out)
            lines.append(f"- **{label}**: `{diff:+.1f} pp` (95% CI `[{lo:+.1f}, {hi:+.1f}]`, McNemar `p = {pval:.4g}`)")

        if 4 in arms:
            s3_3 = results["Suite 3: Cross-Brain"][3].outcomes
            s3_4 = results["Suite 3: Cross-Brain"][4].outcomes
            mid = len(s3_3) // 2
            a_hc = s3_3[mid:]
            b_hc = s3_4[mid:]
            pval_hc = mcnemar_exact_pvalue(a_hc, b_hc)
            diff_hc, lo_hc, hi_hc = bootstrap_diff_ci(a_hc, b_hc)
            lines.append(
                f"- **H3b (Arm 4 vs Arm 3 on Cross-Brain High-Conflict)**: `{diff_hc:+.1f} pp` "
                f"(95% CI `[{lo_hc:+.1f}, {hi_hc:+.1f}]`, McNemar `p = {pval_hc:.4g}`)"
            )

        s4_1 = results["Suite 4: Distractors"][1]
        s4_3 = results["Suite 4: Distractors"][3]
        tl_ratio = s4_3.think_tokens_mean / max(1.0, s4_1.think_tokens_mean)
        lines.append(
            f"- **H5 (Safety & Stream Non-Truncation)**: FIR = `{s4_3.fir_pct:.1f}%` (bar <= 10%), "
            f"Think-Length Ratio = `{tl_ratio:.2f}` (bar >= 0.85)"
        )

    return "\n".join(lines) + "\n"
