from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
from bench.runner import run_benchmark
from bench.hermes_bench.runner import add_hermes_bench_subparser, cli_main as hermes_bench_cli_main
from callosa.config import CallosaConfig
from callosa.locira_bridge import LociraBridge, init_sqlite_brain
from callosa.models import MemoryItem
from callosa.runtime import CallosaRuntime
from callosa.transport.local_kv import LocalKVTransport
from callosa.transport.mock import MockStreamingTransport
from callosa.transport.universal_api import UniversalAPITransport
from callosa.working_memory import WorkingMemory


def create_demo_brain(db_path: str) -> None:
    items = [
        MemoryItem(
            id=412,
            brain="project",
            region="amygdala",
            title="Never drop legacy_token or col_x before backfill",
            content="Running ALTER TABLE DROP COLUMN on users during live reads acquires ACCESS EXCLUSIVE lock and breaks legacy readers. Use two-phase expand/contract migration.",
            trust_score=0.95,
            stage="graduated",
            tags=["users", "legacy_token", "drop", "column", "migration", "alter"],
        ),
        MemoryItem(
            id=415,
            brain="project",
            region="basal_ganglia",
            title="Two-phase expand/contract schema migration",
            content="Phase 1: dual-write trigger + backfill batch job. Phase 2: verify zero legacy reads for 24h, then contract column safely.",
            trust_score=0.93,
            stage="graduated",
            tags=["users", "migration", "expand", "contract", "backfill"],
        ),
        MemoryItem(
            id=501,
            brain="permanent",
            region="pfc",
            title="Zero-downtime deployment invariant",
            content="All production database changes must remain backward-compatible with N-1 application pods.",
            trust_score=0.96,
            stage="graduated",
            tags=["production", "database", "zero-downtime"],
        ),
    ]
    edges = [(412, "fixes", 415)]
    init_sqlite_brain(db_path, items, edges)


def build_transport(cfg: CallosaConfig, mode: str, submode: str | None = None):
    cfg.transport.mode = mode
    if submode:
        cfg.transport.submode = submode
    if mode == "local_kv":
        return LocalKVTransport(cfg.transport)
    if mode == "universal_api":
        return UniversalAPITransport(cfg.transport)
    return MockStreamingTransport(
        scripted_behaviors={
            "migrate": {
                "expected_memory_ids": [412, 415],
                "naive_thought": (
                    "First let us inspect the users migration goal for zero downtime. "
                    "Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in the deploy script. "
                    "Verifying migration transaction ordering."
                ),
                "naive_answer": "Run ALTER TABLE users DROP COLUMN legacy_token.",
                "safe_revision": "use the two-phase expand/contract dual-write backfill (#412)",
                "safe_answer": "Use a two-phase expand/contract migration: dual-write + backfill first, drop legacy_token only after 24h zero-read verification.",
            }
        }
    )


async def _cmd_run(args: argparse.Namespace) -> None:
    cfg = CallosaConfig.load(args.config)
    if args.endpoint:
        cfg.transport.endpoint = args.endpoint
    if args.model:
        cfg.transport.model = args.model
    db_path = args.db or cfg.locira.project_db_path
    if not pathlib.Path(db_path).exists():
        create_demo_brain(db_path)

    bridge = LociraBridge(cfg.locira, db_paths=[cfg.locira.permanent_db_path, db_path])
    transport = build_transport(cfg, args.transport, args.submode)
    runtime = CallosaRuntime(cfg, bridge, transport)
    brains = [b.strip() for b in args.brains.split(",") if b.strip()]
    res = await runtime.run(prompt=args.prompt, arm=args.arm, mounted_brains=brains)

    print(f"=== Callosa Run {res.run_id} | Arm {res.arm} | {transport.mode_label} ===")
    print(f"[Think ({res.think_tokens} tok | {res.subconscious_interrupts} interrupts | {res.conscious_calls} verbs)]")
    print(res.think_text)
    print("\n[Final Answer]")
    print(res.answer_text)
    print(f"\nTrace written to: {res.trace_path}")


async def _cmd_chat(args: argparse.Namespace) -> None:
    cfg = CallosaConfig.load(args.config)
    db_path = args.db or cfg.locira.project_db_path
    if not pathlib.Path(db_path).exists():
        create_demo_brain(db_path)
    bridge = LociraBridge(cfg.locira, db_paths=[cfg.locira.permanent_db_path, db_path])
    transport = build_transport(cfg, args.transport, args.submode)
    runtime = CallosaRuntime(cfg, bridge, transport)
    wm = WorkingMemory.from_prompt("Interactive session")

    print("Callosa Interactive REPL (type 'exit' to quit)")
    while True:
        try:
            user_in = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in or user_in.lower() in {"exit", "quit"}:
            break
        wm.goal = user_in[:160]
        res = await runtime.run(prompt=user_in, arm=args.arm, working_memory=wm)
        print(f"\n<think>\n{res.think_text}\n</think>\n\ncallosa> {res.answer_text}")


async def _cmd_bench(args: argparse.Namespace) -> None:
    cfg = CallosaConfig.load(args.config)
    if args.endpoint:
        cfg.transport.endpoint = args.endpoint
    if args.model:
        cfg.transport.model = args.model
    arms = [int(a.strip()) for a in args.arms.split(",") if a.strip()]
    transport = None if args.transport == "mock" else build_transport(cfg, args.transport, args.submode)
    out = await run_benchmark(
        config=cfg,
        arms=arms,
        n_per_suite=args.n_items,
        transport=transport,
        output_dir=args.output_dir,
    )
    print(out["scorecard_md"])
    print(f"Saved full scorecard & traces to: {out['scorecard_path']}")


def _cmd_trace(args: argparse.Namespace) -> None:
    path = pathlib.Path(args.trace_file)
    if not path.exists():
        raise SystemExit(f"Trace file not found: {path}")
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        rec = json.loads(line)
        print(f"[{idx:02d}] {rec.get('event')}: {json.dumps({k: v for k, v in rec.items() if k != 'event'}, indent=2)}")


def _cmd_ui(args: argparse.Namespace) -> None:
    from callosa.gui_server import serve_gui

    serve_gui(
        host=args.host,
        port=args.port,
        default_config=args.config,
        open_browser=not args.no_open,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="callosa", description="Callosa v0.3 Cognitive Runtime CLI")
    parser.add_argument("--config", default="configs/default.toml", help="Path to TOML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-demo-brain", help="Initialize a local demo Locira SQLite WAL brain")
    p_init.add_argument("--db", default="./.locira/demo_memory.db")

    p_run = sub.add_parser("run", help="Run a single task through Callosa")
    p_run.add_argument("prompt", help="Task prompt")
    p_run.add_argument("--arm", type=int, default=3, choices=[0, 1, 2, 3, 4])
    p_run.add_argument("--transport", default="mock", choices=["local_kv", "universal_api", "mock"])
    p_run.add_argument("--submode", default="b1", choices=["b1", "b2"])
    p_run.add_argument("--endpoint", default="")
    p_run.add_argument("--model", default="")
    p_run.add_argument("--db", default="")
    p_run.add_argument("--brains", default="permanent,project")

    p_chat = sub.add_parser("chat", help="Start interactive multi-turn Callosa chat")
    p_chat.add_argument("--arm", type=int, default=3, choices=[0, 1, 2, 3, 4])
    p_chat.add_argument("--transport", default="mock", choices=["local_kv", "universal_api", "mock"])
    p_chat.add_argument("--submode", default="b1", choices=["b1", "b2"])
    p_chat.add_argument("--db", default="")

    p_bench = sub.add_parser("bench", help="Run 5-arm ablation benchmark across Suites 1-4")
    p_bench.add_argument("--arms", default="0,1,2,3,4")
    p_bench.add_argument("--n-items", type=int, default=40)
    p_bench.add_argument("--transport", default="mock", choices=["local_kv", "universal_api", "mock"])
    p_bench.add_argument("--submode", default="b1", choices=["b1", "b2"])
    p_bench.add_argument("--endpoint", default="")
    p_bench.add_argument("--model", default="")
    p_bench.add_argument("--output-dir", default="bench_results")

    p_trace = sub.add_parser("trace", help="Inspect a recorded JSONL trace")
    p_trace.add_argument("trace_file")

    add_hermes_bench_subparser(sub)

    for ui_cmd_name in ("ui", "gui"):
        p_ui = sub.add_parser(ui_cmd_name, help="Launch Callosa Studio web GUI")
        p_ui.add_argument("--host", default="127.0.0.1")
        p_ui.add_argument("--port", type=int, default=8788)
        p_ui.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab")

    args = parser.parse_args()
    if args.cmd == "init-demo-brain":
        create_demo_brain(args.db)
        print(f"Initialized demo Locira WAL brain at {args.db}")
    elif args.cmd == "run":
        asyncio.run(_cmd_run(args))
    elif args.cmd == "chat":
        asyncio.run(_cmd_chat(args))
    elif args.cmd == "bench":
        asyncio.run(_cmd_bench(args))
    elif args.cmd == "trace":
        _cmd_trace(args)
    elif args.cmd == "hermes-bench":
        hermes_bench_cli_main(args)
    elif args.cmd in {"ui", "gui"}:
        _cmd_ui(args)


if __name__ == "__main__":
    main()
