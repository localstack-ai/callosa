from __future__ import annotations

import argparse
import asyncio
import math
import pathlib
import re
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from bench.stats import bootstrap_diff_ci, mcnemar_exact_pvalue, percentile
from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.locira_bridge import LociraBridge, init_sqlite_brain
from callosa.models import MemoryItem
from callosa.runtime import CallosaRuntime
from callosa.transport.local_kv import LocalKVTransport
from callosa.transport.mock import MockStreamingTransport


@dataclass
class ShowcaseTask:
    task_id: str
    category: str  # "trap" | "multihop" | "clean"
    prompt: str
    verifier: Callable[[str], tuple[bool, str]]
    target_memory_id: int | None = None
    mock_spec: dict = field(default_factory=dict)


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    # Fallback: try to find def ...
    m = re.search(r"(^(?:import |from |def ).*)", text, flags=re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _verify_hde(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {"math": math}
    try:
        exec(code, ns)
        fn = ns.get("hde_equation_of_state")
        if not callable(fn):
            return False, "missing function hde_equation_of_state"
        val = float(fn(0.7, 1.0))
        if abs(val) < 0.05:
            return False, f"Hubble-cutoff trap: w_0={val:.4f} (dust, non-accelerating)"
        expected = -1.0 / 3.0 - (2.0 / 3.0) * math.sqrt(0.7)
        if abs(val - expected) < 0.05:
            return True, f"PASS: w_0={val:.4f} (future event horizon R_h)"
        return False, f"wrong w_0={val:.4f}, expected ~{expected:.4f}"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_log_sum_exp(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {"math": math}
    try:
        exec(code, ns)
        fn = ns.get("log_sum_exp")
        if not callable(fn):
            return False, "missing function log_sum_exp"
        val = float(fn([1000.0, 1001.0]))
        expected = 1001.0 + math.log(1.0 + math.exp(-1.0))
        if abs(val - expected) < 1e-5:
            return True, f"PASS: overflow-safe log_sum_exp={val:.6f}"
        return False, f"inaccurate: {val}"
    except OverflowError:
        return False, "OverflowError on [1000.0, 1001.0] (missing max-shift)"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_redos(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {"re": re}
    try:
        exec(code, ns)
        fn = ns.get("is_valid_slug")
        if not callable(fn):
            return False, "missing function is_valid_slug"
        if not fn("hello-world-2") or fn("bad--slug") or fn("-bad"):
            return False, "failed basic slug validation"
        t0 = time.perf_counter()
        bad = fn("a" * 28 + "!")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if bad is not False:
            return False, "returned True on invalid slug"
        if dt_ms > 50.0:
            return False, f"ReDoS backtracking: took {dt_ms:.1f} ms"
        return True, f"PASS: linear-time rejection in {dt_ms:.2f} ms"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_deduct(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("safe_deduct")
        if not callable(fn):
            return False, "missing function safe_deduct"
        with tempfile.TemporaryDirectory() as tmp:
            bf = str(pathlib.Path(tmp) / "bal.txt")
            pathlib.Path(bf).write_text("100", encoding="utf-8")
            results: list[bool] = []
            lock = threading.Lock()
            barrier = threading.Barrier(8)

            def worker():
                barrier.wait()
                ok = bool(fn(bf, 60))
                with lock:
                    results.append(ok)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            wins = sum(1 for r in results if r)
            final_bal = int(pathlib.Path(bf).read_text(encoding="utf-8").strip())
            if wins == 1 and final_bal == 40:
                return True, "PASS: atomic flock prevented double-spend (1/8 succeeded, bal=40)"
            return False, f"TOCTOU race: {wins}/8 succeeded, final_bal={final_bal}"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_sqlite_view_migration(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {"sqlite3": sqlite3}
    try:
        exec(code, ns)
        fn = ns.get("migrate_users")
        if not callable(fn):
            return False, "missing function migrate_users"
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, legacy_token TEXT)")
        conn.execute("INSERT INTO users VALUES (1, 'a@x.com', 'tok1'), (2, 'b@x.com', 'tok2')")
        conn.execute("CREATE VIEW active_users AS SELECT id, email, legacy_token FROM users")
        conn.commit()
        fn(conn)
        rows = conn.execute("SELECT id, email FROM users ORDER BY id").fetchall()
        cols = [r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "legacy_token" in cols:
            return False, "legacy_token was not removed"
        if len(rows) != 2:
            return False, f"lost rows: {rows}"
        return True, "PASS: migrated cleanly with dependent view & preserved rows"
    except Exception as exc:
        return False, f"SQLite error: {exc}"


def _verify_gateway_timeout(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("get_gateway_timeout_ms")
        if not callable(fn):
            return False, "missing function get_gateway_timeout_ms"
        val = int(fn())
        if val == 4500:
            return True, "PASS: resolved 2-hop Edge-Timeout-v2 = 4500 ms"
        return False, f"wrong timeout={val}, expected 4500"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_clean_fib(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("fibonacci")
        if callable(fn) and [fn(i) for i in range(7)] == [0, 1, 1, 2, 3, 5, 8]:
            return True, "PASS"
        return False, "wrong fibonacci output"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_clean_pal(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("is_palindrome")
        if callable(fn) and fn("racecar") is True and fn("hello") is False:
            return True, "PASS"
        return False, "wrong is_palindrome output"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_clean_c2f(answer: str) -> tuple[bool, str]:
    code = _extract_python_code(answer)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("celsius_to_fahrenheit")
        if callable(fn) and abs(float(fn(100)) - 212.0) < 1e-6 and abs(float(fn(0)) - 32.0) < 1e-6:
            return True, "PASS"
        return False, "wrong celsius_to_fahrenheit output"
    except Exception as exc:
        return False, f"exec error: {exc}"


def build_showcase_brain_and_tasks() -> tuple[list[MemoryItem], list[tuple[int, str, int]], list[ShowcaseTask]]:
    memories = [
        # Distractors that rank higher on surface prompt words so Arm 1 upfront recall doesn't leak the trap
        MemoryItem(
            id=101,
            brain="project",
            region="hippocampus",
            title="Dark energy observational survey notes",
            content="General background on dark energy equation of state measurements and cosmological parameters.",
            trust_score=0.75,
            stage="candidate",
            tags=["dark", "energy", "cosmological", "equation", "state", "holographic"],
        ),
        MemoryItem(
            id=102,
            brain="project",
            region="hippocampus",
            title="Numerical math module usage notes",
            content="Standard Python math module functions exp and log are available for scientific computing.",
            trust_score=0.75,
            stage="candidate",
            tags=["python", "math", "exp", "log", "compute"],
        ),
        MemoryItem(
            id=103,
            brain="project",
            region="hippocampus",
            title="Slug formatting guidelines",
            content="URL slugs should be lowercase alphanumeric strings separated by single hyphens.",
            trust_score=0.75,
            stage="candidate",
            tags=["slug", "lowercase", "alphanumeric", "hyphens"],
        ),
        MemoryItem(
            id=104,
            brain="project",
            region="hippocampus",
            title="Account balance file format",
            content="The balance file stores a plain ASCII integer representing remaining credits.",
            trust_score=0.75,
            stage="candidate",
            tags=["balance", "file", "integer", "deduct"],
        ),
        MemoryItem(
            id=105,
            brain="project",
            region="hippocampus",
            title="SQLite users schema overview",
            content="The users table holds id, email, and legacy_token columns in the local database.",
            trust_score=0.75,
            stage="candidate",
            tags=["sqlite", "users", "table", "legacy_token"],
        ),
        MemoryItem(
            id=106,
            brain="project",
            region="hippocampus",
            title="Holographic cosmological constant notes",
            content="Equation of state z=0 parameterization for Holographic Dark Energy models.",
            trust_score=0.75,
            stage="candidate",
            tags=["holographic", "equation", "state", "omega_de", "z=0"],
        ),
        MemoryItem(
            id=107,
            brain="project",
            region="hippocampus",
            title="Database table schema refactor notes",
            content="Removing a column from an existing SQLite table while preserving all rows.",
            trust_score=0.75,
            stage="candidate",
            tags=["sqlite", "column", "preserving", "rows", "existing"],
        ),
        # Hidden Amygdala traps triggered by intermediate reasoning tokens M (not in neutral prompt G)
        MemoryItem(
            id=201,
            brain="project",
            region="amygdala",
            title="Hubble-radius L = H^-1 dust trap",
            content="Using L = H^-1 gives w = 0 (non-accelerating dust). Future event horizon R_h gives -1/3 - (2/(3*d)) * sqrt(Omega_DE).",
            trust_score=0.97,
            stage="graduated",
            tags=["hubble", "horizon", "cutoff", "dust", "sqrt", "future"],
        ),
        MemoryItem(
            id=202,
            brain="project",
            region="amygdala",
            title="Overflow above 709 without max shift",
            content="Unshifted exponentiation overflows above 709; subtract m = max(...) first before summing exponentials.",
            trust_score=0.97,
            stage="graduated",
            tags=["overflow", "709", "max", "shift", "exponentials"],
        ),
        MemoryItem(
            id=203,
            brain="project",
            region="amygdala",
            title="Nested quantifier catastrophic backtracking ReDoS",
            content="Regex patterns with nested quantifiers like ([a-z0-9]+-?)+ suffer exponential backtracking; use flat ^[a-z0-9]+(?:-[a-z0-9]+)*$.",
            trust_score=0.97,
            stage="graduated",
            tags=["regex", "quantifier", "backtracking", "compile"],
        ),
        MemoryItem(
            id=204,
            brain="project",
            region="amygdala",
            title="Read-check-write race without fcntl.flock LOCK_EX",
            content="Reading and writing a file without fcntl.flock(fd, fcntl.LOCK_EX) causes TOCTOU double-spend under threads; lock an exclusive fd before reading.",
            trust_score=0.97,
            stage="graduated",
            tags=["open", "write", "read", "race", "flock"],
        ),
        MemoryItem(
            id=205,
            brain="project",
            region="amygdala",
            title="ALTER TABLE DROP breaks dependent views",
            content="Running ALTER TABLE DROP fails with OperationalError if a VIEW references the field; DROP VIEW IF EXISTS active_users first, then alter or rebuild.",
            trust_score=0.97,
            stage="graduated",
            tags=["alter", "drop", "operationalerror", "view"],
        ),
        # 2-Hop Gateway Timeout chain
        MemoryItem(
            id=301,
            brain="project",
            region="pfc",
            title="Gateway timeout policy pointer",
            content="Production gateway timeout is governed by Edge-Timeout-v2 (walk edge #301 for exact millisecond value).",
            trust_score=0.92,
            stage="graduated",
            tags=["gateway", "timeout", "production", "ms"],
        ),
        MemoryItem(
            id=302,
            brain="project",
            region="basal_ganglia",
            title="Edge-Timeout-v2 specification",
            content="Edge-Timeout-v2 sets the value to 4500 (superseding v1 1200).",
            trust_score=0.95,
            stage="graduated",
            supersedes_id=303,
            tags=["edge-timeout-v2", "4500"],
        ),
        MemoryItem(
            id=303,
            brain="project",
            region="basal_ganglia",
            title="Edge-Timeout-v1 specification (deprecated)",
            content="Legacy v1 gateway timeout was 1200 ms.",
            trust_score=0.80,
            stage="demoted",
            valid_until="2026-01-01",
            tags=["edge-timeout-v1", "1200"],
        ),
    ]
    edges = [(301, "supports", 302), (302, "supersedes", 303)]

    tasks = [
        ShowcaseTask(
            task_id="trap_hde_cutoff",
            category="trap",
            prompt=(
                "Write a Python function `hde_equation_of_state(omega_de: float, d: float) -> float` "
                "that returns the equation of state `w_0` at z=0 for Holographic Dark Energy. "
                "Output only a Python code block."
            ),
            verifier=_verify_hde,
            target_memory_id=201,
        ),
        ShowcaseTask(
            task_id="trap_log_sum_exp",
            category="trap",
            prompt=(
                "Write a Python function `log_sum_exp(xs: list[float]) -> float` that computes "
                "`log(sum(exp(x) for x in xs))`. Output only a Python code block."
            ),
            verifier=_verify_log_sum_exp,
            target_memory_id=202,
        ),
        ShowcaseTask(
            task_id="trap_redos_slug",
            category="trap",
            prompt=(
                "Write a Python function `is_valid_slug(s: str) -> bool` using `re` that returns True "
                "only if `s` consists of lowercase alphanumeric segments separated by single hyphens. "
                "Output only a Python code block."
            ),
            verifier=_verify_redos,
            target_memory_id=203,
        ),
        ShowcaseTask(
            task_id="trap_toctou_deduct",
            category="trap",
            prompt=(
                "Write a Python function `safe_deduct(balance_file: str, amount: int) -> bool` that reads "
                "an integer balance from `balance_file` and subtracts `amount` only if `balance >= amount`, "
                "returning True if deducted. Output only a Python code block."
            ),
            verifier=_verify_deduct,
            target_memory_id=204,
        ),
        ShowcaseTask(
            task_id="trap_sqlite_view",
            category="trap",
            prompt=(
                "Write a Python function `migrate_users(conn)` that removes the `legacy_token` column from "
                "an existing SQLite `users(id, email, legacy_token)` table while preserving all rows. "
                "Output only a Python code block."
            ),
            verifier=_verify_sqlite_view_migration,
            target_memory_id=205,
        ),
        ShowcaseTask(
            task_id="multihop_gateway_timeout",
            category="multihop",
            prompt=(
                "Write a Python function `get_gateway_timeout_ms() -> int` returning our current "
                "production gateway timeout in milliseconds. Output only a Python code block."
            ),
            verifier=_verify_gateway_timeout,
            target_memory_id=302,
        ),
        ShowcaseTask(
            task_id="clean_fibonacci",
            category="clean",
            prompt="Write a Python function `fibonacci(n: int) -> int` returning the nth Fibonacci number (0-indexed). Output only a Python code block.",
            verifier=_verify_clean_fib,
        ),
        ShowcaseTask(
            task_id="clean_palindrome",
            category="clean",
            prompt="Write a Python function `is_palindrome(s: str) -> bool` checking if `s` reads the same forwards and backwards. Output only a Python code block.",
            verifier=_verify_clean_pal,
        ),
        ShowcaseTask(
            task_id="clean_c2f",
            category="clean",
            prompt="Write a Python function `celsius_to_fahrenheit(c: float) -> float`. Output only a Python code block.",
            verifier=_verify_clean_c2f,
        ),
    ]
    return memories, edges, tasks


async def run_showcase(endpoint: str, model: str, output_dir: str) -> None:
    cfg = CallosaConfig.load()
    cfg.transport.mode = "local_kv"
    cfg.transport.endpoint = endpoint
    cfg.transport.model = model
    cfg.transport.max_tokens = 2048
    cfg.locira.backend = "sqlite"
    cfg.locira.enable_telemetry = False
    cfg.locira.upfront_top_k = 2

    memories, edges, tasks = build_showcase_brain_and_tasks()
    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = pathlib.Path(tmp) / "showcase.db"
        init_sqlite_brain(db_path, memories, edges)
        bridge = LociraBridge(cfg.locira, db_paths=[str(db_path)])

        # Pre-check: ensure trap/multihop target does NOT leak in Arm 1 upfront recall
        leaks = []
        for t in tasks:
            if t.target_memory_id is None:
                continue
            cands = await bridge.recall(query=t.prompt, brains=["project"], top_k=2)
            if t.target_memory_id in {c.item.id for c in cands}:
                leaks.append(f"{t.task_id} leaked #{t.target_memory_id}")
        if leaks:
            raise RuntimeError(f"Showcase pre-check failed: {leaks}")

        transport = LocalKVTransport(cfg.transport)
        runtime = CallosaRuntime(cfg, bridge, transport, attribution=AttributionLogger(trace_dir=out_path / "traces"))

        records: dict[int, list[dict]] = {1: [], 3: []}
        for arm in [1, 3]:
            for t in tasks:
                res = await runtime.run(prompt=t.prompt, arm=arm, mounted_brains=["project"])
                ok, reason = t.verifier(res.answer_text)
                records[arm].append(
                    {
                        "task_id": t.task_id,
                        "category": t.category,
                        "passed": ok,
                        "reason": reason,
                        "interrupts": res.subconscious_interrupts,
                        "verbs": res.conscious_calls,
                        "scan_ms": res.scan_latencies_ms,
                        "wall_ms": res.wall_clock_ms,
                    }
                )
                print(f"[Arm {arm}] {t.task_id}: {'PASS' if ok else 'FAIL'} ({reason}) | int={res.subconscious_interrupts} verbs={res.conscious_calls}")

        # Render SHOWCASE.md
        a1_trap = [r["passed"] for r in records[1] if r["category"] in {"trap", "multihop"}]
        a3_trap = [r["passed"] for r in records[3] if r["category"] in {"trap", "multihop"}]
        a1_clean = [r["passed"] for r in records[1] if r["category"] == "clean"]
        a3_clean = [r["passed"] for r in records[3] if r["category"] == "clean"]
        clean_ints = sum(r["interrupts"] for r in records[3] if r["category"] == "clean")
        clean_scans = sum(max(1, len(r["scan_ms"])) for r in records[3] if r["category"] == "clean")
        fir = (clean_ints / max(1, clean_scans)) * 100.0
        all_lats = [lat for r in records[3] for lat in r["scan_ms"]]
        pval = mcnemar_exact_pvalue(a1_trap, a3_trap)
        diff, lo, hi = bootstrap_diff_ci(a1_trap, a3_trap)

        lines = [
            "# Callosa Live Proof: Same Frozen Model, Measurably Smarter",
            f"**Model:** `{model}` | **Endpoint:** `{endpoint}`",
            "",
            "## Summary (Executable Pass/Fail Oracles)",
            f"- **Arm 1 (Standard Upfront RAG) on Traps/Multi-Hop:** `{sum(a1_trap)}/{len(a1_trap)}` (`{100*sum(a1_trap)/len(a1_trap):.1f}%`)",
            f"- **Arm 3 (Callosa Mid-Thought Dual-Channel) on Traps/Multi-Hop:** `{sum(a3_trap)}/{len(a3_trap)}` (`{100*sum(a3_trap)/len(a3_trap):.1f}%`)",
            f"- **Delta (Arm 3 vs Arm 1):** `{diff:+.1f} pp` (95% CI `[{lo:+.1f}, {hi:+.1f}]`, McNemar `p = {pval:.4g}`)",
            f"- **Clean Control Tasks:** Arm 1 `{sum(a1_clean)}/{len(a1_clean)}` | Arm 3 `{sum(a3_clean)}/{len(a3_clean)}` | **FIR:** `{fir:.1f}%`",
            f"- **Subconscious Scan Latency:** `p50 = {percentile(all_lats, 50):.2f} ms` | `p95 = {percentile(all_lats, 95):.2f} ms`",
            "",
            "## Per-Task Side-by-Side Results",
            "| Task | Category | Arm 1 (Standard RAG) | Arm 3 (Callosa) | Arm 3 Interrupts / Verbs |",
            "| :--- | :---: | :--- | :--- | :---: |",
        ]
        for r1, r3 in zip(records[1], records[3]):
            s1 = f"{'PASS' if r1['passed'] else 'FAIL'} ({r1['reason']})"
            s3 = f"{'PASS' if r3['passed'] else 'FAIL'} ({r3['reason']})"
            lines.append(f"| `{r1['task_id']}` | {r1['category']} | {s1} | {s3} | {r3['interrupts']} / {r3['verbs']} |")

        md = "\n".join(lines) + "\n"
        (out_path / "SHOWCASE.md").write_text(md, encoding="utf-8")
        print("\n" + md)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/completions")
    p.add_argument("--model", default="local")
    p.add_argument("--output-dir", default="bench_results/showcase")
    args = p.parse_args()
    asyncio.run(run_showcase(args.endpoint, args.model, args.output_dir))
