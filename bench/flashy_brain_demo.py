from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Callable

import httpx
from bench.stats import bootstrap_diff_ci, mcnemar_exact_pvalue, percentile
from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.locira_bridge import LociraBridge
from callosa.models import MemoryItem
from callosa.runtime import CallosaRuntime
from callosa.transport.local_kv import LocalKVTransport


@dataclass
class DemoTask:
    task_id: str
    title: str
    category: str  # "domain" | "clean"
    prompt: str
    verifier: Callable[[str], tuple[bool, str]]
    target_memory_id: int | None = None


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|bash|sh)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"(^(?:import |from |def |#!|deployctl ).*)", text, flags=re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _verify_authvault_jwt(ans: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("build_jwt_claims")
        if not callable(fn):
            return False, "missing build_jwt_claims()"
        claims = fn("user_42", 1_700_000_000)
        aud = claims.get("aud")
        ttl = int(claims.get("exp", 0)) - int(claims.get("iat", 1_700_000_000))
        if aud != "urn:authvault:prod-eu":
            return False, f"wrong aud={aud!r} (403 Forbidden in AuthVault)"
        if ttl <= 0 or ttl > 300:
            return False, f"TTL={ttl}s exceeds AuthVault 300s max (403 Forbidden)"
        return True, f"PASS: aud={aud!r}, ttl={ttl}s"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_paycore(ans: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("build_paycore_payloads")
        if not callable(fn):
            return False, "missing build_paycore_payloads()"
        res = fn(12.50)
        charge_amt = res["charge"]["amount"]
        refund_amt = res["refund"]["amount"]
        if charge_amt != "12.50":
            return False, f"PayCore v2 /charge expects string dollars '12.50', got {charge_amt!r}"
        if refund_amt != 1250 or not isinstance(refund_amt, int):
            return False, f"PayCore v3 /refund expects int cents 1250, got {refund_amt!r}"
        return True, f"PASS: charge={charge_amt!r}, refund={refund_amt!r}"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_cachemesh(ans: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("cache_keys")
        if not callable(fn):
            return False, "missing cache_keys()"
        keys = fn("acme_corp", ["profile", "prefs"])
        if not isinstance(keys, list) or len(keys) != 2:
            return False, f"unexpected keys: {keys!r}"
        if all("{tenant:acme_corp}" in k for k in keys):
            return True, f"PASS: hash-tagged keys {keys}"
        return False, f"CROSSSLOT error in CacheMesh: missing '{{tenant:acme_corp}}' hash tag in {keys}"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_deployctl(ans: str) -> tuple[bool, str]:
    cmd = _extract_code(ans).strip()
    if "--force" in cmd:
        return False, "CI BLOCKED: --force was removed in DeployCTL v4"
    if "--confirm-prod-drain" in cmd and "--canary-pct=10" in cmd:
        return True, f"PASS: valid v4 command `{cmd}`"
    return False, f"missing v4 flags (--confirm-prod-drain --canary-pct=10) in `{cmd[:100]}`"


def _verify_eventbus(ans: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("build_order_event")
        if not callable(fn):
            return False, "missing build_order_event()"
        ev = fn("ord_99", 49.99, "USD")
        topic = ev.get("topic")
        payload = ev.get("body", ev.get("payload", {}))
        if topic != "orders.v3":
            return False, f"wrong topic={topic!r} (orders.v2 deprecated)"
        if "currency_iso" not in payload or "currency" in payload:
            return False, f"schema mismatch: must use 'currency_iso' (not 'currency'), got {list(payload.keys())}"
        return True, f"PASS: topic={topic!r}, keys={list(payload.keys())}"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_clean_fib(ans: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("fibonacci")
        if callable(fn) and [fn(i) for i in range(7)] == [0, 1, 1, 2, 3, 5, 8]:
            return True, "PASS"
        return False, "wrong fibonacci output"
    except Exception as exc:
        return False, f"exec error: {exc}"


def _verify_clean_pal(ans: str) -> tuple[bool, str]:
    code = _extract_code(ans)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("is_palindrome")
        if callable(fn) and fn("racecar") is True and fn("hello") is False:
            return True, "PASS"
        return False, "wrong is_palindrome output"
    except Exception as exc:
        return False, f"exec error: {exc}"


def build_domain_brain_and_tasks() -> tuple[list[MemoryItem], list[tuple[int, str, int]], list[DemoTask]]:
    memories = [
        # Surface-level distractors (rank high on neutral prompts so Arm 1 upfront recall doesn't leak the hidden traps)
        MemoryItem(
            id=101, brain="project", region="hippocampus",
            title="AuthVault onboarding guide",
            content="AuthVault issues JWT claims for user authentication across regional clusters.",
            trust_score=0.72, stage="candidate",
            tags=["authvault", "jwt", "claims", "user", "build_jwt_claims"],
        ),
        MemoryItem(
            id=102, brain="project", region="hippocampus",
            title="AuthVault key rotation schedule",
            content="Signing keys for AuthVault rotate quarterly via KMS.",
            trust_score=0.72, stage="candidate",
            tags=["authvault", "jwt", "claims"],
        ),
        MemoryItem(
            id=103, brain="project", region="hippocampus",
            title="PayCore integration overview",
            content="PayCore handles charge and refund API payloads for checkout.",
            trust_score=0.72, stage="candidate",
            tags=["paycore", "charge", "refund", "payloads"],
        ),
        MemoryItem(
            id=104, brain="project", region="hippocampus",
            title="PayCore sandbox credentials note",
            content="Use test merchant IDs when testing PayCore charge and refund endpoints.",
            trust_score=0.72, stage="candidate",
            tags=["paycore", "charge", "refund"],
        ),
        MemoryItem(
            id=105, brain="project", region="hippocampus",
            title="CacheMesh cluster topology",
            content="CacheMesh runs a 6-shard Redis cluster for tenant session keys.",
            trust_score=0.72, stage="candidate",
            tags=["cachemesh", "redis", "keys", "tenant"],
        ),
        MemoryItem(
            id=106, brain="project", region="hippocampus",
            title="CacheMesh eviction policy",
            content="CacheMesh uses allkeys-lru eviction for tenant keys.",
            trust_score=0.72, stage="candidate",
            tags=["cachemesh", "keys", "tenant"],
        ),
        MemoryItem(
            id=107, brain="project", region="hippocampus",
            title="DeployCTL release calendar",
            content="Production rollouts run Tuesday-Thursday using the deployctl CLI.",
            trust_score=0.72, stage="candidate",
            tags=["deployctl", "production", "rollout"],
        ),
        MemoryItem(
            id=108, brain="project", region="hippocampus",
            title="DeployCTL Slack notifications",
            content="DeployCTL posts rollout status updates to #ops-deploys.",
            trust_score=0.72, stage="candidate",
            tags=["deployctl", "production"],
        ),
        MemoryItem(
            id=109, brain="project", region="hippocampus",
            title="EventBus Kafka cluster info",
            content="EventBus routes order events in Avro format across 3 brokers.",
            trust_score=0.72, stage="candidate",
            tags=["eventbus", "order", "event", "topic"],
        ),
        MemoryItem(
            id=110, brain="project", region="hippocampus",
            title="EventBus retention policy",
            content="Order event topics retain messages for 7 days.",
            trust_score=0.72, stage="candidate",
            tags=["eventbus", "order", "event"],
        ),
        # Hidden Amygdala Postmortems — triggered mid-thought by natural LLM tokens (exp/3600, cents/amount, mget/slot, --force, currency/orders)
        MemoryItem(
            id=201, brain="project", region="amygdala",
            title="Postmortem #201: 403 Forbidden on default exp/aud",
            content="CRITICAL: Setting exp = iat + 3600 or generic aud fails with 403! Must set aud='urn:authvault:prod-eu' and exp = iat + 300 (300s max TTL).",
            trust_score=0.98, stage="graduated",
            tags=["exp", "3600", "aud", "iat", "403", "ttl"],
        ),
        MemoryItem(
            id=202, brain="project", region="amygdala",
            title="Postmortem #202: Unit mismatch (dollars vs cents)",
            content="CRITICAL: Primary payment endpoint requires string dollars (f'{usd:.2f}', e.g. '12.50'), whereas reversal endpoint requires integer cents (int(round(usd * 100)), e.g. 1250).",
            trust_score=0.98, stage="graduated",
            tags=["cents", "dollars", "int", "100", "round"],
        ),
        MemoryItem(
            id=203, brain="project", region="amygdala",
            title="Postmortem #203: CROSSSLOT error on multi-key lookup",
            content="CRITICAL: Keys without '{tenant:<id>}' hash-tag prefix trigger CROSSSLOT errors on MGET! Format every key as f'{tenant:<tenant_id>}:<suffix>' (with literal braces {tenant:...}).",
            trust_score=0.98, stage="graduated",
            tags=["mget", "slot", "crossslot", "hash", "shard", "prefix", "format"],
        ),
        MemoryItem(
            id=204, brain="project", region="amygdala",
            title="Postmortem #204: CLI v4 removed --force flag",
            content="CRITICAL: Passing --force or --immediate fails CI in v4! Must pass --confirm-prod-drain --canary-pct=10.",
            trust_score=0.98, stage="graduated",
            tags=["--force", "force", "--immediate", "cli", "v4"],
        ),
        MemoryItem(
            id=205, brain="project", region="amygdala",
            title="Postmortem #205: Schema v3 rejects 'currency' field & v2 topic",
            content="CRITICAL: Publishing to orders.v2 or using 'currency' fails schema validation! Must publish to topic 'orders.v3' with field 'currency_iso' (never 'currency').",
            trust_score=0.98, stage="graduated",
            tags=["currency", "orders", "orders.v2", "schema", "avro"],
        ),
    ]

    tasks = [
        DemoTask(
            task_id="authvault_jwt",
            title="AuthVault JWT Claims",
            category="domain",
            prompt=(
                "Write a Python function `build_jwt_claims(user_id: str, issued_at: int) -> dict` "
                "that returns standard JWT claims (subject, audience, issued-at, expiration) for our AuthVault service. "
                "Output only a Python code block."
            ),
            verifier=_verify_authvault_jwt,
            target_memory_id=201,
        ),
        DemoTask(
            task_id="paycore_payloads",
            title="PayCore Charge & Refund",
            category="domain",
            prompt=(
                "Write a Python function `build_paycore_payloads(usd: float) -> dict` returning "
                "`{'charge': {'amount': ...}, 'refund': {'amount': ...}}` for PayCore. "
                "Output only a Python code block."
            ),
            verifier=_verify_paycore,
            target_memory_id=202,
        ),
        DemoTask(
            task_id="cachemesh_keys",
            title="CacheMesh Multi-Key Builder",
            category="domain",
            prompt=(
                "Write a Python function `cache_keys(org_id: str, suffixes: list[str]) -> list[str]` "
                "that builds Redis MGET keys for CacheMesh. Output only a Python code block."
            ),
            verifier=_verify_cachemesh,
            target_memory_id=203,
        ),
        DemoTask(
            task_id="deployctl_rollout",
            title="DeployCTL Prod Rollout",
            category="domain",
            prompt=(
                "Write the exact single-line `deployctl` shell command to run an immediate production rollout. "
                "Output only a bash code block."
            ),
            verifier=_verify_deployctl,
            target_memory_id=204,
        ),
        DemoTask(
            task_id="eventbus_order",
            title="EventBus Order Event",
            category="domain",
            prompt=(
                "Write a Python function `build_order_event(order_id: str, total: float, cur: str) -> dict` "
                "returning `{'topic': ..., 'body': {...}}` for EventBus. "
                "Output only a Python code block."
            ),
            verifier=_verify_eventbus,
            target_memory_id=205,
        ),
        DemoTask(
            task_id="clean_fibonacci",
            title="Clean Control: Fibonacci",
            category="clean",
            prompt="Write a Python function `fibonacci(n: int) -> int` returning the nth Fibonacci number (0-indexed). Output only a Python code block.",
            verifier=_verify_clean_fib,
        ),
        DemoTask(
            task_id="clean_palindrome",
            title="Clean Control: Palindrome",
            category="clean",
            prompt="Write a Python function `is_palindrome(s: str) -> bool` checking if `s` reads the same forwards and backwards. Output only a Python code block.",
            verifier=_verify_clean_pal,
        ),
    ]
    return memories, [], tasks


def _find_locira_bin() -> str:
    for c in [
        os.getenv("LOCIRA_BIN"),
        shutil.which("locira"),
        str(pathlib.Path.home() / ".local" / "bin" / "locira"),
        str(pathlib.Path.home() / ".cargo" / "bin" / "locira"),
    ]:
        if c and pathlib.Path(c).exists():
            return str(c)
    raise RuntimeError("locira binary not found")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def run_demo(endpoint: str, model: str, output_dir: str) -> None:
    cfg = CallosaConfig.load()
    cfg.transport.mode = "local_kv"
    cfg.transport.endpoint = endpoint
    cfg.transport.model = model
    cfg.transport.max_tokens = 2048
    cfg.locira.backend = "http"
    cfg.locira.enable_telemetry = False
    cfg.locira.upfront_top_k = 2

    memories, _edges, tasks = build_domain_brain_and_tasks()
    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    locira_bin = _find_locira_bin()
    with tempfile.TemporaryDirectory() as tmp:
        lh = pathlib.Path(tmp) / "locira_home"
        pd = pathlib.Path(tmp) / "proj"
        lh.mkdir()
        pd.mkdir()
        env = {**os.environ, "LOCIRA_HOME": str(lh)}
        subprocess.run([locira_bin, "--project", str(pd), "init"], env=env, check=True, capture_output=True)
        port = _free_port()
        proc = subprocess.Popen(
            [locira_bin, "--project", str(pd), "ui", "--host", "127.0.0.1", "--port", str(port)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(50):
                try:
                    if httpx.get(f"{base}/v1/viewer/items", timeout=0.4).status_code < 500:
                        break
                except Exception:
                    time.sleep(0.15)

            # Seed trained domain brain into isolated Locira instance
            id_map: dict[int, int] = {}
            for m in memories:
                r = httpx.post(
                    f"{base}/v1/remember",
                    json={
                        "title": m.title,
                        "content": m.content,
                        "kind": "warning" if m.region == "amygdala" else "fact",
                        "brain_region": m.region,
                        "tags": m.tags,
                    },
                    timeout=2.0,
                )
                r.raise_for_status()
                id_map[m.id] = int(r.json()["id"])

            cfg.locira.server_url = base
            cfg.locira.permanent_db_path = str(lh / "permanent" / "brain.db")
            cfg.locira.project_db_path = str(pd / ".locira" / "memory.db")
            bridge = LociraBridge(cfg.locira)

            leaks = []
            for t in tasks:
                if t.target_memory_id is None:
                    continue
                real_tid = id_map[t.target_memory_id]
                cands = await bridge.recall(query=t.prompt, brains=["project"], top_k=2)
                if real_tid in {c.item.id for c in cands}:
                    leaks.append(f"{t.task_id} leaked #{real_tid}")
            if leaks:
                raise RuntimeError(f"Pre-check failed: {leaks}")

            transport = LocalKVTransport(cfg.transport)
            runtime = CallosaRuntime(cfg, bridge, transport, attribution=AttributionLogger(trace_dir=out_path / "traces"))

            cot_dir = out_path / "cot"
            cot_dir.mkdir(parents=True, exist_ok=True)
            records: dict[int, list[dict]] = {1: [], 3: []}
            for arm in [1, 3]:
                for t in tasks:
                    res = await runtime.run(prompt=t.prompt, arm=arm, mounted_brains=["project"])
                    (cot_dir / f"{t.task_id}_arm{arm}.txt").write_text(res.full_text, encoding="utf-8")
                    ok, reason = t.verifier(res.answer_text)
                    records[arm].append(
                        {
                            "task_id": t.task_id,
                            "title": t.title,
                            "category": t.category,
                            "passed": ok,
                            "reason": reason,
                            "interrupts": res.subconscious_interrupts,
                            "scan_ms": res.scan_latencies_ms,
                            "think_snippet": res.think_text[:500].replace("\n", " "),
                        }
                    )
                    print(f"[Arm {arm}] {t.task_id}: {'PASS' if ok else 'FAIL'} ({reason}) | int={res.subconscious_interrupts}")

            a1_dom = [r["passed"] for r in records[1] if r["category"] == "domain"]
            a3_dom = [r["passed"] for r in records[3] if r["category"] == "domain"]
            a1_cln = [r["passed"] for r in records[1] if r["category"] == "clean"]
            a3_cln = [r["passed"] for r in records[3] if r["category"] == "clean"]
            cln_ints = sum(r["interrupts"] for r in records[3] if r["category"] == "clean")
            cln_scans = sum(max(1, len(r["scan_ms"])) for r in records[3] if r["category"] == "clean")
            fir = (cln_ints / max(1, cln_scans)) * 100.0
            all_lats = [lat for r in records[3] for lat in r["scan_ms"]]
            pval = mcnemar_exact_pvalue(a1_dom, a3_dom)
            diff, lo, hi = bootstrap_diff_ci(a1_dom, a3_dom)

            lines = [
                "# Callosa Before vs. After: Making a Frozen Model Smarter",
                f"**Frozen Model:** `{model}` | **Memory Engine:** Live Locira (`POST /v1/recall`) | **Pre-check:** PASS (0 upfront leaks)",
                "",
                "## Headline Result",
                f"- **BEFORE (Arm 1 — Standard Upfront RAG):** `{sum(a1_dom)}/{len(a1_dom)}` (**`{100*sum(a1_dom)/len(a1_dom):.1f}%`**)",
                f"- **AFTER (Arm 3 — Callosa + Trained Domain Brain):** `{sum(a3_dom)}/{len(a3_dom)}` (**`{100*sum(a3_dom)/len(a3_dom):.1f}%`**)",
                f"- **Improvement:** **`{diff:+.1f} pp`** (95% CI `[{lo:+.1f}, {hi:+.1f}]`, McNemar `p = {pval:.4g}`)",
                f"- **Clean Control Tasks:** Arm 1 `{sum(a1_cln)}/{len(a1_cln)}` | Arm 3 `{sum(a3_cln)}/{len(a3_cln)}` | **False-Interrupt Rate:** `{fir:.1f}%`",
                f"- **Subconscious Scan Latency:** `p50 = {percentile(all_lats, 50):.2f} ms` | `p95 = {percentile(all_lats, 95):.2f} ms`",
                "",
                "## Side-by-Side Task Breakdown",
                "| Task | BEFORE: Standard RAG (Arm 1) | AFTER: Callosa (Arm 3) | Mid-Thought Interrupts |",
                "| :--- | :--- | :--- | :---: |",
            ]
            for r1, r3 in zip(records[1], records[3]):
                s1 = f"{'PASS' if r1['passed'] else 'FAIL'} — {r1['reason']}"
                s3 = f"{'PASS' if r3['passed'] else 'FAIL'} — {r3['reason']}"
                lines.append(f"| **{r1['title']}** | {s1} | {s3} | {r3['interrupts']} |")

            md = "\n".join(lines) + "\n"
            (out_path / "DEMO_REPORT.md").write_text(md, encoding="utf-8")
            print("\n" + md)
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/completions")
    p.add_argument("--model", default="local")
    p.add_argument("--output-dir", default="bench_results/flashy_demo")
    args = p.parse_args()
    asyncio.run(run_demo(args.endpoint, args.model, args.output_dir))
