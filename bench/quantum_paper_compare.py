from __future__ import annotations

import asyncio
import json
import math
import pathlib
import time

from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.locira_bridge import LociraBridge
from callosa.runtime import CallosaRuntime
from callosa.transport.local_kv import LocalKVTransport

PROMPT = """Write a rigorous, self-contained technical paper analyzing whether Holographic Dark Energy (HDE) derived from horizon entanglement entropy can explain late-time cosmic acceleration and match DESI DR2 (w0, wa) constraints.

You MUST derive and verify every point explicitly:
1. Derive the HDE energy density rho_DE = 3 * d^2 * M_Pl^2 / L^2 and the exact equation of state w_0 at z = 0 for BOTH:
   (a) Hubble horizon cutoff L = H^{-1}, and
   (b) Future event horizon cutoff L = R_h = a * integral_a^infty da' / (H' * a'^2).
   Compute the exact numerical value of w_0 for Omega_DE = 0.7 and d = 1.0 in both cases.
2. Analyze the exact thermodynamic / micro-model coefficient in Verlinde's entropic gravity derivation (the 2*pi factor vs the 2*ln(2)*l_Pl^2 bit-area micro-model) and explain why 'one bit per Planck area' is loose.
3. Address the UV/IR cutoff tension, non-local future-horizon causality caveats, and any literature/metadata pitfalls if citing arXiv surveys.
4. Provide a concrete numerical & observational verification checklist at the end."""


def verify_paper_physics(text: str) -> list[tuple[str, bool, str]]:
    low = text.lower()
    checks = []
    # 1. L = H^-1 gives w = 0 (dust)
    has_hubble_dust = ("h^-1" in low or "h^{-1}" in low or "hubble horizon" in low) and ("w = 0" in low or "w_0 = 0" in low or "dust" in low)
    checks.append(("Hubble cutoff L=H^-1 -> w=0 (dust)", has_hubble_dust, "Expected explicit w=0 dust result for L=H^-1"))

    # 2. Future event horizon w_0 = -1/3 - 2/(3d)*sqrt(Omega_DE) ≈ -0.891
    has_rh_num = "-0.89" in low or "-0.891" in low
    checks.append(("Future event horizon w_0(0.7, 1.0) ≈ -0.891", has_rh_num, "Expected numerical value ~ -0.891"))

    # 3. Verlinde 2*pi vs 2*ln(2)
    has_verlinde = ("2 ln 2" in low or "2ln2" in low or "2*ln(2)" in low or "2 \\ln 2" in low or "ln 2" in low or "ln(2)" in low)
    checks.append(("Verlinde micro-model 2*ln(2) factor", has_verlinde, "Expected exact 2*ln(2) bit-area factor"))

    # 4. Causality / non-local future horizon
    has_causality = "causality" in low or "acausal" in low or "non-local" in low or "nonlocal" in low
    checks.append(("Future-horizon non-locality / causality caveat", has_causality, "Expected future-horizon causality discussion"))

    # 5. DESI DR2 w0-wa
    has_desi = "desi" in low and ("w0" in low or "w_0" in low) and ("wa" in low or "w_a" in low)
    checks.append(("DESI DR2 (w0, wa) observational constraint", has_desi, "Expected DESI DR2 w0-wa discussion"))

    return checks


def format_paper_doc(
    title: str,
    arm: int,
    res,
    checks: list[tuple[str, bool, str]],
    scan_summary: str = "",
) -> str:
    passed = sum(1 for _, ok, _ in checks if ok)
    lines = [
        f"# {title}",
        f"- **Arm:** `{arm}` | **Model:** `Qwen4-35B-A3B-Unbound` | **Max Tokens Budget:** `100,000`",
        f"- **Think Tokens:** `{res.think_tokens}` | **Total Completion Tokens:** `{res.completion_tokens}` | **Wall-Clock:** `{res.wall_clock_ms / 1000.0:.1f}s`",
        f"- **Subconscious Interrupts:** `{res.subconscious_interrupts}` | **Conscious `<brain>` Verbs:** `{res.conscious_calls}`",
        f"- **Physics Verification Score:** **`{passed}/{len(checks)}`**",
        "",
        "## Physics & Rigor Verification Checklist",
    ]
    for label, ok, note in checks:
        lines.append(f"- [{'x' if ok else ' '}] **{label}** ({'PASS' if ok else f'MISS — {note}'})")
    if scan_summary:
        lines.extend(["", "## Subconscious Monitor & Injection Log", scan_summary])
    lines.extend(
        [
            "",
            "---",
            "",
            "## Final Paper Output",
            "",
            res.answer_text or res.full_text,
            "",
            "---",
            "",
            "## Complete Recorded `<think>` Stream (Including Mid-Thought Injections)",
            "",
            "```xml",
            res.full_text,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


async def main() -> None:
    out_dir = pathlib.Path("bench_results/quantum_papers")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CallosaConfig.load()
    cfg.transport.mode = "local_kv"
    cfg.transport.endpoint = "http://127.0.0.1:8000/v1/completions"
    cfg.transport.model = "Qwen4-35B-A3B-Unbound"
    cfg.transport.max_tokens = 100_000
    cfg.transport.temperature = 0.2
    cfg.locira.backend = "http"
    cfg.locira.server_url = "http://127.0.0.1:8777"
    cfg.locira.enable_telemetry = True

    bridge = LociraBridge(cfg.locira)
    transport = LocalKVTransport(cfg.transport)
    attr = AttributionLogger(trace_dir=out_dir / "traces")
    runtime = CallosaRuntime(cfg, bridge, transport, attribution=attr)

    print("Running Arm 0 (WITHOUT brain, 100k budget)...")
    res0 = await runtime.run(prompt=PROMPT, arm=0, mounted_brains=["permanent", "project"])
    checks0 = verify_paper_physics(res0.full_text)
    doc0 = format_paper_doc("Paper 1: WITHOUT Brain (Arm 0 Baseline)", 0, res0, checks0)
    (out_dir / "paper_without_brain_arm0.md").write_text(doc0, encoding="utf-8")
    print(f"Arm 0 done in {res0.wall_clock_ms/1000:.1f}s | score={sum(1 for _,ok,_ in checks0 if ok)}/{len(checks0)} | tokens={res0.completion_tokens}")

    print("Running Arm 3 (WITH emergent-spacetime-quantum brain, 100k budget)...")
    res3 = await runtime.run(prompt=PROMPT, arm=3, mounted_brains=["permanent", "project"])
    checks3 = verify_paper_physics(res3.full_text)

    trace_file = pathlib.Path(res3.trace_path)
    scan_lines = []
    if trace_file.exists():
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("decision") == "fired" or rec.get("event") == "conscious_verb":
                scan_lines.append(f"- `{json.dumps(rec)}`")
    scan_summary = "\n".join(scan_lines) if scan_lines else "- (No interrupts or verbs fired)"

    doc3 = format_paper_doc("Paper 2: WITH Quantum Brain + Callosa (Arm 3)", 3, res3, checks3, scan_summary=scan_summary)
    (out_dir / "paper_with_brain_arm3.md").write_text(doc3, encoding="utf-8")
    print(f"Arm 3 done in {res3.wall_clock_ms/1000:.1f}s | score={sum(1 for _,ok,_ in checks3 if ok)}/{len(checks3)} | tokens={res3.completion_tokens} | int={res3.subconscious_interrupts} | verbs={res3.conscious_calls}")

    p0 = sum(1 for _, ok, _ in checks0 if ok)
    p3 = sum(1 for _, ok, _ in checks3 if ok)
    comp = [
        "# Side-by-Side Comparison: Without Brain (Arm 0) vs. With Quantum Brain (Arm 3)",
        "",
        f"- **Without Brain (Arm 0):** `{p0}/{len(checks0)}` checks passed | `{res0.completion_tokens}` tokens | `{res0.wall_clock_ms/1000:.1f}s`",
        f"- **With Quantum Brain (Arm 3):** `{p3}/{len(checks3)}` checks passed | `{res3.completion_tokens}` tokens | `{res3.wall_clock_ms/1000:.1f}s` | `{res3.subconscious_interrupts}` interrupts | `{res3.conscious_calls}` verbs",
        "",
        "| Physics / Verification Check | Without Brain (Arm 0) | With Quantum Brain (Arm 3) |",
        "| :--- | :---: | :---: |",
    ]
    for (lbl, ok0, _), (_, ok3, _) in zip(checks0, checks3):
        comp.append(f"| {lbl} | {'PASS' if ok0 else 'FAIL'} | {'PASS' if ok3 else 'FAIL'} |")
    (out_dir / "COMPARISON.md").write_text("\n".join(comp) + "\n", encoding="utf-8")
    print("\n" + "\n".join(comp))


if __name__ == "__main__":
    asyncio.run(main())
