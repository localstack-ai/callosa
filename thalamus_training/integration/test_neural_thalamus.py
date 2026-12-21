"""Offline integration tests using the real Ryzen 9 9950X `tier1_nano_int8.zip` bundle."""
from __future__ import annotations

import asyncio
import http.server
import json
import math
import pathlib
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thalamus_training.integration import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusConfig,
    ThalamusScore,
    Tier1OnnxScorer,
    Tier2GgufDistiller,
)
from thalamus_training.integration.neural_thalamus import (
    check_literal_preservation,
    parse_tier2_output,
)

BUNDLE = ROOT / "thalamus_training" / "downloads" / "tier1_nano_int8.zip"


class _FakeTier2:
    def __init__(self, dec: str, text: str | None) -> None:
        self.dec = dec
        self.text = text
        self.calls = 0

    def distill(self, task_goal: str, clause: str, cand: ThalamusCandidateInput):
        self.calls += 1
        return self.dec, self.text, 12.5


class _SlowTier1:
    def score_candidates(self, task_goal, clause, candidates, top_k=3):
        time.sleep(0.25)
        return []

    def close(self):
        pass


class _LoopingTier1:
    def __init__(self, action_label: int = 0, loop_flag: bool = True) -> None:
        self.action_label = action_label
        self.loop_flag = loop_flag

    def score_candidates(self, task_goal, clause, candidates, top_k=3):
        c = candidates[0]
        p_inj = 0.85 if self.action_label == 2 else 0.05
        return [
            ThalamusScore(
                candidate=c,
                action_probs=(0.85 - p_inj * 0.8, 0.15 - p_inj * 0.1, p_inj),
                action_label=self.action_label,
                loop_prob=0.92 if self.loop_flag else 0.05,
                loop_flag=self.loop_flag,
                latency_ms=10.0,
            )
        ]

    def close(self):
        pass


@unittest.skipUnless(BUNDLE.exists(), f"Missing real bundle: {BUNDLE}")
class TestRealTier1Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scorer = Tier1OnnxScorer(BUNDLE, threads=4, tau_inject_override=0.35, tau_loop_override=0.65)
        cls.scorer.load()
        # Warmup once
        cls.scorer.score_one(
            "Fix socket startup",
            "I will check os.path.exists before connecting.",
            ThalamusCandidateInput(1, "coding-core-v1", "amygdala", "Socket race", "Catch ConnectionRefusedError directly.", 0.9),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.scorer.close()

    def test_real_homonym_polarity_pitfall_and_latency(self) -> None:
        # 1) Homonym hard negative: coding "token" vs unrelated electronics/RF note
        hom = ThalamusCandidateInput(
            10,
            "coding-core-v1",
            "neocortex",
            "RF antenna tuning capacitor token",
            "Adjust the trim capacitor on the 20m ham radio antenna matching network when SWR exceeds 1.8.",
            0.88,
        )
        s_hom = self.scorer.score_one(
            "Fix JWT auth middleware",
            "The bearer token expired before refresh ran in the HTTP middleware.",
            hom,
        )
        self.assertNotEqual(s_hom.action_label, 2, f"Homonym wrongly injected: {s_hom}")
        self.assertLess(s_hom.latency_ms, 60.0)

        # 2) Pitfall INJECT_NOW: agent is about to hit the exact trap
        pit = ThalamusCandidateInput(
            11,
            "coding-core-v1",
            "amygdala",
            "Python 3.10 fromisoformat rejects trailing Z",
            "TRIGGER: datetime.fromisoformat on ISO UTC timestamps. FAILURE: ValueError on Python <3.11 for 'Z'. FIX: Replace trailing 'Z' with '+00:00' first.",
            0.91,
        )
        s_pit = self.scorer.score_one(
            "Parse UTC timestamps from API logs",
            "I will parse the raw string '2026-01-01T12:00:00Z' directly with datetime.fromisoformat(ts) on Python 3.10.",
            pit,
        )
        self.assertEqual(s_pit.action_label, 2, f"Pitfall missed: {s_pit}")
        self.assertLess(s_pit.latency_ms, 60.0)

        # 3) Polarity minimal pair: agent is ALREADY applying the fix
        s_pol = self.scorer.score_one(
            "Parse UTC timestamps from API logs",
            "Since we are on Python 3.10, I will replace the trailing 'Z' with '+00:00' before calling datetime.fromisoformat(ts).",
            pit,
        )
        self.assertNotEqual(s_pol.action_label, 2, f"Compliant polarity wrongly injected: {s_pol}")
        self.assertLess(s_pol.latency_ms, 60.0)

    def test_tau_inject_override_changes_decision(self) -> None:
        pit = ThalamusCandidateInput(
            11,
            "coding-core-v1",
            "amygdala",
            "Python 3.10 fromisoformat rejects trailing Z",
            "On Python <3.11, fromisoformat() rejects trailing 'Z'; replace 'Z' with '+00:00' first.",
            0.91,
        )
        low = Tier1OnnxScorer(BUNDLE, threads=4, tau_inject_override=0.05)
        high = Tier1OnnxScorer(BUNDLE, threads=4, tau_inject_override=0.99)
        try:
            s_low = low.score_one("Parse UTC timestamp", "Call datetime.fromisoformat on the raw string.", pit)
            s_high = high.score_one("Parse UTC timestamp", "Call datetime.fromisoformat on the raw string.", pit)
            self.assertEqual(s_low.action_label, 2)
            self.assertNotEqual(s_high.action_label, 2)
        finally:
            low.close()
            high.close()


class TestCoordinatorModes(unittest.TestCase):
    def setUp(self) -> None:
        self.cand = ThalamusCandidateInput(
            42,
            "coding-core-v1",
            "amygdala",
            "Socket race condition",
            "Catch ConnectionRefusedError directly instead of checking os.path.exists.",
            0.70,
        )

    def test_off_mode_passthrough(self) -> None:
        coord = NeuralThalamusCoordinator(ThalamusConfig(mode="off"))
        try:
            d = coord.evaluate_sync(
                task_goal="fix", clause="clause", candidates=[self.cand],
                heuristic_fire=True, heuristic_reason="fired", heuristic_winner=self.cand,
            )
            self.assertTrue(d.fire)
            self.assertEqual(d.reason, "fired")
            self.assertIsNone(d.top_score)
        finally:
            coord.close()

    def test_shadow_mode_never_alters_heuristic(self) -> None:
        coord = NeuralThalamusCoordinator(
            ThalamusConfig(mode="shadow", tier1_prefilter_ratio=0.35),
            tier1=_LoopingTier1(action_label=2, loop_flag=False),
        )
        try:
            d = coord.evaluate_sync(
                task_goal="fix", clause="clause", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=self.cand,
            )
            self.assertFalse(d.fire)
            self.assertEqual(d.reason, "below_tau")
            tel = d.to_telemetry()
            self.assertEqual(tel["thalamus_action"], "INJECT_NOW")
            self.assertIn("thalamus_p_inject", tel)
        finally:
            coord.close()

    def test_tier1_rescues_below_tau_and_suppresses_homonym(self) -> None:
        c_pos = NeuralThalamusCoordinator(
            ThalamusConfig(mode="tier1", tier1_prefilter_ratio=0.35),
            tier1=_LoopingTier1(action_label=2, loop_flag=False),
        )
        c_neg = NeuralThalamusCoordinator(
            ThalamusConfig(mode="tier1", tier1_prefilter_ratio=0.35),
            tier1=_LoopingTier1(action_label=0, loop_flag=False),
        )
        try:
            d_rescue = c_pos.evaluate_sync(
                task_goal="fix", clause="clause", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=self.cand,
            )
            self.assertTrue(d_rescue.fire)
            self.assertEqual(d_rescue.reason, "tier1_inject")

            d_suppress = c_neg.evaluate_sync(
                task_goal="fix", clause="clause", candidates=[self.cand],
                heuristic_fire=True, heuristic_reason="fired", heuristic_winner=self.cand,
            )
            self.assertFalse(d_suppress.fire)
            self.assertEqual(d_suppress.reason, "tier1_skip_skip_irrelevant")
        finally:
            c_pos.close()
            c_neg.close()

    def test_cascade_inject_boilerplate_fallback_and_loop_hysteresis(self) -> None:
        t2_ok = _FakeTier2("INJECT", "I should catch ConnectionRefusedError directly instead of checking exists first.")
        coord = NeuralThalamusCoordinator(
            ThalamusConfig(mode="cascade", tier1_prefilter_ratio=0.35, loop_min_streak=2),
            tier1=_LoopingTier1(action_label=2, loop_flag=False),
            tier2=t2_ok,
        )
        try:
            d1 = coord.evaluate_sync(
                task_goal="fix", clause="clause", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=None,
            )
            self.assertTrue(d1.fire)
            self.assertEqual(d1.reason, "cascade_inject")
            self.assertIn("ConnectionRefusedError", d1.distilled_whisper or "")
            self.assertEqual(t2_ok.calls, 1)
        finally:
            coord.close()

        # Boilerplate rejection check
        dec_bp, txt_bp = parse_tier2_output("INJECT: TRIGGER: socket check FIX: catch error (#42)")
        self.assertEqual(dec_bp, "REJECTED_BOILERPLATE")
        self.assertIsNone(txt_bp)

        # Rejected boilerplate falls back cleanly to Tier 1 decision
        t2_bad = _FakeTier2("REJECTED_BOILERPLATE", None)
        coord_bp = NeuralThalamusCoordinator(
            ThalamusConfig(mode="cascade", tier1_prefilter_ratio=0.35),
            tier1=_LoopingTier1(action_label=2, loop_flag=False),
            tier2=t2_bad,
        )
        try:
            d_bp = coord_bp.evaluate_sync(
                task_goal="fix", clause="clause", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=None,
            )
            self.assertTrue(d_bp.fire)
            self.assertTrue(d_bp.fallback_used)
            self.assertIsNone(d_bp.distilled_whisper)
        finally:
            coord_bp.close()

        # Loop hysteresis: streak=1 suppresses; streak=2 invokes Tier 2 WRAP_UP
        t2_wrap = _FakeTier2("WRAP_UP", "I already checked this twice; let me run the test now.")
        coord_loop = NeuralThalamusCoordinator(
            ThalamusConfig(mode="cascade", tier1_prefilter_ratio=0.35, loop_min_streak=2),
            tier1=_LoopingTier1(action_label=0, loop_flag=True),
            tier2=t2_wrap,
        )
        try:
            dl1 = coord_loop.evaluate_sync(
                task_goal="fix", clause="rechecking again", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=None,
            )
            self.assertFalse(dl1.fire)
            self.assertEqual(dl1.loop_streak, 1)
            self.assertEqual(t2_wrap.calls, 0)

            dl2 = coord_loop.evaluate_sync(
                task_goal="fix", clause="still rechecking", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=None,
            )
            self.assertTrue(dl2.fire)
            self.assertEqual(dl2.reason, "cascade_wrap_up")
            self.assertEqual(dl2.loop_streak, 0)
            self.assertEqual(t2_wrap.calls, 1)
        finally:
            coord_loop.close()

    def test_async_timeout_falls_back_to_heuristic(self) -> None:
        coord = NeuralThalamusCoordinator(
            ThalamusConfig(mode="tier1", tier1_timeout_ms=30.0, fallback_to_heuristic=True),
            tier1=_SlowTier1(),
        )
        try:
            d = asyncio.run(
                coord.evaluate_async(
                    task_goal="fix", clause="clause", candidates=[self.cand],
                    heuristic_fire=True, heuristic_reason="fired", heuristic_winner=self.cand,
                )
            )
            self.assertTrue(d.fire)
            self.assertEqual(d.reason, "fired")
            self.assertTrue(d.fallback_used)
            self.assertEqual(d.error, "timeout")
        finally:
            coord.close()


class TestTier2LlamaServerBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.cand = ThalamusCandidateInput(
            42,
            "coding-core-v1",
            "amygdala",
            "Socket race condition",
            "Catch ConnectionRefusedError directly instead of checking os.path.exists.",
            0.90,
        )
        self.captured_payloads: list[dict] = []
        self.responses: list[str | dict] = []
        test_case = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/completion":
                    n = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(n).decode("utf-8"))
                    test_case.captured_payloads.append(payload)
                    item = test_case.responses.pop(0) if test_case.responses else "SKIP"
                    if isinstance(item, dict):
                        out = str(item.get("content", "SKIP"))
                        cp = item.get("completion_probabilities", [])
                    else:
                        out = item
                        cp = []
                    body = json.dumps({
                        "content": out,
                        "tokens_predicted": 1 if out == "SKIP" else len(out.split()),
                        "tokens_cached": 64,
                        "tokens_evaluated": 120,
                        "timings": {"predicted_ms": 12.0},
                        "completion_probabilities": cp,
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def test_http_backend_prompt_parity_and_standalone_tier2_mode(self) -> None:
        self.responses = [
            "SKIP",
            "INJECT: I should just catch ConnectionRefusedError instead of checking os.path.exists first.",
            "WRAP_UP: I have enough context; let me run pytest now and verify.",
            "INJECT: TRIGGER: bad check FIX: catch error (#42)",
        ]
        distiller = Tier2GgufDistiller(gguf_path="", server_url=self.url, threads=4)
        coord = NeuralThalamusCoordinator(
            ThalamusConfig(
                mode="tier2",
                tier1_bundle_path="",
                tier2_server_url=self.url,
                tier1_prefilter_ratio=0.35,
            ),
            tier2=distiller,
        )
        try:
            self.assertIsNone(coord.tier1)

            # 1) SKIP
            d_skip = coord.evaluate_sync(
                task_goal="Fix socket race",
                clause="Already catching ConnectionRefusedError.",
                candidates=[self.cand],
                heuristic_fire=True,
                heuristic_reason="fired",
                heuristic_winner=self.cand,
            )
            self.assertFalse(d_skip.fire)
            self.assertEqual(d_skip.reason, "tier2_skip")
            self.assertEqual(d_skip.tier2_decision, "SKIP")
            self.assertEqual(distiller.last_meta["tokens_predicted"], 1)
            self.assertEqual(distiller.last_meta["tokens_cached"], 64)

            # Verify exact prompt parity and llama-server request options
            p0 = self.captured_payloads[0]
            self.assertTrue(p0["prompt"].endswith("\nDECISION:\n"))
            self.assertTrue(p0["cache_prompt"])
            self.assertEqual(p0["temperature"], 0.0)
            self.assertEqual(p0["stop"], ["<|im_end|>", "\n\n"])

            # 2) INJECT
            d_inj = coord.evaluate_sync(
                task_goal="Fix socket race",
                clause="Checking os.path.exists before connecting.",
                candidates=[self.cand],
                heuristic_fire=False,
                heuristic_reason="below_tau",
                heuristic_winner=None,
            )
            self.assertTrue(d_inj.fire)
            self.assertEqual(d_inj.reason, "tier2_inject")
            self.assertIn("ConnectionRefusedError", d_inj.distilled_whisper or "")
            tel = d_inj.to_telemetry()
            self.assertEqual(tel["thalamus_t2_decision"], "INJECT")
            self.assertGreater(tel["thalamus_whisper_len_words"], 0)

            # 3) WRAP_UP
            d_wrap = coord.evaluate_sync(
                task_goal="Fix socket race",
                clause="Let me re-read that file a third time.",
                candidates=[self.cand],
                heuristic_fire=False,
                heuristic_reason="below_tau",
                heuristic_winner=None,
            )
            self.assertTrue(d_wrap.fire)
            self.assertEqual(d_wrap.reason, "tier2_wrap_up")
            self.assertIn("pytest", d_wrap.wrap_up_nudge or "")

            # 4) Boilerplate rejected -> heuristic fallback
            d_bp = coord.evaluate_sync(
                task_goal="Fix socket race",
                clause="Checking socket path.",
                candidates=[self.cand],
                heuristic_fire=True,
                heuristic_reason="fired",
                heuristic_winner=self.cand,
            )
            self.assertTrue(d_bp.fire)
            self.assertTrue(d_bp.fallback_used)
            self.assertEqual(d_bp.reason, "fired")
            self.assertEqual(d_bp.error, "tier2_rejected_boilerplate")
        finally:
            coord.close()

    def test_first_token_tau_inject_calibration_override(self) -> None:
        self.responses = [
            # Case 1: greedy SKIP, P("IN") = 0.32 >= tau_inject=0.25 -> triggers cached INJECT: continuation
            {
                "content": "SKIP",
                "completion_probabilities": [{
                    "token": "SKIP",
                    "top_logprobs": [
                        {"token": "SKIP", "logprob": math.log(0.65)},
                        {"token": "IN", "logprob": math.log(0.32)},
                        {"token": "WR", "logprob": math.log(0.03)},
                    ],
                }],
            },
            " I should catch ConnectionRefusedError instead of checking os.path.exists.",
            # Case 2: greedy SKIP, P("IN") = 0.04 < tau_inject=0.25 -> stays 1-call SKIP
            {
                "content": "SKIP",
                "completion_probabilities": [{
                    "token": "SKIP",
                    "top_logprobs": [
                        {"token": "SKIP", "logprob": math.log(0.95)},
                        {"token": "IN", "logprob": math.log(0.04)},
                        {"token": "WR", "logprob": math.log(0.01)},
                    ],
                }],
            },
        ]
        distiller = Tier2GgufDistiller(gguf_path="", server_url=self.url, threads=4, tau_inject=0.25)
        try:
            dec1, txt1, _ = distiller.distill("Fix socket race", "Checking os.path.exists.", self.cand)
            self.assertEqual(dec1, "INJECT")
            self.assertIn("ConnectionRefusedError", txt1 or "")
            self.assertEqual(distiller.last_meta["calibrated_override"], "INJECT")
            self.assertTrue(self.captured_payloads[1]["prompt"].endswith("INJECT:"))
            self.assertEqual(self.captured_payloads[0]["n_probs"], 10)
            self.assertEqual(len(self.captured_payloads), 2)

            dec2, txt2, _ = distiller.distill("Fix socket race", "Already catching ConnectionRefusedError.", self.cand)
            self.assertEqual(dec2, "SKIP")
            self.assertIsNone(txt2)
            self.assertIsNone(distiller.last_meta["calibrated_override"])
            self.assertEqual(len(self.captured_payloads), 3)
        finally:
            distiller.close()

    def test_wrap_up_hijack_prevented_and_literal_guard(self) -> None:
        lit_cand = ThalamusCandidateInput(
            6104,
            "project",
            "amygdala",
            "Callosa wire frame format",
            "TRIGGER: Packing wire frames. FIX: Prepend little-endian magic `0x4B414C32` via `struct.pack('<I', 0x4B414C32)` and compress with zlib level 6.",
            1.20,
        )
        ok_good, miss_good = check_literal_preservation(
            lit_cand,
            "I must pack magic 0x4B414C32 using struct.pack('<I', 0x4B414C32) and zlib level 6.",
        )
        self.assertTrue(ok_good)
        self.assertEqual(miss_good, [])

        ok_bad, miss_bad = check_literal_preservation(
            lit_cand,
            "I should pack the little-endian magic header and compress with zlib level 6.",
        )
        self.assertFalse(ok_bad)
        self.assertIn("0x4B414C32", miss_bad)

        # Tier 1 approved INJECT_NOW (loop_flag=False), but Tier 2 mistakenly emits WRAP_UP -> MUST suppress WRAP_UP!
        t2_wrap = _FakeTier2("WRAP_UP", "I should stop overthinking and run a check.")
        coord_no_hijack = NeuralThalamusCoordinator(
            ThalamusConfig(mode="cascade", tier1_prefilter_ratio=0.35, loop_min_streak=2),
            tier1=_LoopingTier1(action_label=2, loop_flag=False),
            tier2=t2_wrap,
        )
        try:
            d = coord_no_hijack.evaluate_sync(
                task_goal="pack frame", clause="packing bytes", candidates=[lit_cand],
                heuristic_fire=True, heuristic_reason="fired", heuristic_winner=lit_cand,
            )
            self.assertFalse(d.fire)
            self.assertEqual(d.reason, "cascade_t2_skip")
            self.assertIsNone(d.wrap_up_nudge)
        finally:
            coord_no_hijack.close()

        # Tier 2 emits INJECT dropping 0x4B414C32 -> hybrid guard sets distilled_whisper=None & literal_fallback_used=True
        t2_drop = _FakeTier2("INJECT", "I should pack the little-endian magic header and compress with zlib.")
        coord_lit = NeuralThalamusCoordinator(
            ThalamusConfig(mode="cascade", tier1_prefilter_ratio=0.35, tier2_literal_fallback=True),
            tier1=_LoopingTier1(action_label=2, loop_flag=False),
            tier2=t2_drop,
        )
        try:
            d2 = coord_lit.evaluate_sync(
                task_goal="pack frame", clause="packing bytes", candidates=[lit_cand],
                heuristic_fire=True, heuristic_reason="fired", heuristic_winner=lit_cand,
            )
            self.assertTrue(d2.fire)
            self.assertEqual(d2.reason, "cascade_inject_literal_fallback")
            self.assertIsNone(d2.distilled_whisper)
            self.assertTrue(d2.extra["literal_fallback_used"])
            self.assertTrue(d2.to_telemetry()["thalamus_literal_fallback"])
        finally:
            coord_lit.close()

    def test_loop_min_clause_blocks_early_wrap_up(self) -> None:
        t2_wrap = _FakeTier2("WRAP_UP", "I should stop overthinking and act now.")
        coord = NeuralThalamusCoordinator(
            ThalamusConfig(mode="cascade", tier1_prefilter_ratio=0.35, loop_min_streak=2, loop_min_clause=5),
            tier1=_LoopingTier1(action_label=0, loop_flag=True),
            tier2=t2_wrap,
        )
        try:
            # Clauses 1..4 must never trigger tier1_loop_risk even when streak >= 2.
            for idx in (1, 2, 3, 4):
                d = coord.evaluate_sync(
                    task_goal="fix", clause="reading problem statement", candidates=[self.cand],
                    heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=None,
                    clause_index=idx,
                )
                self.assertFalse(d.fire, f"Early WRAP_UP fired at clause {idx}")
                self.assertEqual(t2_wrap.calls, 0)

            # Clause 5 unlocks WRAP_UP when streak >= loop_min_streak.
            d5 = coord.evaluate_sync(
                task_goal="fix", clause="still hesitating", candidates=[self.cand],
                heuristic_fire=False, heuristic_reason="below_tau", heuristic_winner=None,
                clause_index=5,
            )
            self.assertTrue(d5.fire)
            self.assertEqual(d5.reason, "cascade_wrap_up")
            self.assertEqual(t2_wrap.calls, 1)
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
