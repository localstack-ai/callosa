from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import subprocess
import sys
import threading
from typing import Any

import httpx

from bench.hermes_bench.metering_proxy import MeteringProxyServer
from bench.hermes_bench.models import BenchTask, TaskRunResult
from bench.hermes_bench.report import aggregate_run, write_reports
from bench.hermes_bench.suites import (
    TerminalBench2Suite,
    _django_test_label,
    is_compatible_tb2_task,
    parse_tb2_reward,
    swebench_image_for_instance,
)
from callosa.config import CallosaConfig


def test_metering_proxy_server_records_per_task_usage(tmp_path: pathlib.Path) -> None:
    class _FakeLLM(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            raw = json.dumps({"object": "list", "data": [{"id": "qwen-test"}]}).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            _ = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            chunks = [
                {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "qwen-test", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": "stop"}]},
                {
                    "id": "1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen-test",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 15,
                        "total_tokens": 135,
                        "prompt_tokens_details": {"cached_tokens": 90},
                        "completion_tokens_details": {"reasoning_tokens": 5},
                    },
                },
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    cfg = CallosaConfig()
    cfg.transport.mode = "universal_api"
    jsonl_path = tmp_path / "metrics.jsonl"

    try:
        with MeteringProxyServer(
            config=cfg,
            arm=0,
            upstream_endpoint=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            traces_dir=tmp_path / "traces",
            metrics_jsonl_path=jsonl_path,
        ) as proxy:
            proxy.set_active_task("task_alpha")
            r_models = httpx.get(f"{proxy.base_url}/models", timeout=3.0)
            assert r_models.status_code == 200
            r = httpx.post(
                f"{proxy.base_url}/chat/completions",
                json={"model": "qwen-test", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                timeout=5.0,
            )
            assert r.status_code == 200
            recs = proxy.collect_task_metrics("task_alpha")
            assert len(recs) == 1
            assert recs[0].prompt_tokens == 120
            assert recs[0].cached_tokens == 90
            assert recs[0].cache_hit_rate == 75.0
            assert recs[0].total_tokens == 135
            assert jsonl_path.is_file()
    finally:
        srv.shutdown()
        srv.server_close()


def test_swebench_image_tag_and_django_label_helpers() -> None:
    from bench.hermes_bench.suites import _extract_patch_files

    assert (
        swebench_image_for_instance("astropy__astropy-13398")
        == "swebench/sweb.eval.x86_64.astropy_1776_astropy-13398:latest"
    )
    assert (
        swebench_image_for_instance("Django__django-11099")
        == "swebench/sweb.eval.x86_64.django_1776_django-11099:latest"
    )
    assert _django_test_label("test_strip (auth_tests.test_forms.UserTest)") == "auth_tests.test_forms.UserTest.test_strip"
    assert _django_test_label("test_choices (forms.tests.ChoiceTest) [subtest 1]") == "forms.tests.ChoiceTest.test_choices"
    assert _extract_patch_files("diff --git a/tests/a.py b/tests/a.py\n--- a/tests/a.py\n+++ b/tests/a.py\n@@ -1 +1 @@\n") == ["tests/a.py"]


def test_tb2_compatibility_filter_and_reward_parsing(tmp_path: pathlib.Path) -> None:
    assert is_compatible_tb2_task({"environment": {"gpus": 0}, "verifier": {"timeout_sec": 120}}, "FROM python:3.12\nWORKDIR /app\n")[0] is True
    assert is_compatible_tb2_task({"environment": {"gpus": 1}}, "FROM ubuntu:24.04\nWORKDIR /app\n")[0] is False
    assert is_compatible_tb2_task({}, "FROM ubuntu:24.04\nWORKDIR /workspace\n")[0] is False
    assert is_compatible_tb2_task({}, "FROM ubuntu:24.04\nCOPY . /root/app\n")[0] is False
    assert is_compatible_tb2_task({}, "FROM docker:dind\nWORKDIR /app\n")[0] is False

    assert parse_tb2_reward("1\n", 0) is True
    assert parse_tb2_reward("0\n", 0) is False
    assert parse_tb2_reward('{"reward": 1.0}', 1) is True
    assert parse_tb2_reward("", 0) is True
    assert parse_tb2_reward("", 1) is False

    # Discover synthetic TB2 repo tasks
    repo_dir = tmp_path / "tb2"
    for name, diff, df in [
        ("t_good", "hard", "FROM ubuntu:24.04\nWORKDIR /app\n"),
        ("t_bad", "hard", "FROM ubuntu:24.04\nWORKDIR /root\n"),
    ]:
        td = repo_dir / name
        (td / "environment").mkdir(parents=True)
        (td / "tests").mkdir(parents=True)
        (td / "task.toml").write_text(f'[metadata]\ndifficulty = "{diff}"\ncategory = "cli"\n', encoding="utf-8")
        (td / "instruction.md").write_text("Fix the script in /app.", encoding="utf-8")
        (td / "environment" / "Dockerfile").write_text(df, encoding="utf-8")
        (td / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n", encoding="utf-8")

    suite = TerminalBench2Suite()
    discovered = suite.discover_all_tasks(repo_dir)
    compat = [d for d in discovered if d["compatible"]]
    assert [d["task_id"] for d in compat] == ["t_good"]


def test_report_generation_includes_all_required_metrics(tmp_path: pathlib.Path) -> None:
    tasks = [
        BenchTask(task_id="t1", suite="terminal-bench-2", prompt="p1", docker_image="img1", difficulty="hard", category="sys"),
        BenchTask(task_id="t2", suite="terminal-bench-2", prompt="p2", docker_image="img2", difficulty="medium", category="sec"),
    ]
    r1 = aggregate_run(
        run_name="run1_cold_locira",
        arm_label="Run 1: Stock Hermes + Cold Locira",
        arm=0,
        tasks=[
            TaskRunResult(run_name="run1_cold_locira", arm_label="R1", task_id="t1", passed=True, score=1.0, elapsed_s=40.0, prompt_tokens=1000, cached_tokens=400, uncached_prompt_tokens=600, completion_tokens=200, total_tokens=1200, cache_rate_pct=40.0),
            TaskRunResult(run_name="run1_cold_locira", arm_label="R1", task_id="t2", passed=False, score=0.0, elapsed_s=50.0, prompt_tokens=1500, cached_tokens=600, uncached_prompt_tokens=900, completion_tokens=300, total_tokens=1800, cache_rate_pct=40.0),
        ],
        brain_items_before=0,
        brain_items_after=2,
    )
    r2 = aggregate_run(
        run_name="run2_warm_locira",
        arm_label="Run 2: Stock Hermes + Warm Locira",
        arm=0,
        tasks=[
            TaskRunResult(run_name="run2_warm_locira", arm_label="R2", task_id="t1", passed=True, score=1.0, elapsed_s=35.0, prompt_tokens=900, cached_tokens=540, uncached_prompt_tokens=360, completion_tokens=150, total_tokens=1050, cache_rate_pct=60.0),
            TaskRunResult(run_name="run2_warm_locira", arm_label="R2", task_id="t2", passed=False, score=0.0, elapsed_s=45.0, prompt_tokens=1200, cached_tokens=720, uncached_prompt_tokens=480, completion_tokens=250, total_tokens=1450, cache_rate_pct=60.0),
        ],
        brain_items_before=2,
        brain_items_after=2,
    )
    r3 = aggregate_run(
        run_name="run3_callosa_locira",
        arm_label="Run 3: Hermes + Callosa (Arm 3) + Locira",
        arm=3,
        tasks=[
            TaskRunResult(run_name="run3_callosa_locira", arm_label="R3", task_id="t1", passed=True, score=1.0, elapsed_s=28.0, prompt_tokens=800, cached_tokens=600, uncached_prompt_tokens=200, completion_tokens=120, total_tokens=920, cache_rate_pct=75.0, callosa_scans=4, callosa_intuitions=1),
            TaskRunResult(run_name="run3_callosa_locira", arm_label="R3", task_id="t2", passed=True, score=1.0, elapsed_s=32.0, prompt_tokens=1000, cached_tokens=750, uncached_prompt_tokens=250, completion_tokens=180, total_tokens=1180, cache_rate_pct=75.0, callosa_scans=5, callosa_intuitions=2),
        ],
        brain_items_before=2,
        brain_items_after=2,
    )

    paths = write_reports(
        tmp_path,
        {"suite": "terminal-bench-2", "model": "Qwen4-35B-A3B-Unbound", "endpoint": "http://127.0.0.1:8000/v1", "reasoning": "medium", "max_turns": 40, "run_budget": 300, "callosa_arm": 3, "timestamp_utc": "2026-12-18T00:00:00Z"},
        [r1, r2, r3],
        tasks,
    )
    md = paths["summary_md"].read_text(encoding="utf-8")
    assert "Cache Rate" in md
    assert "Total Tokens" in md
    assert "Total Time" in md
    assert "2/2 (100.0%)" in md
    assert "75.0%" in md
    assert "Paired Delta Analysis" in md
    data = json.loads(paths["results_json"].read_text(encoding="utf-8"))
    assert len(data["runs"]) == 3
    assert paths["report_html"].is_file()


def test_cli_hermes_bench_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "callosa.cli", "hermes-bench", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--suite" in proc.stdout
    assert "terminal-bench-2" in proc.stdout
    assert "swebench-verified-mini" in proc.stdout
    assert "--warm-brain" in proc.stdout


def test_clone_brain_and_resolve_warm_brain_home(tmp_path: pathlib.Path) -> None:
    from bench.hermes_bench.hermes_runner import clone_brain, resolve_warm_brain_home

    src_home = tmp_path / "src_locira"
    (src_home / "permanent" / "backups").mkdir(parents=True)
    (src_home / "permanent" / "brain.db").write_text("db", encoding="utf-8")
    (src_home / "permanent" / "backups" / "old.tar.gz").write_text("big", encoding="utf-8")
    (src_home / "config.toml").write_text("[sleep]\n", encoding="utf-8")
    models_target = tmp_path / "shared_models"
    models_target.mkdir()
    (src_home / "models").symlink_to(models_target)

    resolved = resolve_warm_brain_home(str(src_home))
    assert resolved == src_home.resolve()

    dst_home = tmp_path / "dst_locira"
    dst_proj = tmp_path / "dst_proj"
    clone_brain(src_home, None, dst_home, dst_proj)

    assert (dst_home / "permanent" / "brain.db").is_file()
    assert not (dst_home / "permanent" / "backups").exists()
    assert (dst_home / "models").is_symlink()
    assert (dst_proj / ".locira").exists() is False


def test_configure_locira_sleep_toml_replaces_existing_keys(tmp_path: pathlib.Path) -> None:
    import tomllib
    from bench.hermes_bench.hermes_runner import configure_locira_sleep_toml

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[retention]\nraw_days = 90\n\n[sleep]\nprovider = "switchgear"\nmodel = "old-model"\n\n[curiosity]\nenabled = true\n',
        encoding="utf-8",
    )
    configure_locira_sleep_toml(tmp_path, "http://127.0.0.1:8000/v1", "Qwen4-35B-A3B-Unbound")
    updated = cfg_path.read_text(encoding="utf-8")
    parsed = tomllib.loads(updated)
    assert parsed["sleep"]["endpoint"] == "http://127.0.0.1:8000/v1"
    assert parsed["sleep"]["model"] == "Qwen4-35B-A3B-Unbound"
    assert parsed["sleep"]["timeout_secs"] == 300
    assert parsed["sleep"]["max_items_per_run"] == 100
    assert parsed["curiosity"]["enabled"] is True


def test_django_test_modules_ignores_docstrings_and_non_test_files() -> None:
    from bench.hermes_bench.suites import _django_test_modules

    test_patch = (
        "diff --git a/tests/model_forms/models.py b/tests/model_forms/models.py\n"
        "--- a/tests/model_forms/models.py\n+++ b/tests/model_forms/models.py\n"
        "diff --git a/tests/model_forms/test_modelchoicefield.py b/tests/model_forms/test_modelchoicefield.py\n"
        "--- a/tests/model_forms/test_modelchoicefield.py\n+++ b/tests/model_forms/test_modelchoicefield.py\n"
        "diff --git a/tests/model_forms/tests.py b/tests/model_forms/tests.py\n"
        "--- a/tests/model_forms/tests.py\n+++ b/tests/model_forms/tests.py\n"
    )
    entries = [
        "test_choices_radio_blank (model_forms.test_modelchoicefield.ModelChoiceFieldTests)",
        "Regression for #13095: Using base forms with widgets defined in Meta should not raise errors.",
        "Ref #22047.",
    ]
    assert _django_test_modules(test_patch, entries) == [
        "model_forms.test_modelchoicefield",
        "model_forms.tests",
    ]
    assert _django_test_modules("", entries) == ["model_forms.test_modelchoicefield"]


def test_swebench_verify_container_no_allow_empty_and_clean_django_modules(
    tmp_path: pathlib.Path,
    monkeypatch: Any,
) -> None:
    import types
    from bench.hermes_bench import suites

    calls: list[tuple[list[str], str | None]] = []

    def fake_run_cmd(cmd: list[str], timeout: int = 120, input_text: str | None = None) -> Any:
        calls.append((list(cmd), input_text))
        if cmd[:4] == ["docker", "exec", "-w", "/testbed"]:
            sub = cmd[5:]
            if sub[:2] == ["git", "diff"]:
                return types.SimpleNamespace(returncode=0, stdout="diff --git a/django/db/models.py b/django/db/models.py\n+fix\n", stderr="")
            if sub[:3] == ["git", "checkout", "--"] and sub[3] == "tests/new_file.py":
                return types.SimpleNamespace(returncode=1, stdout="", stderr="pathspec did not match")
        return types.SimpleNamespace(returncode=0, stdout="OK\n", stderr="")

    monkeypatch.setattr(suites, "_run_cmd", fake_run_cmd)

    task = BenchTask(
        task_id="django__django-12325",
        suite="swebench-verified-mini",
        prompt="fix",
        docker_image="img",
        metadata={
            "repo": "django/django",
            "test_patch": (
                "diff --git a/tests/invalid_models_tests/test_models.py b/tests/invalid_models_tests/test_models.py\n"
                "--- a/tests/invalid_models_tests/test_models.py\n+++ b/tests/invalid_models_tests/test_models.py\n"
                "diff --git a/tests/new_file.py b/tests/new_file.py\n"
                "--- /dev/null\n+++ b/tests/new_file.py\n"
            ),
            "fail_to_pass": ["test_clash (invalid_models_tests.test_models.OtherModelTests)"],
            "pass_to_pass": ["Ref #22047."],
        },
    )
    ok, msg = suites.SWEBenchVerifiedMiniSuite().verify_container(task, "cid123", tmp_path)
    assert ok is True
    assert "pytest_exit=0" in msg

    assert all(c[:2] != ["docker", "cp"] for c, _ in calls)
    apply_calls = [(c, inp) for c, inp in calls if "apply" in c]
    assert apply_calls, "expected git apply command"
    assert all("--allow-empty" not in c and "-" in c and "-i" in c for c, _ in apply_calls)
    assert apply_calls[0][1] == task.metadata["test_patch"]
    assert any(c[-3:] == ["rm", "-f", "tests/new_file.py"] for c, _ in calls)

    runtests_cmds = [c for c, _ in calls if "./tests/runtests.py" in c]
    assert len(runtests_cmds) == 1
    assert "Ref #22047." not in runtests_cmds[0]
    assert "invalid_models_tests.test_models" in runtests_cmds[0]


def test_find_pids_for_hermes_home_ignores_default_and_empty() -> None:
    from bench.hermes_bench.hermes_runner import _find_pids_for_hermes_home

    assert _find_pids_for_hermes_home("") == []
    assert _find_pids_for_hermes_home(str((pathlib.Path.home() / ".hermes").resolve())) == []


def test_extract_patch_files_includes_empty_new_files_from_diff_header() -> None:
    from bench.hermes_bench.suites import _extract_patch_files

    patch = (
        "diff --git a/tests/roots/test-toctree-index/conf.py b/tests/roots/test-toctree-index/conf.py\n"
        "new file mode 100644\n"
        "index 0000000..e69de29\n"
        "diff --git a/tests/test_environment_toctree.py b/tests/test_environment_toctree.py\n"
        "--- a/tests/test_environment_toctree.py\n+++ b/tests/test_environment_toctree.py\n"
    )
    assert _extract_patch_files(patch) == [
        "tests/roots/test-toctree-index/conf.py",
        "tests/test_environment_toctree.py",
    ]


def test_metering_proxy_captures_task_id_at_start_clamps_max_tokens_and_cancels(tmp_path: pathlib.Path) -> None:
    import time

    seen_bodies: list[dict[str, Any]] = []
    first_started = threading.Event()
    release_first = threading.Event()

    class _FakeSlowLLM(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_bodies.append(body)
            is_slow = body.get("messages", [{}])[0].get("content") == "slow"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if is_slow:
                first_started.set()
                release_first.wait(timeout=3.0)
            chunks = [
                {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
            ]
            try:
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSlowLLM)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    cfg = CallosaConfig()
    cfg.transport.mode = "universal_api"
    try:
        with MeteringProxyServer(
            config=cfg,
            arm=0,
            upstream_endpoint=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            traces_dir=tmp_path / "traces",
            max_completion_tokens=2048,
        ) as proxy:
            proxy.set_active_task("task_one")
            holder: dict[str, Any] = {}

            def _call_slow() -> None:
                holder["resp"] = httpx.post(
                    f"{proxy.base_url}/chat/completions",
                    json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "slow"}]},
                    timeout=5.0,
                )

            th = threading.Thread(target=_call_slow, daemon=True)
            th.start()
            assert first_started.wait(timeout=2.0)
            # Switch active task mid-stream; task_one must still keep its own record
            proxy.set_active_task("task_two")
            release_first.set()
            th.join(timeout=3.0)

            assert len(proxy.collect_task_metrics("task_one")) == 1
            assert len(proxy.collect_task_metrics("task_two")) == 0
            assert seen_bodies[0]["max_tokens"] == 2048

            # Clamp oversized max_tokens and verify cancel_in_flight clears active slow stream
            release_first.clear()
            first_started.clear()
            proxy.set_active_task("task_three")
            th2 = threading.Thread(
                target=lambda: httpx.post(
                    f"{proxy.base_url}/chat/completions",
                    json={"model": "m", "stream": True, "max_tokens": 99999, "messages": [{"role": "user", "content": "slow"}]},
                    timeout=5.0,
                ),
                daemon=True,
            )
            th2.start()
            assert first_started.wait(timeout=2.0)
            assert seen_bodies[1]["max_tokens"] == 2048
            cancelled = proxy.cancel_in_flight(wait_s=1.0)
            assert cancelled >= 1
            release_first.set()
            th2.join(timeout=2.0)
            time.sleep(0.05)
    finally:
        release_first.set()
        srv.shutdown()
        srv.server_close()


def test_load_benchmark_preset_and_ctxpack_warm_brain(tmp_path: pathlib.Path) -> None:
    from bench.hermes_bench.hermes_runner import resolve_warm_brain_home
    from bench.hermes_bench.runner import load_benchmark_preset

    preset = load_benchmark_preset("tb2-20-domain-study")
    assert preset["suite"] == "terminal-bench-2"
    assert len(preset["tasks"]) == 20
    assert len(preset["in_domain_tasks"]) == 14
    assert len(preset["control_tasks"]) == 6
    assert set(preset["in_domain_tasks"]).isdisjoint(set(preset["control_tasks"]))

    fake_pack = tmp_path / "sample.ctxpack"
    fake_pack.write_bytes(b"ctxpack")
    assert resolve_warm_brain_home(str(fake_pack)) == fake_pack.resolve()

    repo_pack = pathlib.Path(__file__).resolve().parent.parent / "bench" / "presets" / "tb2-domain-sample-312.ctxpack"
    assert repo_pack.is_file()
    assert resolve_warm_brain_home(str(repo_pack)) == repo_pack.resolve()


def test_callosa_config_flag_preserves_custom_overrides(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    import argparse
    import bench.hermes_bench.runner as runner_mod

    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text(
        """
[monitor]
min_clause_tokens = 24
max_window_tokens = 40

[gate]
cooldown_tokens = 50
max_subconscious_interrupts = 6
max_session_interrupts = 0
whisper_max_tokens = 320

[gate.thresholds]
tau_amyg = 0.80
tau_neocortex = 0.54

[verbs]
max_conscious_calls = 4
mem_max_tokens = 420

[proxy]
injection_style = "inner_voice"
inner_voice_prompt_mode = "seamless"
echo_inner_voice_downstream = true
enable_upfront_in_proxy = false
hide_injected_xml_downstream = true
""",
        encoding="utf-8",
    )

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    runner_mod.add_hermes_bench_subparser(sub)
    args = parser.parse_args(["hermes-bench", "--runs", "3", "--tasks", "build-cython-ext", "--callosa-config", str(cfg_file)])
    assert args.callosa_config == str(cfg_file)

    captured_cfg: dict[str, Any] = {}

    class _FakeSuite:
        name = "terminal-bench-2"

        def load_tasks(self, **kwargs):
            return [BenchTask(task_id="build-cython-ext", suite="terminal-bench-2", prompt="p", docker_image="img", difficulty="hard", category="build")]

        def prepare_task_image(self, task):
            return "img"

    class _FakeProxy:
        def __init__(self, **kwargs):
            captured_cfg["cfg"] = kwargs["config"]
            self.base_url = "http://127.0.0.1:1/v1"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeLocira:
        base_url = "http://127.0.0.1:2"

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(runner_mod, "get_suite_adapter", lambda _n: _FakeSuite())
    monkeypatch.setattr(runner_mod, "resolve_hermes_bin", lambda: "hermes")
    monkeypatch.setattr(runner_mod, "resolve_locira_bin", lambda: "locira")
    monkeypatch.setattr(runner_mod, "resolve_locira_plugin_dir", lambda: tmp_path)
    monkeypatch.setattr(runner_mod, "resolve_models_dir", lambda: tmp_path)
    monkeypatch.setattr(runner_mod, "init_empty_brain", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod, "count_brain_items", lambda *a, **kw: 13187)
    monkeypatch.setattr(runner_mod, "EphemeralLociraServer", _FakeLocira)
    monkeypatch.setattr(runner_mod, "MeteringProxyServer", _FakeProxy)
    monkeypatch.setattr(runner_mod, "cleanup_containers_by_prefix", lambda _p: None)
    monkeypatch.setattr(
        runner_mod,
        "run_hermes_task",
        lambda **kw: TaskRunResult(
            task_id="build-cython-ext",
            run_name="run3_callosa_locira",
            arm_label="arm3",
            passed=True,
            score=1.0,
            elapsed_s=1.0,
        ),
    )

    out = runner_mod.run_hermes_benchmark(
        suite_name="terminal-bench-2",
        task_ids=["build-cython-ext"],
        runs=[3],
        output_dir=tmp_path / "out",
        callosa_config_path=cfg_file,
    )
    cfg = captured_cfg["cfg"]
    assert cfg.monitor.min_clause_tokens == 24
    assert cfg.monitor.max_window_tokens == 40
    assert cfg.gate.cooldown_tokens == 50
    assert cfg.gate.max_subconscious_interrupts == 6
    assert cfg.gate.max_session_interrupts == 0
    assert cfg.gate.whisper_max_tokens == 320
    assert cfg.gate.thresholds["tau_amyg"] == 0.80
    assert cfg.gate.thresholds["tau_neocortex"] == 0.54
    assert cfg.verbs.max_conscious_calls == 4
    assert cfg.verbs.mem_max_tokens == 420
    assert cfg.proxy.inner_voice_prompt_mode == "seamless"
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["meta"]["callosa_config"] == str(cfg_file.resolve())
    assert out["output_dir"] == str((tmp_path / "out").resolve())


def test_official_tb2_timeouts_unclamped_and_run_budget_zero(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    import argparse
    import bench.hermes_bench.runner as runner_mod

    repo_dir = tmp_path / "tb2"
    td = repo_dir / "long_task"
    (td / "environment").mkdir(parents=True)
    (td / "tests").mkdir(parents=True)
    (td / "task.toml").write_text(
        '[metadata]\ndifficulty = "hard"\ncategory = "ml"\n[agent]\ntimeout_sec = 3600.0\n[verifier]\ntimeout_sec = 1800.0\n',
        encoding="utf-8",
    )
    (td / "instruction.md").write_text("Solve task.", encoding="utf-8")
    (td / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\nWORKDIR /app\n", encoding="utf-8")
    (td / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n", encoding="utf-8")

    discovered = TerminalBench2Suite().discover_all_tasks(repo_dir)
    assert len(discovered) == 1
    assert discovered[0]["agent_timeout_s"] == 3600
    assert discovered[0]["verifier_timeout_s"] == 1800

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    runner_mod.add_hermes_bench_subparser(sub)
    args = parser.parse_args(
        ["hermes-bench", "--preset", "tb2-20-domain-study", "--run-budget", "0", "--output-dir", str(tmp_path / "out")]
    )
    captured: dict[str, Any] = {}
    orig_run = runner_mod.run_hermes_benchmark

    def _fake_run_hermes_benchmark(**kw):
        captured.update(kw)
        return {"output_dir": str(tmp_path / "out"), "summary_md": "ok"}

    monkeypatch.setattr(runner_mod, "run_hermes_benchmark", _fake_run_hermes_benchmark)
    args.list_tasks = False
    runner_mod.cli_main(args)
    assert captured["run_budget"] == 0
    monkeypatch.setattr(runner_mod, "run_hermes_benchmark", orig_run)

    class _FakeSuite:
        name = "terminal-bench-2"

        def load_tasks(self, **kwargs):
            return [BenchTask(task_id="long_task", suite="terminal-bench-2", prompt="p", docker_image="img", agent_timeout_s=3600, verifier_timeout_s=1800)]

        def prepare_task_image(self, task):
            return "img"

    class _FakeProxy:
        def __init__(self, **kwargs):
            self.base_url = "http://127.0.0.1:1/v1"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(runner_mod, "get_suite_adapter", lambda _n: _FakeSuite())
    monkeypatch.setattr(runner_mod, "resolve_hermes_bin", lambda: "hermes")
    monkeypatch.setattr(runner_mod, "resolve_locira_bin", lambda: "locira")
    monkeypatch.setattr(runner_mod, "resolve_locira_plugin_dir", lambda: tmp_path)
    monkeypatch.setattr(runner_mod, "resolve_models_dir", lambda: tmp_path)
    monkeypatch.setattr(runner_mod, "init_empty_brain", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod, "clone_brain", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod, "run_locira_cli", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod, "count_brain_items", lambda *a, **kw: 0)
    monkeypatch.setattr(runner_mod, "MeteringProxyServer", _FakeProxy)
    monkeypatch.setattr(runner_mod, "cleanup_containers_by_prefix", lambda _p: None)
    monkeypatch.setattr(
        runner_mod,
        "run_hermes_task",
        lambda **kw: TaskRunResult(task_id="long_task", run_name="run1_cold_locira", arm_label="r1", passed=True, score=1.0, elapsed_s=1.0),
    )
    runner_mod.run_hermes_benchmark(
        suite_name="terminal-bench-2",
        task_ids=["long_task"],
        runs=[1],
        run_budget=0,
        output_dir=tmp_path / "out2",
    )
    res_meta = json.loads((tmp_path / "out2" / "results.json").read_text(encoding="utf-8"))["meta"]
    assert res_meta["run_budget"] == "official_per_task"


def test_build_task_hermes_config_sets_tmpdir_var_tmp(tmp_path: pathlib.Path) -> None:
    from bench.hermes_bench.hermes_runner import build_task_hermes_config

    task = BenchTask(
        task_id="mcmc-sampling-stan",
        suite="terminal-bench-2",
        prompt="p",
        docker_image="img",
        workdir="/app",
        agent_timeout_s=1800,
    )
    cfg = build_task_hermes_config(
        task=task,
        proxy_base_url="http://127.0.0.1:1234/v1",
        model="local",
        max_turns=80,
        reasoning="medium",
        session_token="tok123",
        locira_home=tmp_path / "locira",
        project_dir=tmp_path / "proj",
    )
    extra = cfg["terminal"]["docker_extra_args"]
    assert "--tmpfs" in extra and "/tmp_exec:rw,exec,nosuid,size=1g,mode=1777" in extra
    assert "-e" in extra and "TMPDIR=/tmp_exec" in extra






