#!/usr/bin/env python3
"""Manage isolated Locira (:8779) and Callosa (:8791) services under Brains/_runtime/.

Never touches ~/.locira/, live Locira (:8777), or live Callosa (:8790).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = pathlib.Path("/home/ai/Projects/Callosa")
BRAINS_ROOT = REPO_ROOT / "Brains"
RUNTIME_DIR = BRAINS_ROOT / "_runtime"
LOCIRA_HOME = RUNTIME_DIR / "locira_home"
CALLOSA_STATE = RUNTIME_DIR / "callosa_state.json"
LOCIRA_LOG = RUNTIME_DIR / "locira.log"
CALLOSA_LOG = RUNTIME_DIR / "callosa.log"
LOCIRA_PID_FILE = RUNTIME_DIR / "locira.pid"
CALLOSA_PID_FILE = RUNTIME_DIR / "callosa.pid"
EMPTY_CONTROL_DIR = RUNTIME_DIR / "empty_control"

LOCIRA_PORT = 8779
CALLOSA_PORT = 8791
LOCIRA_URL = f"http://127.0.0.1:{LOCIRA_PORT}"
CALLOSA_URL = f"http://127.0.0.1:{CALLOSA_PORT}"
LLM_URL = "http://127.0.0.1:8000/v1"
MODEL_ID = "Mistral-5-Nano-Uncensored"

LIVE_LOCIRA_MODELS = pathlib.Path.home() / ".locira" / "models"
LIVE_CALLOSA_STATUS_URL = "http://127.0.0.1:8790/api/status"
CALLOSA_BIN = REPO_ROOT / "target" / "release" / "callosa"
LOCIRA_BIN = pathlib.Path("/home/ai/.local/bin/locira")

SUBJECTS = ["coding", "math", "medicine", "physics", "ham_radio"]
METHODS = [
    "M1_raw_chunks",
    "M2_atomic_facts",
    "M3_trap_playbook",
    "M4_error_driven",
    "M5_graph_sleep",
    "M6_callosa_native_hybrid",
    "M7_curiosity_dream",
]

LOCIRA_CONFIG_TOML = f"""[project]
name = "brains-benchmark-isolated"
stall_days = 10.0

[runtime]
max_onnx_threads = 4
max_intern_threads = 8
ui_telemetry_url = "{LOCIRA_URL}/v1/telemetry/event"

[recall]
default_depth = "balanced"
default_token_budget = 4000
rerank_top_n = 28
max_rerank_tokens = 256
alpha_conv = 0.25
beta_spread = 0.15
max_round2_projects = 2
round2_timeout_ms = 40
min_rerank_score = 0.24
max_playbooks_packed = 6
mmr_lambda = 0.75

[mastery]
min_successes = 3
min_distinct_sessions = 3
min_trust = 0.75
max_failure_ratio = 0.2
quarantine_threshold = 0.35
idle_decay_days = 90.0
idle_decay_floor = 0.55

[sleep]
provider = "switchgear"
model = "{MODEL_ID}"
api_base = "{LLM_URL}"
api_key = ""
max_items_per_run = 200
temperature = 0.25
timeout_secs = 300

[sleep.window]
start_hour = 0
end_hour = 24

[attention]
enabled = false
cadence_hours = 24.0
threshold = 0.3
default_autonomy = "propose"
desktop_notify = false

[inference]
provider = "cpu_builtin"
profile = "lite"
embed_model = "BAAI/bge-small-en-v1.5"
rerank_model = "ms-marco-MiniLM-L-6-v2"
visual_model = ""
caption_provider = "off"
embed_dims = 0
api_base = ""
api_key = ""
timeout_secs = 15

[rsi]
enabled = false
auto_tune_recall_in_sleep = false
auto_apply_cpu_weights = false

[ambient]
enabled = false

[curiosity]
enabled = true
proactivity = 0.55
max_pokes_per_day = 500
max_hop_depth = 2
score_cap = 0.85
min_salience = 0.55
max_edges_for_stub = 5
idle_only = false
dream_in_sleep = true
autonomy = "propose"
base_temperament = "curious"
self_model_enabled = true
initial_research_trust = 0.65

[value]
min_score = 0.6

[dream]
enabled = true
sandbox_backend = "auto"
project_write_mode = "auto_untracked"
max_consolidations_per_run = 25
collision_audit_enabled = true
collision_cluster_size = 10
max_inline_collision_tokens = 90

[storage]
live_jsonl_mirror = false

[mcp]
tool_listing = "auto"
"""


def http_get_json(url: str, timeout: float = 5.0) -> dict | list:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 15.0) -> tuple[int, str]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def init_dirs_and_configs() -> None:
    for d in [
        RUNTIME_DIR,
        LOCIRA_HOME,
        BRAINS_ROOT / "_benchmark" / "datasets_raw",
        BRAINS_ROOT / "_benchmark" / "corpora",
        BRAINS_ROOT / "_scripts",
        BRAINS_ROOT / "_results" / "smoke_25",
        BRAINS_ROOT / "_results" / "full_500",
        EMPTY_CONTROL_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
    for subj in SUBJECTS:
        for meth in METHODS:
            (BRAINS_ROOT / subj / meth).mkdir(parents=True, exist_ok=True)

    # Symlink models dir to live ~/.locira/models (ONNX files, zero downloads)
    models_link = LOCIRA_HOME / "models"
    if models_link.is_symlink():
        if models_link.resolve() != LIVE_LOCIRA_MODELS.resolve():
            models_link.unlink()
            models_link.symlink_to(LIVE_LOCIRA_MODELS)
    elif not models_link.exists():
        models_link.symlink_to(LIVE_LOCIRA_MODELS)

    # Write isolated Locira config.toml
    (LOCIRA_HOME / "config.toml").write_text(LOCIRA_CONFIG_TOML, encoding="utf-8")

    # Fetch live Callosa config to mirror production Neural Thalamus settings
    try:
        live_status = http_get_json(LIVE_CALLOSA_STATUS_URL, timeout=5.0)
        cfg = live_status["config"]
    except Exception as e:
        print(f"WARN: could not read live Callosa status ({e}); using defaults", file=sys.stderr)
        cfg = {
            "cognitive": {
                "enabled": True,
                "enable_subconscious": True,
                "enable_conscious_verbs": True,
                "hide_injected_xml_downstream": False,
                "continuation_mode": "auto",
                "cache_prompt": True,
                "enable_locira_telemetry": True,
                "subconscious_top_k": 6,
                "injection_style": "inner_voice",
                "inner_voice_format": "conversational",
                "inner_voice_prompt_mode": "universal_gated",
                "echo_inner_voice_downstream": False,
            },
            "monitor": {"min_clause_tokens": 24, "max_window_tokens": 40, "max_entity_anchors": 4},
            "gate": {
                "threshold_scale": 0.86,
                "cooldown_tokens": 150,
                "max_subconscious_interrupts": 6,
                "max_conscious_calls": 8,
                "whisper_max_tokens": 320,
                "mem_max_tokens": 1200,
                "conflict_boost": 1.25,
                "title_overlap_threshold": 0.45,
                "region_priority": {
                    "amygdala": 1.6, "basal_ganglia": 1.25, "hippocampus": 0.75,
                    "neocortex": 1.0, "occipital": 0.85, "pfc": 1.4, "temporal": 0.9,
                },
                "thresholds": {
                    "tau_amyg": 0.68, "tau_bridge": 0.82, "tau_conflict": 0.74,
                    "tau_hipp": 0.88, "tau_neocortex": 0.8, "tau_pfc": 0.76, "tau_play": 0.78,
                },
            },
            "thalamus": {
                "mode": "cascade",
                "tier1_bundle_path": "/home/ai/.local/share/callosa/models/tier1_nano_int8.zip",
                "tier1_threads": 4,
                "tier1_tau_inject": 0.45,
                "tier1_tau_loop": 0.65,
                "tier1_prefilter_ratio": 0.35,
                "tier1_top_k": 3,
                "tier1_timeout_ms": 250,
                "loop_min_streak": 2,
                "loop_min_clause": 5,
                "tier2_gguf_path": "/home/ai/.local/share/callosa/models/qwen3-0.6b-Q8_0.gguf",
                "tier2_server_url": "",
                "tier2_llama_server_bin": "/home/ai/src/llama.cpp/build-rocm/bin/llama-server",
                "tier2_ctx_size": 2048,
                "tier2_cache_reuse": 0,
                "tier2_tau_inject": 0.35,
                "tier2_tau_wrap_up": None,
                "tier2_literal_fallback": True,
                "tier2_threads": 8,
                "tier2_timeout_ms": 2500,
                "fallback_to_heuristic": True,
            },
        }

    cfg["server"] = {"host": "127.0.0.1", "port": CALLOSA_PORT, "auto_open_browser": False}
    cfg["network"] = {
        "enable_lan_scan": False,
        "scan_ports": [8000],
        "locira_port": LOCIRA_PORT,
        "scan_timeout_ms": 500,
        "manual_llm_urls": [LLM_URL],
        "locira_url_override": LOCIRA_URL,
        "upstream_api_key": "",
    }
    cfg["selection"] = {"default_model": MODEL_ID, "mounted_brains": []}
    CALLOSA_STATE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Initialized isolated runtime configs in {RUNTIME_DIR}")


def pid_alive(pid_file: pathlib.Path) -> int | None:
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def wait_for_url(url: str, timeout_s: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            http_get_json(url, timeout=2.0)
            return True
        except Exception:
            time.sleep(0.4)
    return False


def start_services() -> None:
    init_dirs_and_configs()
    env = os.environ.copy()
    env["LOCIRA_HOME"] = str(LOCIRA_HOME)
    env["LOCIRA_HOME_OVERRIDE"] = str(LOCIRA_HOME)

    # Start isolated Locira
    if pid_alive(LOCIRA_PID_FILE) is None or not wait_for_url(f"{LOCIRA_URL}/v1/brains", timeout_s=1.0):
        log_f = open(LOCIRA_LOG, "a", encoding="utf-8")
        proc = subprocess.Popen(
            [str(LOCIRA_BIN), "ui", "--host", "127.0.0.1", "--port", str(LOCIRA_PORT), "--home", str(LOCIRA_HOME)],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        LOCIRA_PID_FILE.write_text(str(proc.pid), encoding="utf-8")
        print(f"Started isolated Locira PID={proc.pid} on {LOCIRA_URL}")
        if not wait_for_url(f"{LOCIRA_URL}/v1/brains", timeout_s=30.0):
            print("ERROR: Locira failed to start. Tail log:", file=sys.stderr)
            print(LOCIRA_LOG.read_text(errors="replace")[-2000:], file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Isolated Locira already running PID={pid_alive(LOCIRA_PID_FILE)}")

    # Start isolated Callosa
    if pid_alive(CALLOSA_PID_FILE) is None or not wait_for_url(f"{CALLOSA_URL}/api/status", timeout_s=1.0):
        log_f = open(CALLOSA_LOG, "a", encoding="utf-8")
        proc = subprocess.Popen(
            [
                str(CALLOSA_BIN),
                "--host", "127.0.0.1",
                "--port", str(CALLOSA_PORT),
                "--no-open",
                "--config", str(CALLOSA_STATE),
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        CALLOSA_PID_FILE.write_text(str(proc.pid), encoding="utf-8")
        print(f"Started isolated Callosa PID={proc.pid} on {CALLOSA_URL}")
        if not wait_for_url(f"{CALLOSA_URL}/api/status", timeout_s=30.0):
            print("ERROR: Callosa failed to start. Tail log:", file=sys.stderr)
            print(CALLOSA_LOG.read_text(errors="replace")[-2000:], file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Isolated Callosa already running PID={pid_alive(CALLOSA_PID_FILE)}")

    verify_services()


def verify_services() -> None:
    brains = http_get_json(f"{LOCIRA_URL}/v1/brains", timeout=5.0)
    b_ids = [b.get("id") for b in brains.get("brains", [])]
    print(f"Isolated Locira brains ({len(b_ids)}): {b_ids}")
    if len(b_ids) > 10 and "coding-core-v1" in b_ids:
        raise RuntimeError("SAFETY ABORT: isolated Locira appears to have loaded live brains!")

    status = http_get_json(f"{CALLOSA_URL}/api/status", timeout=5.0)
    loc_info = status.get("discovery", {}).get("locira")
    models = list(status.get("discovery", {}).get("models_index", {}).keys())
    print(f"Isolated Callosa locira={loc_info} | thalamus_mode={status['config']['thalamus']['mode']} | default_model={status['config']['selection']['default_model']} | discovered_models={len(models)}")
    assert loc_info and loc_info.get("url") == LOCIRA_URL, f"Callosa connected to wrong Locira: {loc_info}"
    assert MODEL_ID in models, f"{MODEL_ID} not discovered by Callosa: {models}"


def probe_locira_api() -> None:
    """Create a temp probe brain, test remember/link/recall/sleep/pack export, then unregister it."""
    probe_dir = RUNTIME_DIR / "_probe_tmp"
    if probe_dir.exists():
        import shutil
        shutil.rmtree(probe_dir)
    probe_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["LOCIRA_HOME"] = str(LOCIRA_HOME)
    env["LOCIRA_HOME_OVERRIDE"] = str(LOCIRA_HOME)

    def run_cli(*args: str) -> subprocess.CompletedProcess:
        cmd = [str(LOCIRA_BIN), "--home", str(LOCIRA_HOME), "--json", *args]
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)

    r = run_cli("brain", "create", "probe_tmp", "--isolated", "--path", str(probe_dir), "--description", "Temporary API probe")
    print("brain create rc=", r.returncode, "out=", r.stdout[:300], "err=", r.stderr[:300])

    # Probe HTTP remember (check header X-Locira-Brain & ?brain=)
    code1, body1 = http_post_json(
        f"{LOCIRA_URL}/v1/remember?brain=probe_tmp",
        {
            "brain_region": "amygdala",
            "kind": "warning",
            "title": "Probe Warning Alpha",
            "content": "Always divide wavelength by 2 for a half-wave dipole: L_ft = 468 / f_MHz.",
            "tags": ["probe", "rf"],
        },
        headers={"X-Locira-Brain": "probe_tmp"},
    )
    print("HTTP /v1/remember #1:", code1, body1[:300])

    code2, body2 = http_post_json(
        f"{LOCIRA_URL}/v1/remember?brain=probe_tmp",
        {
            "brain_region": "pfc",
            "kind": "fact",
            "title": "Probe Reference Beta",
            "content": "Quarter-wave vertical radiator length in feet is 234 / f_MHz over resonant ground plane.",
            "tags": ["probe", "rf"],
        },
        headers={"X-Locira-Brain": "probe_tmp"},
    )
    print("HTTP /v1/remember #2:", code2, body2[:300])

    # Also test CLI remember --direct --project
    r_mem = run_cli("remember", "--direct", "--project", str(probe_dir), "--kind", "fact", "--title", "CLI Test", "--content", "Test content for CLI direct mode: c = 299792458 m/s.")
    print("CLI remember rc=", r_mem.returncode, "out=", r_mem.stdout[:300], "err=", r_mem.stderr[:300])

    # Test HTTP link if we got IDs
    try:
        id1 = json.loads(body1).get("id") or json.loads(body1).get("item", {}).get("id")
        id2 = json.loads(body2).get("id") or json.loads(body2).get("item", {}).get("id")
    except Exception:
        id1 = id2 = None
    if id1 and id2:
        lc, lb = http_post_json(
            f"{LOCIRA_URL}/v1/link?brain=probe_tmp",
            {"src": id1, "dst": id2, "rel": "elaborates", "weight": 1.0},
            headers={"X-Locira-Brain": "probe_tmp"},
        )
        print("HTTP /v1/link:", lc, lb[:300])
        rc_call, rb_call = http_post_json(
            f"{LOCIRA_URL}/v1/recall?brain=probe_tmp",
            {"query": "half-wave dipole length MHz", "top_k": 5},
            headers={"X-Locira-Brain": "probe_tmp"},
        )
        print("HTTP /v1/recall:", rc_call, rb_call[:400])

    # Test HTTP pack export
    try:
        req = urllib.request.Request(f"{LOCIRA_URL}/v1/pack/export?brain=probe_tmp", headers={"X-Locira-Brain": "probe_tmp"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
            print("HTTP /v1/pack/export:", resp.status, "bytes=", len(data), "headers=", dict(resp.headers))
    except Exception as e:
        print("HTTP /v1/pack/export err:", e)

    # Test HTTP /v1/sleep
    sc, sb = http_post_json(
        f"{LOCIRA_URL}/v1/sleep?brain=probe_tmp",
        {"brain": "probe_tmp"},
        headers={"X-Locira-Brain": "probe_tmp"},
        timeout=60.0,
    )
    print("HTTP /v1/sleep:", sc, sb[:400])

    # Check CLI pack export
    out_pack = probe_dir / "probe_tmp.ctxpack"
    rp = run_cli("pack", "export", str(out_pack), "--direct", "--project", str(probe_dir), "--pack-id", "probe_tmp")
    print("CLI pack export rc=", rp.returncode, "exists=", out_pack.exists(), "out=", rp.stdout[:200], "err=", rp.stderr[:200])

    # Cleanup probe_tmp
    run_cli("brain", "remove", "probe_tmp")
    import shutil
    shutil.rmtree(probe_dir, ignore_errors=True)

    # Create empty_control brain
    EMPTY_CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    re_ec = run_cli("brain", "create", "empty_control", "--isolated", "--path", str(EMPTY_CONTROL_DIR), "--description", "Empty control brain with zero memories")
    print("empty_control create rc=", re_ec.returncode, "out=", re_ec.stdout[:200], "err=", re_ec.stderr[:200])


def stop_services() -> None:
    for name, pid_file in [("callosa", CALLOSA_PID_FILE), ("locira", LOCIRA_PID_FILE)]:
        pid = pid_alive(pid_file)
        if pid is not None:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                print(f"Stopped isolated {name} (PID {pid})")
            except Exception:
                try:
                    os.kill(pid, signal.SIGTERM)
                    print(f"Stopped isolated {name} (PID {pid})")
                except Exception as e:
                    print(f"WARN stopping {name}: {e}")
            pid_file.unlink(missing_ok=True)
        else:
            print(f"Isolated {name} not running")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["init", "start", "stop", "status", "probe"])
    args = ap.parse_args()
    if args.action == "init":
        init_dirs_and_configs()
    elif args.action == "start":
        start_services()
    elif args.action == "stop":
        stop_services()
    elif args.action == "status":
        verify_services()
    elif args.action == "probe":
        probe_locira_api()


if __name__ == "__main__":
    main()
