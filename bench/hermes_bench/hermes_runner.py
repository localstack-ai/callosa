from __future__ import annotations

import contextlib
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import time
import uuid
from typing import Any

import httpx
import yaml

from bench.hermes_bench.metering_proxy import MeteringProxyServer
from bench.hermes_bench.models import BenchTask, TaskRunResult
from bench.hermes_bench.suites import BenchmarkSuiteAdapter

_DEFAULT_PLUGIN_CANDIDATES = [
    p
    for p in (
        pathlib.Path(os.environ["LOCIRA_HERMES_PLUGIN_DIR"])
        if os.environ.get("LOCIRA_HERMES_PLUGIN_DIR")
        else None,
        pathlib.Path.home() / ".hermes" / "plugins" / "locira",
    )
    if p is not None
]


def resolve_hermes_bin() -> str:
    for cand in (
        os.environ.get("HERMES_BIN"),
        shutil.which("hermes"),
        str(pathlib.Path.home() / ".local" / "bin" / "hermes"),
    ):
        if cand and pathlib.Path(cand).exists():
            return str(cand)
    raise FileNotFoundError("hermes CLI not found on PATH or ~/.local/bin/hermes")


def resolve_locira_bin() -> str:
    for cand in (
        os.environ.get("LOCIRA_BIN"),
        shutil.which("locira"),
        str(pathlib.Path.home() / ".local" / "bin" / "locira"),
        str(pathlib.Path.home() / ".cargo" / "bin" / "locira"),
    ):
        if cand and pathlib.Path(cand).exists():
            return str(cand)
    raise FileNotFoundError("locira CLI not found on PATH or ~/.local/bin/locira")


def resolve_locira_plugin_dir() -> pathlib.Path:
    for cand in _DEFAULT_PLUGIN_CANDIDATES:
        if (cand / "__init__.py").is_file():
            return cand
    raise FileNotFoundError("Locira Hermes plugin (__init__.py) not found")


def resolve_models_dir() -> pathlib.Path | None:
    env_dir = os.environ.get("LOCIRA_MODELS_DIR", "").strip()
    if env_dir and (pathlib.Path(env_dir) / "manifest.json").is_file():
        return pathlib.Path(env_dir)
    default_dir = pathlib.Path.home() / ".locira" / "models"
    if (default_dir / "manifest.json").is_file():
        return default_dir
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def locira_env(locira_home: pathlib.Path, project_dir: pathlib.Path | None = None, models_dir: pathlib.Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["LOCIRA_HOME"] = str(locira_home)
    env["LOCIRA_HOME_OVERRIDE"] = str(locira_home)
    if project_dir is not None:
        env["LOCIRA_PROJECT_ROOT"] = str(project_dir)
    if models_dir is not None:
        env["LOCIRA_MODELS_DIR"] = str(models_dir)
    env.setdefault("OPENAI_API_KEY", "local")
    return env


def run_locira_cli(
    locira_bin: str,
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    args: list[str],
    *,
    models_dir: pathlib.Path | None = None,
    use_project: bool = True,
    timeout: int = 300,
) -> Any:
    cmd = [locira_bin]
    if use_project:
        cmd.extend(["--project", str(project_dir)])
    cmd.extend(["--json", *args])
    proc = subprocess.run(
        cmd,
        cwd=str(project_dir),
        env=locira_env(locira_home, project_dir, models_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"locira {' '.join(args)} failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    out = proc.stdout.strip()
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"raw": out}


def configure_locira_sleep_toml(locira_home: pathlib.Path, llm_endpoint: str, model: str) -> None:
    """Point isolated locira config.toml [sleep] at the local LLM endpoint with generous timeout."""
    import tomllib

    cfg_path = locira_home / "config.toml"
    if not cfg_path.is_file():
        return
    txt = cfg_path.read_text(encoding="utf-8")
    base = llm_endpoint.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"

    desired = {
        "endpoint": json.dumps(base),
        "model": json.dumps(model),
        "timeout_secs": "300",
        "max_items_per_run": "100",
    }

    lines = txt.splitlines()
    out_lines: list[str] = []
    in_sleep = False
    found_sleep = False
    seen_keys: set[str] = set()

    def _flush_missing() -> None:
        for k, v in desired.items():
            if k not in seen_keys:
                out_lines.append(f"{k} = {v}")

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_sleep:
                _flush_missing()
                in_sleep = False
            if stripped == "[sleep]":
                in_sleep = True
                found_sleep = True
            out_lines.append(line)
            continue

        if in_sleep and "=" in stripped and not stripped.startswith("#"):
            key = stripped.split("=", 1)[0].strip()
            if key in desired:
                out_lines.append(f"{key} = {desired[key]}")
                seen_keys.add(key)
                continue
        out_lines.append(line)

    if in_sleep:
        _flush_missing()
    elif not found_sleep:
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        out_lines.append("[sleep]")
        for k, v in desired.items():
            out_lines.append(f"{k} = {v}")

    new_txt = "\n".join(out_lines) + "\n"
    tomllib.loads(new_txt)
    cfg_path.write_text(new_txt, encoding="utf-8")


def init_empty_brain(
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    *,
    locira_bin: str,
    models_dir: pathlib.Path | None,
    llm_endpoint: str,
    model: str,
    project_name: str = "callosa-bench",
) -> None:
    locira_home.mkdir(parents=True, exist_ok=True)
    project_dir.mkdir(parents=True, exist_ok=True)
    run_locira_cli(
        locira_bin,
        locira_home,
        project_dir,
        ["init", "--name", project_name, "--summary", "Isolated Callosa benchmark brain"],
        models_dir=models_dir,
        use_project=True,
    )
    configure_locira_sleep_toml(locira_home, llm_endpoint, model)


def import_ctxpack_into_brain(
    pack_path: pathlib.Path,
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    *,
    locira_bin: str,
    models_dir: pathlib.Path | None,
    llm_endpoint: str,
    model: str,
) -> Any:
    """Initialize an isolated brain if needed and import a portable .ctxpack bundle into it."""
    if not (locira_home / "config.toml").is_file():
        init_empty_brain(
            locira_home,
            project_dir,
            locira_bin=locira_bin,
            models_dir=models_dir,
            llm_endpoint=llm_endpoint,
            model=model,
        )
    return run_locira_cli(
        locira_bin,
        locira_home,
        project_dir,
        ["pack", "import", "--trust-pack", str(pack_path.resolve())],
        models_dir=models_dir,
        use_project=True,
        timeout=300,
    )


def resolve_warm_brain_home(spec: str, locira_bin: str | None = None) -> pathlib.Path:
    """Resolve a Locira brain name (e.g. 'coding-core-v1'), directory path, or .ctxpack file."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Empty warm-brain specification")

    p = pathlib.Path(raw).expanduser()
    if p.is_file() and p.suffix == ".ctxpack":
        return p.resolve()
    if p.is_dir():
        return (p / "locira_home").resolve() if (p / "locira_home").is_dir() else p.resolve()

    home_cand = pathlib.Path.home() / f".locira-{raw}"
    if home_cand.is_dir():
        return home_cand.resolve()

    bin_path = locira_bin or resolve_locira_bin()
    proc = subprocess.run(
        [bin_path, "--json", "brain", "list"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            data = json.loads(proc.stdout)
            entries = data if isinstance(data, list) else (data.get("brains") or [])
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("name") or entry.get("id") or "") == raw:
                    path_val = entry.get("path") or entry.get("home") or entry.get("locira_home")
                    if path_val and pathlib.Path(str(path_val)).is_dir():
                        return pathlib.Path(str(path_val)).resolve()
        except Exception:
            pass

    raise FileNotFoundError(f"Locira warm brain '{spec}' not found as directory or registered brain (~/.locira-{raw})")


def clone_brain(
    src_locira_home: pathlib.Path,
    src_project_dir: pathlib.Path | None,
    dst_locira_home: pathlib.Path,
    dst_project_dir: pathlib.Path,
) -> None:
    """Copy an isolated Locira brain (home + optional project .locira) cleanly and fast."""
    if dst_locira_home.exists():
        shutil.rmtree(dst_locira_home)
    shutil.copytree(
        src_locira_home,
        dst_locira_home,
        symlinks=True,
        ignore=shutil.ignore_patterns("backups", "thumbs", "assets", "permanent.jsonl", "ui-runtime.json", "*.lock", "LOCK"),
    )
    dst_project_dir.mkdir(parents=True, exist_ok=True)
    dst_dot = dst_project_dir / ".locira"
    if dst_dot.exists():
        shutil.rmtree(dst_dot)
    if src_project_dir is not None:
        src_dot = src_project_dir / ".locira"
        if src_dot.is_dir():
            shutil.copytree(
                src_dot,
                dst_dot,
                symlinks=True,
                ignore=shutil.ignore_patterns("backups", "thumbs", "assets", "ui-runtime.json", "*.lock", "LOCK"),
            )


def count_brain_items(
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    *,
    locira_bin: str,
    models_dir: pathlib.Path | None = None,
) -> int:
    try:
        doc = run_locira_cli(
            locira_bin,
            locira_home,
            project_dir,
            ["doctor"],
            models_dir=models_dir,
            use_project=True,
            timeout=30,
        )
        if isinstance(doc, dict):
            # Handle Locira doctor JSON shapes ("stats.items" in v2.0+)
            for key_path in (("stats", "items"), ("stats", "total_items"), ("memories", "total"), ("memory_count",)):
                cur: Any = doc
                for k in key_path:
                    if isinstance(cur, dict) and k in cur:
                        cur = cur[k]
                    else:
                        cur = None
                        break
                if isinstance(cur, (int, float)):
                    return int(cur)
    except Exception:
        pass

    # Deterministic SQLite fallback across permanent + project DBs
    total = 0
    for db_path in (
        locira_home / "permanent" / "brain.db",
        project_dir / ".locira" / "brain.db",
        project_dir / ".locira" / "memory.db",
    ):
        if not db_path.is_file():
            continue
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
            try:
                for tbl in ("memories", "items"):
                    try:
                        row = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                        if row:
                            total += int(row[0] or 0)
                            break
                    except sqlite3.OperationalError:
                        continue
            finally:
                con.close()
        except Exception:
            continue
    return total


class EphemeralLociraServer:
    """Starts an isolated `locira ui` HTTP/MCP server for Callosa Arm 3 live recall & telemetry."""

    def __init__(
        self,
        *,
        locira_bin: str,
        locira_home: pathlib.Path,
        project_dir: pathlib.Path,
        models_dir: pathlib.Path | None = None,
    ) -> None:
        self.locira_bin = locira_bin
        self.locira_home = locira_home
        self.project_dir = project_dir
        self.models_dir = models_dir
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "EphemeralLociraServer":
        env = locira_env(self.locira_home, self.project_dir, self.models_dir)
        self._proc = subprocess.Popen(
            [
                self.locira_bin,
                "--project",
                str(self.project_dir),
                "ui",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
            ],
            cwd=str(self.project_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"Ephemeral locira ui exited early ({self._proc.returncode}): {err[:600]}")
            try:
                r = httpx.get(f"{self.base_url}/v1/viewer/items", timeout=0.6)
                if r.status_code < 500:
                    return self
            except Exception:
                time.sleep(0.2)
        self.__exit__(None, None, None)
        raise RuntimeError(f"Timed out waiting for ephemeral locira ui at {self.base_url}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=3.0)
            self._proc = None


def build_task_hermes_config(
    *,
    model: str,
    proxy_base_url: str,
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    task: BenchTask,
    session_token: str,
    reasoning: str,
    max_turns: int,
    terminal_timeout: int = 180,
) -> dict[str, Any]:
    """Build isolated Hermes config.yaml pointing model -> proxy and terminal -> task Docker image."""
    disabled_toolsets = [
        "a2a",
        "browser",
        "clarify",
        "computer_use",
        "connections",
        "context_engine",
        "cronjob",
        "delegation",
        "discord",
        "discord_admin",
        "image_gen",
        "kanban",
        "session_search",
        "skills",
        "stt",
        "tts",
        "video",
        "video_gen",
        "vision",
        "web",
        "x_search",
    ]
    cli_toolsets = ["file", "terminal", "todo", "memory"]

    return {
        "model": {
            "default": model,
            "provider": "custom",
            "base_url": proxy_base_url,
            "context_length": 200000,
            "api_mode": "chat_completions",
        },
        "terminal": {
            "backend": "docker",
            "docker_image": task.docker_image,
            "cwd": task.workdir,
            "timeout": int(terminal_timeout),
            "container_cpu": 4,
            "container_memory": 6144,
            "container_disk": 20480,
            "container_persistent": True,
            "docker_mount_cwd_to_workspace": False,
            "docker_network": True,
            "docker_extra_args": [
                "--label",
                f"callosa-bench-session={session_token}",
                "--tmpfs",
                "/tmp_exec:rw,exec,nosuid,size=1g,mode=1777",
                "-e",
                "TMPDIR=/tmp_exec",
            ],
        },
        "tools": {
            "tool_search": {"enabled": "off"},
        },
        "tool_loop_guardrails": {
            "warnings_enabled": True,
            "hard_stop_enabled": False,
            "non_interactive_hard_stop_enabled": True,
            "warn_after": {"exact_failure": 2, "same_tool_failure": 3, "idempotent_no_progress": 2},
            "hard_stop_after": {"exact_failure": 5, "same_tool_failure": 8, "idempotent_no_progress": 5},
        },
        "compression": {
            "enabled": True,
            "checkpoint_required": False,
            "progress_notices": False,
            "threshold": 0.65,
        },
        "display": {
            "compact": False,
            "streaming": False,
            "personality": "technical",
            "in_app_tours": False,
            "in_app_tips": False,
        },
        "agent": {
            "max_turns": max_turns,
            "reasoning_effort": reasoning,
            "disabled_toolsets": sorted(set(disabled_toolsets)),
        },
        "memory": {
            "memory_enabled": True,
            "user_profile_enabled": False,
            "prefetch_spill_enabled": False,
            "memory_char_limit": 10000,
            "user_char_limit": 5000,
            "nudge_interval": 20,
            "provider": "locira",
            "locira_home": str(locira_home),
            "locira_project_root": str(project_dir),
            "locira_sync_turns": False,
            "locira_read_only": False,
        },
        "platform_toolsets": {"cli": cli_toolsets},
        "plugins": {"enabled": ["locira"], "disabled": [], "auto_apply": False},
    }


def _read_hermes_state_tokens(hermes_home: pathlib.Path) -> dict[str, Any]:
    db_path = hermes_home / "state.db"
    empty = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "api_calls": 0,
        "tool_calls": 0,
    }
    if not db_path.is_file():
        return empty
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            rows = con.execute(
                """
                SELECT
                    COALESCE(input_tokens, 0),
                    COALESCE(output_tokens, 0),
                    COALESCE(cache_read_tokens, 0),
                    COALESCE(cache_write_tokens, 0),
                    COALESCE(reasoning_tokens, 0),
                    COALESCE(api_call_count, 0),
                    COALESCE(tool_call_count, 0)
                FROM sessions
                """
            ).fetchall()
        finally:
            con.close()
    except Exception:
        return empty

    return {
        "input_tokens": sum(int(r[0] or 0) for r in rows),
        "output_tokens": sum(int(r[1] or 0) for r in rows),
        "cache_read_tokens": sum(int(r[2] or 0) for r in rows),
        "cache_write_tokens": sum(int(r[3] or 0) for r in rows),
        "reasoning_tokens": sum(int(r[4] or 0) for r in rows),
        "api_calls": sum(int(r[5] or 0) for r in rows),
        "tool_calls": sum(int(r[6] or 0) for r in rows),
    }


def _find_session_containers(session_token: str) -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"label=callosa-bench-session={session_token}", "-q"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def _cleanup_session_containers(session_token: str) -> None:
    backoffs = (0.5, 1.0, 1.5, 2.0)
    for delay in backoffs:
        cids = _find_session_containers(session_token)
        if not cids:
            return
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            subprocess.run(
                ["docker", "kill", *cids],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        time.sleep(delay)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            subprocess.run(
                ["docker", "rm", "-f", "-v", *cids],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )


def cleanup_containers_by_prefix(label_prefix: str) -> int:
    """Force-remove any benchmark containers whose callosa-bench-session label starts with label_prefix."""
    if not label_prefix:
        return 0
    try:
        proc = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                "label=callosa-bench-session",
                "--format",
                '{{.ID}}\t{{.Label "callosa-bench-session"}}',
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0
    if proc.returncode != 0:
        return 0
    targets: list[str] = []
    for line in proc.stdout.splitlines():
        if "\t" not in line:
            continue
        cid, lbl = line.split("\t", 1)
        cid = cid.strip()
        if cid and lbl.strip().startswith(label_prefix):
            targets.append(cid)
    if not targets:
        return 0
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        subprocess.run(
            ["docker", "rm", "-f", "-v", *targets],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    return len(targets)


def _find_pids_for_hermes_home(target_home: str) -> list[int]:
    """Return PIDs (excluding self) whose process environ defines exact HERMES_HOME=<target_home>."""
    if not target_home:
        return []
    default_home = str((pathlib.Path.home() / ".hermes").resolve())
    if target_home == default_home:
        return []

    expected = f"HERMES_HOME={target_home}".encode("utf-8", errors="replace")
    self_pid = os.getpid()
    matched: list[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return []

    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        try:
            with open(f"/proc/{pid}/environ", "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if expected in raw.split(b"\x00"):
            matched.append(pid)
    return matched


def _stop_task_hermes_gateway(
    hermes_bin: str,
    task_hermes_home: pathlib.Path,
    env: dict[str, str],
) -> None:
    """Stop any background `hermes gateway --idle-exit` daemon bound to an isolated task HERMES_HOME."""
    target_home = str(task_hermes_home.resolve())
    default_home = str((pathlib.Path.home() / ".hermes").resolve())
    if not target_home or target_home == default_home:
        return

    with contextlib.suppress(Exception):
        subprocess.run(
            [hermes_bin, "gateway", "stop"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    pids = _find_pids_for_hermes_home(target_home)
    if not pids:
        return

    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except OSError:
                continue
        if not alive:
            return
        time.sleep(0.1)

    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def record_leakage_safe_episode_memory(
    *,
    locira_bin: str,
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    models_dir: pathlib.Path | None,
    task: BenchTask,
    passed: bool,
    timed_out: bool,
    agent_stdout_tail: str,
    items_added_by_agent: int,
    run_id: str,
) -> None:
    """Record strictly non-leaking Run 1 episode experience (never reads tests/ or solution/)."""
    clean_tail = re.sub(r"\s+", " ", (agent_stdout_tail or "").strip())[-380:]
    if passed and items_added_by_agent <= 0:
        procedure = (
            f"Completed {task.suite} task '{task.task_id}' (category={task.category}, difficulty={task.difficulty}). "
            f"Inspect environment/files thoroughly, make targeted changes in {task.workdir}, and verify locally before concluding. "
            f"Agent summary excerpt: {clean_tail or 'Completed cleanly.'}"
        )
        run_locira_cli(
            locira_bin,
            locira_home,
            project_dir,
            [
                "lesson",
                "add",
                "--title",
                f"Workflow: {task.category} ({task.task_id})",
                "--trigger",
                f"{task.category} {task.task_id}",
                "--procedure",
                procedure[:800],
                "--verify",
                f"Confirm expected files and local tests pass in {task.workdir}",
                "--scope",
                "universal",
                "--session",
                f"{run_id}_{task.task_id}",
            ],
            models_dir=models_dir,
            use_project=True,
            timeout=30,
        )


def run_hermes_task(
    *,
    task: BenchTask,
    run_name: str,
    arm_label: str,
    suite: BenchmarkSuiteAdapter,
    proxy: MeteringProxyServer,
    locira_home: pathlib.Path,
    project_dir: pathlib.Path,
    run_artifacts_dir: pathlib.Path,
    hermes_bin: str,
    locira_bin: str,
    plugin_src_dir: pathlib.Path,
    models_dir: pathlib.Path | None,
    model: str,
    reasoning: str,
    max_turns: int,
    run_budget: int,
    record_run1_memory: bool = False,
    session_prefix: str = "",
) -> TaskRunResult:
    """Execute one benchmark task with Hermes in an isolated Docker container and meter exact tokens/cache."""
    task_dir = run_artifacts_dir / "tasks" / task.task_id
    task_hermes_home = task_dir / "hermes_home"
    task_hermes_home.mkdir(parents=True, exist_ok=True)
    plugin_dst = task_hermes_home / "plugins" / "locira"
    plugin_dst.parent.mkdir(parents=True, exist_ok=True)
    if plugin_dst.exists():
        shutil.rmtree(plugin_dst)
    shutil.copytree(plugin_src_dir, plugin_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    session_token = f"{session_prefix}{run_name}_{task.task_id}_{uuid.uuid4().hex[:8]}"
    effective_budget = int(run_budget) if int(run_budget) > 0 else max(60, int(task.agent_timeout_s or 900))
    terminal_timeout = min(600, max(180, effective_budget // 3))
    cfg = build_task_hermes_config(
        model=model,
        proxy_base_url=proxy.base_url,
        locira_home=locira_home,
        project_dir=project_dir,
        task=task,
        session_token=session_token,
        reasoning=reasoning,
        max_turns=max_turns,
        terminal_timeout=terminal_timeout,
    )
    (task_hermes_home / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (task_hermes_home / ".env").write_text("OPENAI_API_KEY=local\n", encoding="utf-8")

    qfile = task_dir / "prompt.txt"
    qfile.write_text(task.prompt, encoding="utf-8")

    env = os.environ.copy()
    env["HERMES_HOME"] = str(task_hermes_home)
    env["LOCIRA_HOME"] = str(locira_home)
    env["LOCIRA_HOME_OVERRIDE"] = str(locira_home)
    env["LOCIRA_PROJECT_ROOT"] = str(project_dir)
    env["LOCIRA_BIN"] = locira_bin
    env["OPENAI_API_KEY"] = "local"
    if models_dir is not None:
        env["LOCIRA_MODELS_DIR"] = str(models_dir)

    before_items = count_brain_items(locira_home, project_dir, locira_bin=locira_bin, models_dir=models_dir) if record_run1_memory else 0

    cmd = [
        hermes_bin,
        "chat",
        "-Q",
        "--oneshot",
        "--yolo",
        "--max-turns",
        str(max_turns),
        "--run-budget",
        str(effective_budget),
        "--reasoning",
        reasoning,
        "--query-file",
        str(qfile),
    ]

    _stop_task_hermes_gateway(hermes_bin, task_hermes_home, env)

    proxy.set_active_task(task.task_id)
    timed_out = False
    returncode = 0
    stdout_text = ""
    stderr_text = ""
    passed = False
    verifier_summary = ""
    err_msg = ""

    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(task_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout_text, stderr_text = proc.communicate(timeout=effective_budget + 90)
            returncode = proc.returncode
            stdout_text = stdout_text or ""
            stderr_text = stderr_text or ""
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = -1
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                stdout_text, stderr_text = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                stdout_text, stderr_text = proc.communicate()
            stdout_text = stdout_text or ""
            stderr_text = (stderr_text or "") + f"\nTimed out after {effective_budget + 90}s"

        elapsed_s = round(time.perf_counter() - t0, 2)
        (task_dir / "hermes_stdout.log").write_text(stdout_text, encoding="utf-8")
        (task_dir / "hermes_stderr.log").write_text(stderr_text, encoding="utf-8")

        cids = _find_session_containers(session_token)
        if not cids:
            err_msg = "No Docker container found for task (Hermes may not have initialized terminal tool)."
            verifier_summary = err_msg
            passed = False
        else:
            passed, verifier_summary = suite.verify_container(task, cids[0], task_dir)
    except Exception as exc:
        elapsed_s = round(time.perf_counter() - t0, 2)
        err_msg = str(exc)
        verifier_summary = err_msg
        passed = False
    finally:
        proxy.cancel_in_flight(wait_s=3.0)
        _stop_task_hermes_gateway(hermes_bin, task_hermes_home, env)
        _cleanup_session_containers(session_token)

    if record_run1_memory:
        after_items = count_brain_items(locira_home, project_dir, locira_bin=locira_bin, models_dir=models_dir)
        with contextlib.suppress(Exception):
            record_leakage_safe_episode_memory(
                locira_bin=locira_bin,
                locira_home=locira_home,
                project_dir=project_dir,
                models_dir=models_dir,
                task=task,
                passed=passed,
                timed_out=timed_out,
                agent_stdout_tail=stdout_text[-1200:],
                items_added_by_agent=max(0, after_items - before_items),
                run_id=run_name,
            )

    proxy_records = proxy.collect_task_metrics(task.task_id)
    hermes_tokens = _read_hermes_state_tokens(task_hermes_home)

    prompt_tokens = sum(r.prompt_tokens for r in proxy_records)
    cached_tokens = sum(r.cached_tokens for r in proxy_records)
    uncached_tokens = sum(r.uncached_prompt_tokens for r in proxy_records)
    completion_tokens = sum(r.completion_tokens for r in proxy_records)
    reasoning_tokens = sum(r.reasoning_tokens for r in proxy_records)
    total_tokens = sum(r.total_tokens for r in proxy_records)
    cache_rate_pct = round((cached_tokens / prompt_tokens) * 100.0, 2) if prompt_tokens > 0 else 0.0

    # Fallback to Hermes state.db if proxy captured 0 tokens (e.g. non-streaming error)
    if total_tokens == 0 and (hermes_tokens["input_tokens"] + hermes_tokens["output_tokens"]) > 0:
        prompt_tokens = hermes_tokens["input_tokens"]
        cached_tokens = hermes_tokens["cache_read_tokens"]
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        completion_tokens = hermes_tokens["output_tokens"]
        reasoning_tokens = hermes_tokens["reasoning_tokens"]
        total_tokens = prompt_tokens + completion_tokens
        cache_rate_pct = round((cached_tokens / prompt_tokens) * 100.0, 2) if prompt_tokens > 0 else 0.0

    return TaskRunResult(
        run_name=run_name,
        arm_label=arm_label,
        task_id=task.task_id,
        difficulty=task.difficulty,
        category=task.category,
        passed=passed,
        score=1.0 if passed else 0.0,
        elapsed_s=elapsed_s,
        timed_out=timed_out,
        returncode=returncode,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        uncached_prompt_tokens=uncached_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        cache_rate_pct=cache_rate_pct,
        api_calls=len(proxy_records) or hermes_tokens["api_calls"],
        upstream_segments=sum(r.upstream_segments for r in proxy_records),
        tool_calls=max(hermes_tokens["tool_calls"], sum(r.tool_calls_count for r in proxy_records)),
        callosa_scans=sum(r.scans for r in proxy_records),
        callosa_intuitions=sum(r.intuitions for r in proxy_records),
        callosa_verbs=sum(r.conscious_calls for r in proxy_records),
        prefix_resumes=sum(r.prefix_resumes for r in proxy_records),
        bounded_fallbacks=sum(r.bounded_fallbacks for r in proxy_records),
        hermes_state_tokens=hermes_tokens,
        verifier_output=verifier_summary,
        error=err_msg,
    )
