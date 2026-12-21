from __future__ import annotations

import json
import pathlib
import re
import subprocess
import tomllib
from typing import Any, Protocol

from bench.hermes_bench.models import BenchTask

TB2_REPO_URL = "https://github.com/laude-institute/terminal-bench-2.git"
SWEBENCH_MINI_DATASET = "MariusHobbhahn/swe-bench-verified-mini"


class BenchmarkSuiteAdapter(Protocol):
    name: str

    def load_tasks(
        self,
        limit: int = 10,
        task_ids: list[str] | None = None,
        cache_dir: pathlib.Path | str = ".bench_cache",
    ) -> list[BenchTask]:
        ...

    def prepare_task_image(self, task: BenchTask) -> str:
        ...

    def verify_container(
        self,
        task: BenchTask,
        container_id: str,
        artifacts_dir: pathlib.Path,
    ) -> tuple[bool, str]:
        ...


def _run_cmd(
    cmd: list[str],
    *,
    timeout: int = 300,
    cwd: pathlib.Path | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _inspect_image_workdir(image: str, default: str = "/app") -> str:
    proc = _run_cmd(["docker", "image", "inspect", "--format", "{{.Config.WorkingDir}}", image], timeout=20)
    if proc.returncode == 0:
        wd = proc.stdout.strip()
        if wd and wd != "/":
            return wd
    return default


def is_compatible_tb2_task(task_toml: dict[str, Any], dockerfile_text: str, instruction_text: str = "") -> tuple[bool, str]:
    """Check whether a Terminal-Bench 2.0 task runs cleanly inside Hermes's hardened Docker backend."""
    env_sec = task_toml.get("environment") if isinstance(task_toml.get("environment"), dict) else {}
    ver_sec = task_toml.get("verifier") if isinstance(task_toml.get("verifier"), dict) else {}

    gpus = int(env_sec.get("gpus") or 0)
    if gpus > 0:
        return False, "requires GPU"
    mem_mb = int(env_sec.get("memory_mb") or 0)
    if mem_mb > 8192:
        return False, f"requires >8GB RAM ({mem_mb} MB)"
    ver_timeout = int(ver_sec.get("timeout_sec") or 180)
    if ver_timeout > 3600:
        return False, f"extreme verifier timeout >3600s ({ver_timeout}s)"

    df_low = (dockerfile_text or "").lower()
    if "nvidia/cuda" in df_low or "nvidia-smi" in df_low:
        return False, "requires NVIDIA CUDA base image"

    # Hermes DockerEnvironment bind-mounts /root and /workspace, which would shadow files placed there.
    for line in (dockerfile_text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m_wd = re.match(r"^WORKDIR\s+(\S+)", stripped, re.IGNORECASE)
        if m_wd:
            wd = m_wd.group(1).rstrip("/")
            if wd in {"/root", "/workspace"} or wd.startswith(("/root/", "/workspace/")):
                return False, f"WORKDIR {wd} shadowed by Hermes sandbox mounts"
        if re.match(r"^(?:COPY|ADD)\s+.*\s+(?:/root(?:/|\s|$)|/workspace(?:/|\s|$))", stripped, re.IGNORECASE):
            return False, "copies assets into /root or /workspace"

    # Hermes runs containers with --cap-drop=ALL and no-new-privileges.
    privileged_markers = (
        "docker:dind",
        "dockerd",
        "qemu-system",
        "systemctl",
        "systemd",
        "iptables",
        "modprobe",
        "--privileged",
    )
    for marker in privileged_markers:
        if marker in df_low:
            return False, f"requires privileged/daemon feature ({marker})"

    instr_low = (instruction_text or "").lower()
    if "/workspace/" in instr_low or "/root/" in instr_low:
        # Allow occasional mentions only if WORKDIR isn't /root or /workspace,
        # but skip tasks explicitly directing edits in /workspace or /root.
        if "in /workspace" in instr_low or "at /workspace" in instr_low or "in /root" in instr_low or "at /root" in instr_low:
            return False, "instruction references /root or /workspace paths"

    return True, "compatible"


def parse_tb2_reward(reward_text: str, exit_code: int) -> bool:
    """Parse Terminal-Bench 2.0 /logs/verifier/reward.txt (or reward JSON), falling back to exit code."""
    txt = (reward_text or "").strip()
    if txt:
        try:
            return float(txt.splitlines()[0].strip()) >= 1.0
        except ValueError:
            try:
                data = json.loads(txt)
                if isinstance(data, dict) and "reward" in data:
                    return float(data["reward"]) >= 1.0
            except Exception:
                pass
    return exit_code == 0


class TerminalBench2Suite:
    """Public Terminal-Bench 2.0 benchmark adapter (default)."""

    name = "terminal-bench-2"

    def __init__(self, repo_url: str = TB2_REPO_URL) -> None:
        self.repo_url = repo_url

    def _ensure_repo(self, cache_dir: pathlib.Path) -> pathlib.Path:
        repo_dir = cache_dir / "terminal-bench-2"
        if (repo_dir / ".git").exists():
            return repo_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        proc = _run_cmd(["git", "clone", "--depth", "1", self.repo_url, str(repo_dir)], timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to clone {self.repo_url}: {proc.stderr or proc.stdout}")
        return repo_dir

    def discover_all_tasks(self, repo_dir: pathlib.Path) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for toml_path in sorted(repo_dir.rglob("task.toml")):
            task_dir = toml_path.parent
            instr_path = task_dir / "instruction.md"
            dockerfile_path = task_dir / "environment" / "Dockerfile"
            test_sh_path = task_dir / "tests" / "test.sh"
            if not (instr_path.is_file() and dockerfile_path.is_file() and test_sh_path.is_file()):
                continue
            try:
                parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            instr_text = instr_path.read_text(encoding="utf-8")
            df_text = dockerfile_path.read_text(encoding="utf-8")
            compat, reason = is_compatible_tb2_task(parsed, df_text, instr_text)
            meta = parsed.get("metadata") if isinstance(parsed.get("metadata"), dict) else {}
            env_sec = parsed.get("environment") if isinstance(parsed.get("environment"), dict) else {}
            agent_sec = parsed.get("agent") if isinstance(parsed.get("agent"), dict) else {}
            ver_sec = parsed.get("verifier") if isinstance(parsed.get("verifier"), dict) else {}
            found.append(
                {
                    "task_id": task_dir.name,
                    "task_dir": task_dir,
                    "toml": parsed,
                    "instruction": instr_text,
                    "dockerfile": df_text,
                    "compatible": compat,
                    "compat_reason": reason,
                    "difficulty": str(meta.get("difficulty") or "unknown").lower(),
                    "category": str(meta.get("category") or "general").lower(),
                    "tags": list(meta.get("tags") or []),
                    "docker_image": str(env_sec.get("docker_image") or ""),
                    "agent_timeout_s": max(60, int(float(agent_sec.get("timeout_sec") or 900))),
                    "verifier_timeout_s": max(60, int(float(ver_sec.get("timeout_sec") or 900))),
                }
            )
        return found

    def load_tasks(
        self,
        limit: int = 10,
        task_ids: list[str] | None = None,
        cache_dir: pathlib.Path | str = ".bench_cache",
    ) -> list[BenchTask]:
        repo_dir = self._ensure_repo(pathlib.Path(cache_dir))
        all_entries = self.discover_all_tasks(repo_dir)
        by_id = {e["task_id"]: e for e in all_entries}

        if task_ids:
            selected_entries: list[dict[str, Any]] = []
            for tid in task_ids:
                if tid not in by_id:
                    raise ValueError(f"Terminal-Bench 2.0 task '{tid}' not found in {repo_dir}")
                selected_entries.append(by_id[tid])
        else:
            compat_entries = [e for e in all_entries if e["compatible"]]
            diff_rank = {"hard": 0, "medium": 1, "easy": 2}
            compat_entries.sort(key=lambda e: (diff_rank.get(e["difficulty"], 3), e["category"], e["task_id"]))

            # Pick a diverse curated set across categories while prioritizing hard & medium tasks
            selected_entries = []
            seen_ids: set[str] = set()
            seen_cats: set[str] = set()
            for entry in compat_entries:
                if len(selected_entries) >= limit:
                    break
                if entry["category"] not in seen_cats:
                    selected_entries.append(entry)
                    seen_ids.add(entry["task_id"])
                    seen_cats.add(entry["category"])
            for entry in compat_entries:
                if len(selected_entries) >= limit:
                    break
                if entry["task_id"] not in seen_ids:
                    selected_entries.append(entry)
                    seen_ids.add(entry["task_id"])

        tasks: list[BenchTask] = []
        for entry in selected_entries:
            local_tag = f"callosa-tb2-{re.sub(r'[^a-zA-Z0-9_.-]', '-', entry['task_id'].lower())}:latest"
            image = entry["docker_image"] or local_tag
            tasks.append(
                BenchTask(
                    task_id=entry["task_id"],
                    suite=self.name,
                    prompt=entry["instruction"].strip(),
                    docker_image=image,
                    workdir="/app",
                    difficulty=entry["difficulty"],
                    category=entry["category"],
                    agent_timeout_s=entry["agent_timeout_s"],
                    verifier_timeout_s=entry["verifier_timeout_s"],
                    metadata={
                        "task_dir": str(entry["task_dir"]),
                        "prebuilt_image": entry["docker_image"],
                        "local_build_tag": local_tag,
                        "tags": entry["tags"],
                    },
                )
            )
        return tasks

    def prepare_task_image(self, task: BenchTask) -> str:
        prebuilt = str(task.metadata.get("prebuilt_image") or "").strip()
        local_tag = str(task.metadata.get("local_build_tag") or task.docker_image)
        task_dir = pathlib.Path(str(task.metadata["task_dir"]))

        chosen_tag = ""
        if prebuilt:
            insp = _run_cmd(["docker", "image", "inspect", prebuilt], timeout=20)
            if insp.returncode == 0:
                chosen_tag = prebuilt
            else:
                pull = _run_cmd(["docker", "pull", prebuilt], timeout=300)
                if pull.returncode == 0:
                    chosen_tag = prebuilt

        if not chosen_tag:
            insp_local = _run_cmd(["docker", "image", "inspect", local_tag], timeout=20)
            if insp_local.returncode == 0:
                chosen_tag = local_tag
            else:
                env_dir = task_dir / "environment"
                build = _run_cmd(
                    ["docker", "build", "-t", local_tag, str(env_dir)],
                    timeout=600,
                )
                if build.returncode != 0:
                    raise RuntimeError(
                        f"Docker build failed for TB2 task '{task.task_id}': {(build.stderr or build.stdout)[-1000:]}"
                    )
                chosen_tag = local_tag

        task.docker_image = chosen_tag
        task.workdir = _inspect_image_workdir(chosen_tag, default="/app")
        return chosen_tag

    def verify_container(
        self,
        task: BenchTask,
        container_id: str,
        artifacts_dir: pathlib.Path,
    ) -> tuple[bool, str]:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        task_dir = pathlib.Path(str(task.metadata["task_dir"]))
        tests_dir = task_dir / "tests"

        _run_cmd(["docker", "exec", container_id, "rm", "-rf", "/tests"], timeout=30)
        cp = _run_cmd(["docker", "cp", str(tests_dir), f"{container_id}:/tests"], timeout=60)
        if cp.returncode != 0:
            msg = f"Failed to copy tests into container: {cp.stderr or cp.stdout}"
            (artifacts_dir / f"{task.task_id}_verifier.log").write_text(msg, encoding="utf-8")
            return False, msg

        run_ver = _run_cmd(
            [
                "docker",
                "exec",
                "-e",
                "TMPDIR=/tmp_exec",
                "-w",
                task.workdir,
                container_id,
                "bash",
                "-lc",
                "mkdir -p /logs/verifier /tmp_exec && chmod 1777 /tmp_exec && chmod +x /tests/test.sh && TMPDIR=/tmp_exec bash /tests/test.sh",
            ],
            timeout=max(60, int(task.verifier_timeout_s) + 30),
        )

        reward_text = ""
        rw_proc = _run_cmd(["docker", "exec", container_id, "cat", "/logs/verifier/reward.txt"], timeout=20)
        if rw_proc.returncode == 0:
            reward_text = rw_proc.stdout
        else:
            rj_proc = _run_cmd(["docker", "exec", container_id, "cat", "/logs/verifier/reward.json"], timeout=20)
            if rj_proc.returncode == 0:
                reward_text = rj_proc.stdout

        passed = parse_tb2_reward(reward_text, run_ver.returncode)
        log_text = (
            f"exit_code={run_ver.returncode}\n"
            f"reward_raw={reward_text.strip()!r}\n"
            f"--- STDOUT ---\n{run_ver.stdout}\n"
            f"--- STDERR ---\n{run_ver.stderr}\n"
        )
        (artifacts_dir / f"{task.task_id}_verifier.log").write_text(log_text, encoding="utf-8")
        summary = f"exit={run_ver.returncode} reward={reward_text.strip() or 'none'}"
        return passed, summary


def swebench_image_for_instance(instance_id: str) -> str:
    """Convert SWE-bench instance_id (repo__name-123) into official Docker Hub image tag."""
    slug = instance_id.strip().lower().replace("__", "_1776_")
    return f"swebench/sweb.eval.x86_64.{slug}:latest"


def _parse_test_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    if isinstance(raw, str):
        txt = raw.strip()
        if not txt:
            return []
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if str(x).strip()]
        except Exception:
            pass
    return []


def _extract_patch_files(patch_text: str) -> list[str]:
    """Extract target file paths modified by a unified diff (`diff --git`, `+++ b/...`, or `--- a/...`)."""
    files: list[str] = []
    seen: set[str] = set()
    for line in (patch_text or "").splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
            if m:
                for rel in (m.group(1).strip(), m.group(2).strip()):
                    if rel and rel != "/dev/null" and rel not in seen:
                        seen.add(rel)
                        files.append(rel)
        elif line.startswith("+++ b/") or line.startswith("--- a/"):
            rel = line[6:].strip()
            if rel and rel != "/dev/null" and rel not in seen:
                seen.add(rel)
                files.append(rel)
    return files


def _django_test_label(test_entry: str) -> str:
    """Convert 'test_name (pkg.tests.TestClass) [subtest]' into 'pkg.tests.TestClass.test_name'."""
    cleaned = re.sub(r"\s+\[[^\]]+\]\s*$", "", test_entry.strip())
    m = re.match(r"^([^\s(]+)\s+\(([^)]+)\)$", cleaned)
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    return cleaned


def _django_test_modules(test_patch: str, test_entries: list[str]) -> list[str]:
    """Derive clean Django `./tests/runtests.py` module targets from `test_patch` or valid test entries.

    Official SWE-bench evaluates Django by passing the modified test modules (not individual
    `PASS_TO_PASS` strings, which often contain raw test docstrings such as `'Ref #22047.'`).
    """
    modules: list[str] = []
    for rel in _extract_patch_files(test_patch):
        if rel.startswith("tests/") and rel.endswith(".py"):
            base = rel.rsplit("/", 1)[-1]
            if base == "tests.py" or base.startswith("test_"):
                modules.append(rel[len("tests/") : -3].replace("/", "."))

    if not modules:
        for entry in test_entries:
            cleaned = re.sub(r"\s+\[[^\]]+\]\s*$", "", str(entry).strip())
            m = re.match(r"^[^\s(]+\s+\(([A-Za-z0-9_.]+)\)$", cleaned)
            if m and "." in m.group(1):
                modules.append(m.group(1).rsplit(".", 1)[0])

    deduped = list(dict.fromkeys(modules))
    if deduped:
        return deduped

    return [
        lbl
        for lbl in (_django_test_label(str(e)) for e in test_entries)
        if re.match(r"^[A-Za-z0-9_.]+$", lbl)
    ]


class SWEBenchVerifiedMiniSuite:
    """Public SWE-bench Verified Mini (50-task subset) adapter."""

    name = "swebench-verified-mini"

    def __init__(self, dataset_name: str = SWEBENCH_MINI_DATASET) -> None:
        self.dataset_name = dataset_name

    def load_tasks(
        self,
        limit: int = 10,
        task_ids: list[str] | None = None,
        cache_dir: pathlib.Path | str = ".bench_cache",
    ) -> list[BenchTask]:
        from datasets import load_dataset

        hf_cache = pathlib.Path(cache_dir) / "hf_datasets"
        hf_cache.mkdir(parents=True, exist_ok=True)
        ds = load_dataset(self.dataset_name, split="test", cache_dir=str(hf_cache))

        rows = [dict(row) for row in ds]
        by_id = {str(r["instance_id"]): r for r in rows}

        if task_ids:
            selected_rows = []
            for tid in task_ids:
                if tid not in by_id:
                    raise ValueError(f"SWE-bench Verified Mini instance '{tid}' not found")
                selected_rows.append(by_id[tid])
        else:
            diff_rank = {"1-4 hours": 0, "15 min - 1 hour": 1, ">4 hours": 2, "<15 min fix": 3}
            # Prioritize multi-instance repos and harder tasks (~50% baseline sweet spot)
            repo_counts: dict[str, int] = {}
            for r in rows:
                repo = str(r.get("repo") or "")
                repo_counts[repo] = repo_counts.get(repo, 0) + 1
            rows.sort(
                key=lambda r: (
                    diff_rank.get(str(r.get("difficulty") or ""), 1),
                    -len(str(r.get("patch") or "")),
                    -repo_counts.get(str(r.get("repo") or ""), 0),
                    str(r.get("instance_id") or ""),
                )
            )
            # Round-robin across repos (2+ per repo where available) so Run 1->2/3 tests cross-task repo transfer
            selected_rows = []
            seen_iids: set[str] = set()
            by_repo: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                by_repo.setdefault(str(r.get("repo") or ""), []).append(r)
            repo_order = sorted(by_repo.keys(), key=lambda rp: (-len(by_repo[rp]), rp))
            while len(selected_rows) < limit:
                progressed = False
                for rp in repo_order:
                    if len(selected_rows) >= limit:
                        break
                    bucket = [r for r in by_repo[rp] if str(r["instance_id"]) not in seen_iids]
                    if bucket:
                        pick = bucket[0]
                        selected_rows.append(pick)
                        seen_iids.add(str(pick["instance_id"]))
                        progressed = True
                if not progressed:
                    break

        tasks: list[BenchTask] = []
        for r in selected_rows:
            iid = str(r["instance_id"])
            repo = str(r.get("repo") or "")
            problem = str(r.get("problem_statement") or "").strip()
            prompt = (
                f"You are working inside the repository `{repo}` at `/testbed` (instance `{iid}`).\n"
                f"Python / pytest for this repository live in `/opt/miniconda3/envs/testbed/bin/python` "
                f"and `/opt/miniconda3/envs/testbed/bin/pytest`.\n\n"
                f"Resolve the following issue by editing the repository files in `/testbed` directly and verifying "
                f"your changes with the repository test suite (do NOT modify git history or commit):\n\n"
                f"{problem}"
            )
            tasks.append(
                BenchTask(
                    task_id=iid,
                    suite=self.name,
                    prompt=prompt,
                    docker_image=swebench_image_for_instance(iid),
                    workdir="/testbed",
                    difficulty=str(r.get("difficulty") or "unknown"),
                    category=repo,
                    agent_timeout_s=420,
                    verifier_timeout_s=300,
                    metadata={
                        "repo": repo,
                        "base_commit": str(r.get("base_commit") or ""),
                        "test_patch": str(r.get("test_patch") or ""),
                        "fail_to_pass": _parse_test_list(r.get("FAIL_TO_PASS")),
                        "pass_to_pass": _parse_test_list(r.get("PASS_TO_PASS")),
                    },
                )
            )
        return tasks

    def prepare_task_image(self, task: BenchTask) -> str:
        insp = _run_cmd(["docker", "image", "inspect", task.docker_image], timeout=20)
        if insp.returncode != 0:
            pull = _run_cmd(["docker", "pull", task.docker_image], timeout=600)
            if pull.returncode != 0:
                raise RuntimeError(
                    f"Failed to pull SWE-bench image {task.docker_image}: {(pull.stderr or pull.stdout)[-800:]}"
                )
        task.workdir = "/testbed"
        return task.docker_image

    def verify_container(
        self,
        task: BenchTask,
        container_id: str,
        artifacts_dir: pathlib.Path,
    ) -> tuple[bool, str]:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        diff_proc = _run_cmd(["docker", "exec", "-w", "/testbed", container_id, "git", "diff"], timeout=30)
        patch_text = diff_proc.stdout or ""
        (artifacts_dir / f"{task.task_id}.patch").write_text(patch_text, encoding="utf-8")
        if not patch_text.strip():
            msg = "Empty git diff — agent made no repository changes."
            (artifacts_dir / f"{task.task_id}_verifier.log").write_text(msg, encoding="utf-8")
            return False, msg

        test_patch = str(task.metadata.get("test_patch") or "")
        if test_patch.strip():
            # Reset any test files touched by the agent before applying gold test_patch.
            # Run per-file so newly created files in test_patch don't abort git checkout.
            test_files = _extract_patch_files(test_patch)
            for tf_path in test_files:
                chk = _run_cmd(
                    ["docker", "exec", "-w", "/testbed", container_id, "git", "checkout", "--", tf_path],
                    timeout=30,
                )
                if chk.returncode != 0:
                    _run_cmd(
                        ["docker", "exec", "-w", "/testbed", container_id, "rm", "-f", tf_path],
                        timeout=30,
                    )
            # Pipe patch over stdin instead of `docker cp` to `/tmp`: Hermes Docker containers
            # mount a runtime tmpfs on `/tmp` that shadows files copied into `/tmp`.
            ap = _run_cmd(
                ["docker", "exec", "-i", "-w", "/testbed", container_id, "git", "apply", "-"],
                timeout=30,
                input_text=test_patch,
            )
            if ap.returncode != 0:
                ap = _run_cmd(
                    [
                        "docker",
                        "exec",
                        "-i",
                        "-w",
                        "/testbed",
                        container_id,
                        "git",
                        "apply",
                        "--ignore-space-change",
                        "--ignore-whitespace",
                        "-",
                    ],
                    timeout=30,
                    input_text=test_patch,
                )
            if ap.returncode != 0:
                msg = f"git apply test_patch failed: {ap.stderr or ap.stdout}"
                (artifacts_dir / f"{task.task_id}_verifier.log").write_text(msg, encoding="utf-8")
                return False, msg

        f2p = list(task.metadata.get("fail_to_pass") or [])
        p2p = list(task.metadata.get("pass_to_pass") or [])
        all_tests = f2p + p2p
        if not all_tests:
            return False, "No FAIL_TO_PASS or PASS_TO_PASS tests found in metadata"

        repo = str(task.metadata.get("repo") or "").lower()
        if repo == "django/django":
            labels = _django_test_modules(test_patch, all_tests)
            if not labels:
                return False, "No valid Django test modules derived from test_patch or metadata"
            cmd = [
                "docker",
                "exec",
                "-w",
                "/testbed",
                container_id,
                "/opt/miniconda3/envs/testbed/bin/python",
                "./tests/runtests.py",
                "--verbosity",
                "2",
                "--parallel",
                "1",
                *labels,
            ]
        else:
            cmd = [
                "docker",
                "exec",
                "-w",
                "/testbed",
                container_id,
                "/opt/miniconda3/envs/testbed/bin/pytest",
                "-q",
                "--tb=short",
                *all_tests,
            ]

        test_proc = _run_cmd(cmd, timeout=max(60, int(task.verifier_timeout_s) + 30))
        passed = test_proc.returncode == 0
        log_text = (
            f"exit_code={test_proc.returncode}\n"
            f"fail_to_pass={len(f2p)} pass_to_pass={len(p2p)}\n"
            f"--- STDOUT ---\n{test_proc.stdout}\n"
            f"--- STDERR ---\n{test_proc.stderr}\n"
        )
        (artifacts_dir / f"{task.task_id}_verifier.log").write_text(log_text, encoding="utf-8")
        return passed, f"pytest_exit={test_proc.returncode} (f2p={len(f2p)}, p2p={len(p2p)})"


def get_suite_adapter(suite_name: str) -> BenchmarkSuiteAdapter:
    norm = suite_name.strip().lower()
    if norm in {"terminal-bench-2", "tb2", "terminal-bench"}:
        return TerminalBench2Suite()
    if norm in {"swebench-verified-mini", "swe-bench-verified-mini", "swebench-mini"}:
        return SWEBenchVerifiedMiniSuite()
    raise ValueError(f"Unknown suite '{suite_name}'. Choose 'terminal-bench-2' or 'swebench-verified-mini'.")
