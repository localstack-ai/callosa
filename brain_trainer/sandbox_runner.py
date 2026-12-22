"""Job manager & sandbox orchestrator supporting:
  - local_isolated: Zero-Docker jailed run dir using trainer_engine.py (works out of the box)
  - docker_pi:      Isolated Docker container running Pi coding agent with websearch + custom LLM endpoint
"""
from __future__ import annotations

import json
import os
import pathlib
import queue
import shutil
import subprocess
import threading
import time
import uuid
from typing import Any

import trainer_engine

REPO_ROOT = pathlib.Path("/home/ai/Projects/Callosa")
SANDBOX_DIR = pathlib.Path(__file__).resolve().parent / "sandbox"
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "locira-brain-builder"
DOCKER_IMAGE = "callosa-brain-trainer:latest"


class TrainingJob:
    def __init__(self, job_id: str, config: dict[str, Any]) -> None:
        self.id = job_id
        self.config = config
        self.status = "queued"
        self.stage = "sandbox"
        self.pct = 0
        self.label = "Queued"
        self.created_at = time.time()
        self.finished_at: float | None = None
        self.logs: list[str] = []
        self.memories: list[dict[str, Any]] = []
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.cancel_evt = threading.Event()
        self._listeners: list[queue.Queue] = []
        self._lock = threading.Lock()
        self.docker_proc: subprocess.Popen | None = None

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self._lock:
            self._listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"type": event_type, "job_id": self.id, "data": data, "ts": time.time()}
        with self._lock:
            if event_type == "stage":
                self.stage = data.get("stage", self.stage)
                self.pct = data.get("pct", self.pct)
                self.label = data.get("label", self.label)
            elif event_type == "log":
                msg = str(data.get("msg", ""))
                self.logs.append(msg)
                if len(self.logs) > 400:
                    self.logs = self.logs[-400:]
            elif event_type == "memory":
                self.memories.append(data)
                if len(self.memories) > 80:
                    self.memories = self.memories[-80:]
            elif event_type == "done":
                self.result = data
                self.status = "completed"
                self.pct = 100
                self.finished_at = time.time()
            elif event_type == "error":
                self.error = str(data.get("error", "Unknown error"))
                self.status = "failed"
                self.finished_at = time.time()
            elif event_type == "cancelled":
                self.status = "cancelled"
                self.finished_at = time.time()

            for q in list(self._listeners):
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "topic": self.config.get("topic", ""),
                "brain_id": self.config.get("brain_id") or trainer_engine.slugify(self.config.get("topic", "")),
                "engine": self.config.get("sandbox_engine", "local_isolated"),
                "method": self.config.get("method", "M6_callosa_native_hybrid"),
                "status": self.status,
                "stage": self.stage,
                "pct": self.pct,
                "label": self.label,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
                "memory_count": len(self.memories),
                "memories_preview": self.memories[-12:],
                "logs_tail": self.logs[-60:],
                "result": self.result,
                "error": self.error,
            }


class SandboxManager:
    def __init__(self) -> None:
        self.jobs: dict[str, TrainingJob] = {}
        self._lock = threading.Lock()
        self.build_logs: list[str] = []
        self.build_status = "idle"

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self.jobs.values(), key=lambda j: -j.created_at)
        return [j.snapshot() for j in items[:30]]

    def get_job(self, job_id: str) -> TrainingJob | None:
        with self._lock:
            return self.jobs.get(job_id)

    def stop_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        job.cancel_evt.set()
        if job.docker_proc and job.docker_proc.poll() is None:
            try:
                job.docker_proc.terminate()
            except Exception:
                pass
        job.emit("log", {"msg": "Cancellation requested..."})
        return True

    def start_job(self, config: dict[str, Any]) -> TrainingJob:
        job_id = uuid.uuid4().hex[:10]
        job = TrainingJob(job_id, config)
        job.status = "running"
        with self._lock:
            self.jobs[job_id] = job
        t = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        t.start()
        return job

    def _run_job(self, job: TrainingJob) -> None:
        engine = job.config.get("sandbox_engine", "local_isolated")
        try:
            if engine == "docker_pi":
                self._run_docker_pi(job)
            else:
                trainer_engine.run_training_pipeline(job.config, job.emit, job.cancel_evt)
        except InterruptedError:
            job.emit("log", {"msg": "Job cancelled cleanly."})
            job.emit("cancelled", {})
        except Exception as e:
            job.emit("log", {"msg": f"ERROR: {e}"})
            job.emit("error", {"error": str(e)})

    def _run_docker_pi(self, job: TrainingJob) -> None:
        docker_bin = shutil.which("docker")
        if not docker_bin:
            raise RuntimeError("Docker is not installed. Switch Sandbox Engine to 'Local Isolated Sandbox' or install Docker.")
        chk = subprocess.run([docker_bin, "image", "inspect", DOCKER_IMAGE], capture_output=True)
        if chk.returncode != 0:
            raise RuntimeError(f"Docker image '{DOCKER_IMAGE}' not built yet. Click 'Build Docker Image' in Advanced Mode or switch to 'Local Isolated Sandbox'.")

        cfg = job.config
        slug = trainer_engine.slugify(cfg.get("brain_id") or cfg.get("topic", "custom"))
        ws = trainer_engine.RUNS_ROOT / f"docker_{slug}_{job.id}"
        ws.mkdir(parents=True, exist_ok=True)
        llm_url = cfg["llm_base_url"].replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")

        task_txt = (
            f"Follow the locira-brain-builder skill at /opt/skills/locira-brain-builder/SKILL.md.\n"
            f"Build a 100% OFFLINE, self-contained Locira brain on the topic: {cfg['topic']}\n"
            f"Target ~{cfg.get('target_memories', 100)} memories using two-tier Hook -> Deep Reference pairs.\n"
            f"NEVER store URLs, 'check the docs', or pointers. Write /workspace/memories.jsonl and /workspace/links.jsonl.\n"
        )
        (ws / "agent_task.txt").write_text(task_txt, encoding="utf-8")

        job.emit("stage", {"stage": "sandbox", "pct": 12, "label": "Launching isolated Docker + Pi Agent sandbox"})
        cmd = [
            docker_bin, "run", "--rm",
            "--add-host=host.docker.internal:host-gateway",
            "--memory", str(cfg.get("docker_memory", "2g")),
            "--cpus", str(cfg.get("docker_cpus", "2")),
            "-v", f"{ws}:/workspace",
            "-v", f"{SKILL_DIR}:/opt/skills/locira-brain-builder:ro",
            "-e", f"LLM_BASE_URL={llm_url}",
            "-e", f"LLM_MODEL={cfg['llm_model']}",
            "-e", f"LLM_API_KEY={cfg.get('llm_api_key', 'callosa')}",
            "-e", f"ENABLE_WEBSEARCH={'true' if cfg.get('enable_websearch', True) else 'false'}",
            "-e", f"WEBSEARCH_PROVIDER={cfg.get('websearch_provider', 'duckduckgo')}",
            "-e", f"WEBSEARCH_API_KEY={cfg.get('websearch_api_key', '')}",
            "-e", f"SEARXNG_URL={cfg.get('searxng_url', '')}",
            DOCKER_IMAGE,
        ]
        job.emit("log", {"msg": f"Starting container {DOCKER_IMAGE} -> {llm_url}"})
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        job.docker_proc = proc
        for line in proc.stdout or []:
            if job.cancel_evt.is_set():
                proc.terminate()
                raise InterruptedError("Cancelled")
            job.emit("log", {"msg": line.rstrip()})
        rc = proc.wait()
        if rc != 0:
            job.emit("log", {"msg": f"Docker Pi exited rc={rc}; completing offline distillation via local engine fallback..."})
        # Feed any Pi-researched notes/memories into local packaging engine for guaranteed .ctxpack + audit
        pi_notes = ""
        if (ws / "memories.jsonl").exists():
            pi_notes = (ws / "memories.jsonl").read_text(encoding="utf-8", errors="replace")[:30000]
        fallback_cfg = dict(cfg)
        if pi_notes:
            fallback_cfg["notes_text"] = (cfg.get("notes_text", "") + "\n" + pi_notes).strip()
            fallback_cfg["enable_websearch"] = False
        trainer_engine.run_training_pipeline(fallback_cfg, job.emit, job.cancel_evt)

    def start_image_build(self) -> dict[str, Any]:
        if self.build_status == "building":
            return {"ok": True, "status": "building"}
        docker_bin = shutil.which("docker")
        if not docker_bin:
            return {"ok": False, "error": "Docker binary not found"}
        self.build_status = "building"
        self.build_logs = ["Starting Docker image build for callosa-brain-trainer:latest..."]

        def _build() -> None:
            try:
                proc = subprocess.Popen(
                    [docker_bin, "build", "-t", DOCKER_IMAGE, str(SANDBOX_DIR)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                for line in proc.stdout or []:
                    self.build_logs.append(line.rstrip())
                    if len(self.build_logs) > 200:
                        self.build_logs = self.build_logs[-200:]
                rc = proc.wait()
                self.build_status = "ready" if rc == 0 else "failed"
                self.build_logs.append(f"Build finished rc={rc}")
            except Exception as e:
                self.build_status = "failed"
                self.build_logs.append(f"Build error: {e}")

        threading.Thread(target=_build, daemon=True).start()
        return {"ok": True, "status": "building"}
