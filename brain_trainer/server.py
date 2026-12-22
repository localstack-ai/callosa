#!/usr/bin/env python3
"""Standalone HTTP + SSE backend for Callosa Brain Trainer (default 127.0.0.1:8795).

Also proxied transparently inside Callosa Studio at /api/trainer/*.
"""
from __future__ import annotations

import argparse
import http.server
import json
import mimetypes
import pathlib
import queue
import shutil
import socketserver
import subprocess
import sys
import urllib.parse
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import discovery
import sandbox_runner
import trainer_engine

REPO_ROOT = HERE.parent
BRAINS_ROOT = REPO_ROOT / "Brains"
UI_DIR = HERE / "ui"
LOGO_PATH = REPO_ROOT / "assets" / "logo.png"
REPORT_HTML = BRAINS_ROOT / "_results" / "benchmark_report.html"
DIALIN_HTML = BRAINS_ROOT / "_results" / "recall_dialin_report.html"

MANAGER = sandbox_runner.SandboxManager()

METHODS_CATALOG = [
    {"id": "M9_scaled_error_driven_facts", "label": "Scaled Error-Driven Facts (Recommended Default)", "desc": "Compact standalone pfc/neocortex cards tuned for fast ONNX reranking without Sleep decay."},
    {"id": "M10_web_researched_mastery", "label": "Web-Researched Mastery (Internet Train -> 100% Offline)", "desc": "Researches live Wikipedia/EuropePMC/arXiv during training, distilled into 100% offline compact cards."},
    {"id": "M8_comprehensive_offline_mastery", "label": "Comprehensive Offline Mastery", "desc": "High-coverage offline corpus distillation with graph links across domain concepts."},
    {"id": "M6_callosa_native_hybrid", "label": "Callosa-Native Hybrid (Hook + DeepRef + Sleep)", "desc": "Two-tier lexical-anchor hooks linked to deep offline reference packs + Sleep consolidation."},
    {"id": "M5_graph_sleep", "label": "Two-Tier Graph + Sleep", "desc": "Hook warnings linked to deep offline reference notes with Locira Sleep."},
    {"id": "M7_curiosity_dream", "label": "Curiosity / Dream Self-Study", "desc": "Multi-cycle curiosity research, synthesis, and Sleep/Dream consolidation."},
    {"id": "M4_error_driven", "label": "Error-Driven Blind Spots", "desc": "Targets mistakes and conceptual gaps with self-contained remediations."},
    {"id": "M3_trap_playbook", "label": "Trap / Playbook (TRIGGER/FIX)", "desc": "Classic structured failure-mode and fix memories."},
    {"id": "M2_atomic_facts", "label": "Atomic Fact & Formula Cards", "desc": "Dense self-contained encyclopedic cards without graph links."},
    {"id": "M1_raw_chunks", "label": "Raw Chunks (Baseline)", "desc": "Plain text chunks for baseline comparison."},
]


def scan_library() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not BRAINS_ROOT.exists():
        return out
    for pack in sorted(BRAINS_ROOT.rglob("*.ctxpack")):
        rel = str(pack.relative_to(REPO_ROOT))
        bdir = pack.parent
        genesis_p = bdir / "genesis.json"
        meta: dict[str, Any] = {}
        if genesis_p.exists():
            try:
                meta = json.loads(genesis_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        parts = pack.relative_to(BRAINS_ROOT).parts
        group = parts[0] if len(parts) > 1 else "root"
        if group.startswith("_"):
            continue
        out.append({
            "brain_id": meta.get("brain_id") or pack.stem,
            "group": group,
            "method": meta.get("method") or (parts[1] if len(parts) > 2 else "custom"),
            "rel_path": rel,
            "filename": pack.name,
            "size_kb": round(pack.stat().st_size / 1024, 1),
            "items": meta.get("stored_count") or meta.get("items") or 0,
            "edges": meta.get("edges_inserted") or meta.get("edges") or 0,
            "avg_words": meta.get("avg_words", 0),
            "pointer_rate": meta.get("pointer_rate", 0),
            "model": meta.get("model", ""),
        })
    return out


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TrainerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: pathlib.Path, content_type: str | None = None, download_name: str | None = None) -> None:
        if not path.is_file():
            self._send_json(404, {"error": f"Not found: {path.name}"})
            return
        data = path.read_bytes()
        ct = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ct)
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if p in ("/", "/index.html"):
            return self._send_file(UI_DIR / "index.html", "text/html; charset=utf-8")
        if p == "/styles.css":
            return self._send_file(UI_DIR / "styles.css", "text/css; charset=utf-8")
        if p == "/app.js":
            return self._send_file(UI_DIR / "app.js", "application/javascript; charset=utf-8")
        if p == "/logo.png":
            return self._send_file(LOGO_PATH, "image/png")
        if p == "/report":
            return self._send_file(REPORT_HTML, "text/html; charset=utf-8")
        if p == "/dialin":
            return self._send_file(DIALIN_HTML, "text/html; charset=utf-8")

        if p == "/api/status":
            return self._send_json(200, {
                "online": True,
                "llm_servers": discovery.discover_llm_servers(),
                "locira": discovery.discover_locira(),
                "sandbox": discovery.discover_sandbox_tools(),
                "docker_build": {"status": MANAGER.build_status, "logs_tail": MANAGER.build_logs[-40:]},
                "active_jobs": [j for j in MANAGER.list_jobs() if j["status"] == "running"],
                "library_count": len(scan_library()),
                "report_available": REPORT_HTML.exists(),
                "dialin_available": DIALIN_HTML.exists(),
            })

        if p == "/api/presets":
            return self._send_json(200, {
                "presets": list(trainer_engine.PRESETS.values()),
                "methods": METHODS_CATALOG,
                "websearch_providers": [
                    {"id": "duckduckgo", "label": "Auto Free (Wikipedia / EuropePMC / arXiv / DDG)", "needs_key": False},
                    {"id": "searxng", "label": "SearXNG (Self-Hosted)", "needs_key": False},
                    {"id": "brave", "label": "Brave Search", "needs_key": True},
                    {"id": "tavily", "label": "Tavily", "needs_key": True},
                    {"id": "exa", "label": "Exa", "needs_key": True},
                ],
            })

        if p == "/api/brains":
            return self._send_json(200, {"brains": scan_library()})

        if p == "/api/brains/download":
            rel = (qs.get("path") or [""])[0]
            if not rel:
                return self._send_json(400, {"error": "Missing path"})
            target = (REPO_ROOT / rel).resolve()
            if not str(target).startswith(str(BRAINS_ROOT.resolve())) or target.suffix != ".ctxpack":
                return self._send_json(403, {"error": "Invalid brain path"})
            return self._send_file(target, "application/gzip", download_name=target.name)

        if p == "/api/jobs":
            return self._send_json(200, {"jobs": MANAGER.list_jobs()})

        if p.startswith("/api/jobs/") and p.endswith("/events"):
            job_id = p.split("/")[3]
            job = MANAGER.get_job(job_id)
            if not job:
                return self._send_json(404, {"error": "Job not found"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            q = job.subscribe()
            try:
                # Send initial snapshot
                snap = json.dumps({"type": "snapshot", "data": job.snapshot()})
                self.wfile.write(f"data: {snap}\n\n".encode("utf-8"))
                self.wfile.flush()
                while True:
                    try:
                        evt = q.get(timeout=10.0)
                        self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        if evt["type"] in ("done", "error", "cancelled"):
                            break
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        if job.status in ("completed", "failed", "cancelled"):
                            break
            except Exception:
                pass
            finally:
                job.unsubscribe(q)
            return

        if p.startswith("/api/jobs/"):
            job_id = p.split("/")[3]
            job = MANAGER.get_job(job_id)
            if not job:
                return self._send_json(404, {"error": "Job not found"})
            return self._send_json(200, job.snapshot())

        self._send_json(404, {"error": f"Unknown route: {p}"})

    def do_POST(self) -> None:
        p = urllib.parse.urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as e:
            return self._send_json(400, {"error": f"Invalid JSON: {e}"})

        if p == "/api/jobs/start":
            if not body.get("topic"):
                return self._send_json(400, {"error": "Topic is required"})
            if not body.get("llm_base_url") or not body.get("llm_model"):
                return self._send_json(400, {"error": "LLM base URL and model are required"})
            preset_id = body.get("preset")
            cfg = dict(trainer_engine.PRESETS.get(preset_id, {})) if preset_id else {}
            cfg.update(body)
            job = MANAGER.start_job(cfg)
            return self._send_json(200, {"ok": True, "job": job.snapshot()})

        if p == "/api/jobs/stop":
            jid = body.get("job_id", "")
            ok = MANAGER.stop_job(jid)
            return self._send_json(200 if ok else 404, {"ok": ok})

        if p == "/api/sandbox/build-image":
            return self._send_json(200, MANAGER.start_image_build())

        if p == "/api/brains/install":
            rel = body.get("path", "")
            target = (REPO_ROOT / rel).resolve()
            if not str(target).startswith(str(BRAINS_ROOT.resolve())) or not target.exists():
                return self._send_json(400, {"error": "Invalid .ctxpack path"})
            locira_bin = shutil.which("locira") or str(pathlib.Path.home() / ".local" / "bin" / "locira")
            r = subprocess.run([locira_bin, "pack", "install", str(target)], capture_output=True, text=True, timeout=60)
            return self._send_json(200 if r.returncode == 0 else 500, {
                "ok": r.returncode == 0,
                "stdout": r.stdout[-800:],
                "stderr": r.stderr[-800:],
            })

        self._send_json(404, {"error": f"Unknown route: {p}"})


def main() -> None:
    ap = argparse.ArgumentParser(description="Callosa Brain Trainer standalone backend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8795)
    args = ap.parse_args()
    srv = ThreadedHTTPServer((args.host, args.port), TrainerHandler)
    print(f"Callosa Brain Trainer running at http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
