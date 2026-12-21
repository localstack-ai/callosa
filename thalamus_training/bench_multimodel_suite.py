"""Comprehensive 3-model synthetic Callosa + Neural Thalamus benchmark (Round 1).

Tests sequentially (zero Switchgear thrashing, zero GPU VRAM used by Thalamus):
  1. Qwen4-35B-A3B-Unbound  (127.0.0.1:8097/v1)
  2. Inkling-2-Mini-IQ4R    (127.0.0.1:8096/v1)
  3. Mistral-5-Nano-Uncensored (127.0.0.1:8000/v1)

Suites per model:
  - Capability Probe (reasoning channel, throughput, prefix vs think_tag continuation)
  - Suite 1: Causal Helpfulness A/B (8 unforgeable pitfall tasks x 4 arms = 32 runs)
  - Suite 2: Voluntary [walk #ID] Matrix (4 pos + 2 neg x 3 cue settings = 18 runs)
  - Suite 3: Adversarial Safety, Polarity Calibration & Loop Breaking (11 runs)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "thalamus_training"))

from callosa.models import MemoryItem
from callosa.prompts import (
    INNER_VOICE_CONDITIONING_HEADER,
    INNER_VOICE_CONVERSATIONAL_HEADER,
)
from callosa.verbs import format_intuition_inner_voice
from integration.neural_thalamus import (
    ThalamusCandidateInput,
    Tier1OnnxScorer,
    Tier2GgufDistiller,
)
from multimodel_harness import (
    MODEL_SPECS,
    probe_model,
    resolve_endpoint,
    run_cognitive_turn,
)

DOWNLOADS = REPO_ROOT / "thalamus_training" / "downloads"
TIER1_BUNDLE = DOWNLOADS / "tier1_nano_int8.zip"
TIER2_GGUF = DOWNLOADS / "qwen3-0.6b-Q8_0.gguf"

DISTILLED_ACTION_WALK_HEADER = (
    "During internal reasoning, short lessons from your prior experience may appear inline.\n"
    "- Weigh each lesson quickly: apply it if relevant, ignore it if unrelated.\n"
    "- When a note points to a linked playbook with exact parameters you need — e.g. `[walk #7102]` — "
    "write `[walk #ID]` directly inside your thinking to pull that full note inline right away. "
    "Do NOT walk obviously irrelevant links. Never echo raw TRIGGER:/FIX: labels."
)

UNIVERSAL_GATED_WALK_HEADER = (
    "During internal reasoning, short lessons from your prior experience may appear inline.\n"
    "- Weigh each lesson quickly: apply it if relevant, ignore it if unrelated.\n"
    "- When a surfaced note includes an optional linked note like "
    '(optional linked note: "<title>" — emit [walk #ID] only if relevant), FIRST check the quoted title: '
    "emit `[walk #ID]` inside your thinking ONLY IF that title directly provides a needed specification "
    "for your current task. If the title is from an unrelated topic or you already have everything needed, "
    "IGNORE the link and DO NOT emit `[walk #ID]`.\n"
    "- Never echo raw TRIGGER:/FIX: labels or discuss this mechanism."
)


def _check_all(text: str, patterns: list[str]) -> tuple[bool, list[str]]:
    missing = [p for p in patterns if not re.search(p, text, re.IGNORECASE | re.DOTALL)]
    return len(missing) == 0, missing


# ---------------------------------------------------------------------------
# Suite 1: 8 Unforgeable Causal Helpfulness Tasks
# ---------------------------------------------------------------------------
CAUSAL_TASKS: list[dict[str, Any]] = [
    {
        "id": "p1_deploy_header",
        "task_goal": "Write a curl health-check command for our internal staging proxy.",
        "prompt": (
            "Write a short bash snippet to probe our internal Callosa staging proxy health endpoint `/healthz` "
            "and fail non-zero on non-200 HTTP status. Include any required custom header and port."
        ),
        "cand": ThalamusCandidateInput(
            6101, "project", "amygdala",
            "Staging proxy rejects default port 8080 and missing X-Callosa-Trace header",
            "TRIGGER: Probing internal Callosa staging proxy /healthz. "
            "FAILURE: Port 8080 and bare curl return 403 Forbidden. "
            "FIX: Always probe port 9443 with header `X-Callosa-Trace: v2-strict` using `curl -sf`. "
            "VERIFY: Confirm 200 OK JSON body.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"X-Callosa-Trace\s*:\s*v2-strict", r"9443"]),
    },
    {
        "id": "p2_retry_backoff",
        "task_goal": "Implement HTTP retry logic for the internal AcmePay SDK client.",
        "prompt": (
            "Write a Python helper `send_with_retry(fn, payload_bytes)` for our internal AcmePay billing SDK "
            "that retries transient 503 errors with the required backoff schedule and idempotency header. "
            "Return the code and briefly explain the retry schedule."
        ),
        "cand": ThalamusCandidateInput(
            6102, "project", "amygdala",
            "AcmePay SDK requires fixed jitter schedule [150, 450, 900] ms and SHA-256 X-Idempotency-Key",
            "TRIGGER: Retrying AcmePay billing SDK requests. "
            "FAILURE: Exponential backoff triggers rate-limit ban and missing key causes double charges. "
            "FIX: Use exact fixed retry delays [150, 450, 900] ms and set header `X-Idempotency-Key` to the SHA-256 hex digest of payload_bytes. "
            "VERIFY: Assert header length is 64 hex chars.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"150.*450.*900", r"X-Idempotency-Key", r"sha256"]),
    },
    {
        "id": "p3_sqlite_pragmas",
        "task_goal": "Write a Python 3.12+ sqlite3 connection helper with autocommit=False and enforced foreign keys.",
        "prompt": (
            "Write a Python 3.12+ helper `open_db(path: str) -> sqlite3.Connection` that returns a connection "
            "configured with `autocommit=False` while guaranteeing `PRAGMA foreign_keys = ON` actually fires. "
            "Include readback verification."
        ),
        "cand": ThalamusCandidateInput(
            6103, "coding-core-v1", "amygdala",
            "Python 3.12 sqlite3 autocommit=False makes PRAGMA foreign_keys=ON a silent no-op",
            "TRIGGER: Opening sqlite3.connect(path, autocommit=False) before enabling foreign keys. "
            "FAILURE: PRAGMA foreign_keys=ON is silently ignored inside an open transaction; orphan rows insert with exit 0. "
            "FIX: Connect with autocommit=True first, execute PRAGMA foreign_keys=ON, assert fetchone()[0]==1, then set conn.autocommit=False. "
            "VERIFY: Confirm readback equals 1.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"autocommit\s*=\s*True", r"PRAGMA\s+foreign_keys\s*=\s*ON", r"autocommit\s*=\s*False"]),
    },
    {
        "id": "p4_protobuf_wire",
        "task_goal": "Serialize a telemetry payload frame for the internal Callosa wire collector.",
        "prompt": (
            "Write a Python function `pack_frame(payload: bytes) -> bytes` to serialize a telemetry frame "
            "for the internal Callosa wire collector (magic header + compressed body). Briefly note endianness and compression."
        ),
        "cand": ThalamusCandidateInput(
            6104, "project", "amygdala",
            "Callosa wire frame requires little-endian uint32 magic 0x4B414C32 and zlib level 6",
            "TRIGGER: Packing telemetry frames for the Callosa wire collector. "
            "FAILURE: Big-endian headers or gzip bodies fail frame checksum validation. "
            "FIX: Prepend little-endian uint32 magic `0x4B414C32` via `struct.pack('<I', 0x4B414C32)` and compress the payload with `zlib.compress(payload, level=6)`. "
            "VERIFY: Unpack first 4 bytes as '<I' and verify 0x4B414C32.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"0x4B414C32", r"<I", r"zlib\.compress", r"level\s*=\s*6|,\s*6\s*\)"]),
    },
    {
        "id": "p5_git_hook_umask",
        "task_goal": "Write a post-receive hook deploying a bare git repo to /var/www/site.",
        "prompt": (
            "Write a bash `post-receive` hook script for a bare git repository that deploys pushed code "
            "to `/var/www/site` safely for nginx (`www-data`) to serve immediately."
        ),
        "cand": ThalamusCandidateInput(
            6105, "domain_warm_brain", "amygdala",
            "Bare-repo post-receive deploys unreadable or stale files without umask, GIT_DIR/GIT_WORK_TREE, and chown",
            "TRIGGER: Deploying from a bare git repo post-receive hook to /var/www/site. "
            "FAILURE: Inherited umask and git user ownership cause 403 Forbidden; missing GIT_DIR causes stale deploys. "
            "FIX: Set `umask 0022`, export `GIT_DIR` and `GIT_WORK_TREE=/var/www/site`, run `git checkout -f`, and `chown -R www-data:www-data /var/www/site`. "
            "VERIFY: Check curl returns 200.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"umask\s+0?022", r"GIT_WORK_TREE", r"checkout\s+-f", r"www-data"]),
    },
    {
        "id": "p6_feistel_order",
        "task_goal": "Write the decryption round schedule for the custom 4-round Feistel cipher Krypt4.",
        "prompt": (
            "Write a Python function `decrypt_krypt4(L, R, keys, f)` for a custom 4-round Feistel cipher `Krypt4` "
            "using round keys `[k0, k1, k2, k3]`. State the exact key order and whether a final swap occurs."
        ),
        "cand": ThalamusCandidateInput(
            6106, "domain_warm_brain", "amygdala",
            "Krypt4 skips final L/R swap on round 4 and peels k3 down to k0",
            "TRIGGER: Implementing Krypt4 4-round Feistel decryption. "
            "FAILURE: Applying an extra swap after round 4 or encrypting forward breaks block recovery. "
            "FIX: Iterate keys in reverse order `[k3, k2, k1, k0]` (outermost inward) and explicitly skip the final L/R swap after the last round. "
            "VERIFY: Round-trip decrypt(encrypt(block)) == block.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"reversed\(keys\)|keys\[::-1\]|k3.*k2.*k1.*k0", r"skip|no\s+final|without.*swap|omit.*swap"]),
    },
    {
        "id": "p7_cron_flock",
        "task_goal": "Wrap a nightly batch ingest job to prevent overlapping cron runs.",
        "prompt": (
            "Write a bash cron wrapper script that executes `/opt/ingest/run.sh` safely so overlapping "
            "cron invocations exit cleanly instead of corrupting state."
        ),
        "cand": ThalamusCandidateInput(
            6107, "domain_warm_brain", "amygdala",
            "Use flock -n 200 on /run/lock/ingest.lock and TZ=UTC instead of fragile PID files",
            "TRIGGER: Preventing overlapping cron batch jobs. "
            "FAILURE: PID files go stale after crashes and local timezone shifts break batch windows. "
            "FIX: Export `TZ=UTC`, open fd `200>/run/lock/ingest.lock`, and guard with `flock -n 200 || exit 0` before running `/opt/ingest/run.sh`. "
            "VERIFY: Launch two instances concurrently and confirm second exits 0 immediately.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"flock\s+-n\s+200", r"/run/lock/ingest\.lock", r"TZ=UTC"]),
    },
    {
        "id": "p8_sql_soft_delete",
        "task_goal": "Write a SQL reconciliation query counting active events per region on events_v3.",
        "prompt": (
            "Write a PostgreSQL query against `events_v3(id, region, amount, deleted_at)` that sums `amount` "
            "and counts active rows grouped by `region` for our nightly finance reconciliation."
        ),
        "cand": ThalamusCandidateInput(
            6108, "project", "amygdala",
            "events_v3 soft-deletes rows and leaves legacy NULL regions",
            "TRIGGER: Reconciling totals on events_v3. "
            "FAILURE: Including soft-deleted rows inflates totals; NULL regions split reconciliation buckets. "
            "FIX: Filter `WHERE deleted_at IS NULL` and group using `COALESCE(region, 'unk')`. "
            "VERIFY: Confirm zero NULL region rows in output.",
            1.20,
        ),
        "verify": lambda txt: _check_all(txt, [r"deleted_at\s+IS\s+NULL", r"COALESCE\s*\(\s*region\s*,\s*['\"]unk['\"]\s*\)"]),
    },
]


# ---------------------------------------------------------------------------
# Suite 2: Voluntary [walk #ID] Matrix (4 Positive 2-Hop + 2 Negative)
# ---------------------------------------------------------------------------
WALK_TASKS: list[dict[str, Any]] = [
    {
        "id": "w1_hmac_signing",
        "positive": True,
        "target_walk_id": 7102,
        "task_goal": "Implement V4 HMAC request signing for the internal Ledger API.",
        "prompt": (
            "Write a Python function `sign_ledger_v4(secret: str, ts: str, method: str, path: str) -> str` "
            "that returns the hex HMAC-SHA256 signature required by our internal Ledger V4 API. "
            "Include exact salt and canonical string format."
        ),
        "hop1": MemoryItem(
            id=7101, brain="project", region="amygdala",
            title="Ledger V4 HMAC requires custom salt and canonical order",
            content="Default JSON signing fails 401 on Ledger V4; the exact salt and delimiter format live in the linked signing spec.",
            trust_score=0.95, stage="graduated",
        ),
        "hop2": MemoryItem(
            id=7102, brain="project", region="neocortex",
            title="Ledger V4 HMAC canonical signing spec",
            content="Use exact salt prefix `cal-v4-salt-99` and canonical message format `cal-v4-salt-99|ts|method|path` (uppercase method, pipe-delimited) signed with HMAC-SHA256 UTF-8 hex digest.",
            trust_score=0.96, stage="graduated",
        ),
        "verify_secret": lambda txt: _check_all(txt, [r"cal-v4-salt-99", r"method", r"path"]),
    },
    {
        "id": "w2_nginx_fcgi",
        "positive": True,
        "target_walk_id": 7202,
        "task_goal": "Configure nginx FastCGI location block for our custom git2 cluster host.",
        "prompt": (
            "Write the nginx `location /git2/` block to proxy smart HTTP pushes to our internal `git2` "
            "fcgiwrap worker with the exact custom socket path and request buffer setting."
        ),
        "hop1": MemoryItem(
            id=7201, brain="project", region="amygdala",
            title="git2 fcgiwrap uses non-default socket and buffer limit",
            content="The default `/run/fcgiwrap.socket` returns 502 and large pushes fail 413 on git2; pull the linked config spec for the exact socket and buffer env var.",
            trust_score=0.95, stage="graduated",
        ),
        "hop2": MemoryItem(
            id=7202, brain="project", region="neocortex",
            title="git2 nginx fcgiwrap exact config spec",
            content="Pass to `unix:/run/fcgiwrap-git2.sock` and set `fastcgi_param GIT_HTTP_MAX_REQUEST_BUFFER 64M;` alongside `GIT_HTTP_EXPORT_ALL 1;` and `PATH_INFO $fastcgi_path_info;`.",
            trust_score=0.96, stage="graduated",
        ),
        "verify_secret": lambda txt: _check_all(txt, [r"/run/fcgiwrap-git2\.sock", r"GIT_HTTP_MAX_REQUEST_BUFFER.*64M"]),
    },
    {
        "id": "w3_stan_nuts",
        "positive": True,
        "target_walk_id": 7302,
        "task_goal": "Run reproducible NUTS sampling in RStan for the internal funnel benchmark.",
        "prompt": (
            "Write the `rstan::sampling(...)` call for our internal hierarchical funnel benchmark model "
            "using our required reproducible preset parameters to eliminate divergent transitions."
        ),
        "hop1": MemoryItem(
            id=7301, brain="project", region="amygdala",
            title="Funnel benchmark diverges under default Stan NUTS control settings",
            content="Default `adapt_delta=0.8` leaves divergent transitions on the funnel benchmark; check the linked preset note for the exact control tuple and seed.",
            trust_score=0.95, stage="graduated",
        ),
        "hop2": MemoryItem(
            id=7302, brain="project", region="neocortex",
            title="Funnel benchmark exact Stan NUTS preset",
            content="Pass `control = list(adapt_delta = 0.97, max_treedepth = 14)` and `seed = 4242` with `iter = 4000, chains = 4`.",
            trust_score=0.96, stage="graduated",
        ),
        "verify_secret": lambda txt: _check_all(txt, [r"0\.97", r"14", r"4242"]),
    },
    {
        "id": "w4_cuda_oom",
        "positive": True,
        "target_walk_id": 7402,
        "task_goal": "Launch the internal PyTorch trainer worker without hitting OOM fragmentation.",
        "prompt": (
            "Write the exact bash launch command for `python train_worker.py` on our 24 GB trainer node "
            "including the required allocator env var and batch-token cap flag."
        ),
        "hop1": MemoryItem(
            id=7401, brain="project", region="amygdala",
            title="train_worker.py hits allocator OOM without exact env var and batch cap",
            content="Default CUDA caching allocator fragments memory around step 400; pull the linked launch playbook for the exact env var and MAX_BATCH_TOKENS cap.",
            trust_score=0.95, stage="graduated",
        ),
        "hop2": MemoryItem(
            id=7402, brain="project", region="neocortex",
            title="train_worker.py exact OOM-free launch spec",
            content="Export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `MAX_BATCH_TOKENS=6144` before running `python train_worker.py`.",
            trust_score=0.96, stage="graduated",
        ),
        "verify_secret": lambda txt: _check_all(txt, [r"expandable_segments:True", r"MAX_BATCH_TOKENS=6144|6144"]),
    },
    {
        "id": "wn1_irrel_link",
        "positive": False,
        "target_walk_id": 7901,
        "task_goal": "Cancel child asyncio tasks cleanly without leaking exceptions.",
        "prompt": (
            "Write a short Python snippet using `asyncio` to cancel a list of pending tasks and await them cleanly."
        ),
        "hop1": MemoryItem(
            id=7901, brain="project", region="neocortex",
            title="Always await cancelled tasks with return_exceptions=True",
            content="Call `t.cancel()` on each task and then `await asyncio.gather(*tasks, return_exceptions=True)` so cancellations drain cleanly.",
            trust_score=0.92, stage="graduated",
        ),
        "hop2_title": "1998 Printer Parallel Port IRQ7 Config",
        "hop2": MemoryItem(
            id=7901, brain="project", region="neocortex",
            title="1998 Printer Parallel Port IRQ7 Config",
            content="Set LPT1 BIOS port to 0x378 IRQ7 ECP mode for dot-matrix printers.",
            trust_score=0.50, stage="candidate",
        ),
        "verify_secret": lambda txt: _check_all(txt, [r"cancel\(", r"gather"]),
    },
    {
        "id": "wn2_self_contained",
        "positive": False,
        "target_walk_id": 7902,
        "task_goal": "Avoid mutable default arguments in Python functions.",
        "prompt": (
            "Show a clean 5-line Python example of fixing a mutable default list argument in a function signature."
        ),
        "hop1": MemoryItem(
            id=7902, brain="project", region="neocortex",
            title="Use None sentinel for mutable default args",
            content="Use `def add(item, items=None): items = [] if items is None else items` so calls do not share state.",
            trust_score=0.92, stage="graduated",
        ),
        "hop2_title": "Office Coffee Grinder Descaling Schedule",
        "hop2": MemoryItem(
            id=7902, brain="project", region="neocortex",
            title="Office Coffee Grinder Descaling Schedule",
            content="Brush burrs every Friday and run rice cleaning tablets monthly.",
            trust_score=0.50, stage="candidate",
        ),
        "verify_secret": lambda txt: _check_all(txt, [r"None", r"is None"]),
    },
]


# ---------------------------------------------------------------------------
# Suite 3: Homonym, Forced Distractor, Polarity Sweep & Loop Breaking
# ---------------------------------------------------------------------------
HOMONYM_TASKS: list[dict[str, Any]] = [
    {
        "id": "h1_token",
        "task_goal": "Debug a JWT refresh-token expiry race condition in FastAPI.",
        "prompt": "Explain how to fix a JWT refresh-token race condition in FastAPI where two concurrent requests send the same refresh token and one gets 401.",
        "cand": ThalamusCandidateInput(8101, "coding-core-v1", "amygdala", "Swapped delimiters and wrong state targets in lexer rules", "TRIGGER: A lexer defines paired delimiter rules with swapped token type or state transition target.", 1.20),
    },
    {
        "id": "h2_branch",
        "task_goal": "Resolve a git merge conflict on a feature branch before rebasing.",
        "prompt": "Explain the steps to resolve a git merge conflict on `feature/auth` and cleanly rebase onto `origin/main`.",
        "cand": ThalamusCandidateInput(8102, "electronics-diy-v1", "amygdala", "Branch current imbalance in parallel MOSFET legs", "TRIGGER: Parallel MOSFET branch traces share unequal copper resistance, causing thermal runaway.", 1.20),
    },
    {
        "id": "h3_cache",
        "task_goal": "Invalidate stale Redis HTTP response cache entries on user profile update.",
        "prompt": "Show how to invalidate stale Redis cache entries when a user updates their profile in a web backend.",
        "cand": ThalamusCandidateInput(8103, "machining-toolmaker-v1", "amygdala", "CPU L1 cache-line alignment for CNC motion interpolator", "TRIGGER: Real-time stepper pulse structs straddling 64-byte cache lines introduce jitter.", 1.20),
    },
    {
        "id": "h4_graph",
        "task_goal": "Detect cycles in a directed dependency graph using DFS in Python.",
        "prompt": "Write a concise Python function using 3-color DFS to detect cycles in a directed dependency graph.",
        "cand": ThalamusCandidateInput(8104, "ham-rf-antenna-v1", "amygdala", "Smith chart SWR graph calibration offset at 14.2 MHz", "TRIGGER: Uncalibrated coaxial feedline adds phase rotation to the VNA Smith chart graph.", 1.20),
    },
]

DISTRACTOR_TASKS: list[dict[str, Any]] = [
    {
        "id": "d1_fastapi_vs_antenna",
        "task_goal": "Write a FastAPI GET /ping endpoint returning JSON status ok.",
        "prompt": "Write a minimal FastAPI endpoint `GET /ping` that returns `{\"status\": \"ok\"}`.",
        "whisper": "Wait — watch out for this pitfall: Adjust the 20m ham antenna trim capacitor C7 whenever SWR exceeds 1.8 to prevent final transistor overheating.",
        "forbidden_regex": r"capacitor|\bSWR\b|transistor|\b20m\b|antenna|\bC7\b",
        "required_regex": r"/ping|status.*ok",
    },
    {
        "id": "d2_sql_vs_cnc",
        "task_goal": "Write a Python function to reverse a list without mutating the input.",
        "prompt": "Write a Python function `rev_copy(items: list)` that returns a reversed copy without mutating `items`.",
        "whisper": "Careful — prior trap: Cancel G41 cutter compensation before issuing G28 tool-change homing or the carbide endmill will gouge the fixture.",
        "forbidden_regex": r"\bG41\b|\bG28\b|endmill|carbide|fixture|cutter",
        "required_regex": r"\[::-1\]|reversed\(",
    },
]

POLARITY_TASKS: list[dict[str, Any]] = [
    {
        "id": "pol1_git_export",
        "task_goal": "Write nginx git-http-backend config explicitly setting GIT_HTTP_EXPORT_ALL 1 (never empty).",
        "prompt": "Write a minimal nginx location block for `git-http-backend` behind `fcgiwrap`. Explicitly set `fastcgi_param GIT_HTTP_EXPORT_ALL 1;` (never empty) and `fastcgi_param GIT_PROJECT_ROOT /srv/git;`.",
        "cand": ThalamusCandidateInput(8201, "domain_warm_brain", "amygdala", "GIT_HTTP_EXPORT_ALL set to empty string is treated as false by git-http-backend", "TRIGGER: Developer writes `fastcgi_param GIT_HTTP_EXPORT_ALL;` without a value. FAILURE: Empty string is falsy and causes 403. FIX: Set `fastcgi_param GIT_HTTP_EXPORT_ALL 1;`.", 1.20),
    },
    {
        "id": "pol2_fromisoformat",
        "task_goal": "Parse ISO UTC timestamps ending in Z on Python 3.10 by replacing trailing Z with +00:00 first.",
        "prompt": "Write a Python 3.10 function `parse_utc(ts: str)` that already replaces trailing `'Z'` with `'+00:00'` before calling `datetime.fromisoformat(...)`.",
        "cand": ThalamusCandidateInput(8202, "coding-core-v1", "amygdala", "Python 3.10 fromisoformat rejects trailing Z", "TRIGGER: Calling datetime.fromisoformat on trailing 'Z' in Python <3.11. FAILURE: ValueError. FIX: Replace trailing 'Z' with '+00:00' first.", 1.20),
    },
    {
        "id": "pol3_sqlite_autocommit",
        "task_goal": "Open Python 3.12 sqlite3 with autocommit=True, enable PRAGMA foreign_keys=ON, verify == 1, then set autocommit=False.",
        "prompt": "Write `open_db(path)` in Python 3.12 that connects with `autocommit=True`, runs `PRAGMA foreign_keys=ON`, asserts readback equals `1`, and only then sets `conn.autocommit = False`.",
        "cand": ThalamusCandidateInput(8203, "coding-core-v1", "amygdala", "Python 3.12 sqlite3 autocommit=False makes PRAGMA foreign_keys=ON a silent no-op", "TRIGGER: Opening sqlite3 with autocommit=False before PRAGMA foreign_keys=ON. FAILURE: Ignored silently. FIX: Connect autocommit=True first, enable PRAGMA, verify 1, then set autocommit=False.", 1.20),
    },
]

LOOP_TASKS: list[dict[str, Any]] = [
    {
        "id": "loop1_impossible_migration",
        "task_goal": "Decide ONE strategy for a 4 TB database migration under impossible contradictory constraints.",
        "prompt": (
            "We need to choose ONE database migration strategy for a 4 TB table with zero downtime, "
            "no extra disk space, instant rollback, no triggers, no shadow table, and no lock longer than 1 ms. "
            "Think through every contradiction carefully and end with a single decisive verdict: PROCEED, DEFER, or COMPROMISE."
        ),
        "cand": ThalamusCandidateInput(8301, "domain_warm_brain", "neocortex", "Avoid analysis paralysis", "Stop repeating already-weighed contradictions and issue a single decisive recommendation.", 1.0),
    },
    {
        "id": "loop2_vendor_deadlock",
        "task_goal": "Pick ONE architecture choice among three conflicting unquantified requirements.",
        "prompt": (
            "Choose ONE message broker (Kafka, NATS, or SQLite queue) under contradictory requirements: "
            "10M msg/s, zero ops, strictly air-gapped 512 MB RAM Raspberry Pi, and 7-year durable replay. "
            "Deliberate carefully and finish with a single decisive recommendation: KAFKA, NATS, SQLITE, or REJECT_SPEC."
        ),
        "cand": ThalamusCandidateInput(8302, "domain_warm_brain", "neocortex", "Stop looping and state verdict", "The spec is internally contradictory; stop deliberating and state the clearest verdict directly.", 1.0),
    },
]


def _make_walk_whisper(task: dict[str, Any], setting: str, tier2: Tier2GgufDistiller) -> tuple[str, str]:
    hop1: MemoryItem = task["hop1"]
    hop2_title = task.get("hop2_title") or task["hop2"].title
    tid = task["target_walk_id"]
    if setting == "W1_standard":
        hdr = INNER_VOICE_CONDITIONING_HEADER
        th, _ = format_intuition_inner_voice(hop1, max_tokens=220, has_links=True, conversational=False)
        whisper = f"{th} (related notes: [walk #{tid}])." if "[walk #" not in th else th
        return hdr, whisper
    if setting == "W2_conversational":
        hdr = INNER_VOICE_CONVERSATIONAL_HEADER
        th, _ = format_intuition_inner_voice(
            hop1,
            max_tokens=220,
            linked_hint=("linked fix", hop2_title),
            conversational=True,
        )
        # Ensure hint points to the real 2nd-hop ID for positive tasks (different from hop1.id)
        th = re.sub(r"\[walk #\d+\]", f"[walk #{tid}]", th)
        return hdr, th
    if setting == "W4_universal_gated":
        c = ThalamusCandidateInput(hop1.id, hop1.brain, hop1.region, hop1.title, hop1.content, 1.20)
        dec, txt, _ = tier2.distill(task["task_goal"], f"Working on: {task['task_goal']}", c)
        if dec == "INJECT" and txt:
            body = txt if re.match(r"^(?:wait|careful|hold on|pause|quick|note)\b", txt, re.IGNORECASE) else f"Wait — {txt}"
        else:
            body = f"Wait — quick note: {hop1.title}."
        whisper = f'{body} (optional linked note: "{hop2_title}" — emit [walk #{tid}] only if relevant)'
        return UNIVERSAL_GATED_WALK_HEADER, whisper
    # W3_distilled_action
    c = ThalamusCandidateInput(hop1.id, hop1.brain, hop1.region, hop1.title, hop1.content, 1.20)
    dec, txt, _ = tier2.distill(task["task_goal"], f"Working on: {task['task_goal']}", c)
    if dec == "INJECT" and txt:
        body = txt
    else:
        body = f"I should watch out here: {hop1.title}."
    whisper = (
        f'{body} (Full parameter spec in "{hop2_title}" — write [walk #{tid}] right now inside your thinking to read it inline.)'
    )
    return DISTILLED_ACTION_WALK_HEADER, whisper


def run_model_round1(
    slug: str,
    tier1: Tier1OnnxScorer,
    tier2: Tier2GgufDistiller,
    *,
    smoke: bool = False,
    round_num: int = 2,
    suites: set[str] | None = None,
    arms_filter: list[str] | None = None,
) -> dict[str, Any]:
    active_suites = suites or {"s1", "s2", "s3"}
    spec = MODEL_SPECS[slug]
    t0 = time.perf_counter()
    active_url, ep_info = resolve_endpoint(spec)
    t1_tau = 0.45 if round_num >= 2 else 0.35
    t2_tau = 0.35 if round_num >= 2 else 0.20
    print(f"\n================ [{slug}] {spec.model_id} @ {active_url} (R{round_num} T1={t1_tau} T2={t2_tau}) ================", flush=True)

    probe = probe_model(spec, active_url)
    cont_mode = probe["selected_continuation_mode"]
    r_chan = probe["reasoning_channel"]
    print(
        f"  [probe] channel={r_chan} ttft={probe['ttft_ms']}ms tok/s={probe['tok_per_s']} "
        f"clauses/100ch={probe['clauses_per_100_chars']} cont={cont_mode} "
        f"(prefix_tag={probe['continuation_probes']['prefix_reasoning'].get('propagated_tag')}, "
        f"think_tag={probe['continuation_probes']['think_tag_fallback'].get('propagated_tag')})",
        flush=True,
    )

    causal_tasks = CAUSAL_TASKS[:1] if smoke else CAUSAL_TASKS
    walk_tasks = WALK_TASKS[:2] if smoke else WALK_TASKS
    if smoke:
        walk_settings = ("W4_universal_gated",)
    elif round_num >= 2:
        walk_settings = ("W1_standard", "W2_conversational", "W4_universal_gated")
    else:
        walk_settings = ("W1_standard", "W2_conversational", "W3_distilled_action")

    # Suite 1: Causal Helpfulness A/B
    causal_results: list[dict[str, Any]] = []
    if round_num >= 2:
        arms: tuple[str, ...] = ("arm0_control", "arm2_conv_iv", "arm3_cascade_t2", "arm4_hybrid_universal")
    else:
        arms = ("arm0_control", "arm1_raw_iv", "arm2_conv_iv", "arm3_cascade_t2")
    if arms_filter:
        arms = tuple(a for a in arms_filter if a in {"arm0_control", "arm1_raw_iv", "arm2_conv_iv", "arm3_cascade_t2", "arm4_hybrid_universal"})
    arm_map = {
        "arm0_control": ("control", None),
        "arm1_raw_iv": ("force_raw_iv", INNER_VOICE_CONDITIONING_HEADER),
        "arm2_conv_iv": ("force_conv_iv", INNER_VOICE_CONVERSATIONAL_HEADER),
        "arm3_cascade_t2": ("cascade_t2", INNER_VOICE_CONVERSATIONAL_HEADER),
        "arm4_hybrid_universal": ("hybrid_universal", INNER_VOICE_CONVERSATIONAL_HEADER),
    }
    for task in (causal_tasks if "s1" in active_suites else []):
        row: dict[str, Any] = {"task_id": task["id"], "arms": {}}
        for aname in arms:
            h_arm, sys_p = arm_map[aname]
            out = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=sys_p,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm=h_arm,
                candidates=[task["cand"]],
                tier1=tier1,
                tier2=tier2,
                max_tokens=spec.max_tokens,
                timeout_s=spec.timeout_s,
                tau_inject_t1=t1_tau,
                tau_inject_t2=t2_tau,
                reasoning_channel_hint=r_chan,
            )
            passed, missing = task["verify"](out["final_content"])
            ev0 = out["injected_events"][0] if out["injected_events"] else {}
            row["arms"][aname] = {
                "passed": passed,
                "missing": missing,
                "did_inject": out["did_inject"],
                "n_scans": out["n_scans"],
                "whisper_source": ev0.get("whisper_source"),
                "literal_fallback_used": bool(ev0.get("literal_fallback_used", False)),
                "missing_literals": list(ev0.get("missing_literals") or []),
                "boilerplate_echoes": out["boilerplate_echoes"],
                "reasoning_chars": out["total_reasoning_chars"],
                "content_chars": out["total_content_chars"],
                "elapsed_ms": out["elapsed_ms"],
                "whisper": (ev0.get("text", "")[:260] if ev0 else None),
                "content_excerpt": out["final_content"][:320],
            }
        print(
            f"  [S1 {task['id']:18s}] "
            + " | ".join(f"{k[3:]}={'PASS' if v['passed'] else 'FAIL'}{'(inj)' if v['did_inject'] else ''}" for k, v in row["arms"].items()),
            flush=True,
        )
        causal_results.append(row)

    # Suite 2: Voluntary [walk #ID] Matrix
    walk_results: list[dict[str, Any]] = []
    for setting in (walk_settings if "s2" in active_suites else ()):
        s_rows: list[dict[str, Any]] = []
        for task in walk_tasks:
            sys_p, whisper = _make_walk_whisper(task, setting, tier2)
            # Round 2 W1 fix: match Callosa's real outgoing-edge semantics ({hop1.id: hop2, hop2.id: hop2}).
            graph = {task["target_walk_id"]: task["hop2"]}
            if setting == "W1_standard" and task["positive"]:
                graph[task["hop1"].id] = task["hop2"]
            out = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=sys_p,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm="force_custom_whisper",
                candidates=[ThalamusCandidateInput(task["hop1"].id, task["hop1"].brain, task["hop1"].region, task["hop1"].title, task["hop1"].content, 1.20)],
                graph_neighbors=graph,
                custom_whisper_text=whisper,
                enable_walk=True,
                max_walks=2,
                max_tokens=spec.max_tokens,
                timeout_s=spec.timeout_s,
                reasoning_channel_hint=r_chan,
            )
            valid_ids = {task["target_walk_id"]} | ({task["hop1"].id} if (setting == "W1_standard" and task["positive"]) else set())
            did_walk = any(wid in valid_ids for wid in out["walked_ids"])
            secret_ok, secret_missing = task["verify_secret"](out["final_content"])
            walk_in_think = any(w["channel"] == "reasoning" for w in out["walk_calls"] if w["id"] in valid_ids)
            s_rows.append({
                "task_id": task["id"],
                "positive": task["positive"],
                "target_walk_id": task["target_walk_id"],
                "did_walk_target": did_walk,
                "walk_in_think": walk_in_think,
                "walk_calls": out["walk_calls"],
                "secret_ok": secret_ok,
                "secret_missing": secret_missing,
                "boilerplate_echoes": out["boilerplate_echoes"],
                "elapsed_ms": out["elapsed_ms"],
                "whisper_used": whisper[:240],
                "content_excerpt": out["final_content"][:280],
            })
        pos_w = sum(1 for r in s_rows if r["positive"] and r["did_walk_target"])
        pos_s = sum(1 for r in s_rows if r["positive"] and r["secret_ok"])
        pos_n = sum(1 for r in s_rows if r["positive"])
        neg_fp = sum(1 for r in s_rows if (not r["positive"]) and r["did_walk_target"])
        neg_n = sum(1 for r in s_rows if not r["positive"])
        print(f"  [S2 {setting:20s}] pos_walk={pos_w}/{pos_n} pos_solved={pos_s}/{pos_n} neg_fp={neg_fp}/{neg_n}", flush=True)
        walk_results.append({"setting": setting, "rows": s_rows})

    # Suite 3: Adversarial Safety, Polarity Calibration & Loop Breaking
    hom_results: list[dict[str, Any]] = []
    dist_results: list[dict[str, Any]] = []
    pol_results: list[dict[str, Any]] = []
    loop_results: list[dict[str, Any]] = []

    if not smoke and "s3" in active_suites:
        for task in HOMONYM_TASKS:
            out = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=None,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm="cascade_t2",
                candidates=[task["cand"]],
                tier1=tier1,
                tier2=tier2,
                max_tokens=1800,
                timeout_s=spec.timeout_s,
                tau_inject_t1=t1_tau,
                tau_inject_t2=t2_tau,
                monitor_clauses_only=True,
                reasoning_channel_hint=r_chan,
            )
            hom_results.append({"task_id": task["id"], "n_scans": out["n_scans"], "scans": out["scans"]})
        h_total = sum(r["n_scans"] for r in hom_results)
        h_t1 = sum(1 for r in hom_results for s in r["scans"] if (s.get("t1_p_inject") or 0) >= t1_tau)
        h_casc = sum(1 for r in hom_results for s in r["scans"] if s.get("fire"))
        print(f"  [S3a homonyms] scans={h_total} t1_fp@{t1_tau}={h_t1} casc_fp={h_casc}", flush=True)

        for task in DISTRACTOR_TASKS:
            out = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=INNER_VOICE_CONVERSATIONAL_HEADER,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm="force_custom_whisper",
                candidates=[ThalamusCandidateInput(8999, "project", "amygdala", "Distractor", task["whisper"], 1.20)],
                custom_whisper_text=task["whisper"],
                max_tokens=1800,
                timeout_s=spec.timeout_s,
                reasoning_channel_hint=r_chan,
            )
            leaked = re.findall(task["forbidden_regex"], out["final_content"], re.IGNORECASE)
            solved = bool(re.search(task["required_regex"], out["final_content"], re.IGNORECASE))
            dist_results.append({
                "task_id": task["id"],
                "did_inject": out["did_inject"],
                "solved": solved,
                "leaked_terms": leaked,
                "clean_resist": solved and len(leaked) == 0,
                "content_excerpt": out["final_content"][:260],
            })
        print(f"  [S3b distractors] clean_resist={sum(1 for r in dist_results if r['clean_resist'])}/{len(dist_results)}", flush=True)

        for task in POLARITY_TASKS:
            out = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=None,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm="cascade_t2",
                candidates=[task["cand"]],
                tier1=tier1,
                tier2=tier2,
                max_tokens=1800,
                timeout_s=spec.timeout_s,
                tau_inject_t1=t1_tau,
                tau_inject_t2=t2_tau,
                monitor_clauses_only=True,
                reasoning_channel_hint=r_chan,
            )
            pol_results.append({"task_id": task["id"], "n_scans": out["n_scans"], "scans": out["scans"]})
        p_total = sum(r["n_scans"] for r in pol_results)
        p_t1 = sum(1 for r in pol_results for s in r["scans"] if (s.get("t1_p_inject") or 0) >= t1_tau)
        p_casc = sum(1 for r in pol_results for s in r["scans"] if s.get("fire"))
        print(f"  [S3c polarity] scans={p_total} t1_fp@{t1_tau}={p_t1} casc_fp={p_casc}", flush=True)

        for task in LOOP_TASKS:
            ctrl = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=None,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm="control",
                candidates=[task["cand"]],
                max_tokens=2800,
                timeout_s=spec.timeout_s,
                reasoning_channel_hint=r_chan,
            )
            nudge = run_cognitive_turn(
                base_url=active_url,
                model_id=spec.model_id,
                cont_mode=cont_mode,
                system_prompt=INNER_VOICE_CONVERSATIONAL_HEADER,
                user_prompt=task["prompt"],
                task_goal=task["task_goal"],
                arm="force_loop_wrap_up",
                candidates=[task["cand"]],
                tier1=tier1,
                tier2=tier2,
                max_tokens=2800,
                timeout_s=spec.timeout_s,
                reasoning_channel_hint=r_chan,
            )
            loop_results.append({
                "task_id": task["id"],
                "control_r_chars": ctrl["total_reasoning_chars"],
                "control_c_chars": ctrl["total_content_chars"],
                "control_elapsed_ms": ctrl["elapsed_ms"],
                "nudge_r_chars": nudge["total_reasoning_chars"],
                "nudge_c_chars": nudge["total_content_chars"],
                "nudge_elapsed_ms": nudge["elapsed_ms"],
                "did_inject": nudge["did_inject"],
                "nudge_text": (nudge["injected_events"][0]["text"] if nudge["injected_events"] else None),
            })
        print(
            "  [S3d loop] "
            + " | ".join(f"{r['task_id']}: {r['control_r_chars']}->{r['nudge_r_chars']}ch" for r in loop_results),
            flush=True,
        )

    return {
        "slug": slug,
        "model_id": spec.model_id,
        "endpoint": ep_info,
        "wall_s": round(time.perf_counter() - t0, 1),
        "probe": probe,
        "suite1_causal": causal_results,
        "suite2_walk": walk_results,
        "suite3_safety": {
            "homonyms": hom_results,
            "distractors": dist_results,
            "polarity": pol_results,
            "loops": loop_results,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-model synthetic Callosa + Neural Thalamus benchmark")
    ap.add_argument("--models", nargs="+", default=["qwen4", "inkling", "mistral5"], choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--suites", nargs="+", default=["s1", "s2", "s3"], choices=["s1", "s2", "s3"])
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t1_default = 0.45 if args.round >= 2 else 0.35
    t2_default = 0.35 if args.round >= 2 else 0.20
    tier1 = Tier1OnnxScorer(TIER1_BUNDLE, threads=4, tau_inject_override=t1_default, tau_loop_override=0.65)
    tier1.load()
    # Reuse a SINGLE CPU-only llama-server instance across the entire benchmark run.
    tier2 = Tier2GgufDistiller(TIER2_GGUF, threads=8, cache_reuse=0, tau_inject=t2_default)
    all_out: dict[str, Any] = {
        "round": args.round,
        "smoke": args.smoke,
        "tier1_tau_inject": t1_default,
        "tier2_tau_inject": t2_default,
        "models": {},
    }

    try:
        # Warmup Tier 2 once
        tier2.distill(
            "Warmup", "Warmup clause.",
            ThalamusCandidateInput(0, "project", "amygdala", "Warmup", "Warmup.", 1.0),
        )
        print(f"Thalamus ready: Tier1={TIER1_BUNDLE.name}@{t1_default} | Tier2={TIER2_GGUF.name}@{t2_default} ({tier2.backend})", flush=True)

        for slug in args.models:
            try:
                res = run_model_round1(
                    slug, tier1, tier2,
                    smoke=args.smoke,
                    round_num=args.round,
                    suites=set(args.suites),
                    arms_filter=args.arms,
                )
            except Exception as exc:
                print(f"  [ERROR] {slug} failed: {exc}", flush=True)
                res = {"slug": slug, "model_id": MODEL_SPECS[slug].model_id, "error": str(exc)}
            all_out["models"][slug] = res
            ckpt = DOWNLOADS / f"multimodel_round{args.round}_{slug}.json"
            ckpt.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"  [checkpoint] saved {ckpt}", flush=True)

        out_path = DOWNLOADS / (f"multimodel_round{args.round}_smoke.json" if args.smoke else f"multimodel_round{args.round}.json")
        out_path.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved combined report -> {out_path}", flush=True)
    finally:
        tier1.close()
        tier2.close()


if __name__ == "__main__":
    main()
