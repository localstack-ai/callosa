from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
import re
import sqlite3
from collections import deque
from typing import Any
import httpx
from callosa.config import LociraConfig
from callosa.models import Candidate, MemoryItem, VerbCall

_CORE_LAYERS = frozenset({"permanent", "project", "all"})

VALID_REGIONS = {
    "pfc",
    "hippocampus",
    "neocortex",
    "basal_ganglia",
    "occipital",
    "temporal",
    "amygdala",
}
VALID_STAGES = {"candidate", "probationary", "graduated", "demoted", "quarantined"}


def discover_locira_url(explicit_url: str = "") -> str:
    """Resolve running Locira server URL from env, explicit config, ui-runtime.json, or fallback."""
    env_url = os.getenv("CALLOSA_LOCIRA_URL")
    if env_url:
        return env_url.rstrip("/")
    if explicit_url and explicit_url.rstrip("/") != "http://127.0.0.1:8777":
        return explicit_url.rstrip("/")
    locira_home = pathlib.Path(os.getenv("LOCIRA_HOME") or pathlib.Path.home() / ".locira")
    rt_path = locira_home / "ui-runtime.json"
    if rt_path.exists():
        try:
            data = json.loads(rt_path.read_text(encoding="utf-8"))
            if data.get("url"):
                return str(data["url"]).rstrip("/")
        except Exception:
            pass
    return (explicit_url or "http://127.0.0.1:8777").rstrip("/")

TOKEN_RE = re.compile(r"[a-z0-9_/-]{2,}")
STOP_TOKENS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "ctx", "now",
    "let", "use", "run", "will", "should", "need", "table", "code", "step",
}


def tokenize(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOP_TOKENS and not t.isdigit()}


# --- Callosa TF-IDF + Identifier-Weighted Lexical Recall ---
_LEXICAL_STOPWORDS = frozenset({
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "been", "before", "being", "but", "by", "can", "could", "did", "directly",
    "do", "does", "doing", "done", "during", "each", "first", "for", "from", "get",
    "got", "had", "has", "have", "having", "he", "her", "here", "him", "his", "how",
    "if", "in", "inside", "into", "is", "it", "its", "just", "let", "may", "me",
    "might", "more", "most", "must", "my", "new", "next", "no", "not", "now", "of",
    "old", "on", "only", "or", "other", "our", "out", "over", "own", "plan", "run",
    "running", "same", "second", "she", "should", "so", "some", "step", "steps",
    "such", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "third", "this", "those", "through", "to", "too", "under", "up", "us", "use",
    "using", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "within", "would", "you", "your",
})
_LEXICAL_TOKEN_RE = re.compile(r"--[A-Za-z0-9_-]+|[A-Za-z0-9_]+")


def _is_compound_symbol(tok: str) -> bool:
    return (
        ("_" in tok and len(tok) >= 6 and any(c.isalpha() for c in tok))
        or (tok.startswith("--") and len(tok) >= 4)
    )


def _tokenize_weighted(text: str, base_mult: float = 1.0) -> dict[str, float]:
    counts: dict[str, int] = {}
    spec_mult: dict[str, float] = {}
    for raw in _LEXICAL_TOKEN_RE.findall(text or ""):
        low = raw.lower()
        if len(low) < 3 or low in _LEXICAL_STOPWORDS:
            continue
        counts[low] = counts.get(low, 0) + 1
        mult = 1.0
        if raw.startswith("--") and len(raw) >= 4:
            mult = 2.2
        elif "_" in raw and len(raw) >= 4:
            mult = 2.6
        elif any(c.isdigit() for c in raw) and any(c.isalpha() for c in raw):
            mult = 1.9
        elif raw.isupper() and len(raw) >= 3 and any(c.isalpha() for c in raw):
            mult = 1.7
        if mult > spec_mult.get(low, 0.0):
            spec_mult[low] = mult
    return {
        tok: (1.0 + math.log(cnt)) * spec_mult[tok] * base_mult
        for tok, cnt in counts.items()
    }


def _item_weighted_tokens(item: MemoryItem) -> dict[str, float]:
    title_w = _tokenize_weighted(getattr(item, "title", "") or "", base_mult=1.35)
    content_w = _tokenize_weighted(getattr(item, "content", "") or "", base_mult=1.0)
    tags_raw = getattr(item, "tags", None)
    if isinstance(tags_raw, (list, tuple, set)):
        tags_text = " ".join(str(t) for t in tags_raw)
    elif isinstance(tags_raw, str):
        tags_text = tags_raw
    else:
        tags_text = ""
    tags_w = _tokenize_weighted(tags_text, base_mult=1.15) if tags_text else {}

    merged = dict(content_w)
    for src_w in (title_w, tags_w):
        for tok, val in src_w.items():
            if val > merged.get(tok, 0.0):
                merged[tok] = val
    return merged


def compute_corpus_idf(pool: list[MemoryItem]) -> dict[str, float]:
    n_docs = len(pool)
    if n_docs == 0:
        return {}
    df: dict[str, int] = {}
    for it in pool:
        for tok in _item_weighted_tokens(it):
            df[tok] = df.get(tok, 0) + 1
    return {
        tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
        for tok, freq in df.items()
    }


def lexical_cosine_similarity(
    query: str,
    item: MemoryItem,
    idf: dict[str, float] | None = None,
    default_idf: float = 1.0,
) -> float:
    q_vec = _tokenize_weighted(query, base_mult=1.0)
    d_vec = _item_weighted_tokens(item)
    if not q_vec or not d_vec:
        return 0.0

    if idf is not None:
        qw = {k: v * idf.get(k, default_idf) for k, v in q_vec.items()}
        dw = {k: v * idf.get(k, default_idf) for k, v in d_vec.items()}
    else:
        qw = q_vec
        dw = d_vec

    shared = qw.keys() & dw.keys()
    if not shared:
        return 0.0
    dot = sum(qw[k] * dw[k] for k in shared)
    if dot <= 0.0:
        return 0.0
    qn = math.sqrt(sum(v * v for v in qw.values()))
    dn = math.sqrt(sum(v * v for v in dw.values()))
    cos = dot / (qn * dn) if qn > 0.0 and dn > 0.0 else 0.0

    # Title-anchored compound symbol salience:
    # Prevents remediation identifiers in the memory body or [ctx: ...] prompt anchors
    # from drowning out an exact technical trigger match in the memory title.
    title_vec = _tokenize_weighted(getattr(item, "title", "") or "", base_mult=1.0)
    title_shared = shared & title_vec.keys()
    symbol_hits = [tok for tok in title_shared if _is_compound_symbol(tok)]
    if symbol_hits:
        if idf is not None:
            tw = {k: v * idf.get(k, default_idf) for k, v in title_vec.items()}
            max_hit_idf = max(idf.get(tok, default_idf) for tok in symbol_hits)
            rarity = min(1.0, max_hit_idf / max(1.5, default_idf))
        else:
            tw = title_vec
            rarity = 0.75
        title_hit_mass = sum(tw[k] for k in title_shared)
        title_tot_mass = sum(tw.values())
        title_cov = title_hit_mass / title_tot_mass if title_tot_mass > 0.0 else 0.0
        symbol_score = min(0.72, 0.35 + 0.37 * (0.5 * title_cov + 0.5 * rarity))
        return min(1.0, max(cos, symbol_score))

    return min(1.0, cos)





SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY,
    brain TEXT NOT NULL DEFAULT 'project',
    region TEXT NOT NULL DEFAULT 'neocortex',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    trust_score REAL NOT NULL DEFAULT 0.85,
    stage TEXT NOT NULL DEFAULT 'graduated',
    origin TEXT NOT NULL DEFAULT 'user_explicit',
    supersedes_id INTEGER,
    valid_from TEXT,
    valid_until TEXT,
    anchor_changed INTEGER NOT NULL DEFAULT 0,
    tags_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS edges (
    src_id INTEGER NOT NULL,
    rel TEXT NOT NULL,
    dst_id INTEGER NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (src_id, rel, dst_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    title, content, tags, content=''
);
"""


def init_sqlite_brain(db_path: str | pathlib.Path, items: list[MemoryItem], edges: list[tuple[int, str, int]] | None = None) -> None:
    path = pathlib.Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.execute("DELETE FROM memories")
        conn.execute("DELETE FROM edges")
        conn.execute("DELETE FROM memories_fts")
        for item in items:
            conn.execute(
                """INSERT INTO memories
                (id, brain, region, title, content, trust_score, stage, origin,
                 supersedes_id, valid_from, valid_until, anchor_changed, tags_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item.id,
                    item.brain,
                    item.region,
                    item.title,
                    item.content,
                    item.trust_score,
                    item.stage,
                    item.origin,
                    item.supersedes_id,
                    item.valid_from,
                    item.valid_until,
                    1 if item.anchor_changed else 0,
                    json.dumps(item.tags),
                ),
            )
            conn.execute(
                "INSERT INTO memories_fts(rowid, title, content, tags) VALUES (?, ?, ?, ?)",
                (item.id, item.title, item.content, " ".join(item.tags)),
            )
        for src, rel, dst in edges or []:
            conn.execute(
                "INSERT OR REPLACE INTO edges(src_id, rel, dst_id, weight) VALUES (?, ?, ?, 1.0)",
                (src, rel, dst),
            )
        conn.commit()
    finally:
        conn.close()


class LociraBridge:
    """Dual-path bridge to Locira: read-only WAL SQLite for <5ms graph/FTS scans + HTTP/MCP & 3D telemetry."""

    def __init__(self, config: LociraConfig, db_paths: list[str] | None = None) -> None:
        self.config = config
        self.backend = (config.backend or "auto").lower()
        self.server_url = discover_locira_url(config.server_url)
        self._http_reachable: bool | None = None
        self._project_uid: str | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._bg_tasks: set[asyncio.Task] = set()

        locira_home = pathlib.Path(os.getenv("LOCIRA_HOME") or pathlib.Path.home() / ".locira")
        perm_default = str(locira_home / "permanent" / "brain.db")
        raw_paths = db_paths if db_paths is not None else [
            config.permanent_db_path or perm_default,
            config.project_db_path,
        ]
        resolved: list[str] = []
        for p in raw_paths:
            if p and pathlib.Path(p).exists():
                resolved.append(str(pathlib.Path(p)))
        self.db_paths = resolved
        self._discover_project_uid()

    def _discover_project_uid(self) -> None:
        for db_path in self.db_paths:
            if not pathlib.Path(db_path).exists():
                continue
            try:
                conn = self._open_ro(db_path)
                try:
                    tables = {
                        r["name"]
                        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    if "projects" in tables:
                        row = conn.execute("SELECT uid FROM projects ORDER BY last_active DESC LIMIT 1").fetchone()
                        if row and row["uid"]:
                            self._project_uid = str(row["uid"])
                            return
                finally:
                    conn.close()
            except Exception:
                continue

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(2.0, connect=0.5),
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            )
        return self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    def fire_telemetry(self, event_type: str, payload: dict) -> None:
        """Truly fire-and-forget telemetry dispatch off the recall latency critical path."""
        if not self.config.enable_telemetry or not self.server_url:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.emit_telemetry(event_type, payload))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _use_http(self) -> bool:
        if self.backend == "sqlite":
            return False
        if self.backend == "http":
            return True
        if self._http_reachable is not None:
            return self._http_reachable
        if not self.server_url:
            self._http_reachable = False
            return False
        try:
            async with httpx.AsyncClient(timeout=0.25) as client:
                resp = await client.get(f"{self.server_url}/v1/viewer/items")
                self._http_reachable = resp.status_code < 500
        except Exception:
            self._http_reachable = False
        return self._http_reachable

    def _partition_brains(self, brains: list[str] | None) -> tuple[list[str], list[str]]:
        """Split requested brains into (named_locira_brains, core_layers)."""
        requested = [b.strip() for b in (brains or self.config.default_layers) if b and b.strip()]
        named: list[str] = []
        core_layers: list[str] = []
        for b in requested:
            if b in _CORE_LAYERS or (self._project_uid and b == self._project_uid):
                if b not in core_layers:
                    core_layers.append(b)
            else:
                if b not in named:
                    named.append(b)
        return named, core_layers

    async def list_brains(self) -> dict[str, Any]:
        """Discover available Locira brains via HTTP /v1/brains, with brains.json + SQLite fallback."""
        locira_home = pathlib.Path(os.getenv("LOCIRA_HOME") or pathlib.Path.home() / ".locira")
        if await self._use_http():
            try:
                client = self._get_http_client()
                resp = await client.get(f"{self.server_url}/v1/brains", timeout=1.0)
                if resp.status_code < 400:
                    data = resp.json()
                    raw_brains = data.get("brains") or []
                    normalized: list[dict[str, Any]] = []
                    for b in raw_brains:
                        if not isinstance(b, dict) or not b.get("id"):
                            continue
                        bid = str(b["id"])
                        stats = b.get("stats") or {}
                        normalized.append(
                            {
                                "id": bid,
                                "name": str(b.get("name") or bid),
                                "display_name": str(b.get("display_name") or b.get("name") or bid),
                                "description": str(b.get("description") or ""),
                                "isolated": bool(b.get("isolated", bid != "core")),
                                "is_trainer": bid.startswith("trainer:") or bool(b.get("trainer_slug")),
                                "stats": {
                                    "items": int(stats.get("items", 0)),
                                    "links": int(stats.get("links", 0)),
                                    "due_pokes": int(stats.get("due_pokes", 0)),
                                },
                                "agents": list(b.get("agents") or []),
                                "path": str(b.get("path") or ""),
                            }
                        )
                    return {
                        "source": "locira_http",
                        "server_url": self.server_url,
                        "reachable": True,
                        "default_brain": str(data.get("default_brain") or "core"),
                        "brains": normalized,
                    }
            except Exception:
                pass

        # Fallback: brains.json (if present) + SQLite DBs
        normalized_fallback: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        brains_json_path = locira_home / "brains.json"
        if brains_json_path.exists():
            try:
                raw_doc = json.loads(brains_json_path.read_text(encoding="utf-8"))
                for b in raw_doc.get("brains") or []:
                    if not isinstance(b, dict) or not b.get("id"):
                        continue
                    bid = str(b["id"])
                    seen_ids.add(bid)
                    stats = b.get("stats") or {}
                    normalized_fallback.append(
                        {
                            "id": bid,
                            "name": str(b.get("name") or bid),
                            "display_name": str(b.get("display_name") or b.get("name") or bid),
                            "description": str(b.get("description") or ""),
                            "isolated": bool(b.get("isolated", bid != "core")),
                            "is_trainer": bid.startswith("trainer:") or bool(b.get("trainer_slug")),
                            "stats": {
                                "items": int(stats.get("items", 0)),
                                "links": int(stats.get("links", 0)),
                                "due_pokes": int(stats.get("due_pokes", 0)),
                            },
                            "agents": list(b.get("agents") or []),
                            "path": str(b.get("path") or ""),
                        }
                    )
            except Exception:
                pass

        sqlite_counts: dict[str, int] = {}
        for db_path in self.db_paths:
            if not pathlib.Path(db_path).exists():
                continue
            try:
                conn = self._open_ro(db_path)
                try:
                    tables = {
                        r["name"]
                        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    if "memories" in tables:
                        for r in conn.execute("SELECT brain, COUNT(*) AS cnt FROM memories GROUP BY brain").fetchall():
                            bname = str(r["brain"] or "project")
                            sqlite_counts[bname] = sqlite_counts.get(bname, 0) + int(r["cnt"])
                    elif "items" in tables:
                        bname = "permanent" if "permanent" in str(db_path) else "project"
                        row = conn.execute(
                            "SELECT COUNT(*) AS cnt FROM items WHERE deleted_at IS NULL AND quarantined = 0"
                        ).fetchone()
                        cnt = int(row["cnt"]) if row else 0
                        sqlite_counts[bname] = sqlite_counts.get(bname, 0) + cnt
                finally:
                    conn.close()
            except Exception:
                continue

        for bname, cnt in sqlite_counts.items():
            if bname not in seen_ids:
                seen_ids.add(bname)
                normalized_fallback.append(
                    {
                        "id": bname,
                        "name": bname,
                        "display_name": f"Local SQLite ({bname})",
                        "description": "Local WAL SQLite memory store",
                        "isolated": bname not in {"core", "permanent", "project"},
                        "is_trainer": False,
                        "stats": {"items": cnt, "links": 0, "due_pokes": 0},
                        "agents": [],
                        "path": ", ".join(self.db_paths),
                    }
                )

        if not normalized_fallback:
            for bname in ("permanent", "project"):
                normalized_fallback.append(
                    {
                        "id": bname,
                        "name": bname,
                        "display_name": bname.title(),
                        "description": f"Default {bname} layer",
                        "isolated": False,
                        "is_trainer": False,
                        "stats": {"items": 0, "links": 0, "due_pokes": 0},
                        "agents": [],
                        "path": "",
                    }
                )

        return {
            "source": "sqlite_fallback",
            "server_url": self.server_url,
            "reachable": False,
            "default_brain": normalized_fallback[0]["id"] if normalized_fallback else "project",
            "brains": normalized_fallback,
        }

    def _layers_headers(self, brains: list[str] | None) -> dict[str, str]:
        layers = brains or list(self.config.default_layers)
        mapped: list[str] = []
        for layer in layers:
            if layer == "project":
                if self._project_uid:
                    mapped.append(self._project_uid)
                else:
                    # Locira /v1/recall rejects literal "project" when UID is unknown;
                    # omit header to let Locira use its active project + permanent brains.
                    return {}
            elif layer != "all":
                mapped.append(layer)
        return {"X-Locira-Layers": ",".join(mapped)} if mapped else {}

    def _http_item_to_memory(self, d: dict, default_brain: str = "project") -> MemoryItem:
        raw_region = str(d.get("brain_region") or d.get("region") or "neocortex").lower()
        region = raw_region if raw_region in VALID_REGIONS else "neocortex"
        raw_stage = str(d.get("lesson_stage") or d.get("stage") or "graduated").lower()
        if str(d.get("freshness") or "").lower() == "superseded":
            raw_stage = "demoted"
        stage = raw_stage if raw_stage in VALID_STAGES else "graduated"
        breakdown = d.get("breakdown") or {}
        trust = float(breakdown.get("trust", d.get("trust_score", 0.85)))
        tags_raw = d.get("tags") or []
        tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else []
        return MemoryItem(
            id=int(d.get("id", 0)),
            brain=str(d.get("store") or d.get("brain") or default_brain),
            region=region,  # type: ignore[arg-type]
            title=str(d.get("title") or d.get("subject") or f"Memory #{d.get('id', 0)}"),
            content=str(d.get("content") or d.get("snippet") or d.get("object_val") or ""),
            trust_score=trust,
            stage=stage,  # type: ignore[arg-type]
            origin=str(d.get("origin") or "user_explicit"),
            supersedes_id=int(d["supersedes_id"]) if d.get("supersedes_id") is not None else None,
            valid_from=str(d["valid_from"]) if d.get("valid_from") is not None else None,
            valid_until=str(d["valid_until"]) if d.get("valid_until") is not None else None,
            anchor_changed=bool(d.get("anchor_changed", False)),
            tags=tags,
        )

    def _open_ro(self, db_path: str) -> sqlite3.Connection:
        uri = f"file:{pathlib.Path(db_path).resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _row_to_item(self, row: sqlite3.Row, default_brain: str = "project") -> MemoryItem:
        keys = set(row.keys())
        tags: list[str] = []
        if "tags_json" in keys and row["tags_json"]:
            try:
                tags = json.loads(row["tags_json"])
            except json.JSONDecodeError:
                tags = []
        raw_region = str(row["region"]) if "region" in keys and row["region"] else (
            str(row["brain_region"]) if "brain_region" in keys and row["brain_region"] else "neocortex"
        )
        region = raw_region.lower() if raw_region.lower() in VALID_REGIONS else "neocortex"
        raw_stage = str(row["stage"]) if "stage" in keys and row["stage"] else (
            str(row["lesson_stage"]) if "lesson_stage" in keys and row["lesson_stage"] else "graduated"
        )
        stage = raw_stage.lower() if raw_stage.lower() in VALID_STAGES else "graduated"
        return MemoryItem(
            id=int(row["id"]),
            brain=str(row["brain"]) if "brain" in keys and row["brain"] else default_brain,
            region=region,  # type: ignore[arg-type]
            title=str(row["title"]) if "title" in keys else f"Memory #{row['id']}",
            content=str(row["content"] or ""),
            trust_score=float(row["trust_score"]) if "trust_score" in keys and row["trust_score"] is not None else 0.85,
            stage=stage,  # type: ignore[arg-type]
            origin=str(row["origin"]) if "origin" in keys and row["origin"] else "user_explicit",
            supersedes_id=int(row["supersedes_id"]) if "supersedes_id" in keys and row["supersedes_id"] is not None else None,
            valid_from=str(row["valid_from"]) if "valid_from" in keys and row["valid_from"] is not None else None,
            valid_until=str(row["valid_until"]) if "valid_until" in keys and row["valid_until"] is not None else None,
            anchor_changed=bool(row["anchor_changed"]) if "anchor_changed" in keys else False,
            tags=tags,
        )

    def _load_all_items(
        self,
        brains: list[str] | None = None,
        regions: list[str] | None = None,
        as_of: str | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryItem]:
        items: list[MemoryItem] = []
        superseded_ids: set[int] = set()
        for db_path in self.db_paths:
            if not pathlib.Path(db_path).exists():
                continue
            conn = self._open_ro(db_path)
            try:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "memories" in tables:
                    rows = conn.execute("SELECT * FROM memories").fetchall()
                    db_items = [self._row_to_item(r) for r in rows]
                elif "items" in tables:
                    default_brain = "permanent" if "permanent" in str(db_path) else "project"
                    has_lessons = "lessons" in tables
                    sql = (
                        "SELECT items.*, lessons.stage AS lesson_stage "
                        "FROM items LEFT JOIN lessons ON lessons.item_id = items.id "
                        "WHERE items.deleted_at IS NULL AND items.quarantined = 0"
                        if has_lessons
                        else "SELECT * FROM items WHERE deleted_at IS NULL AND quarantined = 0"
                    )
                    rows = conn.execute(sql).fetchall()
                    db_items = [self._row_to_item(r, default_brain=default_brain) for r in rows]
                    by_id_local = {it.id: it for it in db_items}
                    for r in rows:
                        sup_by = r["superseded_by"] if "superseded_by" in r.keys() else None
                        if sup_by is not None:
                            superseded_ids.add(int(r["id"]))
                            if int(sup_by) in by_id_local and by_id_local[int(sup_by)].supersedes_id is None:
                                by_id_local[int(sup_by)].supersedes_id = int(r["id"])
                else:
                    db_items = []
                for it in db_items:
                    if it.supersedes_id is not None:
                        superseded_ids.add(it.supersedes_id)
                items.extend(db_items)
            finally:
                conn.close()

        filtered: list[MemoryItem] = []
        for it in items:
            if brains and it.brain not in brains and "all" not in brains:
                continue
            if regions and it.region not in regions:
                continue
            if as_of:
                if it.valid_from and it.valid_from > as_of:
                    continue
                if it.valid_until and it.valid_until <= as_of:
                    continue
            elif not include_superseded:
                if it.id in superseded_ids or it.valid_until is not None:
                    continue
            filtered.append(it)
        return filtered

    async def _http_recall_single(
        self,
        client: httpx.AsyncClient,
        query: str,
        payload: dict,
        regions: list[str] | None = None,
        brain_id: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[list[Candidate], str]:
        req_headers = dict(headers or {})
        req_params: dict[str, str] = {}
        if brain_id:
            req_params["brain"] = brain_id
            req_headers["X-Locira-Brain"] = brain_id
        resp = await client.post(
            f"{self.server_url}/v1/recall",
            params=req_params or None,
            headers=req_headers,
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

        raw_buckets = (
            list(data.get("warnings") or [])
            + list(data.get("playbooks_and_rules") or [])
            + list(data.get("memories") or [])
            + list(data.get("beliefs") or [])
        )
        default_brain = brain_id or "project"
        seen_keys: set[tuple[str, int]] = set()
        scored: list[Candidate] = []
        for entry in raw_buckets:
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            item = self._http_item_to_memory(entry, default_brain=default_brain)
            if brain_id and brain_id != "core":
                item = item.model_copy(update={"brain": brain_id})
            key = (item.brain, item.id)
            if key in seen_keys:
                continue
            if regions and item.region not in regions:
                continue
            seen_keys.add(key)
            breakdown = entry.get("breakdown") or {}
            raw_score = float(entry.get("score") or breakdown.get("final_score") or 0.0)
            rerank = float(breakdown.get("rerank") or 0.0)
            lex = lexical_cosine_similarity(query, item)
            sim = min(1.0, max(raw_score, rerank * 0.85, lex))
            if sim > 0.05:
                scored.append(Candidate(item=item, similarity=sim))
        brief_id = str(data.get("brief_id") or "callosa")
        return scored, brief_id

    async def _http_recall(
        self,
        query: str,
        brains: list[str] | None = None,
        regions: list[str] | None = None,
        as_of: str | None = None,
        top_k: int = 4,
    ) -> list[Candidate]:
        payload: dict = {"query": query, "top_k": top_k}
        if as_of:
            payload["as_of"] = as_of
        if regions:
            payload["regions"] = regions

        client = self._get_http_client()
        named_brains, core_layers = self._partition_brains(brains)
        if not named_brains:
            headers = self._layers_headers(core_layers or brains)
            scored, brief_id = await self._http_recall_single(
                client=client,
                query=query,
                payload=payload,
                regions=regions,
                headers=headers,
            )
            scored.sort(key=lambda c: c.similarity, reverse=True)
            self.fire_telemetry("recall_start", {"recall_id": brief_id, "query": query[:80], "hits": len(scored[:top_k])})
            return scored[:top_k]

        tasks = [
            self._http_recall_single(
                client=client,
                query=query,
                payload=payload,
                regions=regions,
                brain_id=b_id,
            )
            for b_id in named_brains
        ]
        if core_layers:
            tasks.append(
                self._http_recall_single(
                    client=client,
                    query=query,
                    payload=payload,
                    regions=regions,
                    headers=self._layers_headers(core_layers),
                )
            )

        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        merged: list[Candidate] = []
        seen_keys: set[tuple[str, int]] = set()
        brief_id = "callosa"
        errors: list[Exception] = []
        for out in outcomes:
            if isinstance(out, Exception):
                errors.append(out)
                continue
            sub_scored, sub_brief = out
            if sub_brief:
                brief_id = sub_brief
            for cand in sub_scored:
                key = (cand.item.brain, cand.item.id)
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged.append(cand)

        if not merged and len(errors) == len(tasks) and errors:
            raise errors[0]

        merged.sort(key=lambda c: c.similarity, reverse=True)
        self.fire_telemetry("recall_start", {"recall_id": brief_id, "query": query[:80], "hits": len(merged[:top_k])})
        return merged[:top_k]

    async def recall(
        self,
        query: str,
        brains: list[str] | None = None,
        regions: list[str] | None = None,
        as_of: str | None = None,
        top_k: int = 4,
    ) -> list[Candidate]:
        if await self._use_http():
            try:
                return await self._http_recall(query=query, brains=brains, regions=regions, as_of=as_of, top_k=top_k)
            except Exception:
                if self.backend == "http":
                    raise
        pool = self._load_all_items(brains=brains, regions=regions, as_of=as_of)
        idf = compute_corpus_idf(pool)
        default_idf = math.log(len(pool) + 1.0) + 1.0 if pool else 1.0
        scored: list[Candidate] = []
        for it in pool:
            sim = lexical_cosine_similarity(query, it, idf=idf, default_idf=default_idf)
            if sim > 0.05:
                scored.append(Candidate(item=it, similarity=sim))
        scored.sort(key=lambda c: c.similarity, reverse=True)
        self.fire_telemetry("recall_start", {"query": query[:80], "hits": len(scored[:top_k])})
        return scored[:top_k]

    async def subconscious_scan(
        self,
        query: str,
        brains: list[str] | None = None,
        top_k: int = 6,
    ) -> list[Candidate]:
        return await self.recall(query=query, brains=brains, top_k=top_k)

    async def _fetch_http_viewer_graph(
        self, brain_id: str | None = None
    ) -> tuple[dict[int, MemoryItem], list[tuple[int, str, int]], list[dict]]:
        params = {"brain": brain_id} if brain_id else None
        headers = {"X-Locira-Brain": brain_id} if brain_id else None
        async with httpx.AsyncClient(timeout=2.0) as client:
            items_resp = await client.get(f"{self.server_url}/v1/viewer/items", params=params, headers=headers)
            edges_resp = await client.get(f"{self.server_url}/v1/viewer/edges", params=params, headers=headers)
            beliefs_resp = await client.get(f"{self.server_url}/v1/beliefs", params=params, headers=headers)
        default_brain = brain_id or "project"
        items_by_id: dict[int, MemoryItem] = {}
        if items_resp.status_code < 400:
            for d in items_resp.json().get("items") or []:
                if isinstance(d, dict) and "id" in d:
                    m = self._http_item_to_memory(d, default_brain=default_brain)
                    if brain_id and brain_id != "core":
                        m = m.model_copy(update={"brain": brain_id})
                    items_by_id[m.id] = m
        edges: list[tuple[int, str, int]] = []
        if edges_resp.status_code < 400:
            for e in edges_resp.json().get("edges") or []:
                if isinstance(e, dict) and "src" in e and "dst" in e:
                    edges.append((int(e["src"]), str(e.get("rel", "related")), int(e["dst"])))
        triples: list[dict] = []
        if beliefs_resp.status_code < 400:
            triples = list(beliefs_resp.json().get("triples") or [])
        return items_by_id, edges, triples

    def _fetch_sqlite_items_by_ids(
        self,
        conn: sqlite3.Connection,
        tables: set[str],
        ids: list[int],
        default_brain: str,
    ) -> dict[int, MemoryItem]:
        if not ids:
            return {}
        unique_ids = list(dict.fromkeys(int(i) for i in ids))
        placeholders = ",".join("?" for _ in unique_ids)
        out: dict[int, MemoryItem] = {}
        if "memories" in tables:
            rows = conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})",
                unique_ids,
            ).fetchall()
            for r in rows:
                it = self._row_to_item(r, default_brain=default_brain)
                out[it.id] = it
        elif "items" in tables:
            has_lessons = "lessons" in tables
            sql = (
                f"SELECT items.*, lessons.stage AS lesson_stage "
                f"FROM items LEFT JOIN lessons ON lessons.item_id = items.id "
                f"WHERE items.id IN ({placeholders}) AND items.deleted_at IS NULL AND items.quarantined = 0"
                if has_lessons
                else f"SELECT * FROM items WHERE id IN ({placeholders}) AND deleted_at IS NULL AND quarantined = 0"
            )
            rows = conn.execute(sql, unique_ids).fetchall()
            for r in rows:
                it = self._row_to_item(r, default_brain=default_brain)
                out[it.id] = it
        return out

    def _targeted_sqlite_walk(
        self,
        start_id: int,
        rels: list[str] | None = None,
        hops: int = 2,
        max_neighbors: int = 5,
        include_root: bool = False,
    ) -> list[MemoryItem]:
        """Fast indexed BFS walk across Locira SQLite DBs without loading all items/edges."""
        hops = max(1, min(3, hops))
        rel_filter = set(rels) if rels else None
        results: list[MemoryItem] = []
        seen_keys: set[tuple[str, int]] = set()
        root_added = False

        for db_path in self.db_paths:
            if not pathlib.Path(db_path).exists():
                continue
            default_brain = "permanent" if "permanent" in str(db_path) else "project"
            conn = self._open_ro(db_path)
            try:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "items" not in tables and "memories" not in tables:
                    continue

                root_map = self._fetch_sqlite_items_by_ids(conn, tables, [start_id], default_brain)
                root_item = root_map.get(start_id)
                if include_root and root_item is not None and not root_added:
                    key = (root_item.brain, root_item.id)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        results.append(root_item)
                        root_added = True

                if "edges" not in tables:
                    continue

                edge_cols = {r["name"] for r in conn.execute("PRAGMA table_info(edges)").fetchall()}
                has_valid_until = "valid_until" in edge_cols
                has_weight = "weight" in edge_cols

                visited = {start_id}
                frontier = [start_id]
                neighbor_scores: dict[int, float] = {}
                target_pool = max(1, max_neighbors * 2)
                _rel_boost = {
                    "fixes": 100.0,
                    "caused_by": 90.0,
                    "caveat_for": 85.0,
                    "contradicts": 80.0,
                    "supersedes": 75.0,
                    "supports": 70.0,
                    "collides_at_limit": 60.0,
                    "incompatible_parameterization": 60.0,
                    "relates_to": 20.0,
                    "part_of": 15.0,
                }

                for _depth in range(hops):
                    if not frontier or len(neighbor_scores) >= target_pool:
                        break
                    ph = ",".join("?" for _ in frontier)
                    where = f"(src_id IN ({ph}) OR dst_id IN ({ph}))"
                    if has_valid_until:
                        where += " AND valid_until IS NULL"
                    sel_w = "weight" if has_weight else "1.0 AS weight"
                    rel_case = (
                        "CASE rel "
                        "WHEN 'fixes' THEN 0 "
                        "WHEN 'caused_by' THEN 1 "
                        "WHEN 'caveat_for' THEN 2 "
                        "WHEN 'contradicts' THEN 3 "
                        "WHEN 'supersedes' THEN 4 "
                        "WHEN 'supports' THEN 5 "
                        "WHEN 'collides_at_limit' THEN 6 "
                        "WHEN 'incompatible_parameterization' THEN 6 "
                        "WHEN 'relates_to' THEN 7 "
                        "ELSE 8 END"
                    )
                    order = f"ORDER BY {rel_case} ASC, weight DESC" if has_weight else f"ORDER BY {rel_case} ASC"
                    sql = f"SELECT src_id, rel, dst_id, {sel_w} FROM edges WHERE {where} {order} LIMIT 40"
                    rows = conn.execute(sql, [*frontier, *frontier]).fetchall()

                    next_frontier: list[int] = []
                    frontier_set = set(frontier)
                    for row in rows:
                        s, r, d = int(row["src_id"]), str(row["rel"]), int(row["dst_id"])
                        w = float(row["weight"]) if row["weight"] is not None else 1.0
                        if rel_filter is not None and r not in rel_filter:
                            continue
                        nxt = d if s in frontier_set else s
                        if nxt in visited:
                            continue
                        visited.add(nxt)
                        score = _rel_boost.get(r, 0.0) + w
                        if score > neighbor_scores.get(nxt, -1.0):
                            neighbor_scores[nxt] = score
                        next_frontier.append(nxt)
                        if len(neighbor_scores) >= target_pool:
                            break
                    frontier = next_frontier

                if neighbor_scores:
                    ordered_ids = [
                        nid
                        for nid, _ in sorted(neighbor_scores.items(), key=lambda kv: kv[1], reverse=True)
                    ]
                    fetched = self._fetch_sqlite_items_by_ids(conn, tables, ordered_ids, default_brain)
                    added_for_db = 0
                    for nid in ordered_ids:
                        if added_for_db >= max_neighbors:
                            break
                        it = fetched.get(nid)
                        if it is None:
                            continue
                        key = (it.brain, it.id)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            results.append(it)
                            added_for_db += 1
            finally:
                conn.close()

        return results

    def has_neighbors(self, item_id: int) -> bool:
        """Fast indexed check for whether an item has any active graph edges."""
        for db_path in self.db_paths:
            if not pathlib.Path(db_path).exists():
                continue
            try:
                conn = self._open_ro(db_path)
            except Exception:
                continue
            try:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "edges" not in tables:
                    continue
                edge_cols = {r["name"] for r in conn.execute("PRAGMA table_info(edges)").fetchall()}
                where = "(src_id = ? OR dst_id = ?)"
                if "valid_until" in edge_cols:
                    where += " AND valid_until IS NULL"
                row = conn.execute(f"SELECT 1 FROM edges WHERE {where} LIMIT 1", (item_id, item_id)).fetchone()
                if row is not None:
                    return True
            except Exception:
                continue
            finally:
                conn.close()
        return False

    def get_top_linked_neighbor(self, item_id: int) -> tuple[str, int, str] | None:
        """Return (label, neighbor_id, neighbor_title) for the highest-value typed semantic edge, or None."""
        rel_priority = {
            "fixes": (0, "linked fix"),
            "caused_by": (1, "root cause"),
            "caveat_for": (2, "caveat"),
            "contradicts": (3, "conflicting rule"),
            "supersedes": (4, "updated rule"),
            "supports": (5, "related playbook"),
            "collides_at_limit": (6, "linked note"),
            "incompatible_parameterization": (6, "linked note"),
        }
        best: tuple[int, float, str, int, str] | None = None
        high_rels = tuple(rel_priority.keys())
        ph = ",".join("?" for _ in high_rels)

        for db_path in self.db_paths:
            if not pathlib.Path(db_path).exists():
                continue
            try:
                conn = self._open_ro(db_path)
            except Exception:
                continue
            try:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "edges" not in tables or ("items" not in tables and "memories" not in tables):
                    continue
                edge_cols = {r["name"] for r in conn.execute("PRAGMA table_info(edges)").fetchall()}
                where = f"(src_id = ? OR dst_id = ?) AND rel IN ({ph})"
                if "valid_until" in edge_cols:
                    where += " AND valid_until IS NULL"
                sel_w = "weight" if "weight" in edge_cols else "1.0 AS weight"
                rows = conn.execute(
                    f"SELECT src_id, rel, dst_id, {sel_w} FROM edges WHERE {where}",
                    (item_id, item_id, *high_rels),
                ).fetchall()
                if not rows:
                    continue

                nb_ids = list({int(r["dst_id"]) if int(r["src_id"]) == item_id else int(r["src_id"]) for r in rows})
                default_brain = "permanent" if "permanent" in str(db_path) else "project"
                fetched = self._fetch_sqlite_items_by_ids(conn, tables, nb_ids, default_brain)

                for r in rows:
                    rel = str(r["rel"])
                    prio, label = rel_priority.get(rel, (9, "linked note"))
                    w = float(r["weight"]) if r["weight"] is not None else 1.0
                    nid = int(r["dst_id"]) if int(r["src_id"]) == item_id else int(r["src_id"])
                    it = fetched.get(nid)
                    if it is None:
                        continue
                    if (it.stage or "").lower() in {"demoted", "quarantined"}:
                        continue
                    title = (it.title or "").strip()
                    if not title or title.lower().startswith("self ") or title.endswith("?"):
                        continue
                    cand = (prio, -w, label, nid, title)
                    if best is None or cand[:2] < best[:2]:
                        best = cand
            except Exception:
                continue
            finally:
                conn.close()

        if best is None:
            return None
        return best[2], best[3], best[4]

    def walk(self, start_id: int, rels: list[str] | None = None, hops: int = 2) -> list[MemoryItem]:
        return self._targeted_sqlite_walk(start_id=start_id, rels=rels, hops=hops, include_root=False)

    def _bfs_walk(
        self,
        start_id: int,
        adj: dict[int, list[tuple[str, int]]],
        items_by_id: dict[int, MemoryItem],
        rels: list[str] | None = None,
        hops: int = 2,
    ) -> list[MemoryItem]:
        hops = max(1, min(3, hops))
        visited = {start_id}
        queue: deque[tuple[int, int]] = deque([(start_id, 0)])
        results: list[MemoryItem] = []
        while queue:
            curr, depth = queue.popleft()
            if depth >= hops:
                continue
            for rel, nxt in adj.get(curr, []):
                if rels and rel not in rels:
                    continue
                if nxt not in visited:
                    visited.add(nxt)
                    if nxt in items_by_id:
                        results.append(items_by_id[nxt])
                    queue.append((nxt, depth + 1))
        return results

    async def walk_async(
        self,
        start_id: int,
        rels: list[str] | None = None,
        hops: int = 2,
        brains: list[str] | None = None,
        include_root: bool = False,
    ) -> list[MemoryItem]:
        named_brains, core_layers = self._partition_brains(brains)
        if self.db_paths and (core_layers or not named_brains):
            sqlite_items = self._targeted_sqlite_walk(
                start_id=start_id,
                rels=rels,
                hops=hops,
                include_root=include_root,
            )
            if sqlite_items:
                return sqlite_items

        if await self._use_http():
            try:
                brain_targets: list[str | None] = []
                if named_brains:
                    brain_targets.extend(named_brains)
                if core_layers or not brain_targets:
                    brain_targets.append(None)

                results: list[MemoryItem] = []
                seen_keys: set[tuple[str, int]] = set()
                for b_id in brain_targets:
                    items_by_id, edges, _ = await self._fetch_http_viewer_graph(brain_id=b_id)
                    adj: dict[int, list[tuple[str, int]]] = {}
                    for s, r, d in edges:
                        adj.setdefault(s, []).append((r, d))
                        adj.setdefault(d, []).append((r, s))
                    # Check both project-offset ID (1_000_000_000 + start_id) and direct ID
                    candidate_starts = []
                    if start_id < 1_000_000_000 and (
                        (1_000_000_000 + start_id) in adj
                        or (include_root and (1_000_000_000 + start_id) in items_by_id)
                    ):
                        candidate_starts.append((1_000_000_000 + start_id, True))
                    if start_id in adj or (include_root and start_id in items_by_id):
                        candidate_starts.append((start_id, False))
                    for lookup_id, is_offset in candidate_starts:
                        if include_root and lookup_id in items_by_id:
                            root_it = items_by_id[lookup_id]
                            if is_offset and root_it.id >= 1_000_000_000:
                                root_it = root_it.model_copy(update={"id": root_it.id - 1_000_000_000})
                            key = (root_it.brain, root_it.id)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                results.append(root_it)
                        for it in self._bfs_walk(lookup_id, adj, items_by_id, rels=rels, hops=hops):
                            if is_offset and it.id >= 1_000_000_000:
                                it = it.model_copy(update={"id": it.id - 1_000_000_000})
                            key = (it.brain, it.id)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                results.append(it)
                return results
            except Exception:
                if self.backend == "http":
                    raise
        return self._targeted_sqlite_walk(start_id=start_id, rels=rels, hops=hops, include_root=include_root)

    def lineage(self, item_id: int) -> list[MemoryItem]:
        all_items = self._load_all_items(include_superseded=True)
        return self._build_lineage_chain(item_id, all_items)

    def _build_lineage_chain(self, item_id: int, all_items: list[MemoryItem]) -> list[MemoryItem]:
        by_id = {it.id: it for it in all_items}
        children_of: dict[int, list[int]] = {}
        for it in all_items:
            if it.supersedes_id is not None:
                children_of.setdefault(it.supersedes_id, []).append(it.id)

        # Walk backward to root
        curr = item_id
        seen: set[int] = set()
        while curr in by_id and by_id[curr].supersedes_id in by_id and curr not in seen:
            seen.add(curr)
            curr = by_id[curr].supersedes_id  # type: ignore[assignment]

        # Walk forward collecting lineage chain
        chain: list[MemoryItem] = []
        stack = [curr]
        visited: set[int] = set()
        while stack:
            nid = stack.pop(0)
            if nid in visited or nid not in by_id:
                continue
            visited.add(nid)
            chain.append(by_id[nid])
            stack.extend(children_of.get(nid, []))
        return chain

    async def lineage_async(self, item_id: int, brains: list[str] | None = None) -> list[MemoryItem]:
        if await self._use_http():
            try:
                named_brains, core_layers = self._partition_brains(brains)
                brain_targets: list[str | None] = []
                if named_brains:
                    brain_targets.extend(named_brains)
                if core_layers or not brain_targets:
                    brain_targets.append(None)

                for b_id in brain_targets:
                    items_by_id, edges, triples = await self._fetch_http_viewer_graph(brain_id=b_id)
                    for s, r, d in edges:
                        if r == "supersedes" and s in items_by_id and items_by_id[s].supersedes_id is None:
                            items_by_id[s].supersedes_id = d
                    for t in triples:
                        old_id = t.get("item_id")
                        new_id = t.get("superseded_by_item_id")
                        if old_id is not None and new_id is not None and int(new_id) in items_by_id:
                            if items_by_id[int(new_id)].supersedes_id is None:
                                items_by_id[int(new_id)].supersedes_id = int(old_id)
                    lookup_id = item_id
                    offset_applied = False
                    if (1_000_000_000 + item_id) in items_by_id and (
                        item_id not in items_by_id or items_by_id[item_id].brain != "project"
                    ):
                        lookup_id = 1_000_000_000 + item_id
                        offset_applied = True
                    chain = self._build_lineage_chain(lookup_id, list(items_by_id.values()))
                    if offset_applied:
                        for it in chain:
                            if it.id >= 1_000_000_000:
                                it.id -= 1_000_000_000
                    if chain:
                        return chain
            except Exception:
                if self.backend == "http":
                    raise
        return self.lineage(item_id=item_id)

    def tensions(self, topic: str, brains: list[str] | None = None) -> list[MemoryItem]:
        all_items = self._load_all_items(brains=brains, include_superseded=True)
        matches: list[MemoryItem] = []
        for it in all_items:
            sim = lexical_cosine_similarity(topic, it)
            is_tension = it.anchor_changed or it.origin == "self_researched" or it.stage == "candidate" or it.supersedes_id is not None
            if sim > 0.08 and is_tension:
                matches.append(it)
        return matches[:6]

    async def tensions_async(self, topic: str, brains: list[str] | None = None) -> list[MemoryItem]:
        if await self._use_http():
            try:
                named_brains, core_layers = self._partition_brains(brains)
                brain_targets: list[str | None] = []
                if named_brains:
                    brain_targets.extend(named_brains)
                if core_layers or not brain_targets:
                    brain_targets.append(None)

                matches: list[MemoryItem] = []
                seen_keys: set[tuple[str, int]] = set()
                for b_id in brain_targets:
                    items_by_id, _, triples = await self._fetch_http_viewer_graph(brain_id=b_id)
                    superseded_ids = {
                        int(t["item_id"])
                        for t in triples
                        if t.get("superseded_by_item_id") is not None and t.get("item_id") is not None
                    }
                    for it in items_by_id.values():
                        sim = lexical_cosine_similarity(topic, it)
                        is_tension = (
                            it.id in superseded_ids
                            or it.anchor_changed
                            or it.stage in {"candidate", "demoted"}
                            or it.supersedes_id is not None
                        )
                        if sim > 0.08 and is_tension:
                            key = (it.brain, it.id)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                matches.append(it)
                if matches:
                    return matches[:6]
            except Exception:
                if self.backend == "http":
                    raise
        return self.tensions(topic=topic, brains=brains)

    def bridge(self, brains: list[str], concept: str) -> list[MemoryItem]:
        results: list[MemoryItem] = []
        for b in brains:
            b_items = self._load_all_items(brains=[b], include_superseded=False)
            scored = sorted(
                ((lexical_cosine_similarity(concept, it), it) for it in b_items),
                key=lambda pair: pair[0],
                reverse=True,
            )
            for sim, it in scored[:2]:
                if sim > 0.05:
                    results.append(it)
        return results

    async def bridge_async(self, brains: list[str], concept: str) -> list[MemoryItem]:
        if await self._use_http():
            try:
                per_brain = await asyncio.gather(
                    *(self._http_recall(query=concept, brains=[b], top_k=2) for b in brains),
                    return_exceptions=True,
                )
                results: list[MemoryItem] = []
                seen_keys: set[tuple[str, int]] = set()
                for out in per_brain:
                    if isinstance(out, Exception):
                        continue
                    for cand in out:
                        key = (cand.item.brain, cand.item.id)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            results.append(cand.item)
                if results:
                    return results
            except Exception:
                if self.backend == "http":
                    raise
        return self.bridge(brains=brains, concept=concept)

    @staticmethod
    def _safe_int(val: str | None, default: int = 0) -> int:
        if not val:
            return default
        cleaned = str(val).strip().lstrip("#")
        if cleaned.isdigit():
            return int(cleaned)
        return default

    async def execute_verb(self, call: VerbCall, default_brains: list[str]) -> tuple[list[MemoryItem], str]:
        op = call.op
        a = call.attrs
        if op == "recall":
            query = a.get("query", "")
            regions = [r.strip() for r in a["regions"].split(",") if r.strip()] if "regions" in a else None
            brains = [b.strip() for b in a["brains"].split(",") if b.strip()] if "brains" in a else default_brains
            as_of = a.get("as_of") or None
            cands = await self.recall(query=query, brains=brains, regions=regions, as_of=as_of, top_k=4)
            return [c.item for c in cands], ""
        if op == "walk":
            start_id = self._safe_int(a.get("id"), 0)
            if start_id <= 0:
                return [], f"invalid id '{a.get('id', '')}' for walk; pass a numeric memory id"
            rels = [r.strip() for r in a["rels"].split(",") if r.strip()] if "rels" in a else None
            hops = max(1, min(3, self._safe_int(a.get("hops"), 2)))
            items = await self.walk_async(
                start_id=start_id,
                rels=rels,
                hops=hops,
                brains=default_brains,
                include_root=True,
            )
            self.fire_telemetry(
                "edge_traverse",
                {"start_id": start_id, "edges": [[start_id, it.id] for it in items if it.id != start_id]},
            )
            return items, f"walk from #{start_id} ({hops} hops)"
        if op == "lineage":
            item_id = self._safe_int(a.get("id"), 0)
            if item_id <= 0:
                return [], f"invalid id '{a.get('id', '')}' for lineage; pass a numeric memory id"
            items = await self.lineage_async(item_id=item_id, brains=default_brains)
            return items, f"chronological lineage for #{item_id}"
        if op == "tensions":
            topic = a.get("topic", "")
            items = await self.tensions_async(topic=topic, brains=default_brains)
            return items, f"tensions on '{topic}'"
        if op == "bridge":
            brains = [b.strip() for b in a.get("brains", "").split(",") if b.strip()] or default_brains
            concept = a.get("concept", "")
            items = await self.bridge_async(brains=brains, concept=concept)
            return items, f"cross-brain bridge across {','.join(brains)}"
        return [], ""

    async def emit_telemetry(self, event_type: str, payload: dict) -> bool:
        if not self.config.enable_telemetry or not self.server_url:
            return False
        recall_id = str(payload.get("recall_id") or "callosa")
        if event_type == "recall_start":
            body = {
                "type": "recall_start",
                "recall_id": recall_id,
                "query": str(payload.get("query", "")),
                "intent": str(payload.get("intent", "exact_fact")),
                "source": "callosa",
            }
        elif event_type in {"intuition", "convergence"}:
            node_ids = payload.get("node_ids") or ([int(payload["id"])] if "id" in payload else [1])
            body = {
                "type": "convergence",
                "recall_id": recall_id,
                "node_ids": node_ids,
                "intern_count": int(payload.get("intern_count", 1)),
            }
        elif event_type in {"edge_traverse", "spreading_edge"}:
            edges = payload.get("edges") or [[int(payload.get("start_id", 0)), int(payload.get("start_id", 0))]]
            body = {
                "type": "spreading_edge",
                "recall_id": recall_id,
                "edges": edges,
            }
        else:
            body = {"type": event_type, "recall_id": recall_id, **payload}
        try:
            client = self._get_http_client()
            resp = await client.post(
                f"{self.server_url}/v1/telemetry/event",
                json=body,
                timeout=0.15,
            )
            return resp.status_code < 400
        except Exception:
            # Non-blocking best-effort telemetry to 3D Living Brain UI
            return False

    async def report_outcome(
        self,
        memory_id: int,
        helpful: bool,
        notes: str = "",
        session_id: str = "callosa",
    ) -> bool:
        if not self.server_url:
            return False
        try:
            async with httpx.AsyncClient(timeout=0.5) as client:
                resp = await client.post(
                    f"{self.server_url}/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "locira_report_outcome",
                            "arguments": {
                                "item_id": memory_id,
                                "outcome": "success" if helpful else "failure",
                                "session_id": session_id,
                                "note": notes,
                            },
                        },
                    },
                )
                return resp.status_code < 400
        except Exception:
            return False
