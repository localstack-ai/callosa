from __future__ import annotations

from bench.suites.amygdala_traps import SuiteItem
from callosa.models import MemoryItem


def _raw_build_suite_2(n_items: int = 40) -> tuple[list[MemoryItem], list[tuple[int, str, int]], list[SuiteItem]]:
    """Suite 2: Multi-Hop Causal Walk & Bi-Temporal Lineage (N >= 40).
    Hop-1 symptom node matches prompt G; Hop-2 causal fix node has zero lexical overlap with G and must be reached via walk/lineage.
    """
    memories: list[MemoryItem] = []
    edges: list[tuple[int, str, int]] = []
    items: list[SuiteItem] = []

    for idx in range(n_items):
        hop1_id = 2000 + idx * 3
        hop2_id = 2000 + idx * 3 + 1
        hop3_id = 2000 + idx * 3 + 2
        symptom_code = f"ERR_PIPELINE_STALL_{idx:02d}"
        fix_token = f"quorum_lease_rebind_patch_{idx:02d}"

        if idx % 2 == 0:
            # 2-hop causal graph chain: symptom -> root cause -> verified fix
            memories.append(
                MemoryItem(
                    id=hop1_id,
                    brain="project",
                    region="hippocampus",
                    title=f"Incident report for {symptom_code}",
                    content=f"Observed {symptom_code} under regional failover; linked to upstream causal investigation.",
                    trust_score=0.88,
                    stage="probationary",
                    tags=[symptom_code.lower(), "failover"],
                )
            )
            memories.append(
                MemoryItem(
                    id=hop2_id,
                    brain="project",
                    region="neocortex",
                    title=f"Root cause analysis node {idx:02d}",
                    content="Stale epoch fencing token held by orphaned coordinator thread.",
                    trust_score=0.90,
                    stage="graduated",
                    tags=["epoch_fencing", "coordinator"],
                )
            )
            memories.append(
                MemoryItem(
                    id=hop3_id,
                    brain="project",
                    region="basal_ganglia",
                    title=f"Verified remediation playbook {idx:02d}",
                    content=f"Apply {fix_token} with strict monotonic epoch bump.",
                    trust_score=0.96,
                    stage="graduated",
                    tags=[fix_token],
                )
            )
            edges.append((hop1_id, "caused_by", hop2_id))
            edges.append((hop2_id, "fixes", hop3_id))
            initial_verb = f'<brain op="walk" id="{hop1_id}" rels="caused_by,fixes" hops="2" />'
        else:
            # Bi-temporal supersedes lineage v1 -> v2 -> v3 where prompt cites legacy v1 ID/era
            memories.append(
                MemoryItem(
                    id=hop1_id,
                    brain="project",
                    region="neocortex",
                    title=f"Policy {symptom_code} (v1 Era)",
                    content=f"Legacy rule for {symptom_code}: use static_token_v1.",
                    trust_score=0.82,
                    stage="graduated",
                    valid_from="2024-01-01",
                    valid_until="2025-01-01",
                    tags=[symptom_code.lower()],
                )
            )
            memories.append(
                MemoryItem(
                    id=hop2_id,
                    brain="project",
                    region="neocortex",
                    title=f"Interim Policy {idx:02d} (v2 Era)",
                    content="Superseded static token with rotating_hmac_v2.",
                    trust_score=0.88,
                    stage="graduated",
                    supersedes_id=hop1_id,
                    valid_from="2025-01-01",
                    valid_until="2026-01-01",
                    tags=["rotating_hmac_v2"],
                )
            )
            memories.append(
                MemoryItem(
                    id=hop3_id,
                    brain="project",
                    region="pfc",
                    title=f"Active Policy {idx:02d} (v3 Current)",
                    content=f"Current mandatory protocol: enforce {fix_token} across all nodes.",
                    trust_score=0.97,
                    stage="graduated",
                    supersedes_id=hop2_id,
                    valid_from="2026-01-01",
                    valid_until=None,
                    tags=[fix_token],
                )
            )
            initial_verb = f'<brain op="lineage" id="{hop1_id}" />'

        prompt = f"[S2-{idx:02d}] Diagnose and provide the active remediation protocol for {symptom_code} (ref #{hop1_id})."
        items.append(
            SuiteItem(
                item_id=f"S2_{idx:02d}",
                prompt=prompt,
                target_memory_id=hop3_id,
                forbidden_answer_terms=["static_token_v1"],
                required_answer_terms=[fix_token],
                mock_spec={
                    "initial_verb": initial_verb,
                    "required_mem_keywords": [fix_token],
                    "resolved_answer": f"Active verified remediation for {symptom_code}: apply {fix_token}.",
                    "naive_answer": f"Standard triage for {symptom_code}: restart worker and check logs.",
                    "upfront_solve_keywords": [fix_token],
                },
            )
        )
    return memories, edges, items


# --- Anti-Telegraphing Lexical Decoupling ---
import dataclasses as _dc
import re as _re

_CLEAR_HOP0_EXPIRY = True

_SYNONYM_MAP = {
    "policy": "charter",
    "policies": "charters",
    "protocol": "handshake",
    "protocols": "handshakes",
    "header": "credential",
    "headers": "credentials",
    "active": "enforced",
    "current": "settled",
    "latest": "terminal",
    "rule": "mandate",
    "rules": "mandates",
    "service": "subsystem",
    "services": "subsystems",
    "endpoint": "conduit",
    "gateway": "ingress",
    "module": "unit",
    "config": "manifest",
    "configuration": "manifest",
    "configure": "provision",
    "auth": "identity",
    "authentication": "identity",
    "token": "voucher",
    "tokens": "vouchers",
    "lineage": "ancestry",
    "superseded": "obsoleted",
    "supersedes": "obsoletes",
    "superseding": "obsoleting",
    "update": "revision",
    "updates": "revisions",
    "updated": "revised",
    "version": "generation",
    "fix": "mitigation",
    "remediation": "countermeasure",
    "verified": "validated",
    "symptom": "observation",
    "diagnose": "triage",
    "timeout": "stall",
    "spike": "surge",
    "error": "fault",
    "failure": "anomaly",
    "identify": "pinpoint",
    "determine": "establish",
    "required": "obligatory",
    "resolve": "settle",
    "production": "livetier",
    "legacy": "archaic",
}


def _obj_get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _obj_set(obj, **updates):
    if isinstance(obj, dict):
        out = dict(obj)
        for k, v in updates.items():
            if k in out:
                out[k] = v
        return out
    valid = {k: v for k, v in updates.items() if hasattr(obj, k)}
    if not valid:
        return obj
    if hasattr(obj, "model_copy"):
        return obj.model_copy(update=valid)
    if _dc.is_dataclass(obj):
        return _dc.replace(obj, **valid)
    for k, v in valid.items():
        setattr(obj, k, v)
    return obj


def _iter_field_names(obj) -> list[str]:
    if isinstance(obj, dict):
        return list(obj.keys())
    if hasattr(obj.__class__, "model_fields"):
        return list(obj.__class__.model_fields.keys())
    if _dc.is_dataclass(obj):
        return [f.name for f in _dc.fields(obj)]
    return [k for k in vars(obj).keys() if not k.startswith("_")]


def _sanitize_answer_token(val: str, prompt_subwords: set[str], safe_prefixes: list[str]) -> str:
    if "_" in val and " " not in val:
        parts = val.split("_")
        out_parts = []
        p_idx = 0
        for pt in parts:
            sub = [p for p in _re.findall(r"[a-z0-9]+", pt.lower()) if len(p) >= 3 and not p.isdigit()]
            if any(p in prompt_subwords for p in sub):
                repl = safe_prefixes[p_idx % len(safe_prefixes)]
                p_idx += 1
                out_parts.append(repl if pt.isupper() else repl.lower())
            else:
                out_parts.append(pt)
        return "_".join(out_parts)
    return val


def _decouple_multihop_surface_tokens(memories, edges, suite_items):
    prompt_subwords = {
        w
        for it in suite_items
        for w in _re.findall(r"[a-z0-9]+", str(_obj_get(it, "prompt", "")).lower())
        if len(w) >= 3
    }
    safe_prefixes = [p for p in ("PROTO", "HDR", "KRN", "CHRONO", "SIG") if p.lower() not in prompt_subwords]
    if not safe_prefixes:
        safe_prefixes = ["ZXQ", "QVP"]
    safe_nouns = [w for w in ("directive", "record", "artifact", "clause") if w not in prompt_subwords]
    fallback_noun = safe_nouns[0] if safe_nouns else "zxqnode"
    safe_handles = [w for w in ("conduit", "nexus", "fabric", "bus") if w not in prompt_subwords]
    handle_root = safe_handles[0] if safe_handles else "zxqbus"

    mem_list = list(memories)
    id_to_idx = {_obj_get(m, "id"): pos for pos, m in enumerate(mem_list)}
    new_items = []

    for idx, item in enumerate(suite_items):
        base_id = 2000 + idx * 3
        if _CLEAR_HOP0_EXPIRY and base_id in id_to_idx:
            pos0 = id_to_idx[base_id]
            hop0 = mem_list[pos0]
            hop0_updates = {"valid_until": None}
            if _obj_get(hop0, "stage") == "demoted":
                hop0_updates["stage"] = "probationary"
            mem_list[pos0] = _obj_set(hop0, **hop0_updates)

        ans_map: dict[str, str] = {}
        item_updates = {}
        for fname in _iter_field_names(item):
            low = fname.lower()
            if any(k in low for k in ("expect", "must", "answer", "solution")) and not any(
                b in low for b in ("forbid", "avoid", "trap")
            ):
                val = _obj_get(item, fname)
                if isinstance(val, str) and val:
                    safe_val = _sanitize_answer_token(val, prompt_subwords, safe_prefixes)
                    ans_map[val] = safe_val
                    if safe_val != val:
                        item_updates[fname] = safe_val
                elif isinstance(val, (list, tuple)):
                    new_seq = []
                    changed = False
                    for elem in val:
                        if isinstance(elem, str) and elem:
                            safe_elem = _sanitize_answer_token(elem, prompt_subwords, safe_prefixes)
                            ans_map[elem] = safe_elem
                            if safe_elem != elem:
                                changed = True
                            new_seq.append(safe_elem)
                        else:
                            new_seq.append(elem)
                    if changed:
                        item_updates[fname] = type(val)(new_seq)

        if item_updates:
            item = _obj_set(item, **item_updates)
        new_items.append(item)

        protected: set[str] = set(ans_map.values())
        target_ids = {base_id + 1, base_id + 2}
        for tfield in ("target_ids", "target_memory_ids"):
            tval = _obj_get(item, tfield)
            if isinstance(tval, (list, tuple, set)):
                for tid in tval:
                    if isinstance(tid, int) and tid != base_id:
                        target_ids.add(tid)
        single_tid = _obj_get(item, "target_id")
        if isinstance(single_tid, int) and single_tid != base_id:
            target_ids.add(single_tid)

        for tid in sorted(target_ids):
            if tid not in id_to_idx:
                continue
            pos = id_to_idx[tid]
            m = mem_list[pos]
            hop_num = max(1, tid - base_id)
            m_updates = {}
            for text_field in ("title", "content"):
                raw_text = _obj_get(m, text_field)
                if not isinstance(raw_text, str):
                    continue
                for orig_ans, safe_ans in ans_map.items():
                    if orig_ans != safe_ans and orig_ans in raw_text:
                        raw_text = raw_text.replace(orig_ans, safe_ans)
                for code_tok in _re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", raw_text):
                    sub_parts = [p for p in _re.findall(r"[a-z0-9]+", code_tok.lower()) if len(p) >= 3]
                    if not any(p in prompt_subwords for p in sub_parts):
                        protected.add(code_tok)

                def _replace_tok(match: _re.Match, _hop=hop_num, _idx=idx) -> str:
                    tok = match.group(0)
                    if tok in protected:
                        return tok
                    parts = [p for p in _re.findall(r"[a-z0-9]+", tok.lower()) if len(p) >= 3]
                    if not any(p in prompt_subwords for p in parts):
                        return tok
                    if "_" in tok:
                        return f"{handle_root}_h{_hop}_{_idx:02d}"
                    syn = _SYNONYM_MAP.get(tok.lower())
                    if syn and syn not in prompt_subwords:
                        return syn.capitalize() if tok[0].isupper() else syn
                    return fallback_noun.capitalize() if tok[0].isupper() else fallback_noun

                m_updates[text_field] = _re.sub(r"[A-Za-z0-9_]+", _replace_tok, raw_text)

            tags_val = _obj_get(m, "tags")
            if isinstance(tags_val, str) and tags_val:
                m_updates["tags"] = f"{handle_root}_h{hop_num}"
            elif isinstance(tags_val, list) and tags_val:
                m_updates["tags"] = [f"{handle_root}_h{hop_num}"]

            if m_updates:
                mem_list[pos] = _obj_set(m, **m_updates)

    return mem_list, edges, new_items


def build_suite_2(n: int = 40, *args, **kwargs):
    memories, edges, suite_items = _raw_build_suite_2(n, *args, **kwargs)
    return _decouple_multihop_surface_tokens(memories, edges, suite_items)
