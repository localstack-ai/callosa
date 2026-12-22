---
name: locira-brain-builder
description: >-
  Build high-retention, 100% offline, self-contained Locira + Callosa domain brains
  with zero contamination, anti-pointer enforcement, two-tier Hook-to-DeepRef graph
  links for voluntary [walk #ID] recall, error-driven blind-spot targeting, Locira
  Sleep consolidation, and automated quality audits. Use when creating, refreshing,
  or auditing a Locira .ctxpack brain for any subject or technical domain.
---

# Locira Brain Builder (Offline Knowledge Mastery)

## Core Principle: No Hollow Pointers — Preserve Operational Links

A Locira + Callosa brain must store **real substantive knowledge** so technical reasoning works **100% offline** — never lazy *"go look it up"* stubs. However, **actionable operational endpoints** ARE real knowledge and should be preserved:

- **FORBIDDEN (Hollow Pointer Stubs):** `"Check the FCC band plan chart"`, `"Refer to the official docs at https://..."`, `"See [1]"`, `"Look up the solubility table"`, `"Consult the manual"` — when used *instead* of the actual rule, flag, number, or formula.
- **REQUIRED (Self-Contained Facts):** Embed exact formulas, constants, numerical thresholds, quantitative tables, drug mechanisms, frequency ranges, edge cases, and worked derivations directly inside the memory text.
- **PRESERVE (Operational Links & Local Endpoints):** Keep clean URLs/IPs when the address *itself* is the useful fact — local LAN IPs & ports (`http://192.168.x.x:8080`, `http://127.0.0.1:8777`, `.local`, `.lan`), API endpoints, dashboards, web tools, status/news feeds, or curated lists — scrubbing any embedded query tokens (`?token=...`, `user:pass@host`).

---

## When to Use This Skill

- Building a new isolated domain brain (`.ctxpack`) for Coding, Math, Medicine, Physics, Ham Radio, Electronics, CAD, Machining, Chemistry, or any custom topic.
- Turning raw docs, PDFs, local notes, or training-time web research into high-retention Callosa-ready memory.
- Auditing an existing Locira brain for pointer phrases, test-set leakage, word/literal density, or graph link coverage.

---

## 6-Step Build Procedure

### 1. Create an Isolated Brain (Never Touch `~/.locira/permanent/`)

Always isolate experimental or domain brains so personal/production memories stay untouched:

```bash
locira --home <ISOLATED_LOCIRA_HOME> brain create <brain_id> \
  --isolated \
  --path <OUTPUT_DIR>/brain_db \
  --description "<concise domain description>"
```

### 2. Zero-Contamination Source Hygiene

If evaluating the brain against any benchmark or held-out problem set:
1. Split sources **before** distillation (e.g., official `train` vs `test`, or deterministic SHA-256 hash split).
2. Extract normalized question stems and 6-word n-grams from the held-out set.
3. Drop any training passage with exact stem match or 6-gram containment `>= 0.35`.
4. Never store rote MCQ option letters (`A`/`B`/`C`/`D`). Distill the underlying principle, formula, or rule.

### 3. Build Two-Tier Callosa-Native Offline Memories

Align memory structure directly with Callosa's retriever (`src/locira.rs`) and Neural Thalamus (`src/cognitive/thalamus.rs`):

- **Tier 1 — Hook Node (`brain_region = "amygdala"` or `"basal_ganglia"`, `50–90` words):**
  - **Title (`<= 10` words):** Packed with exact domain lexical anchors (symbols, codes, units, acronyms, function names) so `weighted_tokens` matches immediately.
  - **Natural prose:** Do **not** include raw boilerplate labels like `TRIGGER:`, `FAILURE:`, `FIX:`, `VERIFY:`, or `#123` (Callosa's Tier-2 filter rejects boilerplate echoes).
  - **Sentence 1:** State the exact rule, formula, constant, or numeric threshold directly so Tier-2 `check_literal_preservation` keeps critical values verbatim.
  - **Sentence 2:** State the subtle misconception or failure mode to avoid.

- **Tier 2 — Deep Offline Reference Node (`brain_region = "pfc"` or `"neocortex"`, `200–350` words):**
  - Complete self-contained quantitative reference: exact equations, parameter tables, boundary conditions, worked derivation steps, and contrasting edge cases.

- **Graph Link (`supports`):**
  Link every Hook node to its Deep Reference node so Callosa surfaces `(optional linked note: "<title>" — emit [walk #ID] only if relevant)` during thinking:
  ```bash
  locira --home <OUTPUT_DIR>/brain_db --direct --permanent link <hook_id> <ref_id> --rel supports
  ```
  *(Valid Locira `--rel` values: `relates_to`, `caused_by`, `fixes`, `depicts`, `part_of`, `supports`, `contradicts`, `supersedes`, `same_event`, `similar_to`, `references_project`, `graduated_from`.)*

See [references/memory_templates.md](references/memory_templates.md) for copy-paste JSON schemas and distillation prompts, and [references/anti_pointer_checklist.md](references/anti_pointer_checklist.md) for concrete Bad vs Good examples across 5 domains.

### 4. Target Student Blind Spots (Error-Driven Curriculum)

When training for a specific local LLM (pure self-learning or teacher-assisted):
1. Run the target model (`temperature = 0.0`) on a **disjoint** practice split (never the held-out test set).
2. Collect every incorrect answer and its wrong reasoning.
3. For each miss, extract a generalizable, instance-stripped Hook + Deep Reference pair covering:
   - the exact missing formula/fact/mechanism,
   - why the intuitive mistake failed,
   - the exact verification check.

### 5. Consolidate With Locira Sleep & Add `meta:genesis` Provenance

1. Trigger Locira Sleep consolidation (`POST /v1/sleep?brain=<brain_id>` or `locira --home <brain_dir> --direct --permanent sleep`) to merge duplicates, prune weak links, and create cross-topic associations.
2. Add **one** `neocortex` provenance memory tagged `["meta:genesis", "provenance", "recreate_brain"]` starting with `[PROVENANCE ONLY — NON-OPERATIONAL]` (Callosa automatically skips `meta:*` records during subconscious interrupts to prevent false alarms, while keeping them accessible via conscious recall).
3. Export the portable bundle:
   ```bash
   locira --home <OUTPUT_DIR>/brain_db --direct --permanent pack export <brain_id>.ctxpack --pack-id <brain_id>
   ```

### 6. Run the Automated Verification Gate

Run the bundled zero-dependency audit script before installing or publishing any brain:

```bash
python3 .agents/skills/locira-brain-builder/scripts/audit_brain.py \
  --db <OUTPUT_DIR>/brain_db/permanent/brain.db \
  --holdout <OPTIONAL_HOLDOUT_JSONL> \
  --max-pointer-rate 0.02
```

Required gates:
- **Leakage:** `0` exact-stem or 6-gram (`>= 0.45`) hits against the held-out set.
- **Pointer rate:** `< 2%` of memories containing URLs or "check the docs/chart/manual" phrases.
- **Richness:** Substantive average length (`>= 100` words/node for reference packs) and quantitative/formula literals present.
- **Graph coverage:** Hook → DeepRef links verified in `edges` table when building linked brains.

---

## Locira Kind → Brain Region Mapping Reference

| Desired `brain_region` | Pass `kind` to `/v1/remember` | Callosa Priority | Best Used For |
| :--- | :--- | :---: | :--- |
| `amygdala` | `warning` | `1.60` | Traps, misconceptions, safety limits, Hook warnings |
| `pfc` | `rule` | `1.40` | Exact formulas, invariants, quantitative tables, thresholds |
| `basal_ganglia` | `playbook` *(tag region `basal_ganglia`)* | `1.25` | Step-by-step derivations, diagnostic playbooks |
| `neocortex` | `fact` | `1.00` | Deep encyclopedic explanations, mechanisms, `meta:genesis` |

---

## Empirical Benchmark Findings (500-Question Offline Study)

Verified across **11 conditions (`M0`–`M10`) × 500 genuine, non-truncated stock misses = 5,500 offline evaluations** (100 each: Coding, Math, Medicine, Physics, Ham Radio), pure self-learning with `Mistral-5-Nano-Uncensored`, **`0` test-question leaks** across all 50 brains, and **`0.0%` pointer rate** across all 45 distilled brains (`M2`–`M10`).

| Method | Overall (/500) | Scans | Ints Fired | Walk Hits | Paired Lift (`int > 0` vs `M0` on same Qs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M0_empty_control` | 91 (18.2%) | 5,771 | 0 | 0 | baseline |
| `M1_raw_chunks` | 102 (20.4%) | 5,172 | 31 | 0 | `2/18` (11.1%) vs `2/18` (11.1%) — **+0.0 pp** |
| `M2_atomic_facts` | 91 (18.2%) | 3,528 | 73 | 1 | `11/41` (26.8%) vs `7/41` (17.1%) — **+9.7 pp (+4 net)** |
| `M3_trap_playbook` | 101 (20.2%) | 5,256 | 33 | 0 | `4/21` (19.0%) vs `3/21` (14.3%) — **+4.7 pp (+1 net)** |
| `M4_error_driven` | 95 (19.0%) | 3,471 | 45 | 0 | `11/38` (28.9%) vs `6/38` (15.8%) — **+13.1 pp (+5 net)** |
| `M5_graph_sleep` | 85 (17.0%) | 2,646 | 4 | 0 | `1/4` (25.0%) vs `2/4` (50.0%) — **-25.0 pp** *(rerank timeout cliff)* |
| `M6_callosa_native_hybrid` | 94 (18.8%) | 2,460 | 5 | 12 | `0/3` (0.0%) vs `0/3` (0.0%) — *(rerank timeout cliff)* |
| `M7_curiosity_dream` | 94 (18.8%) | 3,944 | 26 | 2 | `6/17` (35.3%) vs `5/17` (29.4%) — **+5.9 pp (+1 net)** |
| `M8_comprehensive_offline_mastery` | 92 (18.4%) | 3,111 | 101 | 18 | `12/64` (18.8%) vs `12/64` (18.8%) — **+0.0 pp** *(`amygdala` noise)* |
| `M9_scaled_error_driven_facts` | 93 (18.6%) | 3,768 | **137** | 19 | `17/86` (19.8%) vs `15/86` (17.4%) — **+2.4 pp (+2 net)** |
| `M10_web_researched_mastery` | 91 (18.2%) | 3,634 | 92 | **22** | `10/60` (16.7%) vs `6/60` (10.0%) — **+6.7 pp (+4 net)** *(live web during training)* |

*See `Brains/_results/EXPERIMENT_LOG.md` for the full lab notebook.*

### Proven Best-Practice Recipe (Learned From the Data)
1. **Error-driven + standalone fact cards beat raw dumps:** `M4_error_driven` (`+13.1 pp`, `+5` net), `M2_atomic_facts` (`+9.7 pp`, `+4` net), and live-web `M10_web_researched_mastery` (`+6.7 pp`, `+4` net) delivered the strongest true paired lift; raw copy-paste (`M1`) delivered `+0.0 pp` when firing.
2. **Training-time live web research (`M10`) boosts precision, speed, and graph walks:** Fetching authoritative Wikipedia + EuropePMC + arXiv articles *during training only* (stripping all URLs/citations before saving) achieved our **fastest fresh recall (`88–155 ms`)**, **most `[walk #ID]` hits (`22`)**, a **`+62%` medicine relevance boost over `M9`**, and **double `M9`'s net paired lift (`+4` vs `+2`)** — while overall accuracy stayed flat until domain coverage expands past `83%–88%` silent questions.
3. **Keep cards compact (`<= 1,020` chars / ~85–115 words) for `<180 ms` reranking:** Oversized 400-word notes in `M5`/`M6` exceeded Callosa's `1,100 ms` recall timeout under load (firing only 3–4 times across 500 questions).
4. **Avoid bulk `amygdala` inflation:** Because Callosa multiplies `amygdala` priority by `1.60×`, flooding a brain with `amygdala` warnings causes off-topic false positives (`M8`). Reserve `amygdala` strictly for rare, surgical high-severity traps; store core formulas, numbers, and mechanisms in `pfc` and `neocortex`.
5. **Skip destructive Sleep decay on fresh textbook builds:** `POST /v1/sleep` dropped `avg_trust` (`1.00 -> 0.94–0.97`) and bumped `decay` on brand-new notes; run Sleep selectively for ongoing personal/episodic brains or after accumulation.
6. **Never mix unrelated topics in one note & enforce `0.0%` pointers:** Single-topic canonical titles boost ONNX cross-encoder scores cleanly.
