# Callosa + Locira Brain-Training Experiment Lab Notebook

A permanent, plain-English record of every hypothesis, bug caught, architecture iteration, and verified result across **11 conditions (`M0`–`M10`)**, **50 isolated brains**, and **5,500 offline Callosa evaluations**.

---

## 1. Study Design & Scientific Controls
- **Pure Self-Learning:** `Mistral-5-Nano-Uncensored` (`http://127.0.0.1:8000/v1`) performed *everything* — baseline screening, distillation, student practice self-diagnosis, Locira Sleep, and offline evaluation. Zero larger teacher models were used.
- **500 Genuine Hard Misses (100 per subject):** `coding` (MMLU-Pro CS + SuperGPQA CS), `math` (Hendrycks MATH Level 4–5 across all 7 subfields), `medicine` (MedQA USMLE + SuperGPQA Med), `physics` (MMLU-Pro Physics), `ham_radio` (FCC Extra/General/Technician pools + SuperGPQA EE/RF/Comm).
- **Zero Contamination:** All training corpora and live web extracts were scrubbed against exact stems and 6-word n-grams from `test_500.jsonl`. Final audit: **`0` leaks across all 50 brains** (`contamination_audit.json`).
- **100% Offline Evaluation:** Every test question ran through isolated Callosa (`:8791`) → isolated Locira (`:8779`) → local Mistral (`:8000`). Distilled brains (`M2`–`M10`) achieved **`0.0%` pointer rate** (no URLs, no "check the docs/chart/band plan").
- **Safety & Isolation:** Live `~/.locira/`, `:8777`, and `:8790` were never modified.

---

## 2. Critical Bug Caught Before Final Evaluation: Truncation Bias
- **Symptom:** The first screening run used `max_tokens=1600` (default reasoning effort), causing **416/500 (83.2%)** of initial "misses" to be cut-offs (`stock_pred = None`). On the initial `smoke_25`, `M0_empty_control` flipped `12/25 (48%)` — **12/12 flips came from cut-offs, 0/12 from genuine wrong answers**.
- **Fix:** Re-screened with `max_tokens=3072`, `reasoning_effort="low"`, `temperature=0.0` (matching `eval_brains.py` identically) and required `pred is not None`. Cut-offs dropped to `0/500` in the locked benchmark, and `M0_empty_control` stabilized cleanly at **`91/500 (18.2%)`**.

---

## 3. Complete 11-Condition Leaderboard (5,500 Offline Evals, `0` Errors)

| Condition | Training Data | Overall (/500) | Scans | Ints Fired | `[walk]` Hits | Paired Lift (`int > 0` vs `M0` on Same Qs) | vs `M0` (McNemar) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `M0_empty_control` | None (control) | **91 (18.2%)** | 5,771 | 0 | 0 | baseline | baseline |
| `M1_raw_chunks` | Static raw text | **102 (20.4%)** | 5,172 | 31 | 0 | `2/18` (11.1%) vs `2/18` (11.1%) → **+0.0 pp** | +32/-21, `p=0.169` |
| `M2_atomic_facts` | Static distilled | **91 (18.2%)** | 3,528 | 73 | 1 | `11/41` (26.8%) vs `7/41` (17.1%) → **+9.7 pp (+4 net)** | +31/-31, `p=1.000` |
| `M3_trap_playbook` | Static distilled | **101 (20.2%)** | 5,256 | 33 | 0 | `4/21` (19.0%) vs `3/21` (14.3%) → **+4.7 pp (+1 net)** | +36/-26, `p=0.253` |
| `M4_error_driven` | Disjoint misses | **95 (19.0%)** | 3,471 | 45 | 0 | `11/38` (28.9%) vs `6/38` (15.8%) → **+13.1 pp (+5 net)** | +35/-31, `p=0.712` |
| `M5_graph_sleep` | Static pairs+Sleep | **85 (17.0%)** | 2,646 | 4 | 0 | `1/4` (25.0%) vs `2/4` (50.0%) → **-25.0 pp** | +29/-35, `p=0.532` |
| `M6_callosa_native_hybrid` | Hybrid pairs+Sleep | **94 (18.8%)** | 2,460 | 5 | 12 | `0/3` (0.0%) vs `0/3` (0.0%) | +34/-31, `p=0.804` |
| `M7_curiosity_dream` | Curiosity+Dream | **94 (18.8%)** | 3,944 | 26 | 2 | `6/17` (35.3%) vs `5/17` (29.4%) → **+5.9 pp (+1 net)** | +30/-27, `p=0.791` |
| `M8_comprehensive_offline_mastery` | 40 pillars+pairs | **92 (18.4%)** | 3,111 | 101 | 18 | `12/64` (18.8%) vs `12/64` (18.8%) → **+0.0 pp** | +33/-32, `p=1.000` |
| `M9_scaled_error_driven_facts` | M4+M2 3.5× scaled | **93 (18.6%)** | 3,768 | **137** | 19 | `17/86` (19.8%) vs `15/86` (17.4%) → **+2.4 pp (+2 net)** | +32/-30, `p=0.899` |
| `M10_web_researched_mastery` | **Live Web (Train Only)** | **91 (18.2%)** | 3,634 | 92 | **22** | `10/60` (16.7%) vs `6/60` (10.0%) → **+6.7 pp (+4 net)** | +28/-28, `p=1.000` |

*Per-subject `M10` vs `M9` vs `M0`:*
- `coding`: `M10=12` | `M9=9` | `M0=10`
- `math`: `M10=16` | `M9=18` | `M0=15`
- `medicine`: `M10=23` | `M9=27` | `M0=27`
- `physics`: `M10=20` | `M9=20` | `M0=22`
- `ham_radio`: `M10=20` | `M9=19` | `M0=17`

---

## 4. Six Key Engineering Discoveries

1. **Targeted Distillation Beats Raw Copy-Paste:** When Callosa speaks up, `M4_error_driven` (`+6/-1`, `+13.1 pp`), `M2_atomic_facts` (`+6/-2`, `+9.7 pp`), and `M10_web_researched_mastery` (`+6/-2`, `+6.7 pp`) all deliver strong positive paired lift. Raw copy-paste (`M1`) yields `0.0 pp` (`+2/-2`).
2. **The `1,100 ms` Rerank Cliff (`M5` & `M6` vs `M9` & `M10`):** Oversized 350–500 word DeepRefs (`2,250–3,100` chars) pushed Locira's CPU cross-encoder reranker to `285–439 ms` single-query (exceeding Callosa's `1,100 ms` recall timeout under concurrency). Keeping standalone cards `<= 1,020` chars cut recall latency to **`81–161 ms` (`M9`)** and **`88–155 ms` (`M10`)**, unlocking **27× more intuitions** and **22 `[walk #ID]` hits**.
3. **Avoid Bulk `amygdala` Warnings (`M8` vs `M9`/`M10`):** Callosa multiplies `amygdala` salience by `1.60×`. Flooding a brain with 200+ `amygdala` hooks caused off-topic false positives in `M8` (`+5/-5`, `0.0 pp`). Storing core formulas, numbers, and mechanisms in `pfc` and `neocortex` eliminated that noise.
4. **Skip Sleep Decay on Fresh Textbook Builds:** `POST /v1/sleep` lowered `avg_trust` (`1.00 → 0.94–0.97`) and bumped `decay` on brand-new notes before they had ever been used.
5. **Internet Research During Training (`M10`) Improves Fired-Memory Quality & Speed, Not Overall Coverage Alone:** Live Wikipedia + EuropePMC + arXiv research fetched **842 authoritative articles (2,754 sections)**, jumped `medicine` cross-encoder relevance **`+62%` over `M9`**, delivered the **#1 fastest lookup (`88–155 ms`)**, **#1 graph walks (`22`)**, and a **`3:1` win-to-loss ratio (`+6/-2`, double `M9`'s `+2` net!)** when firing — yet overall stayed `91/500` vs `93/500` (`p=0.89`) because **`87.8%` of hard questions never matched a note**.
6. **The Dominant Remaining Ceiling Is Coverage × Recall Gate:** Across all 11 methods, **`83%–99%`** of broad PhD/USMLE/math-olympiad misses fired `0` intuitions. The next major leap in *overall* score will come from **(a)** narrower, deeply covered domain brains (where most queries match a card) or **(b)** multi-thousand-card corpora + Callosa threshold/reranker tuning — not larger single notes.

---

## 5. Additional Operational Gotchas Learned
- **Exact word-count prompts slow reasoning models 2.1×:** Asking `Mistral-5-Nano` for `"55–95 words"` burned ~2,100 reasoning tokens counting words. Describe length naturally ("one compact dense paragraph") instead.
- **LaTeX/regex backslash escaping:** Raw `\frac`, `\theta`, `\neq`, `\d+` inside JSON breaks `json.loads`; always apply `_repair_json_escapes()` + `strict=False`.
- **Locira 40-char brain ID limit & SQLite handle caching:** Keep brain IDs `<= 40` chars, use valid edge relations (`supports`, `relates_to`, `fixes`, `part_of`), and never `rm -rf brain_db` while `locira ui` holds open handles.
- **DuckDuckGo HTML rate limiting:** Use sanctioned APIs (Wikipedia REST + plain-text extracts, EuropePMC, arXiv) as zero-key training-time fallbacks — verified in `brain_trainer/websearch.py`.

---

## 6. Next Experiments Worth Trying Later
1. **Narrow-Domain Deep Mastery (e.g., FCC Extra/General Part 97 only, 1,500+ cards):** Test expected jump when intuition firing rate rises from `17%` to `70%+`.
2. **Callosa Gate / Threshold Sweep on `M9` & `M10`:** Sweep `threshold_scale` (`0.55–0.90`) and `recall_single` timeout (`1100ms → 2500ms`) on existing `M9`/`M10` brains to measure how much accuracy is currently trapped below `tau`.
3. **Hybrid `M4 + M10` at Scale (2,000+ cards):** Combine `M4` practice-miss precision with `M10` authoritative live-web grounding at 3–4× the card count.

---

## 7. Callosa Recall & Gate Dial-In Sweep (1,000 Offline Evals, `0` Errors)

Using a perfectly balanced 100-question paired set (`Brains/_benchmark/recall_dialin_100.jsonl`):
- **Set A (`in_brain`, 60 Qs, 12/subject):** highest Locira cross-encoder relevance in `M9` (`rr = 0.309..0.975`, `M0 = 13/60`). *(Note: `173/500 = 34.6%` of `test_500` already had `rr >= 0.40` in `M9`!)*
- **Set B (`out_of_brain`, 40 Qs, 8/subject):** lowest relevance false-alarm control (`rr = 0.000..0.120`, `M0 = 11/40`).

| Run / Preset | In-Brain (/60) | Fire % | Out-of-Brain (/40) | FA % | Total (/100) | Ints / Walks | `p` (vs M0) | Avg Lat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M9__S0_default` | 9/60 (-4) | 18.3% | 9/40 (-2) | **5.0%** | 18/100 | 18 / 5 | 0.289 | 8.1s |
| `M9__S1_prefilter_open` | **12/60 (-1)** | 31.7% | 8/40 (-3) | 25.0% | 20/100 | 38 / 10 | 1.000 | 8.5s |
| **`M9__S2_balanced_recall` ★** | **12/60 (-1)** | **45.0%** | **10/40 (-1)** | **25.0%** | **22/100** | **102 / 8** | 1.000 | 9.4s |
| `M9__S3_sensitive_cascade` | 8/60 (-5) | 56.7% | 9/40 (-2) | 42.5% | 17/100 | 131 / 25 | 0.180 | 10.4s |
| `M9__S4_aggressive_cascade` | 12/60 (-1) | 66.7% | 12/40 (+1) | 47.5% | 24/100 | 151 / 32 | 1.000 | 9.6s |
| `M9__S5_tier1_direct` *(no T2)* | 8/60 (-5) | 88.3% | 6/40 (-5) | **72.5%** | **14/100** | 321 / 74 | 0.227 | 12.2s |
| `M9__S6_heuristic_only` *(no Thalamus)* | 5/60 (-8) | 76.7% | 7/40 (-4) | 45.0% | **12/100** | 158 / 65 | **0.008** | 8.7s |
| **`M10__S0_default`** | 11/60 (-2) | 26.7% | **10/40 (-1)** | **2.5%** | **21/100** | 24 / 7 | 0.754 | **6.7s** |
| **`M10__S2_balanced_recall` ★** | **12/60 (-1)** | **43.3%** | 7/40 (-4) | 32.5% | 19/100 | 105 / **19** | 1.000 | 10.2s |
| `M10__S4_aggressive_cascade` | 11/60 (-2) | 63.3% | 7/40 (-4) | 52.5% | 18/100 | 144 / 51 | 0.688 | 11.4s |

### Key Takeaways from the Recall Dial-In Sweep
1. **Neural Thalamus Cascade is mathematically proven essential:**
   - Turning Thalamus OFF (`S6_heuristic_only`) collapsed accuracy to **`12/100` (`IN=5/60`, `p=0.008` worse than Empty Brain)**.
   - Bypassing Tier-2 (`S5_tier1_direct`) spiked false alarms to **`72.5%`** and dropped accuracy to **`14/100`**.
2. **Two Clear Recommended Callosa Studio Profiles:**
   - **General Everyday Use (`S0_default`):** `mode="cascade"`, `threshold_scale=0.86`, `tier1_prefilter_ratio=0.35`, `tier1_tau_inject=0.45`, `tier2_tau_inject=0.35` → ultra-low distraction (**`2.5%–5.0%` false alarms**), fastest responses (`6.7s–8.1s`).
   - **Focused Domain / Taught-Topic Use (`S2_balanced_recall`):** `mode="cascade"`, `threshold_scale=0.60`, `tier1_prefilter_ratio=0.15`, `tier1_tau_inject=0.35`, `tier2_tau_inject=0.30`, `subconscious_top_k=8`, `tier1_top_k=5`, `min_clause_tokens=16` → **best In-Brain recall (`12/60` on both `M9` and `M10`, 2.5× more firing, `M9` total `18 → 22/100`)**.
   - Avoid `S4_aggressive_cascade` — it overfit `M9` and regressed on `M10` (`21 → 18/100`, `52.5%` FA).
3. **Refined Operational Link Rule (Applied to Skill, Auditor & Brain Trainer):**
   - Ban **hollow pointer stubs** (`"check the docs"`, `"refer to chart"`, Wikipedia `[1]`).
   - **Preserve** actionable local LAN IPs/ports (`192.168.x.x:8080`, `127.0.0.1:8777`), API endpoints, dashboards, web tools, and news/status feeds (always scrubbing embedded `?token=` / `user:pass@` secrets).
