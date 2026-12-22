# Locira Brain Builder — Memory Schemas & Distillation Templates

Copy-paste templates designed for **100% offline, self-contained retention** and clean compatibility with Callosa v2.1 Neural Thalamus.

## 1. Anti-Pointer System Instruction (Include in Every Prompt)

```text
STRICT OFFLINE SELF-CONTAINMENT RULE:
This brain MUST work 100% offline with zero internet access.
NEVER tell the reader to "check the docs", "refer to a chart/table/band plan",
"consult a manual", "look up", or cite URLs.
NEVER store rote MCQ option letters (A/B/C/D).
ALWAYS embed the actual concrete numbers, formulas, constants, frequency ranges,
drug mechanisms, thresholds, edge cases, and step-by-step derivations directly.
```

## 2. Two-Tier Callosa-Native Pack Prompt (Hook → Deep Reference)

```text
Create ONE Callosa-native paired offline memory pack from the source below.

1) HOOK (50–90 words):
   - Title: <= 10 words packed with exact domain keywords, acronyms, symbols, and units.
   - Prose: Natural, crisp first-principles prose. ZERO "TRIGGER:/FAILURE:/FIX:/VERIFY:" labels or "#ID" refs.
   - Sentence 1: State the exact rule, formula, constant, or numeric threshold directly.
   - Sentence 2: State the subtle misconception or mistake to avoid.

2) DEEP_REF (200–350 words):
   - Complete self-contained offline reference card with full equations, quantitative tables/ranges,
     step-by-step derivation, boundary conditions, and contrasting edge cases.

Return valid JSON only:
{
  "hook": {
    "brain_region": "amygdala",
    "kind": "warning",
    "title": "<=10 lexical-anchor words",
    "content": "<50-90 words natural prose with exact literals in sentence 1>",
    "tags": ["domain", "hook", "subtopic"]
  },
  "ref": {
    "brain_region": "pfc",
    "kind": "rule",
    "title": "<specific deep reference title>",
    "content": "<200-350 words complete offline reference>",
    "tags": ["domain", "deep_ref", "subtopic"]
  }
}
```

Link `hook.id -> ref.id` using `rel = "supports"`.

## 3. Error-Driven Blind-Spot Remediation Prompt

```text
The student model got this practice problem WRONG. Extract 1 to 2 GENERALIZABLE,
instance-stripped, 100% self-contained memories (100–200 words each) covering:
1. The exact missing concept, formula, constant, or rule.
2. Why the student's intuitive mistake fails.
3. A concrete 1-line verification check or boundary condition.

Do NOT copy the problem verbatim or mention option letters (A/B/C/D).

PRACTICE TOPIC: {question}
STUDENT MISTAKE: {student_wrong_reasoning}
REFERENCE: {reference_explanation}

Return valid JSON only:
{
  "memories": [
    {
      "brain_region": "amygdala" | "pfc" | "basal_ganglia",
      "kind": "warning" | "rule" | "playbook",
      "title": "<short anchor-rich title>",
      "content": "<100-200 word offline self-contained remediation>",
      "tags": ["domain", "error_driven", "subtopic"]
    }
  ]
}
```

## 4. `meta:genesis` Provenance Memory Schema

Store exactly **one** provenance record in `neocortex` so Callosa suppresses it from subconscious interrupts while keeping it recallable consciously:

```json
{
  "brain_region": "neocortex",
  "kind": "fact",
  "title": "Brain Genesis & Build Recipe (meta:genesis): <brain_id>",
  "tags": ["meta:genesis", "provenance", "brain_build_recipe", "recreate_brain", "<brain_id>"],
  "content": "[PROVENANCE ONLY — NON-OPERATIONAL] Brain: <brain_id> | Model: <model> | Method: <method> | Sources: <sources> | Holdout Split: <split_info> | Stats: items=<n>, edges=<e>, avg_words=<w>, pointer_rate=<p>, leaks=0 | Built: <utc_timestamp>."
}
```
