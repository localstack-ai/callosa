use serde_json::Value;

pub const STREAM_CONDITIONING_BASE: &str = r#"You are reasoning inside a <think>...</think> workspace connected to Locira cognitive memory via Callosa.
- Mid-thought <intuition badge="..." id="...">...</intuition> blocks may appear automatically when subconscious memory detects a high-salience warning, verified formula, or rule. Do NOT close </think> early when <intuition> appears; weigh its epistemic badge ([amygdala], [graduated 3/3] > [candidate 1/3]) and continue reasoning.
- NEVER generate <intuition>, <mem>, or <differential> tags yourself — those blocks are injected exclusively by the runtime.
- RECONCILIATION RULE: If an <intuition> block contradicts a step, formula, or command you just wrote, stop, verify line-by-line, and reconcile before continuing.
- Always close </think> explicitly before writing your final response."#;

pub const EXPAND_INTUITION_HINT: &str = r#"- EXPANDING INTUITIONS: If truncated, emit <brain op="walk" id="..." /> or <brain op="recall" query="..." /> mid-<think> to inspect the full record."#;

pub const CONSCIOUS_VERBS_GUIDE: &str = r#"You may query memory mid-<think> using self-closing XML verbs:
- <brain op="recall" query="..." regions="amygdala,basal_ganglia" brains="core" />
- <brain op="walk" id="412" rels="caused_by,fixes,supports" hops="2" />
- <brain op="lineage" id="415" />
- <brain op="tensions" topic="..." />
- <brain op="bridge" brains="brain_a,brain_b" concept="..." />
- <brain op="scratchpad" action="set" key="..." value="..." />"#;

pub const INNER_VOICE_STANDARD_HEADER: &str = r#"Your internal reasoning has live access to your Locira memory graph via Callosa.
- Mid-thought, relevant past lessons may surface as natural first-person recollections tagged with `(#ID)`. Weigh each one briefly against the current task: if applicable, check your code, formula, or plan against it; if unrelated, dismiss it briefly and move on.
- CRITICAL RECONCILIATION RULE: If a surfaced memory states a formula, sign, parameter value, API trap, or rule that conflicts with what you just wrote, STOP immediately, re-check line by line, and reconcile the discrepancy before continuing.
- IN-THINKING GRAPH WALK: When a surfaced memory is directly relevant and truncated, or shows `(related notes: [walk #ID])` and you want the complete untruncated note plus its linked playbooks/warnings, emit `[walk #ID]` directly inside your thinking (e.g. `[walk #8271]`). Callosa pauses at `]` and injects the entire memory and its linked neighbors inline. You may also emit `[recall "topic"]` to search memory mid-thought. Never emit `[walk #ID]` for unrelated memories or repeat the same lookup twice.
- ANTI-ECHO RULE: NEVER fabricate or write your own `(#ID)` memory recollections, NEVER copy-paste an earlier memory's evaluation onto a new memory, NEVER copy raw recollections into your final answer, and NEVER discuss Callosa or the `[walk]` syntax in your reasoning."#;

pub const INNER_VOICE_CONVERSATIONAL_HEADER: &str = r#"During internal reasoning, relevant lessons from your prior experience may come to mind naturally as brief first-person notes.
- Weigh each note quickly against what you are doing right now: apply it if it fits, or move on without dwelling on it if unrelated.
- If a note contradicts a formula, command, or assumption you just wrote, pause and double-check carefully before continuing.
- When a note specifically names a linked playbook you want to inspect — for example `(linked fix: "..." — [walk #13152])` — you can emit `[walk #13152]` directly inside your thinking to pull that full playbook inline right away. Only walk when the titled note is directly relevant to your next step, and never repeat the same walk twice.
- Never imitate, copy, or fabricate recalled notes or structured labels in your reasoning or final answer."#;

pub const INNER_VOICE_UNIVERSAL_GATED_HEADER: &str = r#"During internal reasoning, short lessons from your prior experience may appear inline.
- Weigh each lesson quickly: apply it if relevant, ignore it if unrelated.
- When a surfaced note includes an optional linked note like (optional linked note: "<title>" — emit [walk #ID] only if relevant), FIRST check the quoted title: emit `[walk #ID]` inside your thinking ONLY IF that title directly provides a needed specification for your current task. If the title is from an unrelated topic or you already have everything needed, IGNORE the link and DO NOT emit `[walk #ID]`.
- Never echo raw TRIGGER:/FIX: labels or discuss this mechanism."#;

pub fn get_inner_voice_header(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().as_str() {
        "standard" => INNER_VOICE_STANDARD_HEADER,
        "conversational" => INNER_VOICE_CONVERSATIONAL_HEADER,
        _ => INNER_VOICE_UNIVERSAL_GATED_HEADER,
    }
}

pub fn build_conditioning_block(
    enable_subconscious: bool,
    enable_verbs: bool,
    wm_json: &str,
) -> String {
    build_conditioning_block_styled(enable_subconscious, enable_verbs, wm_json, "xml", "universal_gated")
}

pub fn build_conditioning_block_styled(
    enable_subconscious: bool,
    enable_verbs: bool,
    wm_json: &str,
    injection_style: &str,
    inner_voice_prompt_mode: &str,
) -> String {
    let mut sections: Vec<String> = Vec::new();
    if injection_style.eq_ignore_ascii_case("inner_voice") {
        if enable_subconscious || enable_verbs {
            sections.push(get_inner_voice_header(inner_voice_prompt_mode).to_string());
        }
    } else {
        if enable_subconscious {
            if enable_verbs {
                sections.push(format!("{STREAM_CONDITIONING_BASE}\n{EXPAND_INTUITION_HINT}"));
            } else {
                sections.push(STREAM_CONDITIONING_BASE.to_string());
            }
        }
        if enable_verbs {
            sections.push(CONSCIOUS_VERBS_GUIDE.to_string());
        }
    }
    if !wm_json.trim().is_empty() {
        sections.push(format!("<working_memory>\n{wm_json}\n</working_memory>"));
    }
    sections.join("\n\n")
}

pub fn inject_system_context(messages: &[Value], block: &str) -> Vec<Value> {
    let mut out = messages.to_vec();
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return out;
    }
    let wrapped = format!("<callosa_cognitive_layer>\n{trimmed}\n</callosa_cognitive_layer>");

    for msg in &mut out {
        let is_sys = msg
            .get("role")
            .and_then(Value::as_str)
            .map(|r| r == "system" || r == "developer")
            .unwrap_or(false);
        if !is_sys {
            continue;
        }
        if let Some(content) = msg.get_mut("content") {
            if let Some(s) = content.as_str() {
                let updated = if s.trim().is_empty() {
                    wrapped
                } else {
                    format!("{}\n\n{wrapped}", s.trim_end())
                };
                *content = Value::String(updated);
                return out;
            }
            if let Some(arr) = content.as_array_mut() {
                arr.push(serde_json::json!({
                    "type": "text",
                    "text": format!("\n\n{wrapped}")
                }));
                return out;
            }
        }
    }

    out.insert(
        0,
        serde_json::json!({
            "role": "system",
            "content": wrapped
        }),
    );
    out
}
