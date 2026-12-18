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

pub fn build_conditioning_block(
    enable_subconscious: bool,
    enable_verbs: bool,
    wm_json: &str,
) -> String {
    let mut sections: Vec<String> = Vec::new();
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
