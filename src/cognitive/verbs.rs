use crate::cognitive::models::{MemoryItem, VerbCall};
use regex::Regex;
use std::collections::BTreeMap;
use std::sync::OnceLock;

fn brain_tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<brain\s+([^>]*?)/?>").expect("valid brain tag regex"))
}

fn attr_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`/]+))"#)
            .expect("valid attr regex")
    })
}

fn bracket_verb_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?i)\[\s*(?P<op>walk|lineage)\s+#?(?P<id>\d+)(?:\s+(?P<rest>[^\]]*?))?\s*\]|\[\s*(?P<qop>recall|tensions|bridge|deduce|compile|check_model|dream)\s+(?:"(?P<dq>[^"\n]{1,200})"|'(?P<sq>[^'\n]{1,200})')\s*\]"#,
        )
        .expect("valid bracket verb regex")
    })
}

fn inline_hints_strip_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)\([^()\n]{0,180}(?:via |related notes:\s*)\[walk #\d+\][^()\n]{0,40}(?:\)|$)|\((?:linked fix|root cause|caveat|conflicting rule|updated rule|related playbook|linked note|optional linked note):\s*"[^"\n]{0,120}"\s*[—–-]\s*(?:emit\s+)?\[walk #\d+\][^()\n]{0,40}(?:\)|$)|\(Recalling from memory — (?:.*?)(?:\)|$)"#,
        )
        .expect("valid inline hints regex")
    })
}

fn section_label_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(TRIGGER|FAILURE|FIX|VERIFY|CAUSE|SYMPTOM|RULE|CHECK|LESSON|SOLUTION)\s*:\s*",
        )
        .expect("valid section label regex")
    })
}

fn is_valid_query(q: &str) -> bool {
    let cleaned = q.trim();
    if cleaned.len() < 3 {
        return false;
    }
    let low = cleaned.to_ascii_lowercase();
    let trimmed = low.trim_matches(|c| c == '.' || c == ' ');
    if trimmed.len() < 3 {
        return false;
    }
    !matches!(
        trimmed,
        "query" | "topic" | "search" | "concept" | "text" | "term" | "..." | "your query" | "your topic" | "id"
    )
}

fn negated_verb_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:do\s+not|don't|dont|cannot|can't|cant|will\s+not|won't|wont|would\s+not|wouldn't|should\s+not|shouldn't|need\s+not|no\s+need(?:\s+to)?|never|avoid|skip|skipping|ignore|ignoring|without|not)(?:\s+(?:to\s+)?(?:emit|emitting|call|calling|use|using|run|running|trigger|triggering|invoke|invoking|include|including|write|writing|output|outputting|send|sending))?\s*$",
        )
        .expect("valid negated verb prefix regex")
    })
}

fn deliberative_verb_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:should\s+i|do\s+i(?:\s+need\s+to)?|need\s+i|whether\s+(?:i\s+should|to)|if\s+i\s+should|wondering\s+(?:if|whether)\s+to)(?:\s+(?:even\s+|really\s+|perhaps\s+|also\s+)?(?:emit|call|use|run|trigger|invoke|include|write))?\s*$",
        )
        .expect("valid deliberative verb prefix regex")
    })
}

fn hint_echo_dash_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)[—–-]\s*emit\s*$").expect("valid hint echo prefix regex"))
}

fn is_negated_or_deliberative_verb_context(
    text: &str,
    match_start: usize,
    match_end: usize,
) -> bool {
    let prefix_full = &text[..match_start];
    let mut clause_start = 0usize;
    for (idx, ch) in prefix_full.char_indices() {
        if matches!(ch, '\n' | '.' | ';' | '!' | '?') {
            clause_start = idx + ch.len_utf8();
        }
    }
    let clause = &prefix_full[clause_start..];
    let char_count = clause.chars().count();
    let local_prefix = if char_count > 80 {
        let skip_chars = char_count - 80;
        let byte_off = clause
            .char_indices()
            .nth(skip_chars)
            .map(|(i, _)| i)
            .unwrap_or(0);
        &clause[byte_off..]
    } else {
        clause
    };
    let trimmed_prefix = local_prefix.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '`' | '\'' | '"' | ':')
    });
    if negated_verb_prefix_regex().is_match(trimmed_prefix)
        || deliberative_verb_prefix_regex().is_match(trimmed_prefix)
        || hint_echo_dash_prefix_regex().is_match(trimmed_prefix)
    {
        return true;
    }

    let after = text[match_end..].trim_start_matches(['`', '"', '\'', ' ']);
    after.starts_with('?') || after.to_ascii_lowercase().starts_with("only if relevant")
}

pub fn strip_injected_memory_hints(text: &str) -> String {
    inline_hints_strip_regex().replace_all(text, " ").into_owned()
}

pub fn find_latest_inline_verb(text: &str) -> Option<(usize, usize, String)> {
    let cleaned = strip_injected_memory_hints(text);
    let mut best: Option<(usize, usize, String)> = None;
    for m in brain_tag_regex().find_iter(&cleaned) {
        if (m.as_str().ends_with("/>") || m.as_str().ends_with('>'))
            && !is_negated_or_deliberative_verb_context(&cleaned, m.start(), m.end())
        {
            best = Some((m.start(), m.end(), m.as_str().to_string()));
        }
    }
    for cap in bracket_verb_regex().captures_iter(&cleaned) {
        let Some(full) = cap.get(0) else { continue };
        if is_negated_or_deliberative_verb_context(&cleaned, full.start(), full.end()) {
            continue;
        }
        if best.as_ref().map(|b| full.end() >= b.1).unwrap_or(true) {
            if parse_verb_tag(full.as_str()).is_some() {
                best = Some((full.start(), full.end(), full.as_str().to_string()));
            }
        }
    }
    best
}

pub fn is_valid_op(op: &str) -> bool {
    matches!(
        op,
        "recall"
            | "walk"
            | "lineage"
            | "tensions"
            | "bridge"
            | "scratchpad"
            | "deduce"
            | "compile"
            | "check_model"
            | "dream"
    )
}

pub fn parse_verb_tag(text: &str) -> Option<VerbCall> {
    let mut candidates: Vec<(usize, VerbCall)> = Vec::new();
    for cap_full in brain_tag_regex().captures_iter(text) {
        let raw_match = cap_full.get(0)?;
        let raw_tag = raw_match.as_str().to_string();
        let attr_blob = cap_full.get(1)?.as_str();
        let mut attrs: BTreeMap<String, String> = BTreeMap::new();
        for cap in attr_regex().captures_iter(attr_blob) {
            let key = cap.get(1)?.as_str().to_ascii_lowercase();
            let val = cap
                .get(2)
                .or_else(|| cap.get(3))
                .or_else(|| cap.get(4))
                .map(|m| m.as_str().trim().to_string())
                .unwrap_or_default();
            attrs.insert(key, val);
        }
        if let Some(op) = attrs.remove("op").map(|s| s.to_ascii_lowercase()) {
            if is_valid_op(&op) {
                candidates.push((raw_match.start(), VerbCall { op, attrs, raw_tag }));
            }
        }
    }
    for cap in bracket_verb_regex().captures_iter(text) {
        let full = cap.get(0)?;
        if let Some(op_m) = cap.name("op") {
            let op = op_m.as_str().to_ascii_lowercase();
            let id = cap.name("id")?.as_str().to_string();
            let mut attrs = BTreeMap::new();
            attrs.insert("id".to_string(), id);
            if let Some(rest) = cap.name("rest") {
                for acap in attr_regex().captures_iter(rest.as_str()) {
                    let k = acap.get(1)?.as_str().to_ascii_lowercase();
                    let v = acap
                        .get(2)
                        .or_else(|| acap.get(3))
                        .or_else(|| acap.get(4))
                        .map(|m| m.as_str().trim().to_string())
                        .unwrap_or_default();
                    if matches!(k.as_str(), "rels" | "hops") && !v.is_empty() {
                        attrs.insert(k, v);
                    }
                }
            }
            candidates.push((
                full.start(),
                VerbCall {
                    op,
                    attrs,
                    raw_tag: full.as_str().to_string(),
                },
            ));
        } else if let Some(qop_m) = cap.name("qop") {
            let op = qop_m.as_str().to_ascii_lowercase();
            let q = cap
                .name("dq")
                .or_else(|| cap.name("sq"))
                .map(|m| m.as_str().trim().to_string())
                .unwrap_or_default();
            if is_valid_query(&q) {
                let key = match op.as_str() {
                    "recall" | "deduce" | "compile" | "check_model" | "dream" => "query",
                    "tensions" => "topic",
                    _ => "concept",
                };
                let mut attrs = BTreeMap::new();
                attrs.insert(key.to_string(), q);
                candidates.push((
                    full.start(),
                    VerbCall {
                        op,
                        attrs,
                        raw_tag: full.as_str().to_string(),
                    },
                ));
            }
        }
    }
    candidates.sort_by_key(|(pos, _)| *pos);
    candidates.into_iter().last().map(|(_, v)| v)
}

fn trim_cleanly(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let window: String = text.chars().take(max_chars).collect();
    let cut = [
        window.rfind(". "),
        window.rfind("; "),
        window.rfind('\n'),
    ]
    .into_iter()
    .flatten()
    .max()
    .filter(|idx| *idx >= window.len() / 2)
    .or_else(|| window.rfind(' '));

    match cut {
        Some(idx) if idx > 0 => window[..=idx].trim_end().to_string(),
        _ => window.trim_end().to_string(),
    }
}

pub fn format_mem_block(
    op: &str,
    items: &[MemoryItem],
    note: &str,
    max_tokens: usize,
) -> String {
    let max_chars = (max_tokens * 4).max(160);
    if items.is_empty() && note.is_empty() {
        return format!("<mem op=\"{op}\" status=\"empty\" />");
    }

    let mut lines = vec![format!("<mem op=\"{op}\">")];
    if !note.is_empty() {
        lines.push(format!("  note: {note}"));
    }
    let per_item_budget = (max_chars.saturating_sub(64) / items.len().max(1)).max(180);

    for item in items {
        let validity = if item.valid_from.is_some() || item.valid_until.is_some() {
            format!(
                " (valid {}..{})",
                item.valid_from.as_deref().unwrap_or("*"),
                item.valid_until.as_deref().unwrap_or("now")
            )
        } else {
            String::new()
        };
        let entry = format!(
            "  - #{} [{}/{}] {}{} {}: {}",
            item.id,
            item.brain,
            item.region,
            item.epistemic_badge(),
            validity,
            item.title,
            item.content
        );
        lines.push(trim_cleanly(&entry, per_item_budget));
    }
    lines.push("</mem>".to_string());

    let joined = lines.join("\n");
    if joined.chars().count() <= max_chars {
        return joined;
    }

    let keep = max_chars.saturating_sub(12);
    let clean = trim_cleanly(&joined, keep);
    format!("{clean}\n</mem>")
}

pub fn format_intuition_block(item: &MemoryItem, max_tokens: usize) -> String {
    format_intuition_block_with_verbs(item, max_tokens, true)
}

pub fn format_intuition_block_with_verbs(
    item: &MemoryItem,
    max_tokens: usize,
    enable_verbs: bool,
) -> String {
    let max_chars = max_tokens * 4;
    let body = format!("{} — {}", item.title, item.content)
        .trim()
        .to_string();
    let prefix = format!(
        "<intuition id=\"{}\" brain=\"{}\" region=\"{}\" badge=\"{}\">",
        item.id,
        item.brain,
        item.region,
        item.epistemic_badge()
    );
    let suffix = "</intuition>";
    let expand_hint = if enable_verbs {
        format!(
            " [... truncated; use conscious walk on id={} or recall for full record]",
            item.id
        )
    } else {
        " [... truncated]".to_string()
    };
    let avail = max_chars
        .saturating_sub(prefix.len() + suffix.len())
        .max(80);
    if body.chars().count() <= avail {
        return format!("{prefix}{body}{suffix}");
    }

    let cut_budget = avail.saturating_sub(expand_hint.len()).max(60);
    let trimmed = trim_cleanly(&body, cut_budget);
    format!("{prefix}{trimmed}{expand_hint}{suffix}")
}

fn clean_single_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn to_conversational_prose(title: &str, content: &str, max_chars: usize) -> String {
    let clean_title = clean_single_line(title)
        .trim_end_matches(|c: char| matches!(c, ' ' | '.' | ';' | ',' | ':'))
        .to_string();
    let clean_body = clean_single_line(content);
    let matches: Vec<_> = section_label_regex().find_iter(&clean_body).collect();
    let mut prose = if !matches.is_empty() {
        let mut sections: BTreeMap<String, String> = BTreeMap::new();
        for (i, m) in matches.iter().enumerate() {
            let key = m
                .as_str()
                .trim_end_matches(|c: char| c == ':' || c.is_whitespace())
                .to_ascii_uppercase();
            let end = matches
                .get(i + 1)
                .map(|nm| nm.start())
                .unwrap_or(clean_body.len());
            let val = clean_body[m.end()..end]
                .trim_matches(|c: char| matches!(c, ' ' | '.' | ';' | ',' | ':'))
                .to_string();
            if !val.is_empty() {
                sections.insert(key, val);
            }
        }
        let mut parts = Vec::new();
        if !clean_title.is_empty() {
            parts.push(format!("{clean_title}."));
        }
        if let Some(fix) = sections
            .get("FIX")
            .or_else(|| sections.get("SOLUTION"))
            .or_else(|| sections.get("RULE"))
        {
            parts.push(format!("{fix}."));
        } else if let Some(fail) = sections.get("FAILURE").or_else(|| sections.get("SYMPTOM")) {
            parts.push(format!("{fail}."));
        }
        if let Some(ver) = sections.get("VERIFY").or_else(|| sections.get("CHECK")) {
            let cand = format!("{} Quick check: {ver}.", parts.join(" "));
            if cand.chars().count() <= max_chars {
                parts.push(format!("Quick check: {ver}."));
            }
        }
        parts.join(" ")
    } else {
        let plain = section_label_regex().replace_all(&clean_body, "").trim().to_string();
        if !clean_title.is_empty()
            && !plain.is_empty()
            && !plain
                .to_ascii_lowercase()
                .starts_with(&clean_title.to_ascii_lowercase().chars().take(24).collect::<String>())
        {
            format!("{clean_title}. {plain}")
        } else if !plain.is_empty() {
            plain
        } else {
            clean_title
        }
    };
    prose = section_label_regex().replace_all(&prose, "").into_owned();
    prose = clean_single_line(&prose)
        .trim_end_matches(|c: char| c == '.' || c == ' ')
        .to_string();
    trim_cleanly(&prose, max_chars)
}

fn format_linked_suffix(item_id: i64, linked_hint: Option<(&str, &str)>, cue_mode: &str) -> String {
    let Some((label, nb_title)) = linked_hint else {
        return String::new();
    };
    let mut clean_nb = clean_single_line(nb_title)
        .replace('"', "'")
        .trim_matches(|c: char| matches!(c, ' ' | '.' | ';' | ',' | ':'))
        .to_string();
    if clean_nb.chars().count() > 80 {
        clean_nb = format!(
            "{}...",
            clean_nb
                .chars()
                .take(77)
                .collect::<String>()
                .trim_end_matches(|c: char| matches!(c, ' ' | ',' | ';' | ':'))
        );
    }
    if clean_nb.is_empty() {
        return String::new();
    }
    if cue_mode.trim().eq_ignore_ascii_case("universal_gated") {
        format!(" (optional linked note: \"{clean_nb}\" — emit [walk #{item_id}] only if relevant).")
    } else {
        format!(" ({label}: \"{clean_nb}\" — [walk #{item_id}]).")
    }
}

pub fn format_intuition_inner_voice(
    item: &MemoryItem,
    max_tokens: usize,
    cue_mode: &str,
    linked_hint: Option<(&str, &str)>,
    conversational: bool,
) -> String {
    let max_chars = (max_tokens * 4).max(140);
    let region = item.region.to_ascii_lowercase();
    let idx = item.id.unsigned_abs() as usize;

    if conversational {
        let leads: &[&str] = match region.as_str() {
            "amygdala" => &[
                "Careful — I ran into a similar trap before: ",
                "Hold on, there is a known failure mode here: ",
                "Quick caution from prior experience: ",
                "Pause and double-check this gotcha: ",
                "Wait — watch out for this pitfall: ",
                "One subtle trap to guard against: ",
            ],
            "pfc" => &[
                "Keep this rule in mind: ",
                "Hold on, there is a constraint to follow here: ",
                "Remember this invariant before proceeding: ",
                "Wait — I should respect this rule: ",
            ],
            "basal_ganglia" | "neocortex" => &[
                "This reminds me of a reliable approach: ",
                "Hold on, a useful pattern comes to mind: ",
                "From prior experience, this works well: ",
                "Wait — a known workflow applies here: ",
            ],
            _ => &[
                "Quick note from prior work: ",
                "Something useful from earlier experience: ",
                "Hold on, I remember something relevant: ",
                "Wait — a relevant note comes to mind: ",
            ],
        };
        let lead = leads[idx % leads.len()];
        let suffix = format_linked_suffix(item.id, linked_hint, cue_mode);
        let avail = max_chars
            .saturating_sub(lead.len() + suffix.len() + 1)
            .max(80);
        let prose = to_conversational_prose(&item.title, &item.content, avail);
        return format!("{lead}{prose}.{suffix}");
    }

    let raw_lead = match region.as_str() {
        "amygdala" => format!("Wait — watch out for this pitfall (#{}): ", item.id),
        "pfc" => format!("Keep this invariant in mind (#{}): ", item.id),
        "basal_ganglia" | "neocortex" => format!("Hold on, I recall a reliable approach here (#{}): ", item.id),
        _ => format!("Quick note from prior work (#{}): ", item.id),
    };
    let body = clean_single_line(&format!("{} — {}", item.title, item.content));
    let suffix = if linked_hint.is_some() {
        format_linked_suffix(item.id, linked_hint, cue_mode)
    } else {
        String::new()
    };
    let avail = max_chars
        .saturating_sub(raw_lead.len() + suffix.len() + 1)
        .max(60);
    let trimmed = trim_cleanly(&body, avail).trim_end_matches(['.', ' ']).to_string();
    format!("{raw_lead}{trimmed}.{suffix}")
}

pub fn format_distilled_inner_voice(
    whisper: &str,
    item_id: i64,
    linked_hint: Option<(&str, &str)>,
    cue_mode: &str,
) -> String {
    let mut body = clean_single_line(whisper);
    if !body.is_empty() && !matches!(body.chars().last(), Some('.' | '!' | '?')) {
        body.push('.');
    }
    let suffix = format_linked_suffix(item_id, linked_hint, cue_mode);
    format!("{body}{suffix}")
}

pub fn format_mem_inner_voice(op: &str, items: &[MemoryItem], note: &str, max_tokens: usize) -> String {
    if op == "dedup" {
        return "(I already pulled that memory earlier — skipping duplicate lookup.)".to_string();
    }
    if op == "scratchpad" {
        return format!("(Noted in working scratchpad: {note}.)");
    }
    if items.is_empty() {
        let topic = if note.is_empty() { op } else { note };
        return format!("(Checked memory for {topic}, nothing additional came up.)");
    }
    let budget = (max_tokens * 4).max(1200);
    let header_topic = if note.is_empty() { op } else { note };
    let mut lines = vec![format!("(Recalling from memory — {header_topic}:")];
    let mut used = 0usize;
    for (idx, it) in items.iter().enumerate() {
        let mut line = format!(
            "- #{} [{}]: {} — {}",
            it.id,
            it.region,
            clean_single_line(&it.title),
            clean_single_line(&it.content)
        );
        if op == "walk" && idx == 0 {
            lines.push(line);
            continue;
        }
        if line.chars().count() > 1200 {
            line = format!("{}...", line.chars().take(1197).collect::<String>().trim_end());
        }
        if used + line.len() + 1 > budget {
            if idx == 0 {
                let avail = budget.saturating_sub(5).max(40);
                lines.push(format!(
                    "{}...",
                    line.chars().take(avail).collect::<String>().trim_end()
                ));
            }
            break;
        }
        used += line.len() + 1;
        lines.push(line);
    }
    format!("{})", lines.join("\n"))
}
