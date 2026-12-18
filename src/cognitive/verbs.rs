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

pub fn is_valid_op(op: &str) -> bool {
    matches!(
        op,
        "recall" | "walk" | "lineage" | "tensions" | "bridge" | "scratchpad"
    )
}

pub fn parse_verb_tag(text: &str) -> Option<VerbCall> {
    let last = brain_tag_regex().captures_iter(text).last()?;
    let raw_tag = last.get(0)?.as_str().to_string();
    let attr_blob = last.get(1)?.as_str();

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

    let op = attrs.remove("op")?.to_ascii_lowercase();
    if !is_valid_op(&op) {
        return None;
    }

    Some(VerbCall { op, attrs, raw_tag })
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
