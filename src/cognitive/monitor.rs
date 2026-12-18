use crate::cognitive::models::WorkingMemory;
use crate::config::MonitorConfig;
use regex::Regex;
use std::sync::OnceLock;

fn delimiter_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[.?!\n;:]\s*$").expect("valid delimiter regex"))
}

fn open_suppress_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)<(intuition|mem|brain|differential)\b").expect("valid open tag regex")
    })
}

fn open_mimicry_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)<(intuition|mem|differential)\b").expect("valid open mimicry tag regex")
    })
}

fn orphan_close_suppress_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)</(?:intuition|mem|brain|differential)\s*>")
            .expect("valid orphan close regex")
    })
}

fn orphan_close_mimicry_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)</(?:intuition|mem|differential)\s*>")
            .expect("valid orphan close mimicry regex")
    })
}

fn open_intuition_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)<intuition\b").expect("valid open intuition regex"))
}

fn open_mem_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)<mem\b").expect("valid open mem regex"))
}

fn open_differential_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)<differential\b").expect("valid open differential regex"))
}

fn close_intuition_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)</intuition\s*>").expect("valid close intuition regex"))
}

fn close_mem_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)</mem\s*>").expect("valid close mem regex"))
}

fn close_differential_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)</differential\s*>").expect("valid close differential regex")
    })
}

fn partial_open_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)</?(?:i(?:n(?:t(?:u(?:i(?:t(?:i(?:o(?:n\s*)?)?)?)?)?)?)?)?|m(?:e(?:m\s*)?)?|b(?:r(?:a(?:i(?:n\s*)?)?)?)?|d(?:i(?:f(?:f(?:e(?:r(?:e(?:n(?:t(?:i(?:a(?:l\s*)?)?)?)?)?)?)?)?)?)?)?)?$",
        )
        .expect("valid partial tag regex")
    })
}

fn partial_mimicry_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)</?(?:i(?:n(?:t(?:u(?:i(?:t(?:i(?:o(?:n\s*)?)?)?)?)?)?)?)?|m(?:e(?:m\s*)?)?|d(?:i(?:f(?:f(?:e(?:r(?:e(?:n(?:t(?:i(?:a(?:l\s*)?)?)?)?)?)?)?)?)?)?)?)?$",
        )
        .expect("valid partial mimicry regex")
    })
}

pub fn estimate_tokens(text: &str) -> usize {
    text.split_whitespace().count().max(1)
}

pub fn ends_at_safe_boundary(text: &str) -> bool {
    let Some(last) = text.chars().last() else {
        return true;
    };
    last.is_whitespace() || matches!(last, '.' | '?' | '!' | ';' | ':' | ',' | '\n' | ')' | ']')
}

pub fn is_boilerplate_clause(clause: &str) -> bool {
    let low = clause.trim().to_ascii_lowercase();
    ["let me think", "let's think", "okay, let's see", "hmm,"]
        .iter()
        .any(|bp| low == *bp || (low.starts_with(bp) && low.len() < 28))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuppressTag {
    Intuition,
    Mem,
    Brain,
    Differential,
}

pub struct StreamXmlStripper {
    suppress_tag: Option<SuppressTag>,
    suppress_depth: usize,
    in_open_tag_head: bool,
    pending_open: String,
    strip_brain: bool,
}

impl Default for StreamXmlStripper {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamXmlStripper {
    pub fn new() -> Self {
        Self {
            suppress_tag: None,
            suppress_depth: 0,
            in_open_tag_head: false,
            pending_open: String::new(),
            strip_brain: true,
        }
    }

    pub fn mimicry_only() -> Self {
        Self {
            suppress_tag: None,
            suppress_depth: 0,
            in_open_tag_head: false,
            pending_open: String::new(),
            strip_brain: false,
        }
    }

    pub fn is_suppressing(&self) -> bool {
        self.suppress_tag.is_some()
    }

    pub fn reset(&mut self) {
        self.suppress_tag = None;
        self.suppress_depth = 0;
        self.in_open_tag_head = false;
        self.pending_open.clear();
    }

    pub fn flush(&mut self) -> String {
        if self.suppress_tag.is_some() {
            self.suppress_tag = None;
            self.suppress_depth = 0;
            self.in_open_tag_head = false;
            self.pending_open.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending_open)
    }

    pub fn push(&mut self, chunk: &str) -> String {
        let mut text = std::mem::take(&mut self.pending_open);
        text.push_str(chunk);
        let mut kept = String::new();
        let open_re = if self.strip_brain {
            open_suppress_regex()
        } else {
            open_mimicry_regex()
        };
        let orphan_close_re = if self.strip_brain {
            orphan_close_suppress_regex()
        } else {
            orphan_close_mimicry_regex()
        };
        let partial_re = if self.strip_brain {
            partial_open_regex()
        } else {
            partial_mimicry_regex()
        };

        while !text.is_empty() {
            if let Some(tag) = self.suppress_tag {
                if self.in_open_tag_head {
                    if let Some(gt) = text.find('>') {
                        let is_self_closing = text[..gt].trim_end().ends_with('/');
                        self.in_open_tag_head = false;
                        text = text[gt + 1..].to_string();
                        if is_self_closing || tag == SuppressTag::Brain {
                            self.suppress_depth = self.suppress_depth.saturating_sub(1);
                            if self.suppress_depth == 0 {
                                self.suppress_tag = None;
                            }
                        }
                        continue;
                    }
                    self.pending_open = tail_chars(&text, 2);
                    break;
                }

                let (nested_open_re, close_re) = match tag {
                    SuppressTag::Intuition => (open_intuition_regex(), close_intuition_regex()),
                    SuppressTag::Mem => (open_mem_regex(), close_mem_regex()),
                    SuppressTag::Differential => {
                        (open_differential_regex(), close_differential_regex())
                    }
                    SuppressTag::Brain => {
                        self.suppress_depth = 0;
                        self.suppress_tag = None;
                        continue;
                    }
                };

                let m_nested = nested_open_re.find(&text);
                let m_close = close_re.find(&text);
                match (m_nested, m_close) {
                    (Some(mo), Some(mc)) if mo.start() < mc.start() => {
                        self.suppress_depth += 1;
                        self.in_open_tag_head = true;
                        text = text[mo.end()..].to_string();
                        continue;
                    }
                    (_, Some(mc)) => {
                        self.suppress_depth = self.suppress_depth.saturating_sub(1);
                        if self.suppress_depth == 0 {
                            self.suppress_tag = None;
                        }
                        text = text[mc.end()..].to_string();
                        continue;
                    }
                    (Some(mo), None) => {
                        self.suppress_depth += 1;
                        self.in_open_tag_head = true;
                        text = text[mo.end()..].to_string();
                        continue;
                    }
                    (None, None) => {
                        self.pending_open = tail_chars(&text, 18);
                        break;
                    }
                }
            }

            let m_open = open_re.captures(&text);
            let m_orphan = orphan_close_re.find(&text);
            let open_start = m_open
                .as_ref()
                .and_then(|c| c.get(0))
                .map(|m| m.start());
            let orphan_start = m_orphan.map(|m| m.start());

            match (open_start, orphan_start) {
                (Some(os), Some(cs)) if cs < os => {
                    let mc = m_orphan.expect("orphan match");
                    kept.push_str(&text[..mc.start()]);
                    text = text[mc.end()..].to_string();
                    continue;
                }
                (None, Some(cs)) => {
                    let _ = cs;
                    let mc = m_orphan.expect("orphan match");
                    kept.push_str(&text[..mc.start()]);
                    text = text[mc.end()..].to_string();
                    continue;
                }
                (Some(_), _) => {
                    let caps = m_open.expect("open match");
                    let full = caps.get(0).expect("group 0 exists");
                    let tag_name = caps
                        .get(1)
                        .map(|m| m.as_str().to_ascii_lowercase())
                        .unwrap_or_default();
                    kept.push_str(&text[..full.start()]);
                    self.suppress_tag = match tag_name.as_str() {
                        "intuition" => Some(SuppressTag::Intuition),
                        "mem" => Some(SuppressTag::Mem),
                        "differential" => Some(SuppressTag::Differential),
                        _ => Some(SuppressTag::Brain),
                    };
                    self.suppress_depth = 1;
                    self.in_open_tag_head = true;
                    text = text[full.end()..].to_string();
                    continue;
                }
                (None, None) => {
                    if let Some(m_partial) = partial_re.find(&text) {
                        kept.push_str(&text[..m_partial.start()]);
                        self.pending_open = m_partial.as_str().to_string();
                    } else {
                        kept.push_str(&text);
                    }
                    break;
                }
            }
        }

        kept
    }
}

pub struct SubconsciousMonitor {
    config: MonitorConfig,
    buffer: String,
    stripper: StreamXmlStripper,
}

impl SubconsciousMonitor {
    pub fn new(config: MonitorConfig) -> Self {
        Self {
            config,
            buffer: String::new(),
            stripper: StreamXmlStripper::new(),
        }
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
        self.stripper.reset();
    }

    pub fn push_chunk(&mut self, chunk: &str) -> Option<String> {
        let clean = self.stripper.push(chunk);
        if clean.is_empty() {
            return None;
        }
        self.buffer.push_str(&clean);
        let stripped = self.buffer.trim();
        if stripped.is_empty() {
            return None;
        }
        let tok_count = estimate_tokens(stripped);
        let sentence_hit =
            tok_count >= self.config.min_clause_tokens && delimiter_regex().is_match(stripped);
        let safe_window_hit =
            tok_count >= self.config.max_window_tokens && ends_at_safe_boundary(&self.buffer);
        let hard_window_hit = tok_count >= self.config.max_window_tokens + 12;

        if sentence_hit || safe_window_hit || hard_window_hit {
            let flushed = stripped.to_string();
            self.buffer.clear();
            return Some(flushed);
        }
        None
    }

    pub fn build_grounded_query(&self, clause: &str, wm: &WorkingMemory) -> String {
        let anchors: Vec<&str> = wm
            .entity_anchors
            .iter()
            .take(self.config.max_entity_anchors)
            .map(String::as_str)
            .collect();
        if anchors.is_empty() {
            clause.trim().to_string()
        } else {
            format!("{} [ctx: {}]", clause.trim(), anchors.join(", "))
        }
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        chars[chars.len() - max_chars..].iter().collect()
    }
}
