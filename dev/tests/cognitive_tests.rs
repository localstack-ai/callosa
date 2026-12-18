use callosa::cognitive::gate::MetacognitiveGate;
use callosa::cognitive::models::{extract_entities, Candidate, MemoryItem, WorkingMemory};
use callosa::cognitive::monitor::{
    ends_at_safe_boundary, is_boilerplate_clause, StreamXmlStripper, SubconsciousMonitor,
};
use callosa::cognitive::prompts::{build_conditioning_block, inject_system_context};
use callosa::cognitive::verbs::{
    format_intuition_block, format_intuition_block_with_verbs, format_mem_block, parse_verb_tag,
};
use callosa::config::{GateConfig, MonitorConfig};
use callosa::locira::parse_http_memory;
use serde_json::json;

fn make_item(id: i64, region: &str, title: &str, trust: f64, stage: &str) -> MemoryItem {
    MemoryItem {
        id,
        brain: "core".to_string(),
        region: region.to_string(),
        title: title.to_string(),
        content: format!("Details for {title}"),
        trust_score: trust,
        stage: stage.to_string(),
        supersedes_id: None,
        valid_from: None,
        valid_until: None,
        anchor_changed: false,
        tags: vec![],
    }
}

#[test]
fn gate_prevents_cross_region_masking_and_enforces_cooldown_and_budget() {
    let mut cfg = GateConfig::default();
    cfg.cooldown_tokens = 30;
    cfg.max_subconscious_interrupts = 2;
    let mut gate = MetacognitiveGate::new(cfg);
    let wm = WorkingMemory::from_prompt("Migrate users table dropping legacy_token", &["core".into()]);

    let hipp = Candidate::new(
        make_item(10, "hippocampus", "General Postgres history", 0.90, "graduated"),
        0.92,
    );
    let amyg = Candidate::new(
        make_item(412, "amygdala", "Never drop legacy_token during live reads", 0.95, "graduated"),
        0.72,
    );

    let dec1 = gate.evaluate(&[hipp, amyg], &wm, 50, 2.0);
    assert!(dec1.fire);
    assert_eq!(dec1.reason, "fired");
    assert_eq!(dec1.winner.as_ref().unwrap().item.id, 412);

    // Cooldown should block immediate second fire
    let next_cand = Candidate::new(
        make_item(501, "pfc", "Backward compatible N-1 pods", 0.95, "graduated"),
        0.90,
    );
    let dec2 = gate.evaluate(&[next_cand.clone()], &wm, 60, 1.5);
    assert!(!dec2.fire);
    assert_eq!(dec2.reason, "cooldown");

    // Past cooldown -> fires second interrupt
    let dec3 = gate.evaluate(&[next_cand], &wm, 100, 1.5);
    assert!(dec3.fire);

    // Budget exhausted -> blocks third interrupt
    let third = Candidate::new(
        make_item(601, "amygdala", "Unique critical guardrail", 0.99, "graduated"),
        0.95,
    );
    let dec4 = gate.evaluate(&[third], &wm, 200, 1.0);
    assert!(!dec4.fire);
    assert_eq!(dec4.reason, "budget");
}

#[test]
fn gate_dedup_and_conflict_override_and_threshold_scale() {
    let mut cfg = GateConfig::default();
    cfg.threshold_scale = 1.5; // stricter thresholds
    let mut gate = MetacognitiveGate::new(cfg);
    let mut wm = WorkingMemory::from_prompt("Audit webhook retry", &["core".into()]);

    let old_item = make_item(100, "neocortex", "Old retry delay 5s", 0.85, "graduated");
    wm.record_memory(&old_item, "upfront", 4);
    gate.mark_delivered(&old_item.brain, old_item.id, &old_item.title);

    // Demoted or quarantined items never fire
    let demoted = Candidate::new(
        make_item(101, "amygdala", "Demoted rule", 0.99, "demoted"),
        0.99,
    );
    let d_dem = gate.evaluate(&[demoted], &wm, 20, 1.0);
    assert!(!d_dem.fire);
    assert_eq!(d_dem.reason, "below_tau");

    // Conflict superseding cited #100 gets boost and bypasses title-overlap dedup,
    // while threshold_scale=1.5 still scales tau_conflict (0.74 * 1.5 = 1.11)
    let mut conflict_item = make_item(102, "neocortex", "Old retry delay updated to 30s", 0.95, "graduated");
    conflict_item.supersedes_id = Some(100);
    let weak_conflict = Candidate::new(conflict_item.clone(), 0.85);
    let d_weak = gate.evaluate(&[weak_conflict], &wm, 100, 1.0);
    assert!(!d_weak.fire);
    assert_eq!(d_weak.reason, "below_tau");

    let strong_conflict = Candidate::new(conflict_item, 0.92);
    let d_conf = gate.evaluate(&[strong_conflict], &wm, 100, 1.0);
    assert!(d_conf.fire);
}

#[test]
fn monitor_flushes_clauses_and_suppresses_split_xml_tags() {
    let cfg = MonitorConfig {
        min_clause_tokens: 6,
        max_window_tokens: 14,
        max_entity_anchors: 3,
    };
    let mut mon = SubconsciousMonitor::new(cfg);

    assert!(mon.push_chunk("Let's inspect ").is_none());
    assert!(mon.push_chunk("the <intu").is_none());
    assert!(mon
        .push_chunk("ition id=\"1\" region=\"amygdala\">secret injected text</intuition> users ")
        .is_none());
    let flushed = mon.push_chunk("migration script step carefully.").unwrap();
    assert!(!flushed.contains("secret injected text"));
    assert!(flushed.contains("users"));
    assert!(flushed.contains("migration"));

    assert!(is_boilerplate_clause("Let me think"));
    assert!(!is_boilerplate_clause("Running ALTER TABLE users DROP COLUMN legacy_token."));

    let wm = WorkingMemory::from_prompt("Migrate legacy_token in postgres_prod", &["core".into()]);
    let grounded = mon.build_grounded_query("Drop column now.", &wm);
    assert!(grounded.contains("[ctx:"));
    assert!(grounded.contains("legacy_token"));
}

#[test]
fn verb_parsing_and_formatting_handles_variants() {
    let v1 = parse_verb_tag(r#"<brain op="recall" query="legacy_token" brains="core,coding" />"#).unwrap();
    assert_eq!(v1.op, "recall");
    assert_eq!(v1.attrs.get("query").unwrap(), "legacy_token");

    let v2 = parse_verb_tag(r"<brain op='walk' id=412 hops=2 />").unwrap();
    assert_eq!(v2.op, "walk");
    assert_eq!(v2.attrs.get("id").unwrap(), "412");
    assert_eq!(v2.attrs.get("hops").unwrap(), "2");

    assert!(parse_verb_tag(r#"<brain op="invalid_op" />"#).is_none());

    let long_item = MemoryItem {
        id: 77,
        brain: "core".into(),
        region: "amygdala".into(),
        title: "Long rule".into(),
        content: "Word ".repeat(120),
        trust_score: 0.95,
        stage: "graduated".into(),
        supersedes_id: None,
        valid_from: None,
        valid_until: None,
        anchor_changed: false,
        tags: vec![],
    };
    let intuition = format_intuition_block(&long_item, 60);
    assert!(intuition.starts_with("<intuition id=\"77\""));
    assert!(intuition.contains("use conscious walk on id=77"));
    assert!(!intuition.contains("<brain op=\"walk\""));
    assert!(intuition.ends_with("</intuition>"));

    let mem = format_mem_block("walk", &[long_item.clone()], "2 hops", 200);
    assert!(mem.starts_with("<mem op=\"walk\">"));
    assert!(mem.ends_with("</mem>"));
    assert!(mem.len() > 360);

    let no_verb_int = format_intuition_block_with_verbs(&long_item, 60, false);
    assert!(!no_verb_int.contains("<brain op=\"walk\""));
    assert!(no_verb_int.contains("[... truncated]"));
}

#[test]
fn monitor_never_flushes_mid_word_and_stream_stripper_handles_split_tags() {
    let cfg = MonitorConfig {
        min_clause_tokens: 4,
        max_window_tokens: 5,
        max_entity_anchors: 3,
    };
    let mut mon = SubconsciousMonitor::new(cfg);
    // 5 words ending mid-word (no trailing space/punctuation) should NOT flush yet
    assert!(mon.push_chunk("one two three four five").is_none());
    assert!(!ends_at_safe_boundary("one two three four five"));
    // Completing the word with trailing space flushes cleanly
    let flushed = mon.push_chunk(" ").unwrap();
    assert_eq!(flushed, "one two three four five");

    let mut stripper = StreamXmlStripper::new();
    let mut out = String::new();
    for piece in [
        "Hello ",
        "<intu",
        "ition id=\"9\">",
        "secret model",
        " mimicry</intui",
        "tion>",
        "world<diff",
        "erential><delta>x</delta></differential>!",
        " Value <",
        " 42.0%",
    ] {
        out.push_str(&stripper.push(piece));
    }
    out.push_str(&stripper.flush());
    assert_eq!(out, "Hello world! Value < 42.0%");
}

#[test]
fn gate_can_scan_respects_cooldown_and_budget() {
    let mut cfg = GateConfig::default();
    cfg.cooldown_tokens = 30;
    cfg.max_subconscious_interrupts = 1;
    let mut gate = MetacognitiveGate::new(cfg);

    assert!(gate.can_scan(10));
    gate.last_interrupt_token = 10;
    gate.turn_interrupt_count = 1;
    assert!(!gate.can_scan(20));
    assert!(!gate.can_scan(100));
}

#[test]
fn working_memory_and_system_prompt_injection() {
    let ents = extract_entities("Refactor auth_middleware in CallosaProxy v2 and FastAPI", 4);
    assert!(ents.contains(&"auth_middleware".to_string()));

    let block = build_conditioning_block(true, true, r#"{"goal":"test"}"#);
    assert!(block.contains("<intuition"));
    assert!(block.contains("<brain op=\"recall\""));

    let msgs = vec![
        json!({ "role": "system", "content": "You are a helpful coding assistant." }),
        json!({ "role": "user", "content": "Hello" }),
    ];
    let injected = inject_system_context(&msgs, &block);
    let sys_txt = injected[0]["content"].as_str().unwrap();
    assert!(sys_txt.starts_with("You are a helpful coding assistant."));
    assert!(sys_txt.contains("<callosa_cognitive_layer>"));
}

#[test]
fn locira_recall_parses_brain_region_and_breakdown_trust() {
    let raw = json!({
        "id": 894,
        "brain_region": "amygdala",
        "kind": "warning",
        "title": "Dark-theme contrast fails without explicit tokens",
        "content": "Avoid low-contrast text-gray-400 on black surfaces.",
        "score": 0.65,
        "breakdown": {
            "final_score": 0.65,
            "rerank": 0.90,
            "trust": 1.0
        }
    });

    let item = parse_http_memory(&raw, "frontend-ui-v1").expect("parsed item");
    assert_eq!(item.region, "amygdala");
    assert!((item.trust_score - 1.0).abs() < 1e-9);
    assert_eq!(item.stage, "graduated");

    let mut gate = MetacognitiveGate::new(GateConfig::default());
    let wm = WorkingMemory::from_prompt(
        "Dark-mode Tailwind CSS dashboard contrast",
        &["coding-core-v1".into(), "frontend-ui-v1".into()],
    );
    let sim = 0.90_f64 * 0.85; // 0.765
    let cand = Candidate::new(item, sim);
    let dec = gate.evaluate(&[cand], &wm, 50, 12.0);
    assert!(dec.fire, "expected amygdala warning to fire, got reason={} winner={:?}", dec.reason, dec.winner.as_ref().map(|w| w.normalized_ratio));
    assert!(dec.winner.as_ref().unwrap().normalized_ratio >= 1.0);
}

#[test]
fn mimicry_stripper_drops_hallucinated_intuition_and_nested_brain_but_keeps_real_brain_verb() {
    let mut stripper = StreamXmlStripper::mimicry_only();
    let mut out = String::new();
    for piece in [
        "Real thought. ",
        "<intu",
        "ition id=\"1016\" region=\"pfc\">Hallucinated copy ",
        "<brain op=\"walk\" id=\"1016\" />",
        "</intu",
        "ition>",
        "<mem op=\"walk\">",
        "fake mem",
        "</mem>",
        " Now genuine verb: <brain op=\"walk\" id=\"415\" />",
    ] {
        out.push_str(&stripper.push(piece));
    }
    out.push_str(&stripper.flush());
    assert!(!out.contains("1016"));
    assert!(!out.contains("Hallucinated"));
    assert!(!out.contains("fake mem"));
    assert!(out.contains("Real thought."));
    assert!(out.contains("<brain op=\"walk\" id=\"415\" />"));
}
