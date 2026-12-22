/* ============================================================
   Callosa Studio — v2.1 frontend logic
   Full behavioral parity with the classic UI (same /api/*
   contract and SSE stream), re-imagined as a sidebar app:
   view switching, activity filters, mini-feed, unread badge.
   ============================================================ */

'use strict';

let appStatus = null;
let activeSnippet = 'openai';
let activityItems = [];
let activityFilter = 'all';
let currentView = 'studio';
let unreadActivity = 0;

const $ = (id) => document.getElementById(id);

const VIEWS = {
  studio: { title: 'Overview', sub: 'Your cognitive studio at a glance — endpoint, models, memory and live activity.' },
  models: { title: 'Models', sub: 'Every OpenAI-compatible server Callosa found on this machine and your LAN. Click a model to make it the default.' },
  memory: { title: 'Memory', sub: 'Locira brains mounted into the cognitive loop. Mount or unmount brains live.' },
  trainer: { title: 'Brain Trainer', sub: 'Build 100% offline, self-contained Locira domain brains with Simple or Advanced Power-User controls.' },
  activity: { title: 'Activity', sub: 'Live stream of proxy requests, scans, intuitions and conscious verbs.' },
  settings: { title: 'Settings', sub: 'Zero-CLI control of the proxy, network sweep, cognitive gate and monitor.' },
};

const REGION_PRIORITY_TIPS = {
  amygdala: {
    what: 'Priority weight for Amygdala memories (hazards, failure traps, safety warnings, "never do X" rules).',
    effect: 'Higher values boost safety warnings ahead of general facts during gate scoring.',
  },
  pfc: {
    what: 'Priority weight for Prefrontal Cortex memories (invariants, active constraints, architectural rules).',
    effect: 'Raising increases the likelihood that system invariants interrupt conflicting plans.',
  },
  basal_ganglia: {
    what: 'Priority weight for Basal Ganglia memories (graduated playbooks, proven workflows, procedures).',
    effect: 'Raising helps established step-by-step workflows surface automatically.',
  },
  neocortex: {
    what: 'Baseline priority weight for Neocortex memories (domain facts, formulas, API references).',
    effect: 'Higher values let factual reference notes interrupt more readily; lower keeps them quieter.',
  },
  temporal: {
    what: 'Priority weight for Temporal lobe memories (episodic timelines, chronological events, version history).',
    effect: 'Adjusts how strongly historical context competes for subconscious interrupt slots.',
  },
  occipital: {
    what: 'Priority weight for Occipital memories (UI layouts, visual/diagrammatic patterns).',
    effect: 'Raising surfaces visual/UI patterns faster during frontend or layout reasoning.',
  },
  hippocampus: {
    what: 'Priority weight for Hippocampus memories (fresh raw observations and early candidate notes).',
    effect: 'Kept lower by default so unverified raw observations never drown out Amygdala warnings.',
  },
};

const REGION_THRESHOLD_TIPS = {
  tau_amyg: {
    what: 'Minimum salience threshold required for Amygdala safety/trap warnings to fire.',
    effect: 'Lower values make hazard warnings trigger earlier; higher values require stronger query match.',
  },
  tau_conflict: {
    what: 'Firing threshold when a memory supersedes an already-cited record or has anchor_changed=true.',
    effect: 'Lower values let rule updates and contradiction alerts interrupt immediately.',
  },
  tau_pfc: {
    what: 'Firing threshold for Prefrontal Cortex invariant and constraint memories.',
    effect: 'Lowering surfaces system invariants on weaker matches; raising makes them stricter.',
  },
  tau_play: {
    what: 'Firing threshold for Basal Ganglia playbooks & graduated (3/3) rules from primary mounted brains.',
    effect: 'Controls how closely reasoning must match a playbook before injecting it.',
  },
  tau_neocortex: {
    what: 'Firing threshold for general Neocortex factual knowledge.',
    effect: 'Raising suppresses tangential facts while keeping high-match references.',
  },
  tau_bridge: {
    what: 'Firing threshold for cross-brain memories coming from secondary mounted sub-brains.',
    effect: 'Higher than primary playbooks by default to avoid noisy cross-brain jumps unless clearly relevant.',
  },
  tau_hipp: {
    what: 'Firing threshold for Hippocampus candidate/raw episodic memories.',
    effect: 'Kept strictest by default so tentative observations only fire on very high similarity.',
  },
};

/* ============ Shared helpers (same contract as classic UI) ============ */

function toast(msg, isErr = false) {
  const stack = $('toastStack');
  const el = document.createElement('div');
  el.className = isErr ? 'toast err' : 'toast';
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

async function apiJson(path, opts = {}) {
  const resp = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function initRichTooltips() {
  const tipEl = $('richTooltip');
  if (!tipEl) return;
  let activeTarget = null;
  let showTimer = null;

  const hide = () => {
    clearTimeout(showTimer);
    activeTarget = null;
    tipEl.classList.remove('visible');
    tipEl.setAttribute('aria-hidden', 'true');
  };

  const positionAt = (target) => {
    const rect = target.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 10;

    tipEl.style.left = '0px';
    tipEl.style.top = '0px';
    const tr = tipEl.getBoundingClientRect();

    let top = rect.bottom + 8;
    if (top + tr.height + margin > vh && rect.top - tr.height - 8 >= margin) {
      top = rect.top - tr.height - 8;
    }
    top = Math.max(margin, Math.min(top, vh - tr.height - margin));

    let left = rect.left + rect.width / 2 - tr.width / 2;
    left = Math.max(margin, Math.min(left, vw - tr.width - margin));

    tipEl.style.left = `${Math.round(left)}px`;
    tipEl.style.top = `${Math.round(top)}px`;
  };

  const show = (target) => {
    const title = target.dataset.tipTitle || '';
    const what = target.dataset.tipWhat || '';
    const effect = target.dataset.tipEffect || '';
    if (!what && !effect) return;

    tipEl.innerHTML =
      (title ? `<div class="tip-title">${escapeHtml(title)}</div>` : '') +
      (what ? `<div class="tip-what">${escapeHtml(what)}</div>` : '') +
      (effect ? `<div class="tip-effect"><span class="tip-label">Effect:</span>${escapeHtml(effect)}</div>` : '');

    tipEl.setAttribute('aria-hidden', 'false');
    positionAt(target);
    tipEl.classList.add('visible');
  };

  document.addEventListener('pointerover', (e) => {
    const target = e.target.closest('[data-tip-what]');
    if (!target) {
      hide();
      return;
    }
    if (target === activeTarget) return;
    activeTarget = target;
    clearTimeout(showTimer);
    showTimer = setTimeout(() => {
      if (activeTarget === target) show(target);
    }, 140);
  });

  document.addEventListener('pointerout', (e) => {
    if (!activeTarget) return;
    const next = e.relatedTarget ? e.relatedTarget.closest('[data-tip-what]') : null;
    if (next !== activeTarget) {
      hide();
    }
  });

  document.addEventListener('focusin', (e) => {
    const target = e.target.closest('[data-tip-what]');
    if (target) {
      activeTarget = target;
      show(target);
    }
  });

  document.addEventListener('focusout', () => hide());
  window.addEventListener('scroll', hide, { passive: true });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') hide();
  });
}

function formatTime(tsMs) {
  const d = new Date(tsMs || Date.now());
  return d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function badgeForKind(kind) {
  switch (kind) {
    case 'intuition':
      return ['INTUITION', 'intuition', 'Subconscious Flash', 'A Locira memory cleared ρ ≥ 1.0 mid-thought and was spliced as an <intuition> block.', 'The LLM sees this warning/fact immediately and adjusts its reasoning before answering.'];
    case 'verb':
      return ['VERB', 'verb', 'Conscious <brain/> Verb', 'The LLM emitted an explicit <brain op="..."/> tag mid-thought to inspect Locira.', 'Callosa paused generation, ran the graph/recall query, and injected <mem> results.'];
    case 'scan':
      return ['SCAN', 'scan', 'Network / Clause Scan', 'Either a localhost/LAN discovery sweep or a subconscious thought-clause scan against Locira.', 'Shows discovery counts or gate evaluation ratio (ρ) and scan latency.'];
    case 'request_start':
      return ['REQ', 'request_start', 'Incoming Agent Request', 'An OpenAI-compatible client sent a chat completion request to Callosa.', 'Indicates which model and cognitive vs pass-through mode handled the turn.'];
    case 'request_done':
      return ['DONE', 'request_done', 'Turn Completed', 'The upstream LLM finished streaming/responding back to the client agent.', 'Summarizes total wall-clock latency, scans, intuitions, and verbs for the turn.'];
    case 'config':
      return ['CONFIG', 'config', 'Configuration Updated', 'Default model, mounted brains, preset, or settings changed.', 'Persisted to ~/.config/callosa/state.json and applied live.'];
    case 'error':
      return ['ERROR', 'error', 'Proxy / Upstream Error', 'An upstream LLM request failed or returned an error response.', 'Check that your selected model server is still running or click Rescan.'];
    default:
      return [String(kind || 'EVENT').toUpperCase(), '', 'Activity Event', 'Recorded proxy lifecycle event.', 'Provides live visibility into agent traffic.'];
  }
}

/* ============ Snippets (same content as classic UI) ============ */

function renderSnippet() {
  if (!appStatus) return;
  const baseUrl = appStatus.urls.local_agent_url;
  const model = appStatus.effective_default_model || 'default';
  const blocks = {
    openai: `export OPENAI_BASE_URL="${baseUrl}"
export OPENAI_API_KEY="callosa"

# Or curl test:
curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ***" \\
  -d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`,

    hermes: `# ~/.hermes/config.yaml
model:
  provider: custom
  default: ${model}
  base_url: ${baseUrl}
  api_key: callosa`,

    opencode: `// opencode.json
{
  "provider": {
    "callosa": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "${baseUrl}",
        "apiKey": "callosa"
      },
      "models": {
        "${model}": {}
      }
    }
  }
}`,

    cursor: `OpenAI-Compatible Settings (Cursor / Cline / Continue):
  Base URL : ${baseUrl}
  API Key  : callosa
  Model ID : ${model}`,
  };
  $('snippetCode').textContent = blocks[activeSnippet] || blocks.openai;
}

/* ============ Status rendering ============ */

function renderStatus(status) {
  appStatus = status;
  const disc = status.discovery || {};
  const servers = disc.servers || [];
  const modelCount = Object.keys(disc.models_index || {}).length;

  // Top bar chips
  if (servers.length > 0 && modelCount > 0) {
    $('llmDot').className = 'chip-dot ok';
    $('llmText').textContent = `LLM · ${modelCount} model${modelCount === 1 ? '' : 's'} · ${servers.length} host${servers.length === 1 ? '' : 's'}`;
  } else {
    $('llmDot').className = 'chip-dot warn';
    $('llmText').textContent = 'LLM · none found';
  }

  if (disc.locira) {
    $('lociraDot').className = 'chip-dot ok';
    $('lociraText').textContent = `Locira · ${disc.locira.brain_count} brain${disc.locira.brain_count === 1 ? '' : 's'} · ${disc.locira.latency_ms}ms`;
    $('lociraChip').dataset.tipEffect = `Backs intuitions, conscious verbs and telemetry. Current probe latency ${disc.locira.latency_ms}ms.`;
  } else {
    $('lociraDot').className = 'chip-dot warn';
    $('lociraText').textContent = 'Locira · offline';
    $('lociraChip').dataset.tipEffect = 'When offline the proxy runs in pass-through mode and the Memory view prompts you to start it.';
  }

  // Cognitive master switch (sidebar)
  const cogEnabled = Boolean(status.config?.cognitive?.enabled);
  $('cogSwitch').checked = cogEnabled;
  if (cogEnabled) {
    $('cogStateText').textContent = status.cognitive_active
      ? 'Active — memories are injecting'
      : 'Standby — no brains mounted or Locira offline';
  } else {
    $('cogStateText').textContent = 'Pass-through — proxy is transparent';
  }

  // Hero endpoint card
  $('heroLocalUrl').textContent = status.urls.local_agent_url;
  if (status.urls.lan_agent_url) {
    $('heroLanUrl').textContent = status.urls.lan_agent_url;
    $('copyLanBtn').disabled = false;
  } else {
    $('heroLanUrl').textContent = status.bind_host === '127.0.0.1' ? 'Localhost only (127.0.0.1)' : 'LAN IP unavailable';
    $('copyLanBtn').disabled = true;
  }
  $('heroModel').textContent = status.effective_default_model || '(none found)';
  renderSnippet();

  // Hero stats
  $('statModels').textContent = String(modelCount);
  $('statHosts').textContent = String(servers.length);
  $('statHostsLabel').textContent = servers.length === 1 ? 'host' : 'hosts';
  $('statBrains').textContent = String((disc.locira_brains || []).length);
  $('statItems').textContent = disc.locira ? String(disc.locira.total_items) : '0';
  $('statScan').textContent = disc.scan_duration_ms != null ? `${disc.scan_duration_ms}ms` : '—';

  // Models view
  $('modelsSummary').textContent = servers.length
    ? `Found ${modelCount} model(s) across ${servers.length} server(s) in ${disc.scan_duration_ms}ms (${disc.scanned_hosts} host(s) checked). Click any model to set default.`
    : `No inference servers detected (${disc.scan_duration_ms}ms scan). Start vLLM, llama-server, Ollama, or LM Studio and click Rescan.`;

  const srvBox = $('serversContainer');
  if (servers.length === 0) {
    srvBox.innerHTML = `<div class="empty-note">No OpenAI-compatible or Ollama servers responded on configured ports.</div>`;
  } else {
    srvBox.innerHTML = servers
      .map((srv) => {
        const pills = srv.models
          .map((m) => {
            const sel = m === status.effective_default_model ? 'selected' : '';
            const tipWhat = sel
              ? `Currently selected as your Default Model on ${srv.engine} (${srv.host}:${srv.port}).`
              : `Model hosted by ${srv.engine} at ${srv.base_url}.`;
            const tipEffect = sel
              ? 'Agents requesting generic aliases (local/default/auto) or unknown IDs route here automatically.'
              : 'Click to make this your Default Model and update the agent snippets immediately.';
            return `<button class="select-pill mono ${sel}" data-model="${escapeHtml(m)}" data-tip-title="${escapeHtml(m)}" data-tip-what="${escapeHtml(tipWhat)}" data-tip-effect="${escapeHtml(tipEffect)}">${sel ? '✓ ' : ''}${escapeHtml(m)}</button>`;
          })
          .join('');
        const locTag = srv.is_local
          ? '<span class="tag local" data-tip-title="Local Host" data-tip-what="Inference server running on this same machine." data-tip-effect="Prioritized first in routing for lowest latency.">local</span>'
          : '<span class="tag lan" data-tip-title="LAN Host" data-tip-what="Inference server discovered on another machine in your local network." data-tip-effect="Callosa forwards requests across your LAN transparently.">LAN</span>';
        return `
          <div class="server-card">
            <div class="server-head">
              <div data-tip-title="${escapeHtml(srv.engine)}" data-tip-what="Discovered inference endpoint at ${escapeHtml(srv.base_url)}." data-tip-effect="Requests specifying any model listed below are routed to this server automatically.">
                <span class="server-title">${escapeHtml(srv.engine)}</span>
                <span class="server-meta mono">${escapeHtml(srv.host)}:${srv.port}</span>
              </div>
              <div style="display:flex; gap:6px; align-items:center;">
                ${locTag}
                <span class="tag latency mono" data-tip-title="Probe Latency" data-tip-what="Round-trip time to query /v1/models during the last network scan." data-tip-effect="Faster hosts are preferred when multiple servers host the same model ID.">${srv.latency_ms}ms</span>
              </div>
            </div>
            <div class="pill-list">${pills}</div>
          </div>
        `;
      })
      .join('');
    srvBox.querySelectorAll('[data-model]').forEach((btn) => {
      btn.addEventListener('click', () => setDefaultModel(btn.dataset.model));
    });
  }

  // Memory view — Locira card
  if (disc.locira) {
    $('lociraMetaText').textContent = `${disc.locira.brain_count} brain${disc.locira.brain_count === 1 ? '' : 's'} · ${disc.locira.total_items} items · ${disc.locira.latency_ms}ms probe`;
    $('lociraUrlText').textContent = disc.locira.url;
    $('lociraOpenLink').href = disc.locira.url;
    $('lociraOpenLink').classList.remove('hidden');
  } else {
    $('lociraMetaText').textContent = 'Offline — the proxy is running in pass-through mode.';
    $('lociraUrlText').textContent = '';
    $('lociraOpenLink').classList.add('hidden');
  }

  // Memory view — brains
  const brainsBox = $('brainsContainer');
  const mounted = new Set(status.effective_mounted_brains || []);
  const brains = disc.locira_brains || [];
  if (!disc.locira) {
    $('brainsSummary').textContent = 'Locira server not detected — running in pass-through mode.';
    brainsBox.innerHTML = `
      <div class="notice-box" data-tip-title="Locira Companion Required for Memory" data-tip-what="Callosa has no built-in memory store and relies on a running Locira server." data-tip-effect="Start 'locira ui' on this computer or your LAN and click Rescan to enable cognitive memory.">
        <strong>Locira is offline.</strong> Start <code>locira ui</code> (default port <code>:${status.config.network.locira_port}</code>) on this machine or your LAN, then click <strong>Rescan</strong>. Agents can still talk to your LLMs in pass-through mode.
      </div>
    `;
  } else {
    $('brainsSummary').textContent = `Connected to ${disc.locira.url} (${disc.locira.total_items} items). Toggle brains to mount or unmount.`;
    if (brains.length === 0) {
      brainsBox.innerHTML = `<div class="empty-note">Locira is connected, but no brains were returned.</div>`;
    } else {
      brainsBox.innerHTML = brains
        .map((b) => {
          const isMounted = mounted.has(b.id);
          const bName = b.name || b.id;
          const tipWhat = `${bName} (${b.item_count} stored memories)${b.description ? ` — ${b.description}` : ''}`;
          const tipEffect = isMounted
            ? 'Currently mounted: subconscious scans and conscious <brain/> verbs query this brain. Toggle off to unmount.'
            : 'Currently unmounted: ignored during proxy requests. Toggle on to mount immediately.';
          return `
            <div class="brain-row ${isMounted ? 'mounted' : ''}">
              <label class="ios-switch" data-tip-title="Locira Brain: ${escapeHtml(bName)}" data-tip-what="${escapeHtml(tipWhat)}" data-tip-effect="${escapeHtml(tipEffect)}">
                <input type="checkbox" data-brain="${escapeHtml(b.id)}" ${isMounted ? 'checked' : ''} aria-label="Mount brain ${escapeHtml(bName)}" />
                <span class="ios-track"></span>
              </label>
              <div class="brain-info">
                <div class="brain-name">${escapeHtml(bName)} <span class="brain-count">${b.item_count} memor${b.item_count === 1 ? 'y' : 'ies'}</span></div>
                ${b.description ? `<div class="brain-desc">${escapeHtml(b.description)}</div>` : ''}
              </div>
            </div>
          `;
        })
        .join('');
      brainsBox.querySelectorAll('[data-brain]').forEach((inp) => {
        inp.addEventListener('change', () => toggleBrain(inp.dataset.brain, inp.checked));
      });
    }
  }

  // Seed activity feed from server log (same rule as classic UI)
  if (Array.isArray(status.recent_activity) && activityItems.length === 0) {
    activityItems = status.recent_activity.slice().reverse();
    renderActivity();
    renderMiniFeed();
  }
}

/* ============ Activity feed ============ */

function filteredItems() {
  if (activityFilter === 'all') return activityItems;
  if (activityFilter === 'request') {
    return activityItems.filter((ev) => ev.kind === 'request_start' || ev.kind === 'request_done');
  }
  return activityItems.filter((ev) => ev.kind === activityFilter);
}

function feedRowHtml(ev) {
  const [label, cls, tipTitle, tipWhat, tipEffect] = badgeForKind(ev.kind);
  const modelTag = ev.model ? `<span class="feed-model mono">[${escapeHtml(ev.model)}]</span> ` : '';
  return `
    <div class="feed-row">
      <span class="feed-time mono">${formatTime(ev.ts_ms)}</span>
      <span class="feed-kind ${cls}" data-tip-title="${escapeHtml(tipTitle)}" data-tip-what="${escapeHtml(tipWhat)}" data-tip-effect="${escapeHtml(tipEffect)}">${label}</span>
      <span class="feed-msg">${modelTag}${escapeHtml(ev.summary)}</span>
    </div>
  `;
}

function renderActivity() {
  const feed = $('activityFeed');
  const items = filteredItems();
  $('activityCount').textContent = activityFilter === 'all'
    ? `${activityItems.length} event${activityItems.length === 1 ? '' : 's'}`
    : `${items.length} of ${activityItems.length} events`;
  if (items.length === 0) {
    feed.innerHTML = `<div class="empty-note">${activityItems.length === 0 ? 'Waiting for agent requests or network scan events…' : 'No events match this filter yet.'}</div>`;
    return;
  }
  feed.innerHTML = items
    .slice(0, 80)
    .map(feedRowHtml)
    .join('');
}

function renderMiniFeed() {
  const feed = $('miniFeed');
  if (activityItems.length === 0) {
    feed.innerHTML = `<div class="empty-note">No activity yet — send an agent request or run a scan.</div>`;
    return;
  }
  feed.innerHTML = activityItems
    .slice(0, 6)
    .map(feedRowHtml)
    .join('');
}

function updateNavBadge() {
  const badge = $('navActivityBadge');
  if (unreadActivity > 0) {
    badge.textContent = unreadActivity > 99 ? '99+' : String(unreadActivity);
    badge.classList.remove('hidden');
  } else {
    badge.classList.add('hidden');
  }
}

/* ============ Settings form ============ */

function populateSettingsForm(cfg) {
  $('setHost').value = cfg.server.host === '127.0.0.1' ? '127.0.0.1' : '0.0.0.0';
  $('setPort').value = cfg.server.port;
  $('setAutoOpen').checked = Boolean(cfg.server.auto_open_browser);

  $('setLanScan').checked = Boolean(cfg.network.enable_lan_scan);
  $('setLociraPort').value = cfg.network.locira_port;
  $('setScanTimeout').value = cfg.network.scan_timeout_ms;
  $('setScanPorts').value = (cfg.network.scan_ports || []).join(', ');
  $('setManualUrls').value = (cfg.network.manual_llm_urls || []).join(', ');
  $('setLociraOverride').value = cfg.network.locira_url_override || '';
  $('setApiKey').value = cfg.network.upstream_api_key || '';

  $('setCogEnabled').checked = Boolean(cfg.cognitive.enabled);
  $('setSubconscious').checked = Boolean(cfg.cognitive.enable_subconscious);
  $('setConsciousVerbs').checked = Boolean(cfg.cognitive.enable_conscious_verbs);
  $('setHideXml').checked = Boolean(cfg.cognitive.hide_injected_xml_downstream);
  $('setCachePrompt').checked = Boolean(cfg.cognitive.cache_prompt);
  $('setTelemetry').checked = Boolean(cfg.cognitive.enable_locira_telemetry);
  const contMode = cfg.cognitive.continuation_mode || 'auto';
  document.querySelectorAll('#contSeg button').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === contMode);
  });
  $('setTopK').value = cfg.cognitive.subconscious_top_k;
  if ($('setThalamusMode')) {
    const th = cfg.thalamus || {};
    $('setThalamusMode').value = th.mode || 'off';
    $('setInjectionStyle').value = cfg.cognitive.injection_style || 'xml';
    $('setIvPromptMode').value = cfg.cognitive.inner_voice_prompt_mode || 'universal_gated';
    $('setEchoIv').checked = Boolean(cfg.cognitive.echo_inner_voice_downstream);
    $('setLitFallback').checked = th.tier2_literal_fallback !== false;
    $('setT1Path').value = th.tier1_bundle_path || '';
    $('setT1Tau').value = th.tier1_tau_inject ?? 0.45;
    $('setT2Gguf').value = th.tier2_gguf_path || '';
    $('setT2Url').value = th.tier2_server_url || '';
    $('setT2Tau').value = th.tier2_tau_inject ?? 0.35;
    $('setLoopMinClause').value = th.loop_min_clause ?? 5;
  }

  $('setThresholdScale').value = cfg.gate.threshold_scale;
  $('thresholdScaleVal').textContent = `${Number(cfg.gate.threshold_scale).toFixed(2)}×`;
  $('setCooldown').value = cfg.gate.cooldown_tokens;
  $('setMaxInterrupts').value = cfg.gate.max_subconscious_interrupts;
  $('setMaxVerbs').value = cfg.gate.max_conscious_calls;
  $('setWhisperTokens').value = cfg.gate.whisper_max_tokens;
  $('setMemTokens').value = cfg.gate.mem_max_tokens;
  $('setMinClause').value = cfg.monitor.min_clause_tokens;
  $('setMaxWindow').value = cfg.monitor.max_window_tokens;
  $('setAnchors').value = cfg.monitor.max_entity_anchors;
  $('setConflictBoost').value = cfg.gate.conflict_boost;
  $('setOverlap').value = cfg.gate.title_overlap_threshold;

  renderKvGrid('regionPriorityGrid', cfg.gate.region_priority || {}, 'prio', REGION_PRIORITY_TIPS);
  renderKvGrid('regionThresholdGrid', cfg.gate.thresholds || {}, 'tau', REGION_THRESHOLD_TIPS);
}

function renderKvGrid(containerId, obj, prefix, tipsMap) {
  const el = $(containerId);
  el.innerHTML = Object.entries(obj)
    .map(([k, v]) => {
      const tip = tipsMap[k] || {
        what: `Configured weight/threshold for ${k}.`,
        effect: 'Saved and applied immediately when you click Save & Apply.',
      };
      return `
        <div class="kv-row" data-tip-title="${escapeHtml(k)}" data-tip-what="${escapeHtml(tip.what)}" data-tip-effect="${escapeHtml(tip.effect)}">
          <span class="mono">${escapeHtml(k)}<span class="help-dot">?</span></span>
          <input type="number" step="0.01" data-kv-group="${prefix}" data-kv-key="${escapeHtml(k)}" value="${Number(v)}" class="mono" />
        </div>
      `;
    })
    .join('');
}

function collectSettingsFromForm() {
  const base = structuredClone(appStatus.config);
  base.server.host = $('setHost').value;
  base.server.port = parseInt($('setPort').value, 10) || 8790;
  base.server.auto_open_browser = $('setAutoOpen').checked;

  base.network.enable_lan_scan = $('setLanScan').checked;
  base.network.locira_port = parseInt($('setLociraPort').value, 10) || 8777;
  base.network.scan_timeout_ms = parseInt($('setScanTimeout').value, 10) || 250;
  base.network.scan_ports = $('setScanPorts')
    .value.split(',')
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => Number.isFinite(n) && n > 0 && n <= 65535);
  base.network.manual_llm_urls = $('setManualUrls')
    .value.split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  base.network.locira_url_override = $('setLociraOverride').value.trim();
  base.network.upstream_api_key = $('setApiKey').value;

  base.cognitive.enabled = $('setCogEnabled').checked;
  base.cognitive.enable_subconscious = $('setSubconscious').checked;
  base.cognitive.enable_conscious_verbs = $('setConsciousVerbs').checked;
  base.cognitive.hide_injected_xml_downstream = $('setHideXml').checked;
  base.cognitive.cache_prompt = $('setCachePrompt').checked;
  base.cognitive.enable_locira_telemetry = $('setTelemetry').checked;
  const contBtn = document.querySelector('#contSeg button.active');
  base.cognitive.continuation_mode = contBtn ? contBtn.dataset.mode : 'auto';
  base.cognitive.subconscious_top_k = parseInt($('setTopK').value, 10) || 6;
  if ($('setThalamusMode')) {
    base.cognitive.injection_style = $('setInjectionStyle').value || 'xml';
    base.cognitive.inner_voice_prompt_mode = $('setIvPromptMode').value || 'universal_gated';
    base.cognitive.echo_inner_voice_downstream = $('setEchoIv').checked;
    base.thalamus = base.thalamus || {};
    base.thalamus.mode = $('setThalamusMode').value || 'off';
    base.thalamus.tier2_literal_fallback = $('setLitFallback').checked;
    base.thalamus.tier1_bundle_path = $('setT1Path').value.trim();
    base.thalamus.tier1_tau_inject = parseFloat($('setT1Tau').value) || 0.45;
    base.thalamus.tier2_gguf_path = $('setT2Gguf').value.trim();
    base.thalamus.tier2_server_url = $('setT2Url').value.trim();
    const t2t = parseFloat($('setT2Tau').value);
    base.thalamus.tier2_tau_inject = Number.isFinite(t2t) ? t2t : null;
    base.thalamus.loop_min_clause = parseInt($('setLoopMinClause').value, 10) || 5;
  }

  base.gate.threshold_scale = parseFloat($('setThresholdScale').value) || 1.0;
  base.gate.cooldown_tokens = parseInt($('setCooldown').value, 10) || 0;
  base.gate.max_subconscious_interrupts = parseInt($('setMaxInterrupts').value, 10) || 0;
  base.gate.max_conscious_calls = parseInt($('setMaxVerbs').value, 10) || 0;
  base.gate.whisper_max_tokens = parseInt($('setWhisperTokens').value, 10) || 180;
  base.gate.mem_max_tokens = parseInt($('setMemTokens').value, 10) || 220;
  base.monitor.min_clause_tokens = parseInt($('setMinClause').value, 10) || 12;
  base.monitor.max_window_tokens = parseInt($('setMaxWindow').value, 10) || 32;
  base.monitor.max_entity_anchors = parseInt($('setAnchors').value, 10) || 4;
  base.gate.conflict_boost = parseFloat($('setConflictBoost').value) || 1.25;
  base.gate.title_overlap_threshold = parseFloat($('setOverlap').value) || 0.45;

  document.querySelectorAll('[data-kv-group="prio"]').forEach((inp) => {
    base.gate.region_priority[inp.dataset.kvKey] = parseFloat(inp.value) || 1.0;
  });
  document.querySelectorAll('[data-kv-group="tau"]').forEach((inp) => {
    base.gate.thresholds[inp.dataset.kvKey] = parseFloat(inp.value) || 0.8;
  });

  return base;
}

/* ============ Actions (same endpoints as classic UI) ============ */

async function setDefaultModel(model) {
  try {
    const status = await apiJson('/api/default-model', {
      method: 'POST',
      body: JSON.stringify({ model }),
    });
    renderStatus(status);
    toast(`Default model set to ${model}`);
  } catch (e) {
    toast(e.message, true);
  }
}

async function toggleBrain(brainId, checked) {
  const cur = new Set(appStatus.effective_mounted_brains || []);
  if (checked) cur.add(brainId);
  else cur.delete(brainId);
  try {
    const status = await apiJson('/api/brains', {
      method: 'POST',
      body: JSON.stringify({ brains: Array.from(cur) }),
    });
    renderStatus(status);
    toast(checked ? `Mounted ${brainId}` : `Unmounted ${brainId}`);
  } catch (e) {
    toast(e.message, true);
    renderStatus(appStatus); // revert the switch state
  }
}

function connectEvents() {
  const es = new EventSource('/api/events');
  es.onopen = () => {
    $('sseDot').className = 'chip-dot ok pulse';
    $('sseText').textContent = 'Live';
  };
  es.onmessage = (evt) => {
    try {
      const ev = JSON.parse(evt.data);
      activityItems.unshift(ev);
      if (activityItems.length > 120) activityItems.length = 120;
      renderActivity();
      renderMiniFeed();
      if (currentView !== 'activity') {
        unreadActivity += 1;
        updateNavBadge();
      }
    } catch (_) {}
  };
  es.onerror = () => {
    $('sseDot').className = 'chip-dot warn';
    $('sseText').textContent = 'Live: reconnecting…';
  };
}

/* ============ View switching ============ */

function switchView(name) {
  if (!VIEWS[name]) return;
  currentView = name;
  document.querySelectorAll('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
  document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
  $('viewTitle').textContent = VIEWS[name].title;
  $('viewSub').textContent = VIEWS[name].sub;
  if (name === 'activity') {
    unreadActivity = 0;
    updateNavBadge();
  }
  if (name === 'settings' && appStatus) {
    populateSettingsForm(appStatus.config);
  }
  if (name === 'trainer') {
    refreshTrainerPanel();
  }
  window.scrollTo({ top: 0 });
}

/* ============ Event wiring ============ */

function bindEvents() {
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
  });

  document.querySelectorAll('[data-copy-target]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const text = $(btn.dataset.copyTarget).textContent;
      await navigator.clipboard.writeText(text);
      toast('Copied to clipboard');
    });
  });

  $('snippetSeg').querySelectorAll('button').forEach((chip) => {
    chip.addEventListener('click', () => {
      activeSnippet = chip.dataset.snippet;
      $('snippetSeg').querySelectorAll('button').forEach((c) => c.classList.toggle('active', c === chip));
      renderSnippet();
    });
  });

  $('copySnippetBtn').addEventListener('click', async () => {
    await navigator.clipboard.writeText($('snippetCode').textContent);
    toast('Snippet copied');
  });

  $('viewAllActivityBtn').addEventListener('click', () => switchView('activity'));

  $('rescanBtn').addEventListener('click', async () => {
    const btn = $('rescanBtn');
    btn.disabled = true;
    btn.textContent = 'Scanning…';
    try {
      const status = await apiJson('/api/rescan', { method: 'POST' });
      renderStatus(status);
      toast('Network scan complete');
    } catch (e) {
      toast(e.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = '↻ Rescan';
    }
  });

  $('cogSwitch').addEventListener('change', async (e) => {
    if (!appStatus) return;
    const next = e.target.checked;
    try {
      const status = await apiJson('/api/toggle', {
        method: 'POST',
        body: JSON.stringify({ enabled: next }),
      });
      renderStatus(status);
      toast(next ? 'Cognitive Memory enabled' : 'Pass-through mode enabled');
    } catch (err) {
      toast(err.message, true);
      e.target.checked = !next; // revert
    }
  });

  $('testConnBtn').addEventListener('click', async () => {
    const btn = $('testConnBtn');
    const banner = $('testResult');
    btn.disabled = true;
    banner.className = 'test-result';
    banner.innerHTML = `<div class="tr-title">Testing…</div><div class="tr-meta">Sending test prompt to active upstream LLM…</div>`;
    banner.classList.remove('hidden');
    try {
      const res = await apiJson('/api/test', { method: 'POST' });
      if (res.ok) {
        banner.className = 'test-result ok';
        banner.innerHTML = `
          <div class="tr-title">✓ Connected</div>
          <div class="tr-meta">${escapeHtml(res.model)} via ${escapeHtml(res.server)} — ${res.latency_ms}ms</div>
          <div class="tr-reply">"${escapeHtml(res.reply_preview)}"</div>
        `;
      } else {
        banner.className = 'test-result err';
        banner.innerHTML = `
          <div class="tr-title">✗ Test failed</div>
          <div class="tr-meta">${escapeHtml(res.error || 'Connection test failed')}</div>
        `;
      }
    } catch (e) {
      banner.className = 'test-result err';
      banner.innerHTML = `
        <div class="tr-title">✗ Test failed</div>
        <div class="tr-meta">${escapeHtml(e.message)}</div>
      `;
    } finally {
      btn.disabled = false;
    }
  });

  $('clearFeedBtn').addEventListener('click', () => {
    activityItems = [];
    renderActivity();
    renderMiniFeed();
  });

  $('activityFilters').querySelectorAll('.filter-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      activityFilter = chip.dataset.filter;
      $('activityFilters').querySelectorAll('.filter-chip').forEach((c) => c.classList.toggle('active', c === chip));
      renderActivity();
    });
  });

  $('setThresholdScale').addEventListener('input', (e) => {
    $('thresholdScaleVal').textContent = `${Number(e.target.value).toFixed(2)}×`;
  });

  document.querySelectorAll('#contSeg button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#contSeg button').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  document.querySelectorAll('.preset-card').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        const status = await apiJson('/api/preset', {
          method: 'POST',
          body: JSON.stringify({ preset: btn.dataset.preset }),
        });
        renderStatus(status);
        populateSettingsForm(status.config);
        toast(`Applied '${btn.dataset.preset}' preset`);
      } catch (e) {
        toast(e.message, true);
      }
    });
  });

  $('saveSettingsBtn').addEventListener('click', async () => {
    const btn = $('saveSettingsBtn');
    btn.disabled = true;
    try {
      const payload = collectSettingsFromForm();
      const res = await apiJson('/api/settings', {
        method: 'PUT',
        body: JSON.stringify(payload),
      });
      renderStatus(res.status);
      populateSettingsForm(res.status.config);
      if (res.rebound && res.redirect_url) {
        toast(`Rebinding to ${res.redirect_url}… redirecting`);
        setTimeout(() => {
          const host = window.location.hostname || '127.0.0.1';
          window.location.href = `${window.location.protocol}//${host}:${res.status.bind_port}`;
        }, 450);
      } else {
        toast('Settings saved and applied');
      }
    } catch (e) {
      toast(e.message, true);
    } finally {
      btn.disabled = false;
    }
  });

  $('resetSettingsBtn').addEventListener('click', async () => {
    try {
      const res = await apiJson('/api/settings/reset', { method: 'POST' });
      renderStatus(res.status);
      populateSettingsForm(res.status.config);
      if (res.rebound && res.redirect_url) {
        toast(`Reset to defaults, redirecting to port ${res.status.bind_port}…`);
        setTimeout(() => {
          const host = window.location.hostname || '127.0.0.1';
          window.location.href = `${window.location.protocol}//${host}:${res.status.bind_port}`;
        }, 450);
      } else {
        toast('Settings reset to defaults');
      }
    } catch (e) {
      toast(e.message, true);
    }
  });
}

/* ============ Boot & Theme ============ */

const THEME_STORAGE_KEY = 'callosa-studio-theme';

function resolveInitialTheme() {
  const pre = document.documentElement.dataset.theme;
  if (pre === 'dark' || pre === 'light') return pre;
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch (_) {}
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light';
}

function applyTheme(theme, persist = false) {
  const next = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = next;
  if (persist) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch (_) {}
  }
  const btn = $('themeToggleBtn');
  const icon = $('themeToggleIcon');
  const label = $('themeToggleLabel');
  if (btn && icon && label) {
    const isDark = next === 'dark';
    btn.setAttribute('aria-pressed', String(isDark));
    icon.textContent = isDark ? '☀' : '☾';
    label.textContent = isDark ? 'Light' : 'Dark';
  }
}

function initTheme() {
  applyTheme(resolveInitialTheme(), false);
  const btn = $('themeToggleBtn');
  if (btn) {
    btn.addEventListener('click', () => {
      const cur = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
      applyTheme(cur === 'dark' ? 'light' : 'dark', true);
    });
  }
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onSystemChange = (e) => {
      try {
        const saved = localStorage.getItem(THEME_STORAGE_KEY);
        if (saved === 'dark' || saved === 'light') return;
      } catch (_) {}
      applyTheme(e.matches ? 'dark' : 'light', false);
    };
    if (mq.addEventListener) mq.addEventListener('change', onSystemChange);
    else if (mq.addListener) mq.addListener(onSystemChange);
  }
}

async function init() {
  initTheme();
  initRichTooltips();
  bindEvents();
  connectEvents();
  renderMiniFeed();
  try {
    const status = await apiJson('/api/status');
    renderStatus(status);
    populateSettingsForm(status.config);
  } catch (e) {
    toast(`Failed to load status: ${e.message}`, true);
  }
}

init();

/* ============ Brain Trainer Page (/api/trainer/* proxy) ============ */
(function initTrainerPage() {
  let trPreset = 'offline_mastery';
  let trJobId = null;
  let trEs = null;

  const setTrAdv = (on) => {
    const sw = $('trAdvSwitch');
    if (!sw) return;
    sw.checked = on;
    $('trAdvPanel').classList.toggle('hidden', !on);
    $('trConsole').classList.toggle('hidden', !on);
    localStorage.setItem('callosa-trainer-adv', on ? '1' : '0');
  };
  setTrAdv(localStorage.getItem('callosa-trainer-adv') === '1');
  if ($('trAdvSwitch')) $('trAdvSwitch').addEventListener('change', (e) => setTrAdv(e.target.checked));

  document.querySelectorAll('.tr-chip').forEach((c) => {
    c.addEventListener('click', () => { $('trTopicInput').value = c.dataset.trTopic; });
  });
  const trNotesEl = $('trNotes');
  if (trNotesEl) {
    trNotesEl.addEventListener('dragover', (e) => { e.preventDefault(); });
    trNotesEl.addEventListener('drop', (e) => {
      e.preventDefault();
      const f = e.dataTransfer?.files?.[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        trNotesEl.value += (trNotesEl.value ? '\n\n' : '') + reader.result;
        toast(`Loaded ${f.name} into Local Notes`);
      };
      reader.readAsText(f);
    });
  }
  const TR_PRESETS = {
    fast: { method: 'M9_scaled_error_driven_facts', target: 40, q: 4, p: 2, links: true, sleep: false },
    offline_mastery: { method: 'M9_scaled_error_driven_facts', target: 120, q: 10, p: 3, links: true, sleep: false },
    deep_research: { method: 'M7_curiosity_dream', target: 180, q: 14, p: 3, links: true, sleep: true },
  };
  document.querySelectorAll('#trPresetSeg .tr-seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      trPreset = b.dataset.trPreset;
      document.querySelectorAll('#trPresetSeg .tr-seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      const d = TR_PRESETS[trPreset];
      if (d) {
        $('trMethod').value = d.method;
        $('trTargetMems').value = d.target;
        $('trMaxQ').value = d.q;
        $('trMaxP').value = d.p;
        $('trLinks').checked = d.links;
        $('trSleep').checked = d.sleep;
      }
    });
  });

  window.refreshTrainerPanel = async function refreshTrainerPanel() {
    try {
      const r = await fetch('/api/trainer/status');
      const d = await r.json();
      const online = !!d.online;
      $('trainerOfflineCard').classList.toggle('hidden', online);
      $('trStartBtn').disabled = !online;
      if (!online) return;
      const srvs = d.llm_servers || [];
      const sel = $('trLlmModel');
      sel.innerHTML = '';
      if (srvs.length) {
        if (!$('trLlmUrl').value) $('trLlmUrl').value = srvs[0].base_url;
        srvs.forEach((s) => (s.models || []).forEach((m) => {
          const o = document.createElement('option');
          o.value = m; o.textContent = m; o.dataset.url = s.base_url;
          sel.appendChild(o);
        }));
      } else {
        sel.innerHTML = '<option value="local">local</option>';
      }
      if (d.docker_build && d.docker_build.status !== 'idle') {
        $('trDockerStatus').textContent = `Image: ${d.docker_build.status}`;
      }
      loadTrLibrary();
    } catch (_) {
      $('trainerOfflineCard').classList.remove('hidden');
    }
  };

  async function loadTrLibrary() {
    try {
      const r = await fetch('/api/trainer/brains');
      const d = await r.json();
      const box = $('trLibGrid');
      const list = d.brains || [];
      if (!list.length) { box.innerHTML = '<div class="empty-note">No .ctxpack brains yet.</div>'; return; }
      box.innerHTML = list.map((b) => `
        <div class="tr-lib-card" data-tip-title="${escapeHtml(b.brain_id)}" data-tip-what="Method: ${escapeHtml(b.method)} | ${b.items} items | ${b.edges} links | ${((b.pointer_rate || 0)*100).toFixed(1)}% pointers" data-tip-effect="Download or install into live Locira.">
          <strong style="font-size:13px; word-break:break-word;">${escapeHtml(b.brain_id)}</strong>
          <span class="tr-hint">${escapeHtml(b.group)} &middot; ${b.avg_words} avg w &middot; ${b.size_kb} KB</span>
          <div class="tr-lib-actions">
            <a class="btn btn-sm" href="/api/trainer/brains/download?path=${encodeURIComponent(b.rel_path)}"
               data-tip-title="Download ${escapeHtml(b.brain_id)}.ctxpack"
               data-tip-what="Downloads the portable offline Locira brain bundle (${b.size_kb} KB)."
               data-tip-effect="Back it up or share it with another Locira instance.">↓ .ctxpack</a>
            <button type="button" class="btn btn-accent btn-sm tr-inst-btn" data-path="${escapeHtml(b.rel_path)}"
                    data-tip-title="Install into Live Locira"
                    data-tip-what="Imports ${escapeHtml(b.brain_id)} into your running Locira server via locira pack install."
                    data-tip-effect="Makes the brain available to mount in the Memory tab.">Install</button>
          </div>
        </div>
      `).join('');
      box.querySelectorAll('.tr-inst-btn').forEach((btn) => {
        btn.addEventListener('click', async () => {
          const res = await fetch('/api/trainer/brains/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: btn.dataset.path }) });
          const jd = await res.json();
          toast(jd.ok ? 'Installed brain into Locira!' : `Install error: ${jd.stderr || jd.error}`, !jd.ok);
        });
      });
    } catch (_) {}
  }

  if ($('trRetryBtn')) $('trRetryBtn').addEventListener('click', window.refreshTrainerPanel);
  if ($('trRefreshLibBtn')) $('trRefreshLibBtn').addEventListener('click', loadTrLibrary);
  if ($('trLlmModel')) $('trLlmModel').addEventListener('change', (e) => {
    const o = e.target.selectedOptions[0];
    if (o && o.dataset.url) $('trLlmUrl').value = o.dataset.url;
  });
  if ($('trBuildDockerBtn')) $('trBuildDockerBtn').addEventListener('click', async () => {
    const r = await fetch('/api/trainer/sandbox/build-image', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    const d = await r.json();
    $('trDockerStatus').textContent = d.ok ? 'Building image…' : `Error: ${d.error}`;
  });
  if ($('trStartBtn')) $('trStartBtn').addEventListener('click', async () => {
    const topic = $('trTopicInput').value.trim();
    if (!topic) { toast('Enter a topic first', true); return; }
    $('trProgCard').classList.remove('hidden');
    $('trMemStream').innerHTML = '';
    $('trConsole').textContent = '';
    $('trProgTitle').textContent = `Training: ${topic}`;
    $('trStartBtn').disabled = true;
    $('trStopBtn').classList.remove('hidden');
    const r = await fetch('/api/trainer/jobs/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topic,
        preset: trPreset,
        llm_base_url: $('trLlmUrl').value.trim(),
        llm_model: $('trLlmModel').value.trim(),
        notes_text: $('trNotes').value,
        sandbox_engine: $('trEngine').value,
        docker_memory: $('trDockerMem').value.trim() || '2g',
        docker_cpus: $('trDockerCpu').value.trim() || '2',
        enable_websearch: $('trWebSwitch').checked,
        websearch_provider: $('trWsProvider').value,
        websearch_api_key: $('trWsKey').value.trim(),
        searxng_url: $('trWsProvider').value === 'searxng' ? $('trWsKey').value.trim() : '',
        max_search_queries: parseInt($('trMaxQ').value, 10) || 8,
        max_pages_per_query: parseInt($('trMaxP').value, 10) || 3,
        method: $('trMethod').value,
        target_memories: parseInt($('trTargetMems').value, 10) || 100,
        temperature: parseFloat($('trTemp').value) || 0.2,
        anti_pointer_strict: $('trStrictPtr').checked,
        enable_links: $('trLinks').checked,
        enable_sleep: $('trSleep').checked,
      }),
    });
    const d = await r.json();
    if (!d.ok) { $('trStartBtn').disabled = false; $('trStopBtn').classList.add('hidden'); toast(d.error || 'Start failed', true); return; }
    trJobId = d.job.id;
    if (trEs) trEs.close();
    trEs = new EventSource(`/api/trainer/jobs/${trJobId}/events`);
    trEs.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        const p = msg.data || {};
        if (msg.type === 'stage' || msg.type === 'snapshot') {
          $('trProgPct').textContent = `${p.pct || 0}%`;
          $('trProgFill').style.width = `${p.pct || 0}%`;
          $('trProgLabel').textContent = p.label || '';
        } else if (msg.type === 'log') {
          const box = $('trConsole');
          box.textContent += (box.textContent ? '\n' : '') + p.msg;
          box.scrollTop = box.scrollHeight;
        } else if (msg.type === 'memory') {
          const card = document.createElement('div');
          card.className = 'tr-mem-card';
          card.dataset.tipTitle = p.title || 'Learned Memory';
          card.dataset.tipWhat = `Region: ${p.brain_region || 'neocortex'} — ${(p.content || '').slice(0, 220)}`;
          card.dataset.tipEffect = 'Saved inside the exported offline .ctxpack bundle.';
          card.innerHTML = `<strong>${escapeHtml(p.title)}</strong><span class="tr-hint">${escapeHtml(p.brain_region)}</span><div>${escapeHtml((p.content || '').slice(0, 140))}…</div>`;
          $('trMemStream').prepend(card);
        } else if (msg.type === 'done') {
          $('trStartBtn').disabled = false; $('trStopBtn').classList.add('hidden');
          $('trProgTitle').textContent = `Ready: ${p.brain_id}.ctxpack (${p.items} memories, ${((p.pointer_rate || 0)*100).toFixed(1)}% ptr)`;
          loadTrLibrary();
          trEs.close();
        } else if (msg.type === 'error' || msg.type === 'cancelled') {
          $('trStartBtn').disabled = false; $('trStopBtn').classList.add('hidden');
          $('trProgTitle').textContent = msg.type === 'error' ? `Failed: ${p.error}` : 'Cancelled';
          trEs.close();
        }
      } catch (_) {}
    };
  });
  if ($('trStopBtn')) $('trStopBtn').addEventListener('click', async () => {
    if (trJobId) await fetch('/api/trainer/jobs/stop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ job_id: trJobId }) });
  });
})();