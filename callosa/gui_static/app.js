(() => {
  "use strict";

  const LOBES = ["amygdala", "pfc", "basal_ganglia", "neocortex", "temporal", "occipital", "hippocampus"];
  const LOBE_LABELS = {
    amygdala: "Amygdala (Hazards)",
    pfc: "PFC (Invariants)",
    basal_ganglia: "Basal Ganglia (Playbooks)",
    neocortex: "Neocortex (Patterns)",
    temporal: "Temporal (Lineage)",
    occipital: "Occipital (Visual)",
    hippocampus: "Hippocampus (Episodic)",
  };

  const state = {
    sessionId: "sess_" + Math.random().toString(36).slice(2, 10),
    arm: 3,
    profile: "default",
    profiles: ["default"],
    config: null,
    defaultConfig: null,
    apiKey: "",
    brains: [],
    mountedBrains: ["permanent", "project"],
    brainFilter: "all",
    brainSearch: "",
    status: null,
    discoveredModels: [],
    isRunning: false,
    abortController: null,
    lobeCounts: Object.fromEntries(LOBES.map((l) => [l, 0])),
    workingMemory: null,
    hermesProfiles: [],
    proxySyncTimer: null,
    proxyEventSource: null,
    proxyRequests: new Map(),
    stageView: "chat",
    telemetrySnapshot: null,
    dashSourceFilter: "all",
    dashEventTypeFilter: "all",
    trainerStatus: null,
    trainerStyle: "balanced",
    trainerLogSlug: null,
    trainerPollTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, kind = "info") {
    const stack = $("toastStack");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function getNested(obj, path) {
    return path.split(".").reduce((acc, k) => (acc && acc[k] !== undefined ? acc[k] : undefined), obj);
  }

  function setNested(obj, path, val) {
    const parts = path.split(".");
    let cur = obj;
    for (let i = 0; i < parts.length - 1; i++) {
      if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
      cur = cur[parts[i]];
    }
    cur[parts[parts.length - 1]] = val;
  }

  // --- Lightweight Safe Markdown Renderer ---
  function renderMarkdown(mdText) {
    const raw = String(mdText || "").trim();
    if (!raw) return "";

    const codeBlocks = [];
    let text = raw.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_m, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "", code });
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    const formatInline = (s) => {
      let out = escapeHtml(s);
      out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return out;
    };

    const lines = text.split("\n");
    const html = [];
    let listType = null;

    const closeList = () => {
      if (listType) {
        html.push(listType === "ul" ? "</ul>" : "</ol>");
        listType = null;
      }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const cbMatch = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
      if (cbMatch) {
        closeList();
        const blk = codeBlocks[Number(cbMatch[1])];
        html.push(
          `<pre><button class="copy-code-btn" type="button">Copy</button><code>${escapeHtml(blk.code)}</code></pre>`
        );
        continue;
      }
      if (!trimmed) {
        closeList();
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
      if (hMatch) {
        closeList();
        const lvl = hMatch[1].length;
        html.push(`<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
      if (ulMatch) {
        if (listType !== "ul") {
          closeList();
          html.push("<ul>");
          listType = "ul";
        }
        html.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (listType !== "ol") {
          closeList();
          html.push("<ol>");
          listType = "ol";
        }
        html.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }
      closeList();
      html.push(`<p>${formatInline(trimmed)}</p>`);
    }
    closeList();
    return html.join("");
  }

  // --- Think Stream Renderer (formats inline <intuition>, <brain/>, <mem> cards) ---
  function renderThinkContent(rawThink) {
    let text = String(rawThink || "");
    text = text.replace(/^<think>\s*/i, "").replace(/<\/think>\s*$/i, "");
    const tagRe = /(<intuition\b[^>]*>[\s\S]*?<\/intuition>|<mem\b[^>]*>[\s\S]*?<\/mem>|<mem\b[^>]*\/>|<brain\b[^>]*\/>)/gi;
    const parts = [];
    let lastIdx = 0;
    let match;
    while ((match = tagRe.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parts.push({ kind: "text", val: text.slice(lastIdx, match.index) });
      }
      parts.push({ kind: "tag", val: match[0] });
      lastIdx = tagRe.lastIndex;
    }
    if (lastIdx < text.length) {
      parts.push({ kind: "text", val: text.slice(lastIdx) });
    }

    return parts
      .map((p) => {
        if (p.kind === "text") {
          return `<span>${escapeHtml(p.val)}</span>`;
        }
        const tag = p.val;
        if (tag.toLowerCase().startsWith("<intuition")) {
          const idM = tag.match(/id="([^"]+)"/i);
          const regM = tag.match(/region="([^"]+)"/i);
          const badgeM = tag.match(/badge="([^"]+)"/i);
          const bodyM = tag.match(/<intuition\b[^>]*>([\s\S]*?)<\/intuition>/i);
          const region = (regM ? regM[1] : "neocortex").toLowerCase();
          const memId = idM ? idM[1] : "?";
          const badge = badgeM ? badgeM[1] : "";
          const body = bodyM ? bodyM[1].trim() : tag;
          return `
            <div class="inline-intuition" data-region="${escapeHtml(region)}">
              <div class="inline-card-head">
                <span>⚡ Subconscious Intuition</span>
                <span class="lobe-pill ${escapeHtml(region)}">${escapeHtml(region)}</span>
                <span class="tag mono">#${escapeHtml(memId)}</span>
                ${badge ? `<span class="tag">${escapeHtml(badge)}</span>` : ""}
              </div>
              <div>${escapeHtml(body)}</div>
            </div>`;
        }
        if (tag.toLowerCase().startsWith("<brain")) {
          return `<div class="inline-mem"><div class="inline-card-head"><span>🧭 Conscious Verb</span><span class="mono">${escapeHtml(tag)}</span></div></div>`;
        }
        const opM = tag.match(/op="([^"]+)"/i);
        const innerM = tag.match(/<mem\b[^>]*>([\s\S]*?)<\/mem>/i);
        const inner = innerM ? innerM[1].trim() : tag;
        return `
          <div class="inline-mem">
            <div class="inline-card-head">
              <span>📚 Memory Return</span>
              ${opM ? `<span class="tag mono">${escapeHtml(opM[1])}</span>` : ""}
            </div>
            <div class="mono" style="font-size:11.5px; white-space:pre-wrap; margin-top:4px;">${escapeHtml(inner)}</div>
          </div>`;
      })
      .join("");
  }

  // --- Initialization ---
  async function init() {
    loadSavedTheme();
    initGlobalTooltips();
    bindTopbarAndControls();
    initLobeGrid();
    await loadStatusAndConfig();
    await loadProxyStateOnInit();
    await loadBrains();
    await loadHermesProfiles();
    await fetchTelemetry();
    loadTrainerStatus();
    connectProxyEventStream();
    loadTraces();
    renderMountedStrip();
    setInterval(() => {
      if (state.telemetrySnapshot) renderTelemetryHeartbeat(state.telemetrySnapshot);
    }, 5000);
  }

  function initGlobalTooltips() {
    const tipEl = $("globalTooltip");
    if (!tipEl) return;
    let activeTarget = null;

    const positionTip = (target) => {
      const rect = target.getBoundingClientRect();
      const pad = 10;
      const tipW = tipEl.offsetWidth || 260;
      const tipH = tipEl.offsetHeight || 64;
      let left = rect.left + rect.width / 2 - tipW / 2;
      if (left < pad) left = pad;
      if (left + tipW > window.innerWidth - pad) left = window.innerWidth - tipW - pad;
      let top = rect.top - tipH - 8;
      if (top < pad) top = rect.bottom + 8;
      if (top + tipH > window.innerHeight - pad) top = Math.max(pad, window.innerHeight - tipH - pad);
      tipEl.style.left = `${Math.round(left)}px`;
      tipEl.style.top = `${Math.round(top)}px`;
    };

    const showTip = (target) => {
      const text = target?.getAttribute("data-tip");
      if (!text) return;
      activeTarget = target;
      tipEl.textContent = text;
      tipEl.classList.add("visible");
      positionTip(target);
    };

    const hideTip = () => {
      activeTarget = null;
      tipEl.classList.remove("visible");
    };

    document.addEventListener("mouseover", (e) => {
      const t = e.target.closest("[data-tip]");
      if (t) showTip(t);
    });
    document.addEventListener("mouseout", (e) => {
      if (!activeTarget) return;
      const to = e.relatedTarget?.closest?.("[data-tip]");
      if (!to || to !== activeTarget) hideTip();
    });
    document.addEventListener("focusin", (e) => {
      const t = e.target.closest("[data-tip]");
      if (t) showTip(t);
    });
    document.addEventListener("focusout", () => hideTip());
  }

  let _proxySyncTimer = null;
  function scheduleProxySync() {
    if (!state.config) return;
    clearTimeout(_proxySyncTimer);
    _proxySyncTimer = setTimeout(() => {
      apiJson("/api/proxy/state", {
        method: "POST",
        body: JSON.stringify({
          arm: state.arm,
          mounted_brains: state.mountedBrains,
          config: state.config,
          api_key: state.apiKey,
        }),
      })
        .then((ps) => {
          $("proxyUpstreamSummary").textContent = `Upstream: ${ps.upstream_base || state.config.transport.endpoint} • Arm ${ps.arm} • ${ps.mounted_brains.length} brain(s)`;
        })
        .catch(() => {});
    }, 250);
  }

  async function loadProxyStateOnInit() {
    try {
      const ps = await apiJson("/api/proxy/state");
      if (ps.arm !== undefined) {
        state.arm = Number(ps.arm);
        $("armSwitcher").querySelectorAll(".arm-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.arm) === state.arm));
      }
      if (ps.config) {
        state.config = ps.config;
        state.defaultConfig = deepClone(ps.config);
      }
      if (Array.isArray(ps.mounted_brains) && localStorage.getItem("callosa_mounted_brains") === null) {
        state.mountedBrains = ps.mounted_brains;
      }
      const proxyUrl = `${window.location.origin}/v1`;
      $("proxyEndpointCode").textContent = proxyUrl;
      $("hermesProxyUrlDisplay").textContent = proxyUrl;
      $("proxyUpstreamSummary").textContent = `Upstream: ${ps.upstream_base || state.config?.transport?.endpoint || ""} • Arm ${state.arm} • ${state.mountedBrains.length} brain(s)`;
      renderKnobs();
      updateStatusPills();
    } catch {}
  }

  function connectProxyEventStream() {
    if (state.proxyEventSource) {
      state.proxyEventSource.close();
    }
    const es = new EventSource("/api/proxy/events");
    state.proxyEventSource = es;
    es.onopen = () => {
      $("proxyBusStatus").textContent = "Live";
    };
    es.onerror = () => {
      $("proxyBusStatus").textContent = "Reconnecting…";
    };
    es.onmessage = (msg) => {
      try {
        const evt = JSON.parse(msg.data);
        handleLiveProxyEvent(evt);
      } catch {}
    };
  }

  function handleLiveProxyEvent(evt) {
    const rid = evt.request_id;
    const isStudio = evt.source === "studio";
    if (rid && !isStudio) {
      if (!state.proxyRequests.has(rid)) {
        state.proxyRequests.set(rid, {
          request_id: rid,
          profile: evt.profile || "default",
          model: evt.model || "",
          arm: evt.arm ?? state.arm,
          mounted_brains: evt.mounted_brains || [],
          prompt_preview: evt.prompt_preview || "",
          has_tools: Boolean(evt.has_tools),
          tool_count: evt.tool_count || 0,
          status: "streaming",
          events: [],
          metrics: null,
          ts: evt.ts || Date.now() / 1000,
        });
      }
      const rec = state.proxyRequests.get(rid);
      if (evt.type === "proxy_request_start") {
        Object.assign(rec, {
          profile: evt.profile || rec.profile,
          model: evt.model || rec.model,
          arm: evt.arm ?? rec.arm,
          mounted_brains: evt.mounted_brains || rec.mounted_brains,
          prompt_preview: evt.prompt_preview || rec.prompt_preview,
          has_tools: Boolean(evt.has_tools),
          tool_count: evt.tool_count || 0,
          status: "streaming",
        });
      } else if (evt.type === "proxy_request_complete") {
        rec.status = "done";
        rec.metrics = evt;
      } else if (evt.type === "proxy_request_error") {
        rec.status = "error";
        rec.error = evt.error;
      } else {
        rec.events.push(evt);
        if (evt.type === "upfront_recall" || evt.type === "conscious_verb") {
          for (const it of evt.items || []) flashLobe(it.region);
        } else if (evt.type === "intuition") {
          flashLobe(evt.region);
        } else if (evt.type === "subconscious_scan") {
          appendTelemetryScan(evt);
        }
      }
      renderProxyTrafficList();
    }
    scheduleTelemetryRefresh();
  }

  let _telemetryTimer = null;
  function scheduleTelemetryRefresh() {
    clearTimeout(_telemetryTimer);
    _telemetryTimer = setTimeout(fetchTelemetry, 150);
  }

  async function fetchTelemetry() {
    try {
      const snap = await apiJson("/api/telemetry");
      state.telemetrySnapshot = snap;
      renderTelemetryDashboard(snap);
    } catch {}
  }

  function formatAgo(ts) {
    if (!ts) return "never";
    const diff = Math.max(0, Math.round(Date.now() / 1000 - ts));
    if (diff < 5) return "just now";
    if (diff < 60) return `${diff}s ago`;
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    return `${Math.floor(diff / 3600)}h ago`;
  }

  function renderTelemetryHeartbeat(snap) {
    const k = snap.kpis || {};
    const last = snap.last_activity || {};
    const banner = $("telemetryHeartbeatBanner");
    const dot = $("dashLiveDot");
    const topDot = $("telemetryLiveDot");
    const title = $("dashHeartbeatTitle");
    const sub = $("dashHeartbeatSub");

    const routedCount = state.hermesProfiles.filter((p) => p.routed_via_callosa).length;
    const isActiveNow = (k.active_requests || 0) > 0;
    const isRecent = last.ts && (Date.now() / 1000 - last.ts) < 120;

    if (isActiveNow) {
      banner.classList.add("active-live");
      dot.className = "dot pulse";
      topDot.className = "dot pulse";
      title.textContent = `LIVE NOW — ${k.active_requests} active turn(s) flowing through Callosa`;
    } else if (last.ts) {
      banner.classList.toggle("active-live", Boolean(isRecent));
      dot.className = isRecent ? "dot ok" : "dot warn";
      topDot.className = isRecent ? "dot ok" : "dot warn";
      title.textContent = `${isRecent ? "ACTIVE" : "IDLE"} — Last ${last.source === "studio" ? "Studio" : `Proxy (${last.profile || "default"})`} turn ${formatAgo(last.ts)}`;
    } else {
      banner.classList.remove("active-live");
      dot.className = "dot warn";
      topDot.className = "dot";
      title.textContent = "Waiting for cognitive traffic…";
    }
    sub.textContent = `Hermes Bridge: ${routedCount}/${state.hermesProfiles.length} profiles routed • ${k.total_scans || 0} clauses scanned • ${k.total_intuitions || 0} intuitions fired`;
    $("telemetryNavBadge").textContent = String(k.total_scans || 0);
  }

  function renderTelemetryDashboard(snap) {
    if (!snap) return;
    renderTelemetryHeartbeat(snap);

    const k = snap.kpis || {};
    const scanLat = snap.scan_latency || {};
    const reqLat = snap.request_latency || {};

    $("kpiTotalTurns").textContent = String(k.total_requests || 0);
    $("kpiTurnsSub").textContent = `${k.proxy_requests || 0} proxy • ${k.studio_requests || 0} studio • ${k.active_requests || 0} active`;
    $("kpiTotalScans").textContent = String(k.total_scans || 0);
    $("kpiScansSub").textContent = `median ${scanLat.median_ms || 0}ms • p95 ${scanLat.p95_ms || 0}ms`;
    $("kpiTotalIntuitions").textContent = String(k.total_intuitions || 0);
    $("kpiIntuitionsSub").textContent = `${Number(k.fire_rate_pct || 0).toFixed(1)}% fire rate`;
    $("kpiTotalVerbs").textContent = String(k.total_conscious_verbs || 0);
    $("kpiVerbsSub").textContent = `${k.total_tool_calls || 0} tool calls • ${k.total_upfront_memories || 0} upfront`;
    $("kpiPrefixResumes").textContent = String(k.prefix_resumes || 0);
    $("kpiPrefixSub").textContent = `${k.bounded_fallbacks || 0} bounded fallbacks`;
    $("kpiTurnLatency").textContent = `${reqLat.median_ms || 0} ms`;
    $("kpiLatencySub").textContent = `p95 ${reqLat.p95_ms || 0} ms • ${k.total_errors || 0} errors`;

    const ratios = (snap.recent_ratios || []).filter((r) => state.dashSourceFilter === "all" || r.source === state.dashSourceFilter);
    renderGateRatioChart(ratios);
    renderLatencySparkline(scanLat);

    // Breakdown panels
    const lobeEntries = LOBES.map((l) => ({
      label: l,
      value: (snap.lobe_counts || {})[l] || 0,
      color: `var(--lobe-${l})`,
    }));
    renderHbarList($("dashLobeBars"), lobeEntries, "No lobe activations recorded yet.");

    const brainEntries = Object.entries(snap.brain_hits || {}).map(([name, val]) => ({
      label: name,
      value: val,
      color: "var(--accent)",
    }));
    renderHbarList($("dashBrainBars"), brainEntries, "No brain hits recorded yet.");

    const decEntries = Object.entries(snap.decision_counts || {})
      .filter(([, v]) => v > 0)
      .sort((a, b) => b[1] - a[1])
      .map(([name, val]) => ({
        label: name,
        value: val,
        color: name === "fired" ? "var(--ok)" : name === "below_tau" ? "var(--accent-2)" : "var(--warn)",
      }));
    const profEntries = Object.entries(snap.profile_counts || {}).map(([name, val]) => ({
      label: `profile:${name}`,
      value: val,
      color: "var(--lobe-temporal)",
    }));
    renderHbarList($("dashDecisionBars"), [...decEntries, ...profEntries], "No gate decisions yet.");

    renderTelemetryEventsTable(snap.recent_events || []);
  }

  function renderHbarList(container, items, emptyMsg) {
    if (!container) return;
    const nonZero = items.filter((i) => i.value > 0);
    const list = nonZero.length > 0 ? items : [];
    if (list.length === 0) {
      container.innerHTML = `<div class="muted" style="font-size:12px;">${escapeHtml(emptyMsg)}</div>`;
      return;
    }
    const maxVal = Math.max(1, ...list.map((i) => i.value));
    container.innerHTML = "";
    for (const item of list) {
      const pct = Math.round((item.value / maxVal) * 100);
      const row = document.createElement("div");
      row.className = "hbar-row";
      row.innerHTML = `
        <div class="hbar-meta">
          <span class="mono">${escapeHtml(item.label)}</span>
          <span class="mono muted">${item.value}</span>
        </div>
        <div class="hbar-track"><div class="hbar-fill" style="width:${pct}%; background:${item.color};"></div></div>
      `;
      container.appendChild(row);
    }
  }

  function renderGateRatioChart(ratios) {
    const svg = $("gateRatioSvg");
    if (!svg) return;
    $("ratioChartSummary").textContent = `last ${ratios.length} scans`;
    const W = 480;
    const H = 170;
    const padL = 28;
    const padR = 10;
    const padT = 12;
    const padB = 18;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    if (!ratios.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="var(--text-muted)" font-size="12">No subconscious clause scans yet</text>`;
      return;
    }

    const maxR = Math.max(1.5, ...ratios.map((r) => Number(r.ratio || 0)));
    const yFor = (val) => padT + plotH - Math.min(1, Math.max(0, val / maxR)) * plotH;
    const yThresh = yFor(1.0);
    const barSlot = plotW / Math.max(1, ratios.length);
    const barW = Math.max(3, Math.min(18, barSlot * 0.72));

    let out = `
      <line x1="${padL}" y1="${yThresh.toFixed(1)}" x2="${W - padR}" y2="${yThresh.toFixed(1)}" stroke="var(--warn)" stroke-width="1.2" stroke-dasharray="4 3" />
      <text x="4" y="${(yThresh + 4).toFixed(1)}" fill="var(--warn)" font-size="10" font-family="var(--font-mono)">1.0</text>
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--border-strong)" stroke-width="1" />
    `;

    ratios.forEach((r, idx) => {
      const val = Number(r.ratio || 0);
      const yTop = yFor(val);
      const h = Math.max(2, padT + plotH - yTop);
      const x = padL + idx * barSlot + (barSlot - barW) / 2;
      const fired = r.decision === "fired" || val >= 1.0;
      const fill = fired ? "var(--ok)" : r.region ? `var(--lobe-${r.region})` : "var(--accent)";
      const tip = `[${r.source}/${r.profile}] ρ=${val.toFixed(3)} (${r.decision}) • ${r.latency_ms}ms${r.top_title ? " • #" + r.top_id + " " + r.top_title : ""}${r.clause ? " — " + r.clause : ""}`;
      out += `<rect x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${fill}" opacity="${fired ? "0.95" : "0.68"}" data-tip="${escapeHtml(tip)}" />`;
    });
    svg.innerHTML = out;
  }

  function renderLatencySparkline(scanLat) {
    const svg = $("scanLatencySvg");
    if (!svg) return;
    const series = scanLat.series || [];
    $("latencyChartSummary").textContent = `min ${scanLat.min_ms || 0} • med ${scanLat.median_ms || 0} • p95 ${scanLat.p95_ms || 0} ms`;
    const W = 480;
    const H = 170;
    const padL = 34;
    const padR = 10;
    const padT = 14;
    const padB = 18;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    if (!series.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="var(--text-muted)" font-size="12">No scan latency samples yet</text>`;
      return;
    }

    const maxLat = Math.max(10, ...series);
    const pts = series.map((v, i) => {
      const x = series.length === 1 ? padL + plotW / 2 : padL + (i / (series.length - 1)) * plotW;
      const y = padT + plotH - (v / maxLat) * plotH;
      return [x, y, v];
    });
    const linePath = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const areaPath = `${linePath} L${pts[pts.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${pts[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
    const medY = padT + plotH - ((scanLat.median_ms || 0) / maxLat) * plotH;

    let out = `
      <defs>
        <linearGradient id="latGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.35" />
          <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.02" />
        </linearGradient>
      </defs>
      <line x1="${padL}" y1="${medY.toFixed(1)}" x2="${W - padR}" y2="${medY.toFixed(1)}" stroke="var(--accent-2)" stroke-width="1" stroke-dasharray="4 3" />
      <text x="3" y="${(medY + 4).toFixed(1)}" fill="var(--accent-2)" font-size="9.5" font-family="var(--font-mono)">${Math.round(scanLat.median_ms || 0)}</text>
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--border-strong)" stroke-width="1" />
      <path d="${areaPath}" fill="url(#latGrad)" />
      <path d="${linePath}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
    `;
    if (pts.length <= 60) {
      for (const [x, y, v] of pts) {
        out += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.6" fill="var(--accent)" data-tip="Scan latency: ${v} ms" />`;
      }
    }
    svg.innerHTML = out;
  }

  function renderTelemetryEventsTable(events) {
    const tbody = $("dashEventsTbody");
    if (!tbody) return;
    const filtered = events.filter((ev) => {
      if (state.dashSourceFilter !== "all" && ev.source !== state.dashSourceFilter) return false;
      if (state.dashEventTypeFilter === "requests") {
        return ["proxy_request_start", "proxy_request_complete", "run_start", "run_complete", "proxy_request_error", "error"].includes(ev.type);
      }
      if (state.dashEventTypeFilter !== "all" && ev.type !== state.dashEventTypeFilter) return false;
      return true;
    });

    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted">No matching telemetry events yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = "";
    for (const ev of filtered.slice(0, 60)) {
      const tr = document.createElement("tr");
      const dt = ev.ts ? new Date(ev.ts * 1000).toLocaleTimeString() : "";
      const metrics = [];
      if (ev.ratio !== undefined && ev.ratio !== null) metrics.push(`ρ=${Number(ev.ratio).toFixed(2)}`);
      if (ev.latency_ms !== undefined) metrics.push(`${ev.latency_ms}ms`);
      if (ev.wall_clock_ms !== undefined) metrics.push(`${ev.wall_clock_ms}ms`);
      if (ev.decision) metrics.push(ev.decision);
      const lobeHtml = ev.region ? `<span class="lobe-pill ${escapeHtml(ev.region)}">${escapeHtml(ev.region)}</span> ` : "";
      const brainHtml = ev.brain ? `<span class="tag mono">${escapeHtml(ev.brain)}</span> ` : "";

      tr.innerHTML = `
        <td class="mono muted" style="white-space:nowrap;">${escapeHtml(dt)}</td>
        <td><span class="tag mono">${escapeHtml(ev.source || "proxy")}/${escapeHtml(ev.profile || "default")}</span></td>
        <td><span class="tag mono">${escapeHtml(ev.type)}</span></td>
        <td>${lobeHtml}${brainHtml}${escapeHtml(ev.summary || "")}</td>
        <td class="mono muted" style="white-space:nowrap;">${escapeHtml(metrics.join(" • "))}</td>
      `;
      tbody.appendChild(tr);
    }
  }

  function renderProxyTrafficList() {
    const box = $("proxyTrafficList");
    if (!box) return;
    if (state.proxyRequests.size === 0) {
      box.innerHTML = `<div class="muted" style="font-size:12px;">Route Hermes (or any OpenAI client) to <code>${escapeHtml(window.location.origin)}/v1</code> via <strong>Hermes Bridge</strong> to watch live cognitive interception here.</div>`;
      return;
    }
    const items = Array.from(state.proxyRequests.values()).reverse().slice(0, 25);
    box.innerHTML = "";
    for (const r of items) {
      const card = document.createElement("div");
      card.className = `proxy-req-card ${r.status === "streaming" ? "live" : ""}`;
      const statusDot = r.status === "streaming" ? "pulse" : r.status === "error" ? "err" : "ok";
      const badges = r.events
        .filter((e) => e.type === "intuition" || e.type === "conscious_verb" || e.type === "upfront_recall")
        .map((e) => {
          if (e.type === "intuition") {
            return `<span class="lobe-pill ${escapeHtml(e.region)}">⚡ #${e.memory_id} ${escapeHtml(e.region)}</span>`;
          }
          if (e.type === "conscious_verb") {
            return `<span class="tag mono">🧭 &lt;brain op="${escapeHtml(e.op)}"/&gt;</span>`;
          }
          return `<span class="tag">📥 ${(e.items || []).length} upfront</span>`;
        })
        .join(" ");

      card.innerHTML = `
        <div style="display:flex; align-items:center; justify-content:space-between; gap:6px; flex-wrap:wrap;">
          <span style="display:flex; align-items:center; gap:5px;">
            <span class="dot ${statusDot}"></span>
            <strong class="mono">${escapeHtml(r.profile)}</strong>
            <span class="tag">Arm ${r.arm}</span>
            ${r.has_tools ? `<span class="tag">${r.tool_count} tools</span>` : ""}
          </span>
          <span class="muted mono">${r.metrics ? `${r.metrics.wall_clock_ms}ms • ${r.metrics.scans} scans` : "live…"}</span>
        </div>
        <div class="muted" style="font-size:11px;">Brains: ${(r.mounted_brains || []).map((b) => escapeHtml(b)).join(", ") || "default"}</div>
        ${r.prompt_preview ? `<div style="font-size:11.5px;">${escapeHtml(r.prompt_preview)}</div>` : ""}
        ${badges ? `<div style="display:flex; flex-wrap:wrap; gap:4px;">${badges}</div>` : ""}
        ${r.error ? `<div style="color:var(--danger); font-size:11px;">${escapeHtml(r.error)}</div>` : ""}
      `;
      box.appendChild(card);
    }
  }

  async function loadHermesProfiles() {
    try {
      const data = await apiJson("/api/hermes/profiles");
      state.hermesProfiles = data.profiles || [];
      const routed = state.hermesProfiles.filter((p) => p.routed_via_callosa).length;
      const total = state.hermesProfiles.length;
      $("hermesDot").className = routed > 0 ? "dot ok" : "dot warn";
      $("hermesBtnText").textContent = total > 0 ? `Hermes: ${routed}/${total}` : "Hermes Bridge";
      $("hermesRoutedSummary").textContent = `${routed}/${total} routed via Callosa`;
      if ($("hermesModal").classList.contains("open")) {
        renderHermesProfilesList();
      }
    } catch {}
  }

  function renderHermesProfilesList() {
    const list = $("hermesProfilesList");
    if (!list) return;
    $("hermesUpstreamLabel").textContent = `Upstream LLM target: ${state.config?.transport?.endpoint || "not configured"}`;
    list.innerHTML = "";
    if (!state.hermesProfiles.length) {
      list.innerHTML = `<div class="muted">No Hermes profiles found in ~/.hermes.</div>`;
      return;
    }
    for (const p of state.hermesProfiles) {
      const card = document.createElement("div");
      card.className = `hermes-profile-card ${p.routed_via_callosa ? "routed" : ""}`;
      const overrideText = Array.isArray(p.brains_override) && p.brains_override.length
        ? p.brains_override.join(", ")
        : "Follow Studio Brains";
      card.innerHTML = `
        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;">
          <div style="display:flex; align-items:center; gap:7px; flex-wrap:wrap;">
            <span class="dot ${p.routed_via_callosa ? "ok" : "warn"}"></span>
            <strong>${escapeHtml(p.name)}</strong>
            <span class="tag mono">${escapeHtml(p.model || "default")}</span>
            ${p.routed_via_callosa ? `<span class="tag core">Routed via Callosa</span>` : `<span class="tag">Direct</span>`}
          </div>
          <div style="display:flex; align-items:center; gap:6px;">
            <button class="btn btn-xs ${p.routed_via_callosa ? "" : "btn-primary"}" data-action="toggle-route">
              ${p.routed_via_callosa ? "Restore Direct" : "Route via Callosa"}
            </button>
          </div>
        </div>
        <div class="field-hint mono">base_url: ${escapeHtml(p.base_url || "(unset)")} ${p.locira_home ? `• locira: ${escapeHtml(p.locira_home)}` : ""}</div>
        <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
          <span class="field-hint">Brains:</span>
          <span class="tag mono" style="flex:1; min-width:160px;">${escapeHtml(overrideText)}</span>
          <button class="btn btn-xs" data-action="pin-studio-brains" title="Pin currently mounted Studio brains specifically to this Hermes profile">Pin Studio Brains (${state.mountedBrains.length})</button>
          ${Array.isArray(p.brains_override) ? `<button class="btn btn-xs btn-ghost" data-action="clear-brains">Follow Studio</button>` : ""}
        </div>
      `;

      card.querySelector('[data-action="toggle-route"]').addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/hermes/route", {
            method: "POST",
            body: JSON.stringify({ profile_name: p.name, enable_callosa: !p.routed_via_callosa }),
          });
          state.hermesProfiles = res.profiles || [];
          await loadHermesProfiles();
          showToast(`${p.name}: ${!p.routed_via_callosa ? "routed via Callosa" : "restored direct"}`, "ok");
        } catch (e) {
          showToast(e.message, "err");
        }
      });

      card.querySelector('[data-action="pin-studio-brains"]').addEventListener("click", async () => {
        try {
          await apiJson("/api/hermes/profile-brains", {
            method: "POST",
            body: JSON.stringify({ profile_name: p.name, brains: state.mountedBrains }),
          });
          await loadHermesProfiles();
          showToast(`Pinned [${state.mountedBrains.join(", ")}] to Hermes '${p.name}'`, "ok");
        } catch (e) {
          showToast(e.message, "err");
        }
      });

      const clrBtn = card.querySelector('[data-action="clear-brains"]');
      if (clrBtn) {
        clrBtn.addEventListener("click", async () => {
          try {
            await apiJson("/api/hermes/profile-brains", {
              method: "POST",
              body: JSON.stringify({ profile_name: p.name, brains: null }),
            });
            await loadHermesProfiles();
            showToast(`Hermes '${p.name}' now follows Studio Brains`, "info");
          } catch (e) {
            showToast(e.message, "err");
          }
        });
      }
      list.appendChild(card);
    }
  }

  function loadSavedTheme() {
    const saved = localStorage.getItem("callosa_theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
  }

  async function loadStatusAndConfig() {
    try {
      const [statusData, cfgResp] = await Promise.all([
        apiJson("/api/status"),
        apiJson(`/api/config?profile=${encodeURIComponent(state.profile)}`),
      ]);
      state.status = statusData;
      state.profiles = statusData.profiles || ["default"];
      state.config = cfgResp.config;
      state.defaultConfig = deepClone(cfgResp.config);

      // Restore saved mounted brains or default layers (allow explicit [] for pass-through)
      const savedBrains = localStorage.getItem("callosa_mounted_brains");
      if (savedBrains !== null) {
        try {
          const parsed = JSON.parse(savedBrains);
          if (Array.isArray(parsed)) state.mountedBrains = parsed;
        } catch {}
      } else if (state.config?.locira?.default_layers?.length) {
        state.mountedBrains = [...state.config.locira.default_layers];
      }

      // Smart first-run auto-config if default endpoint (:8080) isn't up but :8000 is running
      const localLlms = statusData.local_llms || [];
      const curEndpoint = state.config?.transport?.endpoint || "";
      const hasSavedOverrides = localStorage.getItem("callosa_user_configured") === "1";
      if (!hasSavedOverrides && localLlms.length > 0 && curEndpoint.includes(":8080")) {
        const match8080 = localLlms.find((l) => l.base_url.includes(":8080"));
        if (!match8080) {
          const best = localLlms[0];
          state.config.transport.mode = best.mode;
          state.config.transport.submode = best.submode;
          state.config.transport.endpoint = best.endpoint;
          if (best.models && best.models.length > 0) {
            state.config.transport.model = best.models[0];
            state.discoveredModels = best.models;
          }
        }
      } else if (localLlms.length > 0) {
        const matchCur = localLlms.find((l) => curEndpoint.startsWith(l.base_url.replace("/v1", "")));
        if (matchCur && matchCur.models?.length) state.discoveredModels = matchCur.models;
      }

      if (statusData.locira?.server_url) {
        $("openLociraUiLink").href = statusData.locira.server_url;
        if ($("trOpenLociraLink")) $("trOpenLociraLink").href = statusData.locira.server_url;
      }

      renderProfilesDropdown();
      updateStatusPills();
      renderKnobs();
      renderMountedStrip();
    } catch (err) {
      showToast(`Init failed: ${err.message}`, "err");
    }
  }

  function renderProfilesDropdown() {
    const sel = $("profileSelect");
    sel.innerHTML = "";
    for (const p of state.profiles) {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = `Profile: ${p}`;
      if (p === state.profile) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  function updateStatusPills() {
    const loc = state.status?.locira;
    const locDot = $("lociraDot");
    const locTxt = $("lociraStatusText");
    if (loc?.reachable) {
      locDot.className = "dot ok";
      locTxt.textContent = `Locira • ${loc.brain_count} brains`;
      $("openLociraUiLink").href = loc.server_url;
      $("openLociraUiLink").style.display = "";
    } else {
      locDot.className = "dot warn";
      locTxt.textContent = "Locira: SQLite fallback";
      $("openLociraUiLink").style.display = "none";
    }

    const mode = state.config?.transport?.mode || "mock";
    const model = state.config?.transport?.model || "local";
    const llmDot = $("llmDot");
    const llmTxt = $("llmStatusText");
    const localLlms = state.status?.local_llms || [];
    const endpoint = state.config?.transport?.endpoint || "";
    const matchingLocal = localLlms.find((l) => endpoint.startsWith(l.base_url.replace("/v1", "")));

    if (mode === "mock") {
      llmDot.className = "dot warn";
      llmTxt.textContent = "Demo Mock LLM";
    } else if (matchingLocal || !endpoint.includes("127.0.0.1")) {
      llmDot.className = "dot ok";
      llmTxt.textContent = `${model} (${mode === "local_kv" ? "Mode A" : state.config.transport.submode.toUpperCase()})`;
    } else {
      llmDot.className = "dot err";
      llmTxt.textContent = `${model} (offline?)`;
    }

    $("heroStackSummary").textContent = loc?.reachable
      ? `Locira online (${loc.brain_count} brains) • ${mode === "mock" ? "Mock LLM" : model}`
      : `Offline SQLite mode • ${mode === "mock" ? "Mock LLM" : model}`;
  }

  // --- Brains Sidebar ---
  async function loadBrains() {
    try {
      const loc = state.config?.locira || {};
      const qs = new URLSearchParams({
        profile: state.profile,
        server_url: loc.server_url || "",
        backend: loc.backend || "auto",
        project_db: loc.project_db_path || "",
        permanent_db: loc.permanent_db_path || "",
      });
      const data = await apiJson(`/api/brains?${qs.toString()}`);
      state.brains = data.brains || [];

      // If mountedBrains are default layers and real Locira brains exist, keep valid selections or auto-pick core if none match
      if (data.reachable && state.brains.length > 0 && (state.mountedBrains.length > 0 || localStorage.getItem("callosa_mounted_brains") === null)) {
        const ids = new Set(state.brains.map((b) => b.id));
        const hasAnyReal = state.mountedBrains.some((id) => ids.has(id));
        if (!hasAnyReal) {
          const def = data.default_brain && ids.has(data.default_brain) ? data.default_brain : state.brains[0].id;
          state.mountedBrains = [def];
        }
      }
      renderBrains();
      renderMountedStrip();
      renderTrainerRetrainSelect();
    } catch (err) {
      showToast(`Failed to load brains: ${err.message}`, "err");
    }
  }

  function brainCategory(b) {
    if (b.is_trainer || b.id.startsWith("trainer:")) return "trainer";
    if (!b.isolated || ["core", "finance", "health", "permanent", "project"].includes(b.id)) return "core";
    return "domain";
  }

  function renderBrains() {
    const list = $("brainList");
    const q = state.brainSearch.trim().toLowerCase();
    const filter = state.brainFilter;
    const mountedSet = new Set(state.mountedBrains);

    const filtered = state.brains.filter((b) => {
      if (filter === "mounted" && !mountedSet.has(b.id)) return false;
      if (filter === "domain" && brainCategory(b) !== "domain") return false;
      if (filter === "trainer" && brainCategory(b) !== "trainer") return false;
      if (filter === "core" && brainCategory(b) !== "core") return false;
      if (!q) return true;
      return (
        b.id.toLowerCase().includes(q) ||
        (b.display_name || "").toLowerCase().includes(q) ||
        (b.description || "").toLowerCase().includes(q)
      );
    });

    $("mountedCountLabel").textContent = String(state.mountedBrains.length);
    list.innerHTML = "";

    if (filtered.length === 0) {
      list.innerHTML = `<div class="muted" style="padding:12px; font-size:12px;">No brains match this filter.</div>`;
      return;
    }

    for (const b of filtered) {
      const isMounted = mountedSet.has(b.id);
      const cat = brainCategory(b);
      const card = document.createElement("div");
      card.className = `brain-card ${isMounted ? "mounted" : ""}`;
      card.dataset.brainId = b.id;

      const badgeHtml =
        cat === "trainer"
          ? `<span class="tag trainer">Trainer</span>`
          : cat === "core"
          ? `<span class="tag core">Core</span>`
          : `<span class="tag isolated">Domain</span>`;

      card.innerHTML = `
        <div class="brain-card-top">
          <div class="brain-check-wrap">
            <div class="brain-check">${isMounted ? "✓" : ""}</div>
            <div style="min-width:0;">
              <div class="brain-name" title="${escapeHtml(b.display_name || b.name)}">${escapeHtml(b.display_name || b.name)}</div>
              <div class="brain-id-mono">${escapeHtml(b.id)}</div>
            </div>
          </div>
          ${badgeHtml}
        </div>
        ${b.description ? `<div class="brain-desc">${escapeHtml(b.description)}</div>` : ""}
        <div class="brain-meta">
          <span>${Number(b.stats?.items || 0).toLocaleString()} items • ${Number(b.stats?.links || 0).toLocaleString()} links</span>
          ${b.stats?.due_pokes ? `<span style="color:var(--warn);">${b.stats.due_pokes} pokes</span>` : ""}
        </div>
      `;

      card.addEventListener("click", () => toggleBrainMount(b.id));
      list.appendChild(card);
    }
  }

  function toggleBrainMount(brainId) {
    const idx = state.mountedBrains.indexOf(brainId);
    if (idx >= 0) {
      state.mountedBrains.splice(idx, 1);
    } else {
      state.mountedBrains.push(brainId);
    }
    localStorage.setItem("callosa_mounted_brains", JSON.stringify(state.mountedBrains));
    renderBrains();
    renderMountedStrip();
    scheduleProxySync();
  }

  function renderMountedStrip() {
    const strip = $("mountedStrip");
    $("mountedCountLabel").textContent = String(state.mountedBrains.length);
    if (state.mountedBrains.length === 0) {
      strip.innerHTML = `<span style="color:var(--warn);">⏸ 0 brains mounted — Proxy is in pass-through mode (select any brain on the left to activate Callosa).</span>`;
      return;
    }
    strip.innerHTML = `<span class="muted">Mounted (${state.mountedBrains.length}):</span>`;
    for (const id of state.mountedBrains) {
      const chip = document.createElement("span");
      chip.className = "mounted-chip";
      chip.innerHTML = `<span>${escapeHtml(id)}</span><button type="button" title="Unmount ${escapeHtml(id)}">×</button>`;
      chip.querySelector("button").addEventListener("click", () => toggleBrainMount(id));
      strip.appendChild(chip);
    }
  }

  // --- Quick Recall Probe ---
  async function runRecallProbe() {
    const q = $("probeQueryInput").value.trim();
    if (!q) return;
    const resBox = $("probeResults");
    resBox.innerHTML = `<div class="muted" style="font-size:11.5px;">Recalling across ${state.mountedBrains.length || "default"} brain(s)…</div>`;
    try {
      const data = await apiJson("/api/recall-test", {
        method: "POST",
        body: JSON.stringify({
          query: q,
          brains: state.mountedBrains,
          top_k: state.config?.locira?.upfront_top_k || 6,
          locira: state.config?.locira || {},
        }),
      });
      $("probeLatencyBadge").textContent = `${data.latency_ms} ms`;
      resBox.innerHTML = "";
      if (!data.results || data.results.length === 0) {
        resBox.innerHTML = `<div class="muted" style="font-size:11.5px;">No matching memories found.</div>`;
        return;
      }
      for (const item of data.results) {
        const el = document.createElement("div");
        el.className = "probe-item";
        el.innerHTML = `
          <div style="display:flex; align-items:center; gap:5px; flex-wrap:wrap; margin-bottom:3px;">
            <span class="lobe-pill ${escapeHtml(item.region)}">${escapeHtml(item.region)}</span>
            <span class="tag mono">${escapeHtml(item.brain)}</span>
            <span class="tag mono">#${item.id}</span>
            <span class="muted mono" style="margin-left:auto;">sim ${item.similarity}</span>
          </div>
          <div style="font-weight:600;">${escapeHtml(item.title)}</div>
          <div class="muted" style="font-size:11px; margin-top:2px;">${escapeHtml((item.content || "").slice(0, 160))}</div>
        `;
        resBox.appendChild(el);
      }
    } catch (err) {
      resBox.innerHTML = `<div style="color:var(--danger); font-size:11.5px;">${escapeHtml(err.message)}</div>`;
    }
  }

  // --- Settings & Knobs Renderer ---
  function renderKnobs() {
    if (!state.config) return;
    const c = state.config;
    if (!c.proxy) {
      c.proxy = {
        continuation_mode: "auto",
        cache_prompt: true,
        enable_upfront_in_proxy: false,
        hide_injected_xml_downstream: true,
        intercept_completions: true,
      };
    }
    const container = $("knobsContainer");
    container.innerHTML = "";

    const tipHtml = (tip) =>
      tip ? `<span class="info-tip" tabindex="0" data-tip="${escapeHtml(tip)}">?</span>` : "";

    const makeRangeField = (path, label, min, max, step, hint = "", lobe = null, tip = "") => {
      const val = Number(getNested(c, path) ?? 0);
      const wrap = document.createElement("div");
      wrap.className = "field-row";
      wrap.innerHTML = `
        <div class="field-head">
          <span class="field-label">
            ${lobe ? `<span class="lobe-dot" style="background:var(--lobe-${lobe});"></span>` : ""}
            ${escapeHtml(label)}
            ${tipHtml(tip)}
          </span>
        </div>
        <div class="slider-pair">
          <input type="range" min="${min}" max="${max}" step="${step}" value="${val}" data-path="${path}" />
          <input type="number" class="num-input" min="${min}" max="${max}" step="${step}" value="${val}" data-path="${path}" />
        </div>
        ${hint ? `<span class="field-hint">${escapeHtml(hint)}</span>` : ""}
      `;
      const [rangeEl, numEl] = wrap.querySelectorAll("input");
      const sync = (nextVal) => {
        const parsed = Number(nextVal);
        if (Number.isNaN(parsed)) return;
        rangeEl.value = String(parsed);
        numEl.value = String(parsed);
        setNested(state.config, path, step >= 1 ? Math.round(parsed) : parsed);
        localStorage.setItem("callosa_user_configured", "1");
        updateStatusPills();
        scheduleProxySync();
      };
      rangeEl.addEventListener("input", () => sync(rangeEl.value));
      numEl.addEventListener("change", () => sync(numEl.value));
      return wrap;
    };

    const makeCheckboxField = (path, label, hint = "", tip = "", onAfterChange = null) => {
      const checked = Boolean(getNested(c, path));
      const wrap = document.createElement("div");
      wrap.className = "field-row";
      wrap.innerHTML = `
        <label class="switch-row">
          <span class="field-label">${escapeHtml(label)} ${tipHtml(tip)}</span>
          <input type="checkbox" ${checked ? "checked" : ""} />
        </label>
        ${hint ? `<span class="field-hint">${escapeHtml(hint)}</span>` : ""}
      `;
      wrap.querySelector("input").addEventListener("change", (e) => {
        setNested(state.config, path, e.target.checked);
        localStorage.setItem("callosa_user_configured", "1");
        if (onAfterChange) onAfterChange(e.target.checked);
        scheduleProxySync();
      });
      return wrap;
    };

    const makeSelectField = (path, label, options, hint = "", tip = "") => {
      const val = String(getNested(c, path) ?? "");
      const wrap = document.createElement("div");
      wrap.className = "field-row";
      wrap.innerHTML = `
        <span class="field-label">${escapeHtml(label)} ${tipHtml(tip)}</span>
        <select class="input">
          ${options.map((o) => `<option value="${escapeHtml(o.value)}" ${o.value === val ? "selected" : ""}>${escapeHtml(o.label)}</option>`).join("")}
        </select>
        ${hint ? `<span class="field-hint">${escapeHtml(hint)}</span>` : ""}
      `;
      wrap.querySelector("select").addEventListener("change", (e) => {
        setNested(state.config, path, e.target.value);
        localStorage.setItem("callosa_user_configured", "1");
        updateStatusPills();
        scheduleProxySync();
      });
      return wrap;
    };

    const makeTextField = (path, label, placeholder = "", hint = "", tip = "") => {
      const val = String(getNested(c, path) ?? "");
      const wrap = document.createElement("div");
      wrap.className = "field-row";
      wrap.innerHTML = `
        <span class="field-label">${escapeHtml(label)} ${tipHtml(tip)}</span>
        <input type="text" class="input mono" value="${escapeHtml(val)}" placeholder="${escapeHtml(placeholder)}" />
        ${hint ? `<span class="field-hint">${escapeHtml(hint)}</span>` : ""}
      `;
      wrap.querySelector("input").addEventListener("input", (e) => {
        setNested(state.config, path, e.target.value);
        localStorage.setItem("callosa_user_configured", "1");
        updateStatusPills();
        scheduleProxySync();
      });
      return wrap;
    };

    const makeGroup = (title, open, builders, tip = "") => {
      const det = document.createElement("details");
      det.className = "knob-group";
      if (open) det.open = true;
      det.innerHTML = `<summary><span>${escapeHtml(title)} ${tipHtml(tip)}</span><span class="muted">▾</span></summary>`;
      const body = document.createElement("div");
      body.className = "knob-group-body";
      for (const el of builders) body.appendChild(el);
      det.appendChild(body);
      container.appendChild(det);
    };

    // 0. Proxy Gateway (In-Between for Hermes / Any Agent)
    const upfrontProxyStatus = document.createElement("div");
    upfrontProxyStatus.className = "field-hint mono";
    const updateProxyUpfrontNote = (enabled) => {
      upfrontProxyStatus.textContent = enabled
        ? `Proxy upfront: ON (injecting up to ${c.locira.upfront_top_k} memories before turn)`
        : "Proxy upfront: OFF (effective upfront_top_k = 0 — Hermes handles upfront Locira recall)";
    };
    updateProxyUpfrontNote(Boolean(c.proxy.enable_upfront_in_proxy));

    makeGroup(
      "🔌 Proxy Gateway (In-Between)",
      true,
      [
        makeCheckboxField(
          "proxy.enable_upfront_in_proxy",
          "Upfront Recall in Proxy",
          "Keep OFF when Hermes already uses Locira; turn ON for agents without Locira.",
          "When OFF, Callosa sets effective upfront_top_k = 0 on proxied agent requests so Hermes's own Locira brief isn't duplicated. Callosa still runs mid-thought <intuition> interrupts and <brain/> verbs.",
          updateProxyUpfrontNote
        ),
        upfrontProxyStatus,
        makeSelectField(
          "proxy.continuation_mode",
          "Continuation Strategy",
          [
            { value: "auto", label: "auto (Prefix KV first, fallback to bounded)" },
            { value: "prefix", label: "prefix (Native reasoning_content + prefix:true)" },
            { value: "bounded", label: "bounded (Standard multi-turn continuation)" },
          ],
          "Controls how Callosa resumes generation mid-thought after injecting <intuition>.",
          "auto tries Radiance/vLLM native reasoning_content + prefix:true (zero synthetic user turns, full tool_calls support) and falls back cleanly to bounded continuation for cloud APIs that reject prefix:true."
        ),
        makeCheckboxField(
          "proxy.cache_prompt",
          "Reuse KV Prompt Cache (cache_prompt)",
          "Sends cache_prompt=true to Radiance / llama.cpp for fast continuation.",
          "Tells local inference engines to reuse the KV cache of the system prompt, tools, and thought prefix when resuming after an interrupt."
        ),
        makeCheckboxField(
          "proxy.hide_injected_xml_downstream",
          "Hide Injected XML from Agents",
          "Keeps <intuition> & <mem> tags internal to the model + Proxy tab.",
          "When ON, Callosa injects memories into the model's reasoning context cleanly without echoing raw <intuition>/<mem> XML back into Hermes or IDE chat logs."
        ),
        makeCheckboxField(
          "proxy.intercept_completions",
          "Intercept /v1/completions (Mode A)",
          "Also run subconscious memory control on raw completion callers.",
          "When ON, clients hitting Callosa's /v1/completions endpoint also receive Mode A KV append-forward <intuition> interrupts inside <think>."
        ),
      ],
      "Settings for Callosa's OpenAI-compatible in-between gateway (/v1/chat/completions & /v1/completions) used by Hermes and other agents."
    );

    // 1. Transport & Model
    const endpointWrap = makeTextField(
      "transport.endpoint",
      "Upstream LLM Endpoint URL",
      "http://127.0.0.1:8000/v1/chat/completions",
      "",
      "The upstream model server Callosa forwards requests to (e.g., Radiance :8000, llama-server :8080, Ollama :11434, or OpenRouter). Never point this to Callosa's own port (:8788)."
    );
    const probeRow = document.createElement("div");
    probeRow.style.display = "flex";
    probeRow.style.gap = "6px";
    probeRow.style.marginTop = "4px";
    const testLlmBtn = document.createElement("button");
    testLlmBtn.className = "btn btn-xs";
    testLlmBtn.textContent = "Test & Fetch Models";
    const llmProbeInfo = document.createElement("span");
    llmProbeInfo.className = "field-hint";
    testLlmBtn.addEventListener("click", async () => {
      llmProbeInfo.textContent = "Probing…";
      try {
        const r = await apiJson("/api/probe-llm", {
          method: "POST",
          body: JSON.stringify({ endpoint: state.config.transport.endpoint, api_key: state.apiKey }),
        });
        if (r.reachable) {
          state.discoveredModels = r.models || [];
          llmProbeInfo.textContent = `✓ ${r.models.length} models (${r.latency_ms} ms)`;
          renderKnobs();
        } else {
          llmProbeInfo.textContent = `✗ ${r.error}`;
        }
      } catch (e) {
        llmProbeInfo.textContent = `✗ ${e.message}`;
      }
    });
    probeRow.appendChild(testLlmBtn);
    probeRow.appendChild(llmProbeInfo);
    endpointWrap.appendChild(probeRow);

    const modelWrap = document.createElement("div");
    modelWrap.className = "field-row";
    modelWrap.innerHTML = `
      <span class="field-label">Model ID ${tipHtml("Default model ID used by Callosa Studio chat. Proxied agents (like Hermes) pass their own requested model ID through.")}</span>
      <input type="text" class="input mono" list="knobModelList" value="${escapeHtml(c.transport.model)}" />
      <datalist id="knobModelList">
        ${state.discoveredModels.map((m) => `<option value="${escapeHtml(m)}"></option>`).join("")}
      </datalist>
    `;
    modelWrap.querySelector("input").addEventListener("input", (e) => {
      state.config.transport.model = e.target.value;
      localStorage.setItem("callosa_user_configured", "1");
      updateStatusPills();
      scheduleProxySync();
    });

    const apiKeyWrap = document.createElement("div");
    apiKeyWrap.className = "field-row";
    const envKeys = state.status?.env_keys || {};
    const activeEnv = Object.entries(envKeys).filter(([, v]) => v).map(([k]) => k).join(", ");
    apiKeyWrap.innerHTML = `
      <span class="field-label">API Key (session-only) ${tipHtml("Optional Bearer token for cloud APIs (OpenAI / OpenRouter). Kept strictly in memory for this session and never saved to TOML files.")}</span>
      <input type="password" class="input mono" value="${escapeHtml(state.apiKey)}" placeholder="Optional Bearer key (never saved)" />
      <span class="field-hint">${activeEnv ? `Env detected: ${escapeHtml(activeEnv)}` : "Stored in browser memory only."}</span>
    `;
    apiKeyWrap.querySelector("input").addEventListener("input", (e) => {
      state.apiKey = e.target.value;
      scheduleProxySync();
    });

    makeGroup("🚀 Transport & Model", false, [
      makeSelectField(
        "transport.mode",
        "Studio Chat Mode",
        [
          { value: "universal_api", label: "universal_api (Mode B Chat / Cloud / Radiance)" },
          { value: "local_kv", label: "local_kv (Mode A llama-server / vLLM)" },
          { value: "mock", label: "mock (Offline Deterministic Demo)" },
        ],
        "",
        "Transport adapter used by Callosa Studio chat: universal_api for /v1/chat/completions, local_kv for raw /v1/completions KV streaming, or mock for offline demos."
      ),
      makeSelectField(
        "transport.submode",
        "Submode (Universal API)",
        [
          { value: "b1", label: "b1 — Visible Reasoning (<think> / reasoning_content)" },
          { value: "b2", label: "b2 — Opaque / Signed CoT Continuation" },
        ],
        "",
        "Mode B1 monitors visible reasoning tokens mid-stream; Mode B2 uses bounded continuation for APIs with hidden or cryptographically signed thinking blocks."
      ),
      makeCheckboxField(
        "transport.supports_prefix",
        "Supports Assistant Prefix",
        "Enable if API accepts prefix: true on assistant turn",
        "Enables assistant message prefix:true in Callosa Studio's direct UniversalAPITransport (used by Radiance, DeepSeek, and vLLM chat endpoints)."
      ),
      endpointWrap,
      modelWrap,
      apiKeyWrap,
      makeRangeField(
        "transport.max_tokens",
        "Max Tokens",
        256,
        32768,
        256,
        "",
        null,
        "Maximum completion tokens generated per Studio chat turn (proxied clients pass their own max_tokens)."
      ),
      makeRangeField(
        "transport.temperature",
        "Temperature",
        0.0,
        2.0,
        0.05,
        "",
        null,
        "Sampling randomness for Studio chat. Lower (0.1–0.3) gives deterministic technical reasoning; higher increases creativity."
      ),
    ]);

    // 2. Locira Bridge
    const locUrlWrap = makeTextField(
      "locira.server_url",
      "Locira Server URL",
      "http://127.0.0.1:8777",
      "",
      "URL of your running Locira memory server (auto-discovered from ~/.locira/ui-runtime.json if available)."
    );
    const locBtnRow = document.createElement("div");
    locBtnRow.style.display = "flex";
    locBtnRow.style.gap = "6px";
    locBtnRow.style.marginTop = "4px";
    const testLocBtn = document.createElement("button");
    testLocBtn.className = "btn btn-xs";
    testLocBtn.textContent = "Test & Reload Brains";
    testLocBtn.addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/probe-locira", {
          method: "POST",
          body: JSON.stringify({ server_url: state.config.locira.server_url }),
        });
        showToast(res.reachable ? `Locira OK (${res.brain_count} brains, ${res.latency_ms}ms)` : `Locira unreachable: ${res.error}`, res.reachable ? "ok" : "err");
        await loadStatusAndConfig();
        await loadBrains();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    const initDemoBtn = document.createElement("button");
    initDemoBtn.className = "btn btn-xs";
    initDemoBtn.textContent = "Init Demo DB";
    initDemoBtn.addEventListener("click", async () => {
      try {
        const r = await apiJson("/api/demo-brain/init", {
          method: "POST",
          body: JSON.stringify({ db_path: state.config.locira.project_db_path }),
        });
        showToast(`Demo brain initialized at ${r.db_path}`, "ok");
        await loadBrains();
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    locBtnRow.appendChild(testLocBtn);
    locBtnRow.appendChild(initDemoBtn);
    locUrlWrap.appendChild(locBtnRow);

    makeGroup("🧠 Locira Memory Bridge", false, [
      makeSelectField(
        "locira.backend",
        "Backend Mode",
        [
          { value: "auto", label: "auto (HTTP when live, SQLite fallback)" },
          { value: "http", label: "http (Locira server only)" },
          { value: "sqlite", label: "sqlite (Local WAL files only)" },
        ],
        "",
        "auto uses Locira's live HTTP API when reachable and falls back to read-only SQLite WAL files when offline."
      ),
      locUrlWrap,
      makeCheckboxField(
        "locira.enable_telemetry",
        "Live 3D Brain UI Telemetry",
        "Streams firing events to Locira 3D viewer",
        "Fires non-blocking events to Locira's 3D brain visualizer whenever memories recall, edges walk, or <intuition> flashes fire."
      ),
      makeRangeField(
        "locira.upfront_top_k",
        "Studio Upfront Recall top_k",
        0,
        16,
        1,
        "Memories injected upfront in Studio chat (Arms 1–3). Set 0 to disable upfront recall.",
        null,
        "Number of memories recalled before generation starts in Studio chat (Arms 1–3). In Proxy mode, upfront recall stays OFF (0) unless you enable 'Upfront Recall in Proxy'."
      ),
      makeRangeField(
        "locira.subconscious_top_k",
        "Subconscious Scan top_k",
        1,
        20,
        1,
        "Candidates scored per thought clause",
        null,
        "How many candidate memories are fetched from each mounted brain per thought clause and evaluated by the Metacognitive Gate."
      ),
      makeTextField(
        "locira.permanent_db_path",
        "Permanent DB Path (optional)",
        "~/.locira/permanent/brain.db",
        "",
        "Path to a local permanent SQLite WAL database used when Locira HTTP is offline."
      ),
      makeTextField(
        "locira.project_db_path",
        "Project / Demo DB Path",
        "./.locira/demo_memory.db",
        "",
        "Path to the local project or demo SQLite WAL database used in SQLite fallback or Offline Demo mode."
      ),
    ]);

    // 3. Subconscious Monitor
    makeGroup("👁 Subconscious Monitor", false, [
      makeRangeField(
        "monitor.min_clause_tokens",
        "Min Clause Tokens",
        4,
        64,
        1,
        "Minimum tokens before punctuation triggers a clause flush",
        null,
        "Prevents tiny fragments from triggering scans. Once a clause reaches this many tokens and hits punctuation (.?!;: or newline), Callosa scans memory."
      ),
      makeRangeField(
        "monitor.max_window_tokens",
        "Max Window Tokens",
        8,
        128,
        2,
        "Hard token window to force a subconscious scan",
        null,
        "If the model writes a long run-on sentence without punctuation, Callosa forces a subconscious scan once the buffer hits this token limit."
      ),
      makeRangeField(
        "monitor.max_entity_anchors",
        "Max Entity Anchors",
        0,
        12,
        1,
        "WorkingMemory entity anchors appended as [ctx: ...]",
        null,
        "Solves pronoun/anaphora drift ('drop that column') by appending up to N key identifiers from WorkingMemory to every clause query."
      ),
    ]);

    // 4. Metacognitive Gate
    makeGroup("⚡ Metacognitive Gate", true, [
      makeRangeField(
        "gate.cooldown_tokens",
        "Cooldown Tokens",
        0,
        400,
        4,
        "Tokens before another <intuition> interrupt can fire",
        null,
        "Anti-spam cooldown measured AFTER an injected whisper finishes, preventing consecutive interrupts from interrupting the model every sentence."
      ),
      makeRangeField(
        "gate.max_subconscious_interrupts",
        "Max Subconscious Interrupts",
        0,
        16,
        1,
        "Per-turn whisper budget",
        null,
        "Maximum number of automatic <intuition> pauses allowed in a single assistant turn (set to 0 to silence whispers while keeping conscious verbs)."
      ),
      makeRangeField(
        "gate.whisper_max_tokens",
        "Whisper Max Tokens",
        40,
        500,
        10,
        "Truncates injected <intuition> length",
        null,
        "Maximum token length of an injected <intuition> block. Longer records are cleanly trimmed at sentence boundaries with a <brain op='walk'/> hint."
      ),
      makeRangeField(
        "gate.conflict_boost",
        "Conflict Boost",
        0.5,
        3.0,
        0.05,
        "Multiplier when memory supersedes or changes an anchor",
        null,
        "Salience multiplier applied when a candidate memory supersedes an already-cited memory or carries an anchor_changed flag."
      ),
      makeRangeField(
        "gate.title_overlap_threshold",
        "Title Overlap Threshold",
        0.1,
        1.0,
        0.05,
        "Jaccard redundancy guard against duplicate sibling topics",
        null,
        "Suppresses sibling memories covering the exact same subtopic already delivered in this session (never suppresses genuine conflict updates)."
      ),
    ]);

    // 5. Region Priorities
    const LOBE_TIPS = {
      amygdala: "Safety hazards, failure traps, and 'never do X' warnings. Higher priority boosts warnings ahead of neutral notes.",
      pfc: "Core architectural rules, invariants, and hard constraints.",
      basal_ganglia: "Proven step-by-step playbooks, procedures, and tool workflows.",
      neocortex: "General domain patterns, concepts, and factual knowledge.",
      temporal: "Chronological history, versions, and supersession timelines.",
      occipital: "Visual, UI layout, CAD geometry, and diagram knowledge.",
      hippocampus: "Recent episodic context and casual session notes.",
    };
    makeGroup("🗺 Region Priorities", false, [
      ...LOBES.map((l) =>
        makeRangeField(`gate.region_priority.${l}`, LOBE_LABELS[l] || l, 0.1, 3.0, 0.05, "", l, LOBE_TIPS[l] || "")
      ),
    ], "Salience multipliers p_region per brain lobe. Raising a lobe makes its memories fire more easily.");

    // 6. Gate Thresholds
    const formulaNote = document.createElement("div");
    formulaNote.className = "field-hint mono";
    formulaNote.textContent = "Fires when ρ = (sim × w_trust × p_region) / τ ≥ 1.0";
    makeGroup("🎚 Gate Thresholds (τ)", false, [
      formulaNote,
      makeRangeField("gate.thresholds.tau_amyg", "tau_amyg (Amygdala)", 0.2, 1.5, 0.01, "", "amygdala", "Threshold τ for Amygdala warnings. Lower = warnings interrupt more aggressively; higher = stricter."),
      makeRangeField("gate.thresholds.tau_conflict", "tau_conflict (Supersession)", 0.2, 1.5, 0.01, "", null, "Threshold τ for memories that supersede an earlier memory or mark anchor_changed."),
      makeRangeField("gate.thresholds.tau_pfc", "tau_pfc (PFC)", 0.2, 1.5, 0.01, "", "pfc", "Threshold τ for Prefrontal Cortex invariants and architectural constraints."),
      makeRangeField("gate.thresholds.tau_play", "tau_play (Playbooks)", 0.2, 1.5, 0.01, "", "basal_ganglia", "Threshold τ for Basal Ganglia graduated playbooks within primary mounted brains."),
      makeRangeField("gate.thresholds.tau_neocortex", "tau_neocortex (Patterns)", 0.2, 1.5, 0.01, "", "neocortex", "Threshold τ for general Neocortex semantic memories."),
      makeRangeField("gate.thresholds.tau_bridge", "tau_bridge (Cross-Brain)", 0.2, 1.5, 0.01, "", null, "Threshold τ for cross-brain bridge playbooks pulled from secondary mounted brains."),
      makeRangeField("gate.thresholds.tau_hipp", "tau_hipp (Hippocampus)", 0.2, 1.5, 0.01, "", "hippocampus", "Threshold τ for Hippocampus episodic notes. Kept higher (0.88) to prevent noisy chat notes from interrupting."),
    ], "Lobe-specific firing thresholds τ. Lowering τ makes that memory type fire more often; raising τ suppresses false interrupts.");

    // 7. Conscious Verbs
    makeGroup("🧭 Conscious Verbs (<brain/>)", false, [
      makeRangeField("verbs.max_conscious_calls", "Max Conscious Calls", 0, 24, 1, "", null, "Maximum deliberate <brain op='...'/> lookups the model can execute mid-thought in one turn."),
      makeRangeField("verbs.local_timeout_ms", "Local Timeout (ms)", 10, 500, 10, "", null, "Timeout budget in milliseconds for local SQLite WAL verb execution."),
      makeRangeField("verbs.http_timeout_ms", "HTTP Timeout (ms)", 50, 2000, 25, "", null, "Timeout budget in milliseconds for Locira HTTP verb execution."),
      makeRangeField("verbs.mem_max_tokens", "Mem Block Max Tokens", 60, 600, 10, "", null, "Maximum tokens formatted inside a <mem>...</mem> response block returned to the model."),
      makeCheckboxField("verbs.small_model_safe", "Small Model Safe Mode", "Caps <mem> blocks to 120 tokens for <3B models", "Restricts <mem> blocks to <= 120 tokens and simplifies formatting so smaller local models don't lose coherence."),
    ], "Controls deliberate memory queries emitted by the model via <brain op='recall|walk|lineage|tensions|bridge'/>.");
  }

  // --- Telemetry & Working Memory Views ---
  function initLobeGrid() {
    const grid = $("lobeGrid");
    grid.innerHTML = "";
    for (const l of LOBES) {
      const card = document.createElement("div");
      card.className = "lobe-meter";
      card.id = `lobe-meter-${l}`;
      card.innerHTML = `
        <span style="display:flex; align-items:center; gap:6px;">
          <span class="lobe-dot" style="background:var(--lobe-${l});"></span>
          <span>${l}</span>
        </span>
        <span class="mono" id="lobe-count-${l}">0</span>
      `;
      grid.appendChild(card);
    }
  }

  function flashLobe(region) {
    const r = (region || "neocortex").toLowerCase();
    if (!LOBES.includes(r)) return;
    state.lobeCounts[r] = (state.lobeCounts[r] || 0) + 1;
    const countEl = $(`lobe-count-${r}`);
    const meterEl = $(`lobe-meter-${r}`);
    if (countEl) countEl.textContent = String(state.lobeCounts[r]);
    if (meterEl) {
      meterEl.classList.add("firing");
      setTimeout(() => meterEl.classList.remove("firing"), 900);
    }
  }

  function resetTelemetryView() {
    for (const l of LOBES) {
      state.lobeCounts[l] = 0;
      const el = $(`lobe-count-${l}`);
      if (el) el.textContent = "0";
    }
    $("telemetryScans").innerHTML = "";
  }

  function appendTelemetryScan(scan) {
    const box = $("telemetryScans");
    const ratio = Number(scan.top_ratio || 0);
    const pct = Math.min(100, Math.round((ratio / 1.5) * 100));
    const fired = scan.decision === "fired";
    const card = document.createElement("div");
    card.className = "scan-card";
    card.innerHTML = `
      <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
        <span class="mono" style="font-weight:700;">Clause #${scan.clause_index}</span>
        <span class="tag" style="${fired ? "color:var(--ok); border-color:var(--ok);" : ""}">${escapeHtml(scan.decision)} • ρ=${ratio.toFixed(2)}</span>
        <span class="muted mono">${Number(scan.latency_ms || 0).toFixed(1)}ms</span>
      </div>
      <div class="ratio-track" title="Normalized gate ratio ρ (threshold line at 1.0)">
        <div class="ratio-fill ${fired ? "fired" : ""}" style="width:${pct}%;"></div>
        <div class="ratio-threshold-tick"></div>
      </div>
      <div class="muted" style="font-size:11px;">${escapeHtml((scan.clause || "").slice(0, 140))}</div>
      ${scan.top_title ? `<div style="font-size:11px;"><span class="lobe-pill ${escapeHtml(scan.top_region || "neocortex")}">${escapeHtml(scan.top_region || "")}</span> #${scan.top_id} ${escapeHtml(scan.top_title)}</div>` : ""}
    `;
    box.prepend(card);
  }

  function renderWorkingMemory(wm) {
    state.workingMemory = wm;
    const box = $("workingMemoryView");
    if (!wm) {
      box.innerHTML = `<div class="muted" style="font-size:12px;">No active WorkingMemory yet.</div>`;
      return;
    }
    const anchors = (wm.entity_anchors || []).map((a) => `<span class="tag mono">${escapeHtml(a)}</span>`).join("");
    const cited = (wm.cited_memories || [])
      .map(
        (cm) => `
      <div class="scan-card">
        <div style="display:flex; align-items:center; gap:5px; flex-wrap:wrap;">
          <span class="lobe-pill ${escapeHtml(cm.region)}">${escapeHtml(cm.region)}</span>
          <span class="tag mono">${escapeHtml(cm.brain || "project")}</span>
          <span class="tag mono">#${cm.id}</span>
          <span class="tag">${escapeHtml(cm.channel)}</span>
        </div>
        <div style="font-size:11.5px; font-weight:600;">${escapeHtml(cm.summary)}</div>
      </div>`
      )
      .join("");
    const tensions = (wm.open_tensions || []).map((t) => `<li>${escapeHtml(t)}</li>`).join("");
    const scratchEntries = Object.entries(wm.scratch || {})
      .map(([k, v]) => `<div><span class="mono" style="color:var(--accent);">${escapeHtml(k)}</span>: ${escapeHtml(v)}</div>`)
      .join("");

    box.innerHTML = `
      <div class="scan-card">
        <div class="panel-title">Goal</div>
        <div>${escapeHtml(wm.goal || "")}</div>
      </div>
      <div class="scan-card">
        <div class="panel-title">Entity Anchors [ctx]</div>
        <div style="display:flex; flex-wrap:wrap; gap:5px;">${anchors || '<span class="muted">None</span>'}</div>
      </div>
      <div class="scan-card">
        <div class="panel-title">Cited Memories (${(wm.cited_memories || []).length})</div>
        <div style="display:flex; flex-direction:column; gap:6px;">${cited || '<span class="muted">None yet</span>'}</div>
      </div>
      ${tensions ? `<div class="scan-card"><div class="panel-title">Open Tensions</div><ul style="margin:0; padding-left:16px;">${tensions}</ul></div>` : ""}
      ${scratchEntries ? `<div class="scan-card"><div class="panel-title">Scratchpad</div>${scratchEntries}</div>` : ""}
    `;
  }

  // --- Traces Tab ---
  async function loadTraces() {
    try {
      const data = await apiJson("/api/traces");
      const list = $("tracesList");
      list.innerHTML = "";
      const traces = data.traces || [];
      if (traces.length === 0) {
        list.innerHTML = `<div class="muted" style="font-size:12px;">No trace files found in traces/.</div>`;
        return;
      }
      for (const tr of traces.slice(0, 30)) {
        const btn = document.createElement("button");
        btn.className = "scan-card";
        btn.style.textAlign = "left";
        const dt = new Date(tr.mtime * 1000).toLocaleTimeString();
        btn.innerHTML = `
          <div style="display:flex; justify-content:space-between; gap:6px;">
            <span class="mono" style="font-weight:700; color:var(--accent);">${escapeHtml(tr.run_id)}</span>
            <span class="muted">${dt}</span>
          </div>
          <div class="muted" style="font-size:11px;">${tr.event_count} events • ${(tr.size_bytes / 1024).toFixed(1)} KB</div>
        `;
        btn.addEventListener("click", () => loadTraceDetail(tr.run_id));
        list.appendChild(btn);
      }
    } catch {}
  }

  async function loadTraceDetail(runId) {
    try {
      const data = await apiJson(`/api/traces/${encodeURIComponent(runId)}`);
      const detail = $("traceDetail");
      detail.innerHTML = `<div class="panel-title">Trace: ${escapeHtml(runId)}</div>`;
      for (const ev of data.events || []) {
        const card = document.createElement("div");
        card.className = "scan-card";
        const { idx, event, ...rest } = ev;
        card.innerHTML = `
          <div style="display:flex; justify-content:space-between;">
            <span class="tag mono">#${idx} ${escapeHtml(event || "event")}</span>
          </div>
          <pre class="mono" style="margin:0; font-size:10.5px; white-space:pre-wrap; overflow-x:auto;">${escapeHtml(JSON.stringify(rest, null, 2))}</pre>
        `;
        detail.appendChild(card);
      }
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  // --- Chat & SSE Execution ---
  function splitLiveBuffer(buf) {
    if (buf.includes("<think>")) {
      const after = buf.split("<think>")[1];
      if (after.includes("</think>")) {
        const [thinkPart, ansPart] = after.split("</think>", 2);
        return { think: thinkPart, answer: ansPart, inThink: false };
      }
      return { think: after, answer: "", inThink: true };
    }
    return { think: "", answer: buf, inThink: false };
  }

  async function sendPrompt(overridePrompt = null) {
    const input = $("promptInput");
    const prompt = (overridePrompt !== null ? overridePrompt : input.value).trim();
    if (!prompt || state.isRunning) return;
    if (overridePrompt === null) {
      input.value = "";
      input.style.height = "auto";
    }

    $("welcomeWrap").style.display = "none";
    state.isRunning = true;
    state.abortController = new AbortController();
    $("sendBtn").style.display = "none";
    $("stopBtn").style.display = "";
    resetTelemetryView();

    const msgGroup = document.createElement("div");
    msgGroup.className = "msg-group";

    const brainsUsed = state.mountedBrains.length ? [...state.mountedBrains] : [...(state.config?.locira?.default_layers || ["permanent", "project"])];
    const userEl = document.createElement("div");
    userEl.className = "msg-user";
    userEl.innerHTML = `
      <div>${escapeHtml(prompt)}</div>
      <div class="msg-user-meta">
        <span class="tag">Arm ${state.arm}</span>
        ${brainsUsed.map((b) => `<span class="tag mono">${escapeHtml(b)}</span>`).join("")}
      </div>
    `;
    msgGroup.appendChild(userEl);

    const asstEl = document.createElement("div");
    asstEl.className = "msg-assistant";
    asstEl.innerHTML = `
      <div class="metrics-strip">
        <span class="dot pulse" data-role="live-dot"></span>
        <span data-role="status-label">Initializing Arm ${state.arm}…</span>
        <span class="metric-badge" data-role="m-think">think: 0 tok</span>
        <span class="metric-badge" data-role="m-scans">scans: 0</span>
        <span class="metric-badge" data-role="m-int">intuitions: 0</span>
        <span class="metric-badge" data-role="m-verbs">verbs: 0</span>
        <span class="metric-badge" data-role="m-wall" style="margin-left:auto;">streaming</span>
      </div>
      <div data-role="upfront-slot"></div>
      <div data-role="council-slot"></div>
      <details class="disclosure-box" open data-role="think-box">
        <summary class="disclosure-summary">
          <span>💭 Cognitive Stream (&lt;think&gt; &amp; live memory control)</span>
          <span class="muted" data-role="think-summary-badge">streaming</span>
        </summary>
        <div class="disclosure-body">
          <div class="think-stream" data-role="think-stream"></div>
        </div>
      </details>
      <div class="answer-body" data-role="answer-body"></div>
      <div data-role="credit-slot"></div>
    `;
    msgGroup.appendChild(asstEl);
    $("messagesContainer").appendChild(msgGroup);

    const q = (role) => asstEl.querySelector(`[data-role="${role}"]`);
    let rawBuffer = "";
    let scanCount = 0;
    let intuitionCount = 0;
    let verbCount = 0;

    const scrollBottom = () => {
      const sc = $("chatScroll");
      sc.scrollTop = sc.scrollHeight;
    };
    scrollBottom();

    try {
      const resp = await fetch("/api/run/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          prompt,
          arm: state.arm,
          mounted_brains: brainsUsed,
          config: state.config,
          api_key: state.apiKey,
          session_id: state.sessionId,
          reset_session: false,
        }),
      });
      if (!resp.ok) {
        const errObj = await resp.json().catch(() => ({}));
        throw new Error(errObj.error || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let sseRemainder = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        sseRemainder += decoder.decode(value, { stream: true });
        const frames = sseRemainder.split("\n\n");
        sseRemainder = frames.pop() || "";

        for (const frame of frames) {
          const dataLines = frame
            .split("\n")
            .filter((ln) => ln.startsWith("data:"))
            .map((ln) => ln.slice(5).trim());
          if (dataLines.length === 0) continue;
          const evt = JSON.parse(dataLines.join("\n"));

          if (evt.type === "run_start") {
            q("status-label").textContent = `${evt.mode_label || "Callosa"} • ${evt.model || ""}`;
          } else if (evt.type === "upfront_recall" && evt.items?.length) {
            for (const it of evt.items) flashLobe(it.region);
            q("upfront-slot").innerHTML = `
              <details class="disclosure-box">
                <summary class="disclosure-summary">
                  <span>📥 Upfront Recall (${evt.items.length} memories mounted)</span>
                  <span class="muted">expand</span>
                </summary>
                <div class="disclosure-body">
                  ${evt.items
                    .map(
                      (it) => `
                    <div class="probe-item">
                      <span class="lobe-pill ${escapeHtml(it.region)}">${escapeHtml(it.region)}</span>
                      <span class="tag mono">${escapeHtml(it.brain)}</span>
                      <span class="tag mono">#${it.id}</span>
                      <strong>${escapeHtml(it.title)}</strong>
                      <div class="muted" style="font-size:11px; margin-top:2px;">${escapeHtml(it.content)}</div>
                    </div>`
                    )
                    .join("")}
                </div>
              </details>
            `;
          } else if (evt.type === "council_lens") {
            for (const it of evt.items || []) flashLobe(it.region);
            const lensCard = document.createElement("details");
            lensCard.className = "disclosure-box";
            lensCard.innerHTML = `
              <summary class="disclosure-summary">
                <span>🏛 Council Lens: ${escapeHtml(evt.lens)} (${(evt.regions || []).join(", ")})</span>
                <span class="muted">${(evt.items || []).length} memories</span>
              </summary>
              <div class="disclosure-body">
                <div class="muted" style="font-size:11.5px;">${escapeHtml(evt.directive)}</div>
                ${(evt.items || [])
                  .map(
                    (it) => `<div class="probe-item"><span class="lobe-pill ${escapeHtml(it.region)}">${escapeHtml(it.region)}</span> #${it.id} <strong>${escapeHtml(it.title)}</strong></div>`
                  )
                  .join("")}
              </div>
            `;
            q("council-slot").appendChild(lensCard);
          } else if (evt.type === "token") {
            rawBuffer += evt.chunk || "";
            const split = splitLiveBuffer(rawBuffer);
            const ts = q("think-stream");
            ts.innerHTML = renderThinkContent(split.think);
            ts.scrollTop = ts.scrollHeight;
            if (split.answer) {
              q("answer-body").innerHTML = renderMarkdown(split.answer);
            }
            const approxTok = split.think ? split.think.trim().split(/\s+/).length : 0;
            q("m-think").textContent = `think: ${approxTok} tok`;
            scrollBottom();
          } else if (evt.type === "subconscious_scan") {
            scanCount += 1;
            q("m-scans").textContent = `scans: ${scanCount}`;
            appendTelemetryScan(evt);
          } else if (evt.type === "intuition") {
            intuitionCount += 1;
            q("m-int").textContent = `intuitions: ${intuitionCount}`;
            flashLobe(evt.region);
          } else if (evt.type === "conscious_verb") {
            verbCount += 1;
            q("m-verbs").textContent = `verbs: ${verbCount}`;
            for (const it of evt.items || []) flashLobe(it.region);
          } else if (evt.type === "working_memory") {
            renderWorkingMemory(evt);
          } else if (evt.type === "error") {
            throw new Error(evt.message || "Streaming error");
          } else if (evt.type === "run_complete") {
            q("live-dot").className = evt.cancelled ? "dot warn" : "dot ok";
            q("status-label").textContent = evt.cancelled ? "Stopped" : `Run ${evt.run_id}`;
            q("m-think").textContent = `think: ${evt.think_tokens || 0} tok`;
            q("m-wall").textContent = `${Math.round(evt.wall_clock_ms || 0)} ms`;
            q("think-summary-badge").textContent = evt.think_text ? `${evt.think_tokens} tokens` : "none";
            if (!evt.think_text) {
              q("think-box").style.display = "none";
            } else {
              q("think-stream").innerHTML = renderThinkContent(evt.think_text);
            }
            if (evt.answer_text) {
              q("answer-body").innerHTML = renderMarkdown(evt.answer_text);
            }
            if (evt.working_memory) {
              renderWorkingMemory(evt.working_memory);
            }
            if (evt.injections && evt.injections.length > 0) {
              const bar = document.createElement("div");
              bar.className = "credit-bar";
              bar.innerHTML = `
                <span>Epistemic Credit Assignment (${evt.injections.length} injected memories):</span>
                <div style="display:flex; gap:6px;">
                  <button class="btn btn-xs" data-verdict="pass">👍 Helpful / Pass</button>
                  <button class="btn btn-xs" data-verdict="fail">👎 Failed</button>
                </div>
              `;
              bar.querySelectorAll("button").forEach((btn) => {
                btn.addEventListener("click", async () => {
                  try {
                    const verdict = btn.dataset.verdict;
                    const res = await apiJson("/api/credit", {
                      method: "POST",
                      body: JSON.stringify({
                        run_id: evt.run_id,
                        verdict,
                        injections: evt.injections,
                        think_text: evt.think_text || "",
                        locira: state.config?.locira || {},
                      }),
                    });
                    bar.innerHTML = `<span style="color:var(--ok);">✓ Credit recorded (${verdict}) for ${res.feedback.length} memories.</span>`;
                    showToast("Epistemic credit saved", "ok");
                  } catch (e) {
                    showToast(e.message, "err");
                  }
                });
              });
              q("credit-slot").appendChild(bar);
            }
            loadTraces();
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        q("live-dot").className = "dot warn";
        q("status-label").textContent = "Cancelled by user";
      } else {
        q("live-dot").className = "dot err";
        q("status-label").textContent = "Error";
        q("answer-body").innerHTML = `<div style="color:var(--danger);">Error: ${escapeHtml(err.message)}</div>`;
        showToast(err.message, "err");
      }
    } finally {
      state.isRunning = false;
      state.abortController = null;
      $("sendBtn").style.display = "";
      $("stopBtn").style.display = "none";
      scrollBottom();
    }
  }

  // --- Quick Setup Modal ---
  async function openSetupModal(autoRunDetect = false) {
    const c = state.config;
    if (c) {
      $("setupMode").value = c.transport.mode;
      $("setupSubmode").value = c.transport.submode;
      $("setupEndpoint").value = c.transport.endpoint;
      $("setupModel").value = c.transport.model;
      $("setupLociraUrl").value = c.locira.server_url;
      $("setupApiKey").value = state.apiKey;
    }
    const envKeys = state.status?.env_keys || {};
    const activeEnv = Object.entries(envKeys).filter(([, v]) => v).map(([k]) => k).join(", ");
    $("setupEnvKeyHint").textContent = activeEnv ? `Env set: ${activeEnv}` : "Never saved to TOML.";
    $("setupLlmProbeResult").textContent = "";
    $("setupLociraProbeResult").textContent = "";
    $("setupModal").classList.add("open");
    if (autoRunDetect) {
      await runAutoDetectInModal();
    }
  }

  async function runAutoDetectInModal() {
    $("setupScanBadge").textContent = "Scanning…";
    try {
      const st = await apiJson("/api/status");
      state.status = st;
      updateStatusPills();

      const box = $("detectedServersBox");
      box.innerHTML = "";
      const llms = st.local_llms || [];
      if (st.locira?.reachable) {
        $("setupLociraUrl").value = st.locira.server_url;
        $("setupLociraProbeResult").textContent = `✓ Connected: ${st.locira.brain_count} brains (${st.locira.total_items.toLocaleString()} items, ${st.locira.latency_ms}ms)`;
      } else {
        $("setupLociraProbeResult").textContent = "Locira HTTP server not detected — SQLite/Demo mode available.";
      }

      if (llms.length > 0) {
        box.style.display = "flex";
        box.innerHTML = `<div class="field-label">Detected Local LLM Servers (click to select):</div>`;
        for (const srv of llms) {
          const btn = document.createElement("button");
          btn.className = "preset-card";
          btn.innerHTML = `
            <div style="display:flex; justify-content:space-between;">
              <strong>${escapeHtml(srv.name)}</strong>
              <span class="tag">${srv.models.length} models • ${srv.latency_ms}ms</span>
            </div>
            <span class="field-hint mono">${escapeHtml(srv.endpoint)}</span>
          `;
          btn.addEventListener("click", () => {
            $("setupMode").value = srv.mode;
            $("setupSubmode").value = srv.submode;
            $("setupEndpoint").value = srv.endpoint;
            if (srv.models?.length) {
              $("setupModel").value = srv.models[0];
              populateModelDatalist("setupModelList", srv.models);
              state.discoveredModels = srv.models;
            }
            $("setupLlmProbeResult").textContent = `✓ Selected ${srv.name}`;
          });
          box.appendChild(btn);
        }
        // Pre-select the first detected server
        const first = llms[0];
        $("setupMode").value = first.mode;
        $("setupSubmode").value = first.submode;
        $("setupEndpoint").value = first.endpoint;
        if (first.models?.length) {
          $("setupModel").value = first.models[0];
          populateModelDatalist("setupModelList", first.models);
          state.discoveredModels = first.models;
        }
        $("setupScanBadge").textContent = `Found ${llms.length} LLM + ${st.locira?.reachable ? "Locira" : "SQLite"}`;
        showToast(`Auto-detected ${first.name} (${first.models[0] || "ready"})`, "ok");
      } else {
        box.style.display = "none";
        $("setupScanBadge").textContent = st.locira?.reachable ? "Locira OK • No local LLM" : "Offline";
        showToast("No local LLM servers detected on :8000/:8080/:11434/:1234", "info");
      }
    } catch (e) {
      $("setupScanBadge").textContent = "Scan failed";
      showToast(e.message, "err");
    }
  }

  function populateModelDatalist(id, models) {
    const dl = $(id);
    if (!dl) return;
    dl.innerHTML = (models || []).map((m) => `<option value="${escapeHtml(m)}"></option>`).join("");
  }

  // --- Simple Brain Trainer ---
  const _TRAINER_STOPWORDS = new Set([
    "what", "why", "how", "when", "where", "who", "which", "does", "do", "did",
    "is", "are", "was", "were", "be", "been", "being", "can", "could", "should",
    "would", "will", "may", "might", "the", "a", "an", "of", "in", "on", "at",
    "to", "for", "from", "by", "with", "about", "into", "through", "over", "and", "or",
  ]);

  function slugifyBrainName(text) {
    return String(text || "")
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48)
      .replace(/-+$/, "");
  }

  function slugifyTrainerGoal(text) {
    const words = String(text || "").trim().toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
    if (!words.length) return "";
    const filtered = words.filter((w) => w.length >= 2 && !_TRAINER_STOPWORDS.has(w));
    const chosen = (filtered.length ? filtered : words).slice(0, 5);
    return chosen.join("-").slice(0, 48).replace(/^-+|-+$/g, "");
  }

  function _updateTrainerSlugPreview() {
    const name = ($("trNewName")?.value || "").trim();
    const goal = ($("trNewGoal")?.value || "").trim();
    const slug = name ? slugifyBrainName(name) : slugifyTrainerGoal(goal);
    if ($("trNewSlugTag")) {
      $("trNewSlugTag").textContent = slug ? `slug: ${slug}` : "slug: auto";
    }
  }

  function startTrainerPolling() {
    stopTrainerPolling();
    state.trainerPollTimer = setInterval(() => {
      if (state.stageView !== "trainer") return;
      loadTrainerStatus();
    }, 3500);
  }

  function stopTrainerPolling() {
    if (state.trainerPollTimer) {
      clearInterval(state.trainerPollTimer);
      state.trainerPollTimer = null;
    }
  }

  function renderTrainerRetrainSelect() {
    const sel = $("trRetrainSelect");
    if (!sel) return;
    const prev = sel.value;
    const nonTrainers = (state.brains || []).filter((b) => !String(b.id || "").startsWith("trainer:"));
    sel.innerHTML = "";
    if (!nonTrainers.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No Locira brains detected";
      sel.appendChild(opt);
      return;
    }
    for (const b of nonTrainers) {
      const opt = document.createElement("option");
      opt.value = b.id;
      const itemCount = b.stats?.items ?? b.items;
      const items = itemCount !== undefined ? ` (${Number(itemCount).toLocaleString()} items)` : "";
      opt.textContent = `${b.display_name || b.name || b.id}${items}`;
      sel.appendChild(opt);
    }
    if (prev && nonTrainers.some((b) => b.id === prev)) {
      sel.value = prev;
    }
  }

  async function loadTrainerStatus(showErrToast = false) {
    try {
      const data = await apiJson("/api/trainer/status");
      state.trainerStatus = data;
      const trainers = data.trainers || [];
      const runningCount = trainers.filter((t) => t.running).length;
      const dot = $("trainerLiveDot");
      const badge = $("trainerNavBadge");
      if (dot) dot.className = runningCount > 0 ? "dot pulse" : (data.ok ? "dot ok" : "dot warn");
      if (badge) badge.textContent = runningCount > 0 ? `${runningCount} live` : String(trainers.length);

      if (data.defaults) {
        const mInp = $("trAdvModel");
        const eInp = $("trAdvEndpoint");
        if (mInp && !mInp.dataset.touched) mInp.value = state.config?.transport?.model || data.defaults.model || "Qwen4-35B-A3B-Unbound";
        if (eInp && !eInp.dataset.touched) eInp.value = data.defaults.endpoint || "http://127.0.0.1:8000/v1";
      }
      renderTrainerView();
      if (state.stageView === "trainer" && state.trainerLogSlug) {
        loadTrainerLog(state.trainerLogSlug);
      }
    } catch (e) {
      const dot = $("trainerLiveDot");
      if (dot) dot.className = "dot warn";
      if (showErrToast) showToast(`Trainer status failed: ${e.message}`, "err");
    }
  }

  function renderTrainerView() {
    const data = state.trainerStatus;
    const grid = $("trCardsGrid");
    if (!grid) return;
    if (!data || !data.ok) {
      $("trSubtitle").textContent = data?.error || "Locira trainer service unreachable. Start Locira UI (:8777) to manage trainers.";
      grid.innerHTML = `<div class="muted" style="padding:12px;">Locira trainer not reachable. Check Setup -> Locira Server URL.</div>`;
      return;
    }

    const trainers = data.trainers || [];
    const topicsBySlug = new Map((data.topics || []).map((t) => [t.slug, t]));
    const runningCount = trainers.filter((t) => t.running).length;
    $("trSubtitle").textContent = runningCount > 0
      ? `${runningCount} trainer(s) actively studying • ${trainers.length} workspace(s)`
      : `${trainers.length} trainer workspace(s) ready • standalone sandboxes do not modify ~/.locira until plugged in`;

    if (!state.trainerLogSlug && runningCount > 0) {
      state.trainerLogSlug = trainers.find((t) => t.running).slug;
      loadTrainerLog(state.trainerLogSlug);
    }

    grid.innerHTML = "";
    if (!trainers.length) {
      grid.innerHTML = `<div class="muted" style="padding:12px;">No trainer brains yet. Enter a topic or question above and click <strong>Start Training</strong>.</div>`;
      return;
    }

    for (const tr of trainers) {
      const slug = tr.slug;
      const tMeta = topicsBySlug.get(slug) || {};
      const act = tr.active_settings || tMeta || {};
      const lst = tr.last_stats || {};
      const kb = tr.pack_bytes ? `${Math.max(1, Math.round(tr.pack_bytes / 1024))} KB pack` : "no pack yet";
      const styleTag = act.research_profile || "balanced";
      const itemsCount = tr.items ?? lst.items ?? 0;
      const linksCount = tr.links ?? lst.links ?? 0;

      const card = document.createElement("div");
      card.className = `trainer-card ${tr.running ? "running" : ""}`;
      card.innerHTML = `
        <div class="trainer-card-head">
          <div style="min-width:0;">
            <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
              <span class="dot ${tr.running ? "pulse" : "warn"}"></span>
              <strong style="font-size:13.5px; word-break:break-word;">${escapeHtml(tr.name || tMeta.name || slug)}</strong>
            </div>
            <div class="muted mono" style="font-size:11px; margin-top:2px;">${escapeHtml(slug)} ${tr.in_place ? "• in-place" : "• sandbox"}</div>
          </div>
          <span class="tag ${tr.running ? "core" : ""}">${tr.running ? `LIVE c${tr.cycle || 0}` : `Cycle ${tr.cycle || 0}`}</span>
        </div>
        <div class="muted" style="font-size:11.5px; line-height:1.45;">
          Items: <strong>${Number(itemsCount).toLocaleString()}</strong> • Links: <strong>${Number(linksCount).toLocaleString()}</strong> • Style: <span class="mono">${escapeHtml(styleTag)}</span> • ${escapeHtml(kb)}
        </div>
        <div class="trainer-card-actions">
          ${tr.running
            ? `<button class="btn btn-danger btn-xs" data-action="stop">■ Stop</button>`
            : `<button class="btn btn-primary btn-xs" data-action="start">▶ Start</button>`}
          <button class="btn btn-xs" data-action="log">📜 Log</button>
          ${!tr.in_place ? `<button class="btn btn-xs" data-action="plug" data-tip="Install this trained .ctxpack as a sub-brain in ~/.locira">⚡ Add to Main</button>` : ""}
        </div>
        <div class="trainer-seed-inline">
          <input type="text" class="input" data-role="seed-input" placeholder="Drop a new seed question…" style="font-size:11.5px; padding:5px 8px; flex:1; min-width:0;" />
          <button class="btn btn-xs" data-action="seed">🌱 +Seed</button>
        </div>
      `;

      const startBtn = card.querySelector('[data-action="start"]');
      if (startBtn) {
        startBtn.addEventListener("click", async () => {
          startBtn.disabled = true;
          try {
            await startExistingTrainer(slug);
          } finally {
            startBtn.disabled = false;
          }
        });
      }
      const stopBtn = card.querySelector('[data-action="stop"]');
      if (stopBtn) {
        stopBtn.addEventListener("click", async () => {
          stopBtn.disabled = true;
          await stopTrainer(slug);
          stopBtn.disabled = false;
        });
      }
      card.querySelector('[data-action="log"]').addEventListener("click", () => loadTrainerLog(slug, true));
      const plugBtn = card.querySelector('[data-action="plug"]');
      if (plugBtn) {
        plugBtn.addEventListener("click", async () => {
          plugBtn.disabled = true;
          await plugTrainer(slug);
          plugBtn.disabled = false;
        });
      }
      const seedInput = card.querySelector('[data-role="seed-input"]');
      const seedBtn = card.querySelector('[data-action="seed"]');
      const submitSeed = async () => {
        const q = (seedInput.value || "").trim();
        if (q.length < 3) {
          seedInput.focus();
          showToast("Enter a seed question (at least 3 characters)", "err");
          return;
        }
        seedBtn.disabled = true;
        const ok = await seedTrainerBrain(`trainer:${slug}`, q);
        seedBtn.disabled = false;
        if (ok) seedInput.value = "";
      };
      seedBtn.addEventListener("click", submitSeed);
      seedInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          submitSeed();
        }
      });

      grid.appendChild(card);
    }
  }

  function _collectTrainerLaunchOptions() {
    return {
      model: ($("trAdvModel")?.value || "").trim() || "Qwen4-35B-A3B-Unbound",
      endpoint: ($("trAdvEndpoint")?.value || "").trim() || "http://127.0.0.1:8000/v1",
      reasoning: $("trAdvReasoning")?.value || "max",
      curiosity_depth: $("trAdvDepth")?.value || "auto",
      study_minutes: parseFloat($("trAdvStudyMin")?.value) || 10,
      max_cycles: parseInt($("trAdvMaxCycles")?.value, 10) || 0,
      schedule: ($("trAdvSchedule")?.value || "").trim(),
      auto_plug: Boolean($("trAdvAutoPlug")?.checked),
      plug_mode: "sub-brain",
    };
  }

  async function startNewTrainer(planOnly) {
    const name = ($("trNewName")?.value || "").trim();
    const goal = ($("trNewGoal").value || "").trim();
    if (name.length < 2 && goal.length < 3) {
      ($("trNewName") || $("trNewGoal")).focus();
      showToast("Enter a brain name or what this brain should learn", "err");
      return;
    }
    const seeds = ($("trNewSeeds").value || "")
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 12);
    const derivedSlug = (name ? slugifyBrainName(name) : slugifyTrainerGoal(goal)) || "custom-brain";
    const isQuestion = !name && (goal.includes("?") || goal.split(/\s+/).length >= 4);
    const opts = _collectTrainerLaunchOptions();

    const startBtn = $("trStartNewBtn");
    const planBtn = $("trPlanOnlyBtn");
    startBtn.disabled = true;
    planBtn.disabled = true;
    try {
      const res = await apiJson("/api/trainer/start", {
        method: "POST",
        body: JSON.stringify({
          topic: isQuestion ? "__question__" : (name || derivedSlug),
          question: goal || name,
          seeds,
          plan_only: Boolean(planOnly),
          research_profile: state.trainerStyle || "balanced",
          ...opts,
        }),
      });
      if (!res.ok) throw new Error(res.error || "Failed to start trainer");
      const slug = res.slug || derivedSlug;
      showToast(planOnly ? `Seeded & planned '${slug}'` : `Started '${slug}' trainer`, "ok");
      state.trainerLogSlug = slug;
      await loadTrainerStatus();
      await loadTrainerLog(slug, true);
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      startBtn.disabled = false;
      planBtn.disabled = false;
    }
  }

  async function startExistingTrainer(slug) {
    const opts = _collectTrainerLaunchOptions();
    try {
      const res = await apiJson("/api/trainer/start", {
        method: "POST",
        body: JSON.stringify({ topic: slug, ...opts }),
      });
      if (!res.ok) throw new Error(res.error || "Start failed");
      showToast(`Started '${slug}'`, "ok");
      state.trainerLogSlug = slug;
      await loadTrainerStatus();
      await loadTrainerLog(slug);
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function stopTrainer(slug) {
    try {
      const res = await apiJson("/api/trainer/stop", {
        method: "POST",
        body: JSON.stringify({ topic: slug }),
      });
      if (!res.ok) throw new Error(res.error || "Stop failed");
      showToast(`Stopped '${slug}'`, "info");
      await loadTrainerStatus();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function plugTrainer(slug) {
    try {
      const res = await apiJson("/api/trainer/plug", {
        method: "POST",
        body: JSON.stringify({ topic: slug, mode: "sub-brain", trust_pack: true }),
      });
      if (!res.ok) throw new Error(res.error || "Add pack failed");
      showToast(`Added '${slug}' to Main Brain (+${res.imported || 0} items)`, "ok");
      await loadBrains();
      await loadTrainerStatus();
    } catch (e) {
      showToast(e.message, "err");
    }
  }

  async function seedTrainerBrain(brainId, question) {
    try {
      const res = await apiJson("/api/trainer/seed", {
        method: "POST",
        body: JSON.stringify({ brain: brainId, question }),
      });
      if (res.error) throw new Error(res.error);
      showToast(`Seed planted into '${brainId}' (#${res.id ?? "?"})`, "ok");
      await loadTrainerStatus();
      return true;
    } catch (e) {
      showToast(`Seed failed: ${e.message}`, "err");
      return false;
    }
  }

  async function retrainExistingBrain() {
    const brainId = $("trRetrainSelect").value;
    if (!brainId) {
      showToast("Select a Locira brain first", "err");
      return;
    }
    const focus = ($("trRetrainGoal").value || "").trim();
    const btn = $("trRetrainBtn");
    btn.disabled = true;
    try {
      const res = await apiJson("/api/trainer/import-brain", {
        method: "POST",
        body: JSON.stringify({
          source_brain_id: brainId,
          focus_question: focus || undefined,
        }),
      });
      if (!res.ok) throw new Error(res.error || "Attach failed");
      showToast(`Attached '${res.slug}' in-place — click ▶ Start on its card to train`, "ok");
      $("trRetrainGoal").value = "";
      await loadTrainerStatus();
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      btn.disabled = false;
    }
  }

  async function loadTrainerLog(slug, scrollIntoView = false) {
    if (!slug) return;
    state.trainerLogSlug = slug;
    const logCard = $("trLogCard");
    logCard.classList.remove("hidden");
    $("trLogSlugLabel").textContent = slug;
    if (scrollIntoView) {
      logCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    try {
      const data = await apiJson(`/api/trainer/log?topic=${encodeURIComponent(slug)}&lines=300`);
      $("trLogLiveDot").className = data.running ? "dot pulse" : "dot warn";
      const pre = $("trLogPre");
      const txt = data.log || (data.running ? "Starting up… waiting for log output." : `No log yet for '${slug}'.`);
      if (pre.textContent !== txt) {
        pre.textContent = txt;
        if ($("trLogAutoScroll").checked) {
          pre.scrollTop = pre.scrollHeight;
        }
      }
    } catch (e) {
      $("trLogPre").textContent = `Failed to load log: ${e.message}`;
    }
  }

  // --- Event Bindings ---
  function bindTopbarAndControls() {
    // Arm Switcher
    $("armSwitcher").querySelectorAll(".arm-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.arm = Number(btn.dataset.arm);
        $("armSwitcher").querySelectorAll(".arm-btn").forEach((b) => b.classList.toggle("active", b === btn));
        scheduleProxySync();
      });
    });

    // Profile Switcher
    $("profileSelect").addEventListener("change", async (e) => {
      state.profile = e.target.value;
      const resp = await apiJson(`/api/config?profile=${encodeURIComponent(state.profile)}`);
      state.config = resp.config;
      state.defaultConfig = deepClone(resp.config);
      renderKnobs();
      updateStatusPills();
      await loadBrains();
      scheduleProxySync();
      showToast(`Loaded profile '${state.profile}'`, "ok");
    });

    // Theme & Drawer Toggles
    $("themeToggleBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("callosa_theme", next);
    });
    $("toggleLeftBtn").addEventListener("click", () => $("workspace").classList.toggle("hide-left"));
    $("toggleRightBtn").addEventListener("click", () => $("workspace").classList.toggle("hide-right"));

    // Brains sidebar controls
    $("brainSearchInput").addEventListener("input", (e) => {
      state.brainSearch = e.target.value;
      renderBrains();
    });
    $("brainFilterPills").querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.brainFilter = btn.dataset.filter;
        $("brainFilterPills").querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderBrains();
      });
    });
    $("selectAllBrainsBtn").addEventListener("click", () => {
      state.mountedBrains = state.brains.map((b) => b.id);
      localStorage.setItem("callosa_mounted_brains", JSON.stringify(state.mountedBrains));
      renderBrains();
      renderMountedStrip();
      renderTrainerRetrainSelect();
      scheduleProxySync();
    });
    $("coreOnlyBrainsBtn").addEventListener("click", () => {
      const hasCore = state.brains.some((b) => b.id === "core");
      state.mountedBrains = hasCore ? ["core"] : ["permanent", "project"];
      localStorage.setItem("callosa_mounted_brains", JSON.stringify(state.mountedBrains));
      renderBrains();
      renderMountedStrip();
      renderTrainerRetrainSelect();
      scheduleProxySync();
    });
    $("clearBrainsBtn").addEventListener("click", () => {
      state.mountedBrains = [];
      localStorage.setItem("callosa_mounted_brains", JSON.stringify(state.mountedBrains));
      renderBrains();
      renderMountedStrip();
      renderTrainerRetrainSelect();
      scheduleProxySync();
    });
    $("refreshBrainsBtn").addEventListener("click", loadBrains);

    // Quick Recall Probe
    $("probeToggle").addEventListener("click", () => {
      const body = $("probeBody");
      body.style.display = body.style.display === "none" ? "flex" : "none";
    });
    $("probeRunBtn").addEventListener("click", runRecallProbe);
    $("probeQueryInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runRecallProbe();
    });

    // Inspector Tabs
    $("inspectorTabs").querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        $("inspectorTabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
        if (tab === "traces") loadTraces();
      });
    });

    // Knobs Footer
    $("saveProfileBtn").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/config/save", {
          method: "POST",
          body: JSON.stringify({ profile_name: state.profile, config: state.config }),
        });
        state.profiles = res.profiles;
        renderProfilesDropdown();
        showToast(`Saved configs/${state.profile}.toml`, "ok");
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("saveAsProfileBtn").addEventListener("click", async () => {
      const name = prompt("Save profile as (letters, numbers, _, -):", `${state.profile}_custom`);
      if (!name) return;
      try {
        const res = await apiJson("/api/config/save", {
          method: "POST",
          body: JSON.stringify({ profile_name: name.trim(), config: state.config }),
        });
        state.profile = res.profile;
        state.profiles = res.profiles;
        renderProfilesDropdown();
        showToast(`Saved configs/${state.profile}.toml`, "ok");
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("resetKnobsBtn").addEventListener("click", () => {
      if (!state.defaultConfig) return;
      state.config = deepClone(state.defaultConfig);
      renderKnobs();
      updateStatusPills();
      showToast("Reset knobs to loaded profile", "info");
    });

    // Composer & Starters
    const ta = $("promptInput");
    ta.addEventListener("input", () => {
      ta.style.height = "auto";
      ta.style.height = Math.min(150, ta.scrollHeight) + "px";
    });
    ta.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendPrompt();
      }
    });
    $("sendBtn").addEventListener("click", () => sendPrompt());
    $("stopBtn").addEventListener("click", async () => {
      if (state.abortController) state.abortController.abort();
      await apiJson("/api/run/cancel", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId }),
      }).catch(() => {});
    });
    $("resetSessionBtn").addEventListener("click", async () => {
      await apiJson("/api/session/reset", {
        method: "POST",
        body: JSON.stringify({ session_id: state.sessionId }),
      }).catch(() => {});
      state.sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
      $("messagesContainer").innerHTML = "";
      $("welcomeWrap").style.display = "";
      renderWorkingMemory(null);
      resetTelemetryView();
      showToast("Started fresh session & cleared WorkingMemory", "ok");
    });

    // Copy code button delegation
    $("messagesContainer").addEventListener("click", (e) => {
      const btn = e.target.closest(".copy-code-btn");
      if (!btn) return;
      const codeEl = btn.parentElement?.querySelector("code");
      if (!codeEl) return;
      navigator.clipboard.writeText(codeEl.textContent || "").then(() => {
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy"), 1400);
      });
    });

    // Welcome quick actions & starter cards
    $("welcomeAutoConnectBtn").addEventListener("click", () => openSetupModal(true));
    $("welcomeDemoBtn").addEventListener("click", async () => {
      try {
        await apiJson("/api/demo-brain/init", {
          method: "POST",
          body: JSON.stringify({ db_path: state.config?.locira?.project_db_path || "./.locira/demo_memory.db" }),
        });
        state.config.transport.mode = "mock";
        state.config.locira.backend = "sqlite";
        state.mountedBrains = ["permanent", "project"];
        localStorage.setItem("callosa_mounted_brains", JSON.stringify(state.mountedBrains));
        renderKnobs();
        updateStatusPills();
        await loadBrains();
        showToast("Offline Demo Mode ready — running migration trap prompt!", "ok");
        sendPrompt("Migrate the users table with zero downtime.");
      } catch (e) {
        showToast(e.message, "err");
      }
    });

    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const p = card.dataset.prompt;
        if (p) sendPrompt(p);
      });
    });

    // Setup Modal controls
    $("openSetupBtn").addEventListener("click", () => openSetupModal(false));
    $("lociraStatusPill").addEventListener("click", () => openSetupModal(false));
    $("llmStatusPill").addEventListener("click", () => openSetupModal(false));
    $("closeSetupBtn").addEventListener("click", () => $("setupModal").classList.remove("open"));
    $("setupCancelBtn").addEventListener("click", () => $("setupModal").classList.remove("open"));
    $("autoDetectBtn").addEventListener("click", runAutoDetectInModal);

    $("setupPresets").querySelectorAll(".preset-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.dataset.preset;
        if (preset === "local_chat") {
          $("setupMode").value = "universal_api";
          $("setupSubmode").value = "b1";
          $("setupEndpoint").value = "http://127.0.0.1:8000/v1/chat/completions";
        } else if (preset === "local_kv") {
          $("setupMode").value = "local_kv";
          $("setupSubmode").value = "b1";
          $("setupEndpoint").value = "http://127.0.0.1:8080/v1/completions";
        } else if (preset === "cloud_api") {
          $("setupMode").value = "universal_api";
          $("setupSubmode").value = "b1";
          $("setupEndpoint").value = "https://openrouter.ai/api/v1/chat/completions";
        } else if (preset === "offline_demo") {
          $("setupMode").value = "mock";
          $("setupSubmode").value = "b1";
        }
      });
    });

    $("setupProbeLlmBtn").addEventListener("click", async () => {
      $("setupLlmProbeResult").textContent = "Testing…";
      try {
        const r = await apiJson("/api/probe-llm", {
          method: "POST",
          body: JSON.stringify({ endpoint: $("setupEndpoint").value, api_key: $("setupApiKey").value }),
        });
        if (r.reachable) {
          populateModelDatalist("setupModelList", r.models);
          state.discoveredModels = r.models || [];
          if (r.models?.length && (!$("setupModel").value || $("setupModel").value === "local")) {
            $("setupModel").value = r.models[0];
          }
          $("setupLlmProbeResult").textContent = `✓ Reachable (${r.models.length} models, ${r.latency_ms}ms)`;
        } else {
          $("setupLlmProbeResult").textContent = `✗ Unreachable: ${r.error}`;
        }
      } catch (e) {
        $("setupLlmProbeResult").textContent = `✗ ${e.message}`;
      }
    });

    $("setupProbeLociraBtn").addEventListener("click", async () => {
      $("setupLociraProbeResult").textContent = "Testing…";
      try {
        const r = await apiJson("/api/probe-locira", {
          method: "POST",
          body: JSON.stringify({ server_url: $("setupLociraUrl").value }),
        });
        $("setupLociraProbeResult").textContent = r.reachable
          ? `✓ Connected: ${r.brain_count} brains (${r.total_items.toLocaleString()} items, ${r.latency_ms}ms)`
          : `✗ Unreachable: ${r.error}`;
      } catch (e) {
        $("setupLociraProbeResult").textContent = `✗ ${e.message}`;
      }
    });

    $("setupInitDemoBtn").addEventListener("click", async () => {
      try {
        const r = await apiJson("/api/demo-brain/init", {
          method: "POST",
          body: JSON.stringify({ db_path: state.config?.locira?.project_db_path || "./.locira/demo_memory.db" }),
        });
        $("setupLociraProbeResult").textContent = `✓ Initialized demo SQLite brain at ${r.db_path}`;
        await loadBrains();
      } catch (e) {
        $("setupLociraProbeResult").textContent = `✗ ${e.message}`;
      }
    });

    $("setupApplyBtn").addEventListener("click", async () => {
      state.config.transport.mode = $("setupMode").value;
      state.config.transport.submode = $("setupSubmode").value;
      state.config.transport.endpoint = $("setupEndpoint").value.trim();
      state.config.transport.model = $("setupModel").value.trim() || "local";
      state.config.locira.server_url = $("setupLociraUrl").value.trim() || "http://127.0.0.1:8777";
      state.config.locira.backend = state.config.transport.mode === "mock" ? "sqlite" : "auto";
      state.apiKey = $("setupApiKey").value;
      localStorage.setItem("callosa_user_configured", "1");

      $("setupModal").classList.remove("open");
      renderKnobs();
      updateStatusPills();
      await loadBrains();
      scheduleProxySync();
      showToast("Setup applied!", "ok");
    });

    // Hermes Bridge Modal & Proxy Traffic controls
    $("openHermesBtn").addEventListener("click", async () => {
      $("hermesModal").classList.add("open");
      await loadHermesProfiles();
      renderHermesProfilesList();
    });
    $("closeHermesBtn").addEventListener("click", () => $("hermesModal").classList.remove("open"));
    $("hermesDoneBtn").addEventListener("click", () => $("hermesModal").classList.remove("open"));
    $("hermesRefreshBtn").addEventListener("click", async () => {
      await loadHermesProfiles();
      renderHermesProfilesList();
    });
    $("hermesCopyUrlBtn").addEventListener("click", () => {
      navigator.clipboard.writeText(`${window.location.origin}/v1`).then(() => showToast("Copied proxy URL", "ok"));
    });
    $("copyProxyUrlBtn").addEventListener("click", () => {
      navigator.clipboard.writeText(`${window.location.origin}/v1`).then(() => showToast("Copied proxy URL", "ok"));
    });
    $("clearProxyTrafficBtn").addEventListener("click", () => {
      state.proxyRequests.clear();
      renderProxyTrafficList();
    });
    $("hermesRouteAllBtn").addEventListener("click", async () => {
      try {
        await apiJson("/api/hermes/route", {
          method: "POST",
          body: JSON.stringify({ profile_name: "__all__", enable_callosa: true }),
        });
        await loadHermesProfiles();
        renderHermesProfilesList();
        showToast("All Hermes profiles routed through Callosa!", "ok");
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("hermesRestoreAllBtn").addEventListener("click", async () => {
      try {
        await apiJson("/api/hermes/route", {
          method: "POST",
          body: JSON.stringify({ profile_name: "__all__", enable_callosa: false }),
        });
        await loadHermesProfiles();
        renderHermesProfilesList();
        showToast("All Hermes profiles restored to direct LLM", "info");
      } catch (e) {
        showToast(e.message, "err");
      }
    });

    // Stage View Switcher (Chat | Telemetry | Trainer)
    $("stageViewSwitcher").querySelectorAll(".view-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const view = btn.dataset.view;
        state.stageView = view;
        $("stageViewSwitcher").querySelectorAll(".view-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("chatView").classList.toggle("hidden", view !== "chat");
        $("telemetryView").classList.toggle("hidden", view !== "telemetry");
        $("trainerView").classList.toggle("hidden", view !== "trainer");
        if (view === "telemetry") fetchTelemetry();
        if (view === "trainer") {
          loadTrainerStatus();
          startTrainerPolling();
        } else {
          stopTrainerPolling();
        }
      });
    });

    // Simple Brain Trainer controls
    $("trNewName").addEventListener("input", _updateTrainerSlugPreview);
    $("trNewGoal").addEventListener("input", _updateTrainerSlugPreview);
    $("trStylePills").querySelectorAll(".style-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.trainerStyle = pill.dataset.style || "balanced";
        $("trStylePills").querySelectorAll(".style-pill").forEach((p) => p.classList.toggle("active", p === pill));
      });
    });
    $("trToggleAdvBtn").addEventListener("click", () => {
      const adv = $("trAdvGrid");
      const hidden = adv.classList.toggle("hidden");
      $("trToggleAdvBtn").textContent = hidden ? "⚙ Advanced ▾" : "⚙ Advanced ▴";
    });
    $("trAdvModel").addEventListener("input", () => { $("trAdvModel").dataset.touched = "1"; });
    $("trAdvEndpoint").addEventListener("input", () => { $("trAdvEndpoint").dataset.touched = "1"; });
    $("trStartNewBtn").addEventListener("click", () => startNewTrainer(false));
    $("trPlanOnlyBtn").addEventListener("click", () => startNewTrainer(true));
    $("trRefreshBtn").addEventListener("click", () => loadTrainerStatus(true));
    $("trRetrainBtn").addEventListener("click", retrainExistingBrain);
    $("trLogCloseBtn").addEventListener("click", () => {
      state.trainerLogSlug = null;
      $("trLogCard").classList.add("hidden");
    });
    $("trLogCopyBtn").addEventListener("click", () => {
      navigator.clipboard.writeText($("trLogPre").textContent || "").then(() => showToast("Copied trainer log", "ok"));
    });

    // Telemetry Dashboard controls
    $("dashSourceFilters").querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.dashSourceFilter = btn.dataset.source;
        $("dashSourceFilters").querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.telemetrySnapshot) renderTelemetryDashboard(state.telemetrySnapshot);
      });
    });
    $("dashEventTypeFilters").querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.dashEventTypeFilter = btn.dataset.etype;
        $("dashEventTypeFilters").querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.telemetrySnapshot) renderTelemetryEventsTable(state.telemetrySnapshot.recent_events || []);
      });
    });
    $("dashResetBtn").addEventListener("click", async () => {
      try {
        const snap = await apiJson("/api/telemetry/reset", { method: "POST", body: JSON.stringify({}) });
        state.telemetrySnapshot = snap;
        renderTelemetryDashboard(snap);
        showToast("Telemetry stats cleared", "ok");
      } catch (e) {
        showToast(e.message, "err");
      }
    });
    $("dashExportBtn").addEventListener("click", () => {
      if (!state.telemetrySnapshot) return;
      const blob = new Blob([JSON.stringify(state.telemetrySnapshot, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `callosa-telemetry-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });
    $("dashTestProxyBtn").addEventListener("click", async () => {
      const btn = $("dashTestProxyBtn");
      btn.disabled = true;
      btn.textContent = "Testing…";
      try {
        const model = state.config?.transport?.model || "Qwen4-35B-A3B-Unbound";
        await apiJson("/v1/chat/completions", {
          method: "POST",
          body: JSON.stringify({
            model,
            stream: false,
            max_tokens: 60,
            messages: [
              { role: "system", content: "You are Hermes." },
              { role: "user", content: "Verify database migration safety before dropping legacy_token." },
            ],
          }),
        });
        await fetchTelemetry();
        showToast("Live proxy test completed — telemetry updated!", "ok");
      } catch (e) {
        showToast(`Proxy test failed: ${e.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "🧪 Test Proxy Now";
      }
    });

    $("refreshTracesBtn").addEventListener("click", loadTraces);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
