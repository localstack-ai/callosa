/**
 * Pi Coding Agent Websearch Extension for Callosa Brain Trainer Sandbox.
 * Exposes `web_search` and `fetch_page` strictly during training-time research.
 * Final distilled Locira brains MUST be 100% offline with zero URLs or pointers.
 */
import { Type } from "@sinclair/typebox";

const PROVIDER = (process.env.WEBSEARCH_PROVIDER || "duckduckgo").toLowerCase();
const API_KEY = process.env.WEBSEARCH_API_KEY || "";
const SEARXNG_URL = (process.env.SEARXNG_URL || "").replace(/\/$/, "");

function stripHtml(html) {
  return String(html || "")
    .replace(/<(script|style|noscript|svg|nav|footer)[^>]*>[\s\S]*?<\/\1>/gi, " ")
    .replace(/<(br|p|div|li|h[1-6]|tr)[^>]*>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

async function runSearch(query, maxResults = 6) {
  const q = encodeURIComponent(query);
  if (PROVIDER === "searxng" && SEARXNG_URL) {
    const r = await fetch(`${SEARXNG_URL}/search?q=${q}&format=json`);
    const d = await r.json();
    return (d.results || []).slice(0, maxResults).map((x) => ({
      title: x.title, url: x.url, snippet: x.content,
    }));
  }
  if (PROVIDER === "tavily" && API_KEY) {
    const r = await fetch("https://api.tavily.com/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: API_KEY, query, max_results: maxResults }),
    });
    const d = await r.json();
    return (d.results || []).slice(0, maxResults).map((x) => ({
      title: x.title, url: x.url, snippet: x.content,
    }));
  }
  if (PROVIDER === "brave" && API_KEY) {
    const r = await fetch(`https://api.search.brave.com/res/v1/web/search?q=${q}&count=${maxResults}`, {
      headers: { "X-Subscription-Token": API_KEY, Accept: "application/json" },
    });
    const d = await r.json();
    return ((d.web || {}).results || []).slice(0, maxResults).map((x) => ({
      title: x.title, url: x.url, snippet: x.description,
    }));
  }
  if (PROVIDER === "exa" && API_KEY) {
    const r = await fetch("https://api.exa.ai/search", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-api-key": API_KEY },
      body: JSON.stringify({ query, numResults: maxResults, text: { maxCharacters: 1200 } }),
    });
    const d = await r.json();
    return (d.results || []).slice(0, maxResults).map((x) => ({
      title: x.title, url: x.url, snippet: (x.text || "").slice(0, 600),
    }));
  }
  // Zero-key DuckDuckGo Lite fallback
  const r = await fetch(`https://lite.duckduckgo.com/lite/?q=${q}`, {
    headers: { "User-Agent": "Mozilla/5.0 CallosaBrainTrainer/1.0" },
  });
  const html = await r.text();
  const out = [];
  const linkRe = /<a[^>]+href="([^"]+)"[^>]*class="result-link"[^>]*>([\s\S]*?)<\/a>/gi;
  let m;
  while ((m = linkRe.exec(html)) && out.length < maxResults) {
    let url = m[1];
    if (url.includes("uddg=")) {
      const um = url.match(/uddg=([^&]+)/);
      if (um) url = decodeURIComponent(um[1]);
    }
    if (url.startsWith("http")) {
      out.push({ title: stripHtml(m[2]), url, snippet: "" });
    }
  }
  return out;
}

export default function (pi) {
  pi.registerTool({
    name: "web_search",
    description: "Search the web during training-time research. Always distill concrete facts/formulas into offline memories; never leave URLs in memories.",
    parameters: Type.Object({
      query: Type.String(),
      max_results: Type.Optional(Type.Number()),
    }),
    async execute(_id, params) {
      const res = await runSearch(params.query, params.max_results || 6);
      return { content: [{ type: "text", text: JSON.stringify(res, null, 2) }] };
    },
  });

  pi.registerTool({
    name: "fetch_page",
    description: "Fetch a web page and return cleaned plain text for offline knowledge distillation.",
    parameters: Type.Object({
      url: Type.String(),
      max_chars: Type.Optional(Type.Number()),
    }),
    async execute(_id, params) {
      const r = await fetch(params.url, { headers: { "User-Agent": "Mozilla/5.0 CallosaBrainTrainer/1.0" } });
      const text = stripHtml(await r.text()).slice(0, params.max_chars || 6000);
      return { content: [{ type: "text", text }] };
    },
  });
}
