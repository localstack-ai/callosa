"""Multi-provider training-time websearch & clean text extractor.

Used ONLY during training-time research to gather raw evidence.
The final distilled Locira brains are 100% offline with zero URLs or pointers.
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

UA = "CallosaOfflineBrainStudy/1.0 (https://github.com/callosa; research@local)"
TAG_RE = re.compile(r"<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
WIKI_CITE_RE = re.compile(r"\[(?:\d+|citation needed|clarification needed|edit|note \d+)\]", re.IGNORECASE)
WIKI_TAIL_RE = re.compile(r"\n==+\s*(?:See also|References|External links|Further reading|Notes|Bibliography|Sources)\s*==+[\s\S]*$", re.IGNORECASE)


def clean_html_to_text(raw_html: str, max_chars: int = 8000) -> str:
    txt = TAG_RE.sub(" ", raw_html or "")
    txt = re.sub(r"<(?:br|p|div|li|h[1-6]|tr)[^>]*>", "\n", txt, flags=re.IGNORECASE)
    txt = HTML_TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    lines = []
    for ln in txt.splitlines():
        s = WS_RE.sub(" ", ln).strip()
        if len(s) >= 20:
            lines.append(s)
    return "\n".join(lines)[:max_chars]


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: float = 12.0) -> str:
    hdrs = {"User-Agent": UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _http_post_json(url: str, payload: dict, headers: dict[str, str] | None = None, timeout: float = 15.0) -> dict:
    hdrs = {"User-Agent": UA, "Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def search_duckduckgo(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Zero-API-key DuckDuckGo HTML lite search."""
    q = urllib.parse.quote_plus(query)
    raw = _http_get(f"https://lite.duckduckgo.com/lite/?q={q}", timeout=12.0)
    results: list[dict[str, str]] = []
    # Match result links and snippets from DDG Lite
    links = re.findall(r'<a[^>]+href="([^"]+)"[^>]*class="result-link"[^>]*>(.*?)</a>', raw, re.IGNORECASE | re.DOTALL)
    if not links:
        links = re.findall(r'<a[^>]+rel="nofollow"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', raw, re.IGNORECASE | re.DOTALL)
    snippets = re.findall(r'<td[^>]+class="result-snippet"[^>]*>(.*?)</td>', raw, re.IGNORECASE | re.DOTALL)
    for i, (href, title_html) in enumerate(links):
        if len(results) >= max_results:
            break
        if "uddg=" in href:
            m = re.search(r"uddg=([^&]+)", href)
            if m:
                href = urllib.parse.unquote(m.group(1))
        if not href.startswith("http"):
            continue
        title = WS_RE.sub(" ", html.unescape(HTML_TAG_RE.sub("", title_html))).strip()
        snip = WS_RE.sub(" ", html.unescape(HTML_TAG_RE.sub("", snippets[i]))).strip() if i < len(snippets) else ""
        results.append({"title": title, "url": href, "snippet": snip})
    return results


def search_searxng(query: str, searxng_url: str, max_results: int = 6) -> list[dict[str, str]]:
    base = searxng_url.rstrip("/")
    q = urllib.parse.quote_plus(query)
    raw = _http_get(f"{base}/search?q={q}&format=json", timeout=12.0)
    data = json.loads(raw)
    return [
        {"title": str(r.get("title", "")), "url": str(r.get("url", "")), "snippet": str(r.get("content", ""))}
        for r in (data.get("results") or [])[:max_results]
        if r.get("url")
    ]


def search_brave(query: str, api_key: str, max_results: int = 6) -> list[dict[str, str]]:
    q = urllib.parse.quote_plus(query)
    raw = _http_get(
        f"https://api.search.brave.com/res/v1/web/search?q={q}&count={max_results}",
        headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        timeout=12.0,
    )
    data = json.loads(raw)
    return [
        {"title": str(r.get("title", "")), "url": str(r.get("url", "")), "snippet": str(r.get("description", ""))}
        for r in ((data.get("web") or {}).get("results") or [])[:max_results]
        if r.get("url")
    ]


def search_tavily(query: str, api_key: str, max_results: int = 6) -> list[dict[str, str]]:
    data = _http_post_json(
        "https://api.tavily.com/search",
        {"api_key": api_key, "query": query, "max_results": max_results, "include_answer": False},
    )
    return [
        {"title": str(r.get("title", "")), "url": str(r.get("url", "")), "snippet": str(r.get("content", ""))}
        for r in (data.get("results") or [])[:max_results]
        if r.get("url")
    ]


def search_exa(query: str, api_key: str, max_results: int = 6) -> list[dict[str, str]]:
    data = _http_post_json(
        "https://api.exa.ai/search",
        {"query": query, "numResults": max_results, "text": {"maxCharacters": 1200}},
        headers={"x-api-key": api_key},
    )
    return [
        {"title": str(r.get("title", "")), "url": str(r.get("url", "")), "snippet": str(r.get("text", ""))[:600]}
        for r in (data.get("results") or [])[:max_results]
        if r.get("url")
    ]


def _clean_wiki_text(raw: str, max_chars: int = 16000) -> str:
    txt = WIKI_TAIL_RE.sub("", raw or "")
    txt = WIKI_CITE_RE.sub("", txt)
    lines = []
    for ln in txt.splitlines():
        s = WS_RE.sub(" ", ln).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)[:max_chars]


def search_wikipedia(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Sanctioned Wikipedia REST v1 search with OpenSearch fallback (zero API key)."""
    q = urllib.parse.quote(query.strip())
    if not q:
        return []
    results: list[dict[str, str]] = []
    try:
        raw = _http_get(
            f"https://en.wikipedia.org/w/rest.php/v1/search/page?q={q}&limit={max_results}",
            headers={"Accept": "application/json"},
            timeout=12.0,
        )
        data = json.loads(raw)
        for p in (data.get("pages") or [])[:max_results]:
            title = str(p.get("title") or "").strip()
            key = str(p.get("key") or title.replace(" ", "_")).strip()
            if not title:
                continue
            excerpt = WS_RE.sub(" ", html.unescape(HTML_TAG_RE.sub("", str(p.get("excerpt") or "")))).strip()
            desc = str(p.get("description") or "").strip()
            results.append({
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(key)}",
                "snippet": (desc + " — " + excerpt).strip(" —"),
                "source": "wikipedia",
            })
    except Exception:
        pass
    if results:
        return results
    # Fallback: OpenSearch API
    try:
        raw = _http_get(
            f"https://en.wikipedia.org/w/api.php?action=opensearch&search={q}&limit={max_results}&format=json",
            headers={"Accept": "application/json"},
            timeout=12.0,
        )
        arr = json.loads(raw)
        if isinstance(arr, list) and len(arr) >= 4:
            for title, desc, url in zip(arr[1], arr[2], arr[3]):
                results.append({"title": str(title), "url": str(url), "snippet": str(desc), "source": "wikipedia"})
    except Exception:
        pass
    return results[:max_results]


def fetch_wikipedia_extract(title: str, max_chars: int = 16000) -> str:
    """Fetch clean plain-text Wikipedia article extract (redirects followed, citations/tail stripped)."""
    t = urllib.parse.quote((title or "").replace("_", " ").strip())
    if not t:
        return ""
    try:
        raw = _http_get(
            f"https://en.wikipedia.org/w/api.php?action=query&redirects=1&prop=extracts&explaintext=1&titles={t}&format=json",
            headers={"Accept": "application/json"},
            timeout=15.0,
        )
        data = json.loads(raw)
        pages = ((data.get("query") or {}).get("pages") or {})
        for pid, pinfo in pages.items():
            if str(pid) == "-1":
                continue
            ext = str(pinfo.get("extract") or "")
            if ext:
                return _clean_wiki_text(ext, max_chars=max_chars)
    except Exception:
        pass
    return ""


def search_europepmc(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Sanctioned EuropePMC biomedical literature search (abstracts for clinical/pharma topics)."""
    q = urllib.parse.quote(query.strip())
    if not q:
        return []
    try:
        raw = _http_get(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&pageSize={max_results}&resultType=core",
            headers={"Accept": "application/json"},
            timeout=15.0,
        )
        data = json.loads(raw)
        out: list[dict[str, str]] = []
        for r in ((data.get("resultList") or {}).get("result") or [])[:max_results]:
            title = WS_RE.sub(" ", html.unescape(HTML_TAG_RE.sub("", str(r.get("title") or "")))).strip()
            abs_txt = WS_RE.sub(" ", html.unescape(HTML_TAG_RE.sub("", str(r.get("abstractText") or "")))).strip()
            if not title or len(abs_txt) < 120:
                continue
            yr = str(r.get("pubYear") or "")
            out.append({
                "title": title,
                "url": "",
                "snippet": abs_txt[:2200],
                "year": yr,
                "source": "europepmc",
            })
        return out
    except Exception:
        return []


def search_arxiv(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Sanctioned arXiv Atom API search (math/physics/CS authoritative summaries)."""
    q = urllib.parse.quote(f"all:{query.strip()}")
    if not query.strip():
        return []
    try:
        raw = _http_get(
            f"http://export.arxiv.org/api/query?search_query={q}&max_results={max_results}",
            headers={"Accept": "application/atom+xml"},
            timeout=15.0,
        )
        root = ET.fromstring(raw)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out: list[dict[str, str]] = []
        for entry in root.findall("a:entry", ns)[:max_results]:
            t_el = entry.find("a:title", ns)
            s_el = entry.find("a:summary", ns)
            title = WS_RE.sub(" ", (t_el.text if t_el is not None else "") or "").strip()
            summary = WS_RE.sub(" ", (s_el.text if s_el is not None else "") or "").strip()
            if title and len(summary) >= 120:
                out.append({
                    "title": title,
                    "url": "",
                    "snippet": summary[:2200],
                    "source": "arxiv",
                })
        return out
    except Exception:
        return []


def web_search(
    query: str,
    provider: str = "duckduckgo",
    api_key: str = "",
    searxng_url: str = "",
    max_results: int = 6,
) -> list[dict[str, str]]:
    prov = (provider or "duckduckgo").strip().lower()
    try:
        if prov == "wikipedia":
            return search_wikipedia(query, max_results)
        if prov == "europepmc":
            return search_europepmc(query, max_results)
        if prov == "arxiv":
            return search_arxiv(query, max_results)
        if prov == "searxng" and searxng_url:
            return search_searxng(query, searxng_url, max_results)
        if prov == "brave" and api_key:
            return search_brave(query, api_key, max_results)
        if prov == "tavily" and api_key:
            return search_tavily(query, api_key, max_results)
        if prov == "exa" and api_key:
            return search_exa(query, api_key, max_results)
        ddg = search_duckduckgo(query, max_results)
        if ddg:
            return ddg
        return search_wikipedia(query, max_results)
    except Exception:
        return search_wikipedia(query, max_results)


def fetch_page_text(url: str, max_chars: int = 6000) -> str:
    try:
        m = re.match(r"https?://en\.wikipedia\.org/wiki/([^?#]+)", url or "", re.IGNORECASE)
        if m:
            title = urllib.parse.unquote(m.group(1))
            ext = fetch_wikipedia_extract(title, max_chars=max(max_chars, 12000))
            if ext:
                return ext[:max_chars]
        raw = _http_get(url, timeout=12.0)
        return clean_html_to_text(raw, max_chars=max_chars)
    except Exception:
        return ""
