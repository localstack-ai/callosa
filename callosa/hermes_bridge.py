from __future__ import annotations

import pathlib
import re
from typing import Any
from urllib.parse import urlparse

import yaml

_PROFILE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _default_hermes_home(hermes_home: pathlib.Path | None = None) -> pathlib.Path:
    return hermes_home or (pathlib.Path.home() / ".hermes")


def _profile_config_path(profile_name: str, hermes_home: pathlib.Path | None = None) -> pathlib.Path:
    if not _PROFILE_NAME_RE.match(profile_name):
        raise ValueError("Invalid Hermes profile name")
    home = _default_hermes_home(hermes_home)
    if profile_name == "default":
        return home / "config.yaml"
    return home / "profiles" / profile_name / "config.yaml"


def _callosa_profile_url(profile_name: str, callosa_base: str) -> str:
    base = callosa_base.rstrip("/")
    if profile_name == "default":
        return f"{base}/v1"
    return f"{base}/p/{profile_name}/v1"


def _is_routed_via_callosa(base_url: str, callosa_base: str) -> bool:
    if not base_url:
        return False
    p_cur = urlparse(base_url.strip())
    p_cal = urlparse(callosa_base.strip())
    cur_port = p_cur.port or (443 if p_cur.scheme == "https" else 80)
    cal_port = p_cal.port or (443 if p_cal.scheme == "https" else 80)
    cur_host = (p_cur.hostname or "").lower()
    cal_host = (p_cal.hostname or "").lower()
    local_hosts = {"127.0.0.1", "localhost", "0.0.0.0"}
    if cur_host == cal_host or (cur_host in local_hosts and cal_host in local_hosts):
        return cur_port == cal_port
    return False


def _find_named_provider(data: dict[str, Any], provider_name: str) -> tuple[str | None, str | None, str]:
    """Locate a named custom provider block (`providers:` or `custom_providers:`) matching `provider_name`."""
    clean_name = (provider_name or "").strip()
    norm = clean_name.lower()
    if not norm or norm in {"custom", "auto"}:
        return None, None, ""

    providers_sec = data.get("providers")
    if isinstance(providers_sec, dict):
        if clean_name in providers_sec and isinstance(providers_sec[clean_name], dict):
            entry = providers_sec[clean_name]
            return "providers", clean_name, str(entry.get("base_url") or "")
        for key, entry in providers_sec.items():
            if not isinstance(entry, dict):
                continue
            key_str = str(key)
            entry_name = str(entry.get("name") or "").strip().lower()
            if key_str.strip().lower() == norm or entry_name == norm:
                return "providers", key_str, str(entry.get("base_url") or "")

    custom_list = data.get("custom_providers")
    if isinstance(custom_list, list):
        for entry in custom_list:
            if not isinstance(entry, dict):
                continue
            entry_name = str(entry.get("name") or "").strip()
            if entry_name.lower() == norm:
                return "custom_providers", entry_name, str(entry.get("base_url") or "")

    return None, None, ""


def list_hermes_profiles(
    hermes_home: pathlib.Path | None = None,
    callosa_base: str = "http://127.0.0.1:8788",
    saved_overrides: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Discover local Hermes profiles and their routing/memory configuration (redacting secrets)."""
    home = _default_hermes_home(hermes_home)
    candidates: list[tuple[str, pathlib.Path]] = []
    root_cfg = home / "config.yaml"
    if root_cfg.is_file():
        candidates.append(("default", root_cfg))
    profiles_dir = home / "profiles"
    if profiles_dir.is_dir():
        for child in sorted(profiles_dir.iterdir()):
            cfg_file = child / "config.yaml"
            if child.is_dir() and cfg_file.is_file():
                candidates.append((child.name, cfg_file))

    overrides = saved_overrides or {}
    results: list[dict[str, Any]] = []
    for name, cfg_path in candidates:
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            data = {}
        model_sec = data.get("model") if isinstance(data.get("model"), dict) else {}
        mem_sec = data.get("memory") if isinstance(data.get("memory"), dict) else {}
        provider_name = str(model_sec.get("provider") or "")
        model_base_url = str(model_sec.get("base_url") or "")
        _, prov_key, prov_base_url = _find_named_provider(data, provider_name)
        effective_base_url = prov_base_url or model_base_url
        bak_path = cfg_path.with_name(cfg_path.name + ".callosa.bak")
        results.append(
            {
                "name": name,
                "config_path": str(cfg_path),
                "model": str(model_sec.get("default") or ""),
                "provider": provider_name,
                "named_provider": prov_key or "",
                "base_url": effective_base_url,
                "api_mode": str(model_sec.get("api_mode") or "chat_completions"),
                "memory_provider": str(mem_sec.get("provider") or ""),
                "locira_home": str(mem_sec.get("locira_home") or ""),
                "routed_via_callosa": _is_routed_via_callosa(effective_base_url, callosa_base),
                "callosa_url": _callosa_profile_url(name, callosa_base),
                "has_backup": bak_path.is_file(),
                "brains_override": overrides.get(name),
            }
        )
    return results


def _surgical_set_model_base_url(yaml_text: str, new_base_url: str) -> str:
    """Line-preserving edit of `base_url:` under the top-level `model:` YAML section."""
    lines = yaml_text.splitlines(keepends=True)
    newline = "\r\n" if (lines and lines[0].endswith("\r\n")) else "\n"

    model_idx: int | None = None
    model_end_idx = len(lines)
    base_url_idx: int | None = None
    child_indent = "  "

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" \t"))
        if model_idx is None:
            if indent_len == 0 and re.match(r"^model\s*:", stripped):
                model_idx = i
        else:
            if indent_len == 0:
                model_end_idx = i
                break
            m = re.match(r"^(\s+)base_url\s*:(.*)$", line)
            if m:
                child_indent = m.group(1)
                base_url_idx = i
                break
            m_any = re.match(r"^(\s+)\S", line)
            if m_any:
                child_indent = m_any.group(1)

    if model_idx is None:
        addition = f"{newline}model:{newline}  base_url: {new_base_url}{newline}"
        if yaml_text and not yaml_text.endswith(("\n", "\r\n")):
            return yaml_text + addition
        return yaml_text + addition.lstrip("\r\n")

    if base_url_idx is not None:
        lines[base_url_idx] = f"{child_indent}base_url: {new_base_url}{newline}"
        return "".join(lines)

    insert_at = min(model_idx + 1, model_end_idx)
    lines.insert(insert_at, f"{child_indent}base_url: {new_base_url}{newline}")
    return "".join(lines)


def _surgical_set_named_provider_base_url(yaml_text: str, provider_key: str, new_base_url: str) -> str:
    """Line-preserving edit of `base_url:` under `providers.<provider_key>:`."""
    lines = yaml_text.splitlines(keepends=True)
    newline = "\r\n" if (lines and lines[0].endswith("\r\n")) else "\n"
    target_norm = provider_key.strip().lower()

    providers_idx: int | None = None
    providers_child_indent_len: int | None = None
    entry_idx: int | None = None
    entry_indent_len = 0
    entry_child_indent: str | None = None
    base_url_idx: int | None = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" \t"))
        if providers_idx is None:
            if indent_len == 0 and re.match(r"^providers\s*:", stripped):
                providers_idx = i
            continue

        if indent_len == 0:
            break

        if entry_idx is None:
            if providers_child_indent_len is None:
                providers_child_indent_len = indent_len
            if indent_len == providers_child_indent_len:
                m_key = re.match(r"^(\s+)(['\"]?)(.+?)\2\s*:(?:\s*(?:#.*)?)?$", line.rstrip("\r\n"))
                if m_key:
                    candidate = m_key.group(3).strip()
                    if candidate == provider_key or candidate.lower() == target_norm:
                        entry_idx = i
                        entry_indent_len = indent_len
            continue

        if indent_len <= entry_indent_len:
            break

        if entry_child_indent is None or indent_len < len(entry_child_indent):
            entry_child_indent = line[:indent_len]

        if indent_len == len(entry_child_indent):
            m_base = re.match(r"^(\s+)base_url\s*:(.*)$", line)
            if m_base:
                entry_child_indent = m_base.group(1)
                base_url_idx = i
                break

    if entry_idx is None:
        return yaml_text

    indent = entry_child_indent or (" " * (entry_indent_len + 2))
    if base_url_idx is not None:
        lines[base_url_idx] = f"{indent}base_url: {new_base_url}{newline}"
        return "".join(lines)

    lines.insert(entry_idx + 1, f"{indent}base_url: {new_base_url}{newline}")
    return "".join(lines)


def _surgical_set_custom_providers_list_base_url(yaml_text: str, provider_name: str, new_base_url: str) -> str:
    """Line-preserving edit of `base_url:` inside a `custom_providers:` list item matching `provider_name`."""
    lines = yaml_text.splitlines(keepends=True)
    newline = "\r\n" if (lines and lines[0].endswith("\r\n")) else "\n"
    target_norm = provider_name.strip().lower()

    section_idx: int | None = None
    cur_item_start: int | None = None
    cur_item_indent_len = 0
    cur_item_matched = False
    items: list[tuple[int, int, str, int | None]] = []  # (start, end, child_indent, base_url_idx)
    cur_child_indent = "    "
    cur_base_url_idx: int | None = None

    def _flush_item(end_idx: int) -> None:
        if cur_item_start is not None and cur_item_matched:
            items.append((cur_item_start, end_idx, cur_child_indent, cur_base_url_idx))

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" \t"))
        if section_idx is None:
            if indent_len == 0 and re.match(r"^custom_providers\s*:", stripped):
                section_idx = i
            continue

        if indent_len == 0:
            _flush_item(i)
            cur_item_start = None
            break

        m_item = re.match(r"^(\s*)-\s*(.*)$", line.rstrip("\r\n"))
        if m_item and (cur_item_start is None or indent_len <= cur_item_indent_len):
            _flush_item(i)
            cur_item_start = i
            cur_item_indent_len = len(m_item.group(1))
            cur_child_indent = m_item.group(1) + "  "
            cur_item_matched = False
            cur_base_url_idx = None
            rest = m_item.group(2).strip()
            m_name = re.match(r"^name\s*:\s*(['\"]?)(.+?)\1\s*(?:#.*)?$", rest)
            if m_name and m_name.group(2).strip().lower() == target_norm:
                cur_item_matched = True
            continue

        if cur_item_start is not None:
            if indent_len > cur_item_indent_len:
                cur_child_indent = line[:indent_len]
            m_name = re.match(r"^\s+name\s*:\s*(['\"]?)(.+?)\1\s*(?:#.*)?$", line.rstrip("\r\n"))
            if m_name and m_name.group(2).strip().lower() == target_norm:
                cur_item_matched = True
            m_base = re.match(r"^(\s+)base_url\s*:(.*)$", line)
            if m_base:
                cur_child_indent = m_base.group(1)
                cur_base_url_idx = i
    else:
        _flush_item(len(lines))

    if not items:
        return yaml_text

    item_start, _, child_indent, base_url_idx = items[0]
    if base_url_idx is not None:
        lines[base_url_idx] = f"{child_indent}base_url: {new_base_url}{newline}"
        return "".join(lines)

    lines.insert(item_start + 1, f"{child_indent}base_url: {new_base_url}{newline}")
    return "".join(lines)


def set_hermes_profile_route(
    profile_name: str,
    enable_callosa: bool,
    callosa_base: str = "http://127.0.0.1:8788",
    direct_url: str = "http://127.0.0.1:8000/v1",
    hermes_home: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Safely route or restore a Hermes profile's model/provider base_url with one-time .callosa.bak backup."""
    cfg_path = _profile_config_path(profile_name, hermes_home=hermes_home)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Hermes profile config not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text) or {}
    model_sec = data.get("model") if isinstance(data.get("model"), dict) else {}
    provider_name = str(model_sec.get("provider") or "")
    model_base_url = str(model_sec.get("base_url") or "")
    prov_section, prov_key, prov_base_url = _find_named_provider(data, provider_name)
    previous_url = prov_base_url or model_base_url

    bak_path = cfg_path.with_name(cfg_path.name + ".callosa.bak")
    if not bak_path.exists():
        bak_path.write_text(raw_text, encoding="utf-8")

    target_url = _callosa_profile_url(profile_name, callosa_base) if enable_callosa else direct_url.rstrip("/")
    updated_text = _surgical_set_model_base_url(raw_text, target_url)
    if prov_section == "providers" and prov_key:
        updated_text = _surgical_set_named_provider_base_url(updated_text, prov_key, target_url)
    elif prov_section == "custom_providers" and prov_key:
        updated_text = _surgical_set_custom_providers_list_base_url(updated_text, prov_key, target_url)
    cfg_path.write_text(updated_text, encoding="utf-8")

    return {
        "ok": True,
        "profile": profile_name,
        "config_path": str(cfg_path),
        "provider": provider_name,
        "named_provider": prov_key or "",
        "previous_url": previous_url,
        "base_url": target_url,
        "routed_via_callosa": enable_callosa,
        "backup_path": str(bak_path),
    }
