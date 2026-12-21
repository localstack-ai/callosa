from __future__ import annotations

import os
import pathlib
import tomllib
from pydantic import BaseModel, Field

from callosa.thalamus import ThalamusConfig


class LociraConfig(BaseModel):
    backend: str = "auto"  # "auto" | "http" | "sqlite"
    server_url: str = "http://127.0.0.1:8777"
    enable_telemetry: bool = True
    permanent_db_path: str = ""
    project_db_path: str = "./.locira/demo_memory.db"
    default_layers: list[str] = Field(default_factory=lambda: ["permanent", "project"])
    upfront_top_k: int = 4
    subconscious_top_k: int = 6


class MonitorConfig(BaseModel):
    min_clause_tokens: int = 12
    max_window_tokens: int = 32
    max_entity_anchors: int = 4


class GateConfig(BaseModel):
    cooldown_tokens: int = 48
    max_subconscious_interrupts: int = 6
    max_session_interrupts: int = 0
    whisper_max_tokens: int = 320
    conflict_boost: float = 1.25
    title_overlap_threshold: float = 0.45
    region_priority: dict[str, float] = Field(
        default_factory=lambda: {
            "amygdala": 1.60,
            "pfc": 1.40,
            "basal_ganglia": 1.25,
            "neocortex": 1.00,
            "temporal": 0.90,
            "occipital": 0.85,
            "hippocampus": 0.75,
        }
    )
    thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "tau_amyg": 0.68,
            "tau_conflict": 0.74,
            "tau_pfc": 0.76,
            "tau_play": 0.78,
            "tau_neocortex": 0.80,
            "tau_bridge": 0.82,
            "tau_hipp": 0.88,
        }
    )


class VerbsConfig(BaseModel):
    max_conscious_calls: int = 4
    local_timeout_ms: int = 50
    http_timeout_ms: int = 250
    mem_max_tokens: int = 1200
    small_model_safe: bool = False


class TransportConfig(BaseModel):
    mode: str = "local_kv"
    submode: str = "b1"
    supports_prefix: bool = False
    endpoint: str = "http://127.0.0.1:8080/v1/completions"
    model: str = "local"
    max_tokens: int = 4096
    temperature: float = 0.2


class ProxyConfig(BaseModel):
    continuation_mode: str = "auto"  # "auto" | "prefix" | "bounded"
    cache_prompt: bool = True
    enable_upfront_in_proxy: bool = False
    hide_injected_xml_downstream: bool = True
    injection_style: str = "inner_voice"  # "inner_voice" | "xml"
    inner_voice_prompt_mode: str = "standard"  # "standard" | "seamless" | "action_first" | "conversational" | "universal_gated"
    inner_voice_format: str = "raw"  # "raw" | "conversational"
    echo_inner_voice_downstream: bool = False
    intercept_completions: bool = True


class CallosaConfig(BaseModel):
    locira: LociraConfig = Field(default_factory=LociraConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    verbs: VerbsConfig = Field(default_factory=VerbsConfig)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)
    thalamus: ThalamusConfig = Field(default_factory=ThalamusConfig)

    @classmethod
    def load(cls, path: str | pathlib.Path | None = None) -> "CallosaConfig":
        cfg_path = pathlib.Path(path) if path else pathlib.Path("configs/default.toml")
        data: dict = {}
        if cfg_path.exists():
            with cfg_path.open("rb") as fh:
                data = tomllib.load(fh)
        cfg = cls.model_validate(data)
        if os.getenv("CALLOSA_PERMANENT_DB"):
            cfg.locira.permanent_db_path = os.environ["CALLOSA_PERMANENT_DB"]
        if os.getenv("CALLOSA_PROJECT_DB"):
            cfg.locira.project_db_path = os.environ["CALLOSA_PROJECT_DB"]
        if os.getenv("CALLOSA_LOCIRA_URL"):
            cfg.locira.server_url = os.environ["CALLOSA_LOCIRA_URL"]
        if os.getenv("CALLOSA_LOCIRA_BACKEND"):
            cfg.locira.backend = os.environ["CALLOSA_LOCIRA_BACKEND"]
        if os.getenv("CALLOSA_THALAMUS_MODE"):
            cfg.thalamus.mode = os.environ["CALLOSA_THALAMUS_MODE"]  # type: ignore[assignment]
        if os.getenv("CALLOSA_THALAMUS_TIER1_BUNDLE"):
            cfg.thalamus.tier1_bundle_path = os.environ["CALLOSA_THALAMUS_TIER1_BUNDLE"]
        if os.getenv("CALLOSA_THALAMUS_TIER2_GGUF"):
            cfg.thalamus.tier2_gguf_path = os.environ["CALLOSA_THALAMUS_TIER2_GGUF"]
        if os.getenv("CALLOSA_THALAMUS_TIER2_URL"):
            cfg.thalamus.tier2_server_url = os.environ["CALLOSA_THALAMUS_TIER2_URL"]
        if os.getenv("CALLOSA_THALAMUS_LLAMA_SERVER_BIN"):
            cfg.thalamus.tier2_llama_server_bin = os.environ["CALLOSA_THALAMUS_LLAMA_SERVER_BIN"]
        return cfg
