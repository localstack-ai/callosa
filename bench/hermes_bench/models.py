from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class BenchTask(BaseModel):
    """Normalized benchmark task across Terminal-Bench 2.0 and SWE-bench Verified Mini."""

    task_id: str
    suite: str
    prompt: str
    docker_image: str
    workdir: str = "/app"
    difficulty: str = "unknown"
    category: str = "general"
    agent_timeout_s: int = 300
    verifier_timeout_s: int = 180
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProxyCallRecord(BaseModel):
    """Ground-truth token, cache, timing, and Callosa metrics for one LLM API call."""

    request_id: str
    task_id: str
    arm: int
    wall_clock_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cache_hit_rate: float = 0.0
    upstream_segments: int = 1
    scans: int = 0
    intuitions: int = 0
    conscious_calls: int = 0
    prefix_resumes: int = 0
    bounded_fallbacks: int = 0
    tool_calls_count: int = 0
    finish_reason: str = "stop"


class TaskRunResult(BaseModel):
    """Execution and verification outcome for one task in one benchmark run."""

    run_name: str
    arm_label: str
    task_id: str
    difficulty: str = "unknown"
    category: str = "general"
    passed: bool = False
    score: float = 0.0
    elapsed_s: float = 0.0
    timed_out: bool = False
    returncode: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cache_rate_pct: float = 0.0
    api_calls: int = 0
    upstream_segments: int = 0
    tool_calls: int = 0
    callosa_scans: int = 0
    callosa_intuitions: int = 0
    callosa_verbs: int = 0
    prefix_resumes: int = 0
    bounded_fallbacks: int = 0
    hermes_state_tokens: dict[str, Any] = Field(default_factory=dict)
    verifier_output: str = ""
    error: str = ""


class RunAggregate(BaseModel):
    """Aggregated scorecard row for one full run (Run 1, Run 2, or Run 3)."""

    run_name: str
    arm_label: str
    arm: int
    n_tasks: int = 0
    passed_count: int = 0
    pass_rate_pct: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cache_rate_pct: float = 0.0
    tokens_per_solved_task: float = 0.0
    total_elapsed_s: float = 0.0
    mean_elapsed_s: float = 0.0
    total_api_calls: int = 0
    total_upstream_segments: int = 0
    total_tool_calls: int = 0
    total_scans: int = 0
    total_intuitions: int = 0
    total_verbs: int = 0
    prefix_resumes: int = 0
    bounded_fallbacks: int = 0
    brain_items_before: int = 0
    brain_items_after: int = 0
    tasks: list[TaskRunResult] = Field(default_factory=list)
