from __future__ import annotations

import html
import json
import pathlib
from typing import Any

from bench.hermes_bench.models import BenchTask, RunAggregate, TaskRunResult
from bench.stats import mcnemar_exact_pvalue


def aggregate_run(
    *,
    run_name: str,
    arm_label: str,
    arm: int,
    tasks: list[TaskRunResult],
    brain_items_before: int = 0,
    brain_items_after: int = 0,
) -> RunAggregate:
    n = len(tasks)
    passed = sum(1 for t in tasks if t.passed)
    prompt_tok = sum(t.prompt_tokens for t in tasks)
    cached_tok = sum(t.cached_tokens for t in tasks)
    uncached_tok = sum(t.uncached_prompt_tokens for t in tasks)
    comp_tok = sum(t.completion_tokens for t in tasks)
    reas_tok = sum(t.reasoning_tokens for t in tasks)
    total_tok = sum(t.total_tokens for t in tasks)
    total_time = round(sum(t.elapsed_s for t in tasks), 2)
    cache_rate = round((cached_tok / prompt_tok) * 100.0, 2) if prompt_tok > 0 else 0.0
    pass_rate = round((passed / n) * 100.0, 1) if n > 0 else 0.0
    tok_per_solved = round(total_tok / passed, 1) if passed > 0 else 0.0
    mean_time = round(total_time / n, 2) if n > 0 else 0.0

    return RunAggregate(
        run_name=run_name,
        arm_label=arm_label,
        arm=arm,
        n_tasks=n,
        passed_count=passed,
        pass_rate_pct=pass_rate,
        prompt_tokens=prompt_tok,
        cached_tokens=cached_tok,
        uncached_prompt_tokens=uncached_tok,
        completion_tokens=comp_tok,
        reasoning_tokens=reas_tok,
        total_tokens=total_tok,
        cache_rate_pct=cache_rate,
        tokens_per_solved_task=tok_per_solved,
        total_elapsed_s=total_time,
        mean_elapsed_s=mean_time,
        total_api_calls=sum(t.api_calls for t in tasks),
        total_upstream_segments=sum(t.upstream_segments for t in tasks),
        total_tool_calls=sum(t.tool_calls for t in tasks),
        total_scans=sum(t.callosa_scans for t in tasks),
        total_intuitions=sum(t.callosa_intuitions for t in tasks),
        total_verbs=sum(t.callosa_verbs for t in tasks),
        prefix_resumes=sum(t.prefix_resumes for t in tasks),
        bounded_fallbacks=sum(t.bounded_fallbacks for t in tasks),
        brain_items_before=brain_items_before,
        brain_items_after=brain_items_after,
        tasks=list(tasks),
    )


def _fmt_int(val: int | float) -> str:
    return f"{int(round(val)):,}"


def _pct_delta(new_val: float, old_val: float) -> str:
    if old_val <= 0:
        return "n/a"
    delta = ((new_val - old_val) / old_val) * 100.0
    return f"{delta:+.1f}%"


def render_summary_markdown(meta: dict[str, Any], aggregates: list[RunAggregate], tasks: list[BenchTask]) -> str:
    rb = meta.get("run_budget")
    rb_str = f"{rb}s" if isinstance(rb, int) else str(rb)
    lines = [
        "# Callosa + Hermes + Locira Benchmark Scorecard",
        "",
        f"- **Suite:** `{meta.get('suite', '')}` (`{len(tasks)}` tasks)",
        f"- **Model:** `{meta.get('model', '')}` (`{meta.get('endpoint', '')}`)",
        f"- **Settings:** `reasoning={meta.get('reasoning')}`, `max_turns={meta.get('max_turns')}`, `run_budget={rb_str}`, `callosa_arm={meta.get('callosa_arm')}`",
        f"- **Generated (UTC):** `{meta.get('timestamp_utc', '')}`",
        "",
        "## Headline 3-Run Comparison",
        "",
        "| Run | Score | Prompt Tokens | Cached Tokens | Cache Rate | Uncached Prompt | Completion Tokens | Total Tokens | Tok / Solved | Total Time | Avg / Task | API Calls | Tool Calls | Callosa Int. / Verbs | Brain Items (Start -> End) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for agg in aggregates:
        score_str = f"{agg.passed_count}/{agg.n_tasks} ({agg.pass_rate_pct:.1f}%)"
        tok_solved = _fmt_int(agg.tokens_per_solved_task) if agg.passed_count > 0 else "n/a"
        callosa_str = f"{agg.total_intuitions} / {agg.total_verbs}" if agg.arm > 0 else "-"
        brain_str = f"{agg.brain_items_before} -> {agg.brain_items_after}"
        lines.append(
            f"| {agg.arm_label} | **{score_str}** | {_fmt_int(agg.prompt_tokens)} | {_fmt_int(agg.cached_tokens)} | "
            f"**{agg.cache_rate_pct:.1f}%** | {_fmt_int(agg.uncached_prompt_tokens)} | {_fmt_int(agg.completion_tokens)} | "
            f"**{_fmt_int(agg.total_tokens)}** | {tok_solved} | **{agg.total_elapsed_s:.1f}s** | {agg.mean_elapsed_s:.1f}s | "
            f"{agg.total_api_calls} | {agg.total_tool_calls} | {callosa_str} | {brain_str} |"
        )

    by_name = {a.run_name: a for a in aggregates}
    pairs = [
        ("Run 2 (Warm Locira) vs Run 1 (Cold Locira)", "run1_cold_locira", "run2_warm_locira"),
        ("Run 3 (Callosa + Locira) vs Run 1 (Cold Locira)", "run1_cold_locira", "run3_callosa_locira"),
        ("Run 3 (Callosa + Locira) vs Run 2 (Warm Locira)", "run2_warm_locira", "run3_callosa_locira"),
    ]
    available_pairs = [(lbl, by_name[a], by_name[b]) for lbl, a, b in pairs if a in by_name and b in by_name]
    if available_pairs:
        lines.extend(["", "## Paired Delta Analysis", ""])
        for label, base, cand in available_pairs:
            base_map = {t.task_id: t.passed for t in base.tasks}
            cand_map = {t.task_id: t.passed for t in cand.tasks}
            common_ids = [t.task_id for t in tasks if t.task_id in base_map and t.task_id in cand_map]
            a_out = [base_map[tid] for tid in common_ids]
            b_out = [cand_map[tid] for tid in common_ids]
            pval_str = f"`{mcnemar_exact_pvalue(a_out, b_out):.4g}`" if common_ids else "n/a"
            score_pp = cand.pass_rate_pct - base.pass_rate_pct
            cache_pp = cand.cache_rate_pct - base.cache_rate_pct
            tok_delta = _pct_delta(cand.total_tokens, base.total_tokens)
            time_delta = _pct_delta(cand.total_elapsed_s, base.total_elapsed_s)
            lines.append(
                f"- **{label}**: Score `{score_pp:+.1f} pp` (McNemar p={pval_str}) | "
                f"Total Tokens `{tok_delta}` | Cache Rate `{cache_pp:+.1f} pp` | Time `{time_delta}`"
            )

    lines.extend(["", "## Per-Task Breakdown", ""])
    header = "| Task | Difficulty | Category | " + " | ".join(
        f"{a.arm_label} (Score / Tok / Cache% / Time)" for a in aggregates
    ) + " |"
    sep = "| :--- | :---: | :--- | " + " | ".join(":---:" for _ in aggregates) + " |"
    lines.extend([header, sep])

    task_maps = {a.run_name: {t.task_id: t for t in a.tasks} for a in aggregates}
    for task in tasks:
        cells: list[str] = []
        for agg in aggregates:
            tr = task_maps[agg.run_name].get(task.task_id)
            if tr is None:
                cells.append("-")
            else:
                badge = "PASS" if tr.passed else ("TIMEOUT" if tr.timed_out else "FAIL")
                cells.append(f"{badge} / {_fmt_int(tr.total_tokens)} / {tr.cache_rate_pct:.1f}% / {tr.elapsed_s:.1f}s")
        lines.append(f"| `{task.task_id}` | {task.difficulty} | {task.category} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def render_html_report(meta: dict[str, Any], aggregates: list[RunAggregate], tasks: list[BenchTask]) -> str:
    max_tok = max([a.total_tokens for a in aggregates] or [1]) or 1
    max_time = max([a.total_elapsed_s for a in aggregates] or [1.0]) or 1.0

    def _bar(pct: float, color: str) -> str:
        w = max(2.0, min(100.0, pct))
        return f'<div class="bar-track"><div class="bar-fill" style="width:{w:.1f}%;background:{color}"></div></div>'

    run_cards = []
    colors = ["#64748b", "#38bdf8", "#22c55e"]
    for idx, agg in enumerate(aggregates):
        col = colors[idx % len(colors)]
        run_cards.append(
            f"""
            <div class="card">
              <div class="card-title">{html.escape(agg.arm_label)}</div>
              <div class="kpi">{agg.passed_count}/{agg.n_tasks} <span>({agg.pass_rate_pct:.1f}%)</span></div>
              <div class="meta">Total Tokens: <b>{_fmt_int(agg.total_tokens)}</b> &middot; Cache Rate: <b>{agg.cache_rate_pct:.1f}%</b> &middot; Time: <b>{agg.total_elapsed_s:.1f}s</b></div>
              <div class="bar-label">Score ({agg.pass_rate_pct:.1f}%)</div>{_bar(agg.pass_rate_pct, col)}
              <div class="bar-label">Cache Hit Rate ({agg.cache_rate_pct:.1f}%)</div>{_bar(agg.cache_rate_pct, "#a855f7")}
              <div class="bar-label">Total Tokens ({_fmt_int(agg.total_tokens)})</div>{_bar((agg.total_tokens / max_tok) * 100.0, "#f59e0b")}
              <div class="bar-label">Wall Time ({agg.total_elapsed_s:.1f}s)</div>{_bar((agg.total_elapsed_s / max_time) * 100.0, "#ec4899")}
            </div>
            """
        )

    summary_rows = []
    for agg in aggregates:
        tok_solved = _fmt_int(agg.tokens_per_solved_task) if agg.passed_count > 0 else "n/a"
        summary_rows.append(
            f"<tr><td>{html.escape(agg.arm_label)}</td>"
            f"<td><b>{agg.passed_count}/{agg.n_tasks} ({agg.pass_rate_pct:.1f}%)</b></td>"
            f"<td>{_fmt_int(agg.prompt_tokens)}</td>"
            f"<td>{_fmt_int(agg.cached_tokens)}</td>"
            f"<td><b>{agg.cache_rate_pct:.1f}%</b></td>"
            f"<td>{_fmt_int(agg.uncached_prompt_tokens)}</td>"
            f"<td>{_fmt_int(agg.completion_tokens)}</td>"
            f"<td><b>{_fmt_int(agg.total_tokens)}</b></td>"
            f"<td>{tok_solved}</td>"
            f"<td><b>{agg.total_elapsed_s:.1f}s</b></td>"
            f"<td>{agg.total_scans} / {agg.total_intuitions} / {agg.total_verbs}</td></tr>"
        )

    task_maps = {a.run_name: {t.task_id: t for t in a.tasks} for a in aggregates}
    task_headers = "".join(f"<th>{html.escape(a.arm_label)}</th>" for a in aggregates)
    task_rows = []
    for task in tasks:
        tds = []
        for agg in aggregates:
            tr = task_maps[agg.run_name].get(task.task_id)
            if tr is None:
                tds.append("<td>-</td>")
            else:
                cls = "pass" if tr.passed else "fail"
                badge = "PASS" if tr.passed else ("TIMEOUT" if tr.timed_out else "FAIL")
                tds.append(
                    f'<td><span class="pill {cls}">{badge}</span> '
                    f"{_fmt_int(tr.total_tokens)} tok &middot; {tr.cache_rate_pct:.1f}% cache &middot; {tr.elapsed_s:.1f}s</td>"
                )
        task_rows.append(
            f"<tr><td><code>{html.escape(task.task_id)}</code></td>"
            f"<td>{html.escape(task.difficulty)}</td>"
            f"<td>{html.escape(task.category)}</td>"
            + "".join(tds)
            + "</tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Callosa Benchmark Report — {html.escape(str(meta.get('suite', '')))}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 28px; }}
    h1, h2 {{ margin: 0 0 12px; color: #f8fafc; }}
    .sub {{ color: #94a3b8; margin-bottom: 24px; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 28px; }}
    .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 18px; }}
    .card-title {{ font-size: 14px; color: #94a3b8; font-weight: 600; margin-bottom: 6px; }}
    .kpi {{ font-size: 28px; font-weight: 700; color: #f8fafc; }}
    .kpi span {{ font-size: 16px; color: #94a3b8; font-weight: 500; }}
    .meta {{ font-size: 12px; color: #cbd5e1; margin: 8px 0 12px; }}
    .bar-label {{ font-size: 11px; color: #94a3b8; margin: 6px 0 3px; }}
    .bar-track {{ height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    table {{ width: 100%; border-collapse: collapse; background: #111827; border: 1px solid #1f2937; border-radius: 10px; overflow: hidden; margin-bottom: 28px; font-size: 13px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #1f2937; text-align: left; }}
    th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
    code {{ color: #7dd3fc; }}
    .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-right: 4px; }}
    .pill.pass {{ background: rgba(34,197,94,0.18); color: #4ade80; }}
    .pill.fail {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  </style>
</head>
<body>
  <h1>Callosa + Hermes + Locira Benchmark</h1>
  <div class="sub">Suite: <code>{html.escape(str(meta.get('suite', '')))}</code> &middot; Model: <code>{html.escape(str(meta.get('model', '')))}</code> &middot; Tasks: <b>{len(tasks)}</b> &middot; Generated: {html.escape(str(meta.get('timestamp_utc', '')))}</div>
  <div class="grid">{''.join(run_cards)}</div>
  <h2>Run Aggregates</h2>
  <table>
    <thead><tr><th>Run</th><th>Score</th><th>Prompt</th><th>Cached</th><th>Cache Rate</th><th>Uncached</th><th>Completion</th><th>Total Tokens</th><th>Tok/Solved</th><th>Time</th><th>Callosa (S/I/V)</th></tr></thead>
    <tbody>{''.join(summary_rows)}</tbody>
  </table>
  <h2>Per-Task Breakdown</h2>
  <table>
    <thead><tr><th>Task ID</th><th>Difficulty</th><th>Category</th>{task_headers}</tr></thead>
    <tbody>{''.join(task_rows)}</tbody>
  </table>
</body>
</html>
"""


def write_reports(
    output_dir: pathlib.Path,
    meta: dict[str, Any],
    aggregates: list[RunAggregate],
    tasks: list[BenchTask],
) -> dict[str, pathlib.Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_md = render_summary_markdown(meta, aggregates, tasks)
    html_report = render_html_report(meta, aggregates, tasks)
    payload = {
        "meta": meta,
        "tasks": [t.model_dump() for t in tasks],
        "runs": [a.model_dump() for a in aggregates],
    }

    md_path = output_dir / "SUMMARY.md"
    json_path = output_dir / "results.json"
    html_path = output_dir / "report.html"
    md_path.write_text(summary_md, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(html_report, encoding="utf-8")
    return {"summary_md": md_path, "results_json": json_path, "report_html": html_path}
