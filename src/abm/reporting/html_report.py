"""รายงานผลนโยบายเป็น HTML ไฟล์เดียว (Plan.md §7.6)

เปิดออฟไลน์ได้ (กราฟเป็น SVG ฝังในไฟล์ ไม่มี JavaScript) มีสไตล์สำหรับพิมพ์ ใช้ "Save as PDF" ของ browser
ได้ PDF ตัวเลขทุกตัวมาจาก `Comparison`/`Multiplier` ชุดเดียวกับ report.md และ dashboard
"""

import io
from collections.abc import Mapping
from html import escape

import numpy as np

from abm.experiments.compare import Comparison
from abm.experiments.report import (
    OPEN_ECONOMY_METRICS,
    STANDARD_METRICS,
    WINDOWS,
    clip_windows,
    window_table,
)
from abm.experiments.results import ExperimentResult
from abm.reporting.glossary import metric_text
from abm.reporting.reliability import (
    Level,
    intervention_warnings,
    limitations,
    metric_reliability,
)

_CSS = """
:root { --fg:#1c2330; --muted:#5b6575; --line:#d9dee6; --bg:#fff; --ok:#1d7a46;
        --caution:#a15c00; --bad:#b3261e; --bad-bg:#fdecea; --band:#2563eb; }
body { font:15px/1.55 system-ui,"Noto Sans Thai",sans-serif; color:var(--fg); background:var(--bg);
       max-width:980px; margin:2rem auto; padding:0 1rem; }
h1 { font-size:1.6rem; margin-bottom:.2rem } h2 { font-size:1.15rem; margin-top:2rem;
     border-bottom:1px solid var(--line); padding-bottom:.25rem }
.muted { color:var(--muted); font-size:.9rem }
table { border-collapse:collapse; width:100%; margin:.6rem 0; font-size:.9rem }
th,td { border-bottom:1px solid var(--line); padding:.3rem .5rem; text-align:right }
th:first-child,td:first-child { text-align:left }
.badge { display:inline-block; padding:0 .45rem; border-radius:.6rem; font-size:.75rem;
         border:1px solid currentColor }
.ok { color:var(--ok) } .caution { color:var(--caution) } .unreliable { color:var(--bad) }
.warn { background:var(--bad-bg); border-left:4px solid var(--bad); padding:.6rem .9rem;
        margin:1rem 0 }
.figs { display:grid; grid-template-columns:repeat(2,1fr); gap:.6rem }
figure { margin:0; break-inside:avoid } figure svg { width:100%; height:auto }
figcaption { font-size:.8rem; color:var(--muted) }
code,pre { font-family:ui-monospace,monospace; font-size:.85rem; background:#f3f5f8;
           padding:.1rem .3rem }
pre { padding:.6rem; overflow-x:auto }
@media print { body { max-width:none; margin:0 } .figs { grid-template-columns:repeat(2,1fr) }
               h2 { break-after:avoid } table { break-inside:avoid } }
"""


def _svg(c: Comparison, title: str) -> str:
    """impulse response ของ 1 metric เป็นสตริง SVG (ชื่อ metric เป็นอังกฤษ: font ของ matplotlib)"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    lo = max(0, c.t0 - 8)
    x = c.periods[lo:]
    ax.fill_between(x, c.lower[lo:], c.upper[lo:], alpha=0.25, linewidth=0, color="#2563eb")
    ax.plot(x, c.mean[lo:], linewidth=1.4, color="#2563eb")
    ax.axhline(0.0, color="grey", linewidth=0.6)
    ax.axvline(0.0, color="grey", linewidth=0.6, linestyle=":")
    ax.set_title(f"{title} ({'%' if c.mode == 'percent' else 'Δ'})", fontsize=9)
    ax.set_xlabel("quarters from t0", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    buffer = io.StringIO()
    # ไม่ใส่วันที่และตั้ง salt ของ id: รายงานเดียวกันต้องได้ไฟล์เดียวกัน
    with plt.rc_context({"svg.hashsalt": "abm"}):
        fig.savefig(buffer, format="svg", metadata={"Date": None})
    plt.close(fig)
    svg = buffer.getvalue()
    return svg[svg.index("<svg") :]


def _badge(metric: str) -> str:
    r = metric_reliability(metric)
    return f'<span class="badge {r.level.value}" title="{escape(r.reason)}">{r.label}</span>'


def _fmt(value: object) -> str:
    return escape(str(value))


def render_html_report(
    result: ExperimentResult,
    labels: Mapping[str, str] | None = None,
) -> str:
    """รายงาน HTML ฉบับเต็มของผลการทดลองหนึ่งชุด"""
    labels = labels or {
        m: metric_text(m, label)
        for m, (_, label) in {**STANDARD_METRICS, **OPEN_ECONOMY_METRICS}.items()
    }
    meta, comparisons = result.meta, result.comparisons
    levels = {m: metric_reliability(m) for m in comparisons}
    horizon = next(iter(comparisons.values())).mean.size - meta.t0
    windows = clip_windows(WINDOWS, horizon)
    table = window_table(comparisons, windows)

    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Policy report: {_fmt(meta.name)}</title><style>{_CSS}</style></head><body>",
        f"<h1>Policy results: {_fmt(meta.name)}</h1>",
        f"<p class='muted'>Generated from <code>{_fmt(meta.config)}</code> · "
        f"{_fmt(meta.created)} · "
        f"config hash <code>{_fmt(meta.config_hash)}</code></p>",
    ]

    unreliable = [m for m, r in levels.items() if r.level is Level.UNRELIABLE]
    warnings = intervention_warnings(i.parameter for i in meta.interventions)
    if unreliable or warnings:
        items = "".join(f"<li>{_fmt(w)}</li>" for w in warnings)
        names = ", ".join(labels.get(m, m) for m in unreliable)
        parts.append(
            "<div class='warn'><strong>Read first:</strong> results labeled "
            "<span class='badge unreliable'>Unreliable</span> should not be used as policy "
            "conclusions "
            f"({_fmt(names)})" + (f"<ul>{items}</ul>" if items else "") + "</div>"
        )

    parts += [
        "<h2>Experiment</h2>",
        "<table><tr><th>intervention</th><th>start (quarter)</th><th>end</th>"
        "<th>before</th><th>after</th></tr>",
    ]
    for i in meta.interventions:
        end = "permanent" if i.end is None else i.end
        parts.append(
            f"<tr><td>{_fmt(i.parameter)}</td><td>{i.start}</td><td>{end}</td>"
            f"<td>{_fmt(i.before)}</td><td>{_fmt(i.value)}</td></tr>"
        )
    parts.append("</table>")
    crn_ok = meta.pre_t0_max_abs == 0.0
    parts.append(
        f"<p>baseline and scenario use the same {len(meta.seeds)} seeds "
        f"({meta.seeds[0]}–{meta.seeds[-1]}) over {meta.n_periods} quarters, t₀ = {meta.t0}. "
        f"Difference before t₀: max |Δ| = {meta.pre_t0_max_abs:.1e} "
        f"({'common random numbers passed' if crn_ok else 'CRN broken: cannot interpret'})</p>"
    )

    windows_cols = [
        c for c in table.columns if c not in ("metric", "unit") and "significant" not in c
    ]
    head = "".join(f"<th>{c}</th>" for c in windows_cols)
    parts += [
        "<h2>Effects by window after t₀</h2>",
        "<p class='muted'>Mean of Δ = scenario − baseline (% for level variables, direct "
        "difference for "
        "rates and ratios). ✱ = 95% CI excludes 0 in every quarter of the window</p>",
        f"<table><tr><th>metric</th><th>reliability</th>{head}</tr>",
    ]
    for _, row in table.iterrows():
        metric = str(row["metric"])
        cells = "".join(
            f"<td>{row[c]:+.4f}{'✱' if row[f'{c} significant'] else ''}</td>" for c in windows_cols
        )
        parts.append(
            f"<tr><td>{_fmt(labels.get(metric, metric))} ({row['unit']})</td>"
            f"<td>{_badge(metric)}</td>{cells}</tr>"
        )
    parts.append("</table>")

    parts.append("<h2>Impulse response</h2><div class='figs'>")
    for metric, c in comparisons.items():
        parts.append(
            f"<figure>{_svg(c, metric)}<figcaption>{_fmt(labels.get(metric, metric))} · "
            f"{_badge(metric)} · band = 95% CI (paired t)</figcaption></figure>"
        )
    parts.append("</div>")

    m = result.multiplier
    if m is not None:
        parts += [
            f"<h2>Cumulative multiplier M(h) = ΣΔ{_fmt(m.y)} / ΣΔ{_fmt(m.x)}</h2>",
            "<table><tr><th>h (quarters)</th><th>M(h)</th><th>CI 95% (bootstrap)</th></tr>",
        ]
        for h in (1, 4, 8, 12, 20):
            if h <= m.value.size and np.isfinite(m.value[h - 1]):
                parts.append(
                    f"<tr><td>{h}</td><td>{m.value[h - 1]:.3f}</td>"
                    f"<td>[{m.lower[h - 1]:.3f}, {m.upper[h - 1]:.3f}]</td></tr>"
                )
        parts.append("</table>")

    multiplier_flags = (
        f" --multiplier-y {meta.multiplier[0]} --multiplier-x {meta.multiplier[1]}"
        if meta.multiplier
        else ""
    )
    parts.append("<h2>Model limitations</h2><ul>")
    parts += [f"<li>{_fmt(item)}</li>" for item in limitations(levels)]
    parts += [
        "</ul>",
        "<h2>Reproduce</h2>",
        f"<pre>uv run abm experiment {_fmt(meta.config)} --runs {len(meta.seeds)} "
        f"--seed-start {meta.seeds[0]}{multiplier_flags}</pre>",
        "</body></html>",
    ]
    return "\n".join(parts)
