"""กราฟของ dashboard (Plan.md §7.9): plotly figure จากข้อมูลของ `experiments/` ไม่มี state ของ Streamlit

สีทำตามวิธีของ dataviz: ฟ้า = scenario/ผลต่างที่เพิ่ม, เทา = baseline/ไม่มีผล, แดง = ผลต่างที่ลดหรือกลับทิศ
(คู่ตรงข้ามแบบ diverging ที่ผ่านเกณฑ์ CVD/contrast ทั้ง light และ dark: ΔE ≥ 20) ตัวอักษรใช้สี text ไม่ใช้สีของ
series พื้นหลังโปร่งใส (ใช้พื้นของธีม) เส้น 2px แถบ CI เป็นสีเดียวกันจาง ๆ เส้นตารางบางและเงียบ
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from abm._typing import F64
from abm.experiments.compare import Comparison, Multiplier
from abm.experiments.report import OPEN_ECONOMY_METRICS, STANDARD_METRICS
from abm.reporting.glossary import metric_text, parameter_label
from abm.reporting.reliability import Level, metric_reliability

Theme = Literal["light", "dark"]
LEVEL_ICON = {Level.OK: "🟢", Level.CAUTION: "🟡", Level.UNRELIABLE: "🔴"}
# ผลต่างแบบ diff ที่เป็นอัตราหรือสัดส่วน แสดงเป็นจุดเปอร์เซ็นต์ (× 100)
PP_METRICS = frozenset(
    {
        "unemployment_rate",
        "vacancy_rate",
        "inflation_yoy",
        "inflation_qoq",
        "loans_to_gdp",
        "government_debt_to_gdp",
        "government_deficit_to_gdp",
        "firm_failure_rate",
        "bank_capital_ratio_min",
    }
)
# ดัชนี 0–1 ที่ผลต่างมีขนาดหลักพัน: คงสเกล 0–1 แต่แสดง 4 ทศนิยม (2 ทศนิยมจะเห็น −0.00)
GINI_METRICS = frozenset({"income_gini", "wealth_gini"})
# metric ที่ตารางสรุปแสดงเป็น "ค่าจริงของ scenario" แทนผลต่าง (Gini: คนอ่านเป็นระดับ 0–1 ไม่ใช่ผลต่าง)
LEVEL_METRICS = ("income_gini", "wealth_gini")
LABELS = {
    m: metric_text(m, label)
    for m, (_, label) in {**STANDARD_METRICS, **OPEN_ECONOMY_METRICS}.items()
}


@dataclass(frozen=True)
class Palette:
    """ค่าสีของธีมหนึ่ง (ฟ้า/แดง/เทา ตรวจด้วย validate_palette.js แล้วทั้งสองโหมด)"""

    text: str
    muted: str
    grid: str
    blue: str
    red: str
    gray: str
    blue_wash: str  # ~15% ของฟ้า สำหรับแถบ CI
    gray_wash: str
    blue_cell: str  # สีช่องของ heatmap (เข้ม = มีนัยสำคัญ, จาง = ไม่มี)
    blue_cell_weak: str
    red_cell: str
    red_cell_weak: str
    cell_neutral: str


LIGHT = Palette(
    text="#191919",
    muted="#666666",
    grid="rgba(0,0,0,0.08)",
    blue="#257de0",
    red="#ec4647",
    gray="#8a8a8a",
    blue_wash="rgba(37,125,224,0.16)",
    gray_wash="rgba(138,138,138,0.16)",
    blue_cell="#84b9f3",
    blue_cell_weak="#dbe9fb",
    red_cell="#f29a9b",
    red_cell_weak="#fbe0e0",
    cell_neutral="#efefef",
)
DARK = Palette(
    text="#efefef",
    muted="#9c9c9c",
    grid="rgba(255,255,255,0.10)",
    blue="#338ced",
    red="#eb6263",
    gray="#8f8f8f",
    blue_wash="rgba(51,140,237,0.22)",
    gray_wash="rgba(143,143,143,0.22)",
    blue_cell="#1b64be",
    blue_cell_weak="#1d3556",
    red_cell="#b5393a",
    red_cell_weak="#4b2425",
    cell_neutral="#383838",
)


def palette(theme: str | None) -> Palette:
    return DARK if theme == "dark" else LIGHT


def display_scale(metric: str, mode: str) -> tuple[float, str]:
    """(ตัวคูณ, หน่วย) ที่ใช้แสดงผลต่างของ metric: % คงเดิม, อัตราเป็น pp, อื่น ๆ ตามค่าจริง"""
    if mode == "percent":
        return 1.0, "%"
    if metric in PP_METRICS:
        return 100.0, " pp"
    return 1.0, ""


def effect_digits(metric: str) -> int:
    """จำนวนทศนิยมของผลต่าง: ดัชนี 0–1 ใช้ 4 ตำแหน่ง ที่เหลือ 2"""
    return 4 if metric in GINI_METRICS else 2


def metric_label(metric: str) -> str:
    return LABELS.get(metric, metric)


def tagged_label(metric: str) -> str:
    """ชื่อ metric พร้อมไอคอนความน่าเชื่อถือ (ไอคอน + ข้อความ ไม่ใช้สีอย่างเดียว)"""
    return f"{LEVEL_ICON[metric_reliability(metric).level]} {metric_label(metric)}"


def format_effect(value: float, metric: str, mode: str, digits: int | None = None) -> str:
    factor, unit = display_scale(metric, mode)
    digits = effect_digits(metric) if digits is None else digits
    return f"{value * factor:+.{digits}f}{unit}"


def describe_effect(effect: float, metric: str, mode: str) -> str:
    """ผลต่างเป็นคำ: "เพิ่มขึ้น 4.52%", "ลดลง 4.55 จุดเปอร์เซ็นต์" (ไม่ใช่ +4.52 / −4.55 pp)"""
    factor, unit = display_scale(metric, mode)
    value = abs(effect * factor)
    digits = effect_digits(metric)
    if round(value, digits) == 0:
        return "no change"
    word = "up" if effect > 0 else "down"
    suffix = " percentage points" if unit == " pp" else unit
    return f"{word} {value:.{digits}f}{suffix}"


def _base_layout(fig: go.Figure, pal: Palette, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": pal.muted, "size": 12},
        title={"font": {"size": 14, "color": pal.text}, "x": 0.0, "xanchor": "left"},
        hoverlabel={"font": {"size": 12}},
        showlegend=False,
    )
    axis = {"gridcolor": pal.grid, "gridwidth": 1, "zeroline": False, "linecolor": "rgba(0,0,0,0)"}
    fig.update_xaxes(**axis, ticks="", automargin=True)
    fig.update_yaxes(**axis, ticks="", automargin=True)
    return fig


def _t0_marker(fig: go.Figure, pal: Palette) -> None:
    fig.add_vline(x=0, line={"color": pal.muted, "width": 1, "dash": "dot"})


def impulse_figure(
    c: Comparison, title: str, pal: Palette, pre: int = 8, height: int = 240
) -> go.Figure:
    """Δ̄ ราย period พร้อมแถบ CI 95% ตั้งแต่ `pre` ไตรมาสก่อน t₀ ถึงท้าย run"""
    factor, unit = display_scale(c.metric, c.mode)
    lo = max(0, c.t0 - pre)
    x = c.periods[lo:]
    mean, low, high = (a[lo:] * factor for a in (c.mean, c.lower, c.upper))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=high, mode="lines", line={"width": 0}, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x,
            y=low,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=pal.blue_wash,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=mean,
            mode="lines",
            line={"color": pal.blue, "width": 2, "shape": "spline", "smoothing": 0.3},
            customdata=np.stack([low, high], axis=1),
            hovertemplate=(
                "Quarter %{x}<br><b>%{y:+.3f}" + unit + "</b>"
                "<br>CI 95% [%{customdata[0]:+.3f}, %{customdata[1]:+.3f}]<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line={"color": pal.muted, "width": 1})
    _t0_marker(fig, pal)
    fig.update_layout(title={"text": f"{title}  ({unit.strip() or 'Δ'})"})
    return _base_layout(fig, pal, height)


def paths_figure(
    baseline: np.ndarray,
    scenario: np.ndarray,
    t0: int,
    title: str,
    pal: Palette,
    height: int = 340,
) -> go.Figure:
    """ค่าเฉลี่ยข้าม seed ของ baseline (เทา) เทียบ scenario (ฟ้า) พร้อมช่วง 5–95% ข้าม seed

    `baseline`, `scenario` = array (seed × t)"""
    t = np.arange(baseline.shape[1]) - t0
    fig = go.Figure()
    for name, values, line, wash in (
        ("baseline", baseline, pal.gray, pal.gray_wash),
        ("scenario", scenario, pal.blue, pal.blue_wash),
    ):
        fig.add_trace(
            go.Scatter(
                x=t,
                y=np.nanpercentile(values, 95, axis=0),
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=np.nanpercentile(values, 5, axis=0),
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=wash,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=np.nanmean(values, axis=0),
                mode="lines",
                name=name,
                line={"color": line, "width": 2},
                hovertemplate=f"{name} · quarter %{{x}}<br><b>%{{y:.4g}}</b><extra></extra>",
            )
        )
    _t0_marker(fig, pal)
    fig.update_layout(
        title={"text": title},
        showlegend=True,
        legend={"orientation": "h", "y": 1.12, "x": 1.0, "xanchor": "right", "font": {"size": 12}},
    )
    return _base_layout(fig, pal, height).update_layout(showlegend=True)


def multiplier_figure(m: Multiplier, pal: Palette, height: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=m.horizons, y=m.upper, mode="lines", line={"width": 0}, hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(
            x=m.horizons,
            y=m.lower,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=pal.blue_wash,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=m.horizons,
            y=m.value,
            mode="lines",
            line={"color": pal.blue, "width": 2},
            customdata=np.stack([m.lower, m.upper], axis=1),
            hovertemplate=(
                "h = %{x} quarters<br><b>M = %{y:.3f}</b>"
                "<br>CI 95% [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line={"color": pal.muted, "width": 1})
    fig.update_layout(title={"text": f"Cumulative multiplier M(h) = ΣΔ{m.y} / ΣΔ{m.x}"})
    fig.update_xaxes(title_text="h (quarters after t₀)")
    return _base_layout(fig, pal, height)


def _window_bounds(name: str) -> tuple[int, int]:
    """ชื่อคอลัมน์ `Qlo–Qhi` ของ `window_table` → (lo, hi + 1) ครึ่งเปิดแบบเดียวกับ `window_mean`"""
    lo, hi = (int(part) for part in re.findall(r"\d+", name)[:2])
    return lo, hi + 1


def effect_heatmap(
    table: pd.DataFrame,
    comparisons: Mapping[str, Comparison],
    pal: Palette,
    height_per_row: int = 34,
    levels: Mapping[str, tuple[F64, F64]] | None = None,
) -> go.Figure:
    """ตารางทิศทางของผลต่อช่วงหลัง t₀: สี = เครื่องหมาย (ฟ้า = เพิ่ม, แดง = ลด) เข้ม = CI ไม่คร่อม 0 ทุกไตรมาส

    `table` มาจาก `report.window_table` แถวเรียงตามลำดับของตาราง
    `levels[metric] = (baseline, scenario)`: ค่าเฉลี่ยข้าม seed ราย period ของ metric ที่แสดงเป็น **ค่าจริง**
    (Gini) แทนผลต่าง: ในช่องแสดงค่าของ scenario สีและ ✱ ยังบอกทิศ/นัยสำคัญของผลต่างเหมือนเดิม ส่วนค่าฐาน
    และผลต่างอยู่ใน tooltip"""
    levels = levels or {}
    windows = [c for c in table.columns if c not in ("metric", "unit") and "significant" not in c]
    metrics = [str(m) for m in table["metric"]]
    z, text, hover = [], [], []
    for _, row in table.iterrows():
        metric = str(row["metric"])
        mode = comparisons[metric].mode
        z_row, t_row, h_row = [], [], []
        for w in windows:
            value, significant = float(row[w]), bool(row[f"{w} significant"])
            sign = np.sign(value) if np.isfinite(value) else 0.0
            z_row.append(sign * (1.0 if significant else 0.35))
            note = (
                "<br>95% CI excludes 0 in every quarter"
                if significant
                else "<br>not significant over the window"
            )
            if metric in levels:
                lo, hi = _window_bounds(w)
                t0 = comparisons[metric].t0
                base_level = float(np.nanmean(levels[metric][0][t0 + lo : t0 + hi]))
                scen_level = float(np.nanmean(levels[metric][1][t0 + lo : t0 + hi]))
                digits = effect_digits(metric)
                t_row.append(f"{scen_level:.{digits}f}" + ("  ✱" if significant else ""))
                h_row.append(
                    f"{metric_label(metric)} · {w}<br>scenario {scen_level:.{digits}f}"
                    f" · baseline {base_level:.{digits}f}"
                    f"<br>difference {format_effect(value, metric, mode)}{note}"
                )
                continue
            t_row.append(format_effect(value, metric, mode) + ("  ✱" if significant else ""))
            h_row.append(f"{metric_label(metric)} · {w}<br>{t_row[-1].replace('  ✱', '')}{note}")
        z.append(z_row)
        text.append(t_row)
        hover.append(h_row)
    colors = [
        [0.0, pal.red_cell],
        [0.325, pal.red_cell_weak],
        [0.5, pal.cell_neutral],
        [0.675, pal.blue_cell_weak],
        [1.0, pal.blue_cell],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=windows,
            y=[tagged_label(m) for m in metrics],
            text=text,
            texttemplate="%{text}",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=colors,
            zmin=-1,
            zmax=1,
            showscale=False,
            xgap=2,
            ygap=2,
            textfont={"size": 12, "color": pal.text},
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_layout(title={"text": ""})
    return _base_layout(fig, pal, 70 + height_per_row * len(metrics)).update_layout(
        margin={"l": 8, "r": 8, "t": 28, "b": 8}
    )


STATUS_Z = {"confirmed": 1.0, "weak": 0.4, "unclear": -0.4, "reversed": -1.0}
STATUS_LABEL = {
    "confirmed": "same direction, significant",
    "weak": "same direction, not significant",
    "unclear": "opposite direction, not significant",
    "reversed": "reversed direction, significant",
}


def robustness_matrix(
    table: pd.DataFrame,
    scenario: str,
    pal: Palette,
    metrics: Sequence[str] | None = None,
    reliable_only: bool = True,
) -> go.Figure | None:
    """variant (แถว) × (metric, ช่วง) (คอลัมน์) สีตามสถานะเทียบกับกรณีฐาน: ฟ้า = ทิศเดิม, แดง = กลับทิศ

    ใช้เฉพาะ metric × ช่วงที่ผลฐานมีนัยสำคัญ (ที่เหลือไม่มีทิศทางให้ตรวจ) variant ที่ล่มหรือเริ่มต้นไม่ได้ไม่แสดง
    คืน None ถ้าไม่มีอะไรให้แสดง"""
    from abm.experiments.robustness import BASE_VARIANT, classify, is_significant

    data = table[(table["scenario"] == scenario) & (table["status"] == "ok") & ~table["collapsed"]]
    base = data[data["variant"] == BASE_VARIANT].set_index(["metric", "window"])
    columns = [
        key
        for key in base.index
        if is_significant(base.loc[key].to_dict())
        and (metrics is None or key[0] in metrics)
        and not (reliable_only and metric_reliability(str(key[0])).level is Level.UNRELIABLE)
    ]
    variants = [v for v in dict.fromkeys(data["variant"]) if v != BASE_VARIANT]
    if not columns or not variants:
        return None
    cells = data[data["variant"] != BASE_VARIANT].set_index(["variant", "metric", "window"])
    z, hover = [], []
    for v in variants:
        z_row, h_row = [], []
        for metric, window in columns:
            row = cells.loc[(v, metric, window)].to_dict()
            status = classify(base.loc[(metric, window)].to_dict(), row)
            factor, unit = display_scale(str(metric), str(row["mode"]))
            z_row.append(STATUS_Z[status])
            reference = base.loc[(metric, window)]["mean"] * factor
            h_row.append(
                f"{v}<br>{metric_label(str(metric))} · {window}"
                f"<br>{row['mean'] * factor:+.3f}{unit} (baseline {reference:+.3f})"
                f"<br><b>{STATUS_LABEL[status]}</b>"
            )
        z.append(z_row)
        hover.append(h_row)
    colors = [
        [0.0, pal.red_cell],
        [0.3, pal.red_cell_weak],
        [0.7, pal.blue_cell_weak],
        [1.0, pal.blue_cell],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"{metric_label(str(m))} · {w}" for m, w in columns],
            y=variants,
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=colors,
            zmin=-1,
            zmax=1,
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )
    fig.update_xaxes(side="top", tickangle=-45, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    _base_layout(fig, pal, 140 + 18 * len(variants))
    return fig.update_layout(margin={"l": 8, "r": 8, "t": 150, "b": 8})


# --------------------------------------------------------------------------------------
# ภาพประกอบของหน้าผลและหน้าสร้าง scenario: ผลของช่วง, sparkline, สรุปเป็นประโยค, timeline ของ
# intervention และแผนภาพภาคของโมเดล (SVG ใช้ currentColor เป็นสีตัวอักษรเพื่อให้ถูกต้องทั้งธีมสว่างและมืด)


@dataclass(frozen=True)
class WindowEffect:
    """ผลต่าง Δ̄ เฉลี่ยในช่วงหนึ่งหลัง t₀ และความไม่แน่นอน"""

    mean: float
    half_width: float  # ครึ่งหนึ่งของความกว้าง CI 95% เฉลี่ยในช่วง
    significant: bool  # CI 95% ไม่คร่อม 0 ทุกไตรมาสในช่วง

    @property
    def direction(self) -> Literal["up", "down", "flat"]:
        return "flat" if not self.significant else ("up" if self.mean > 0 else "down")


def window_effect(c: Comparison, window: tuple[int, int]) -> WindowEffect:
    """ผลของ metric ในช่วง [t₀ + lo, t₀ + hi) (ใช้ร่วมกันทั้งการ์ด, ตาราง และประโยคสรุป)"""
    lo, hi = window
    sl = slice(c.t0 + lo, c.t0 + hi)
    half = float(np.nanmean(c.upper[sl] - c.lower[sl])) / 2
    significant = bool(np.all(c.lower[sl] > 0) or np.all(c.upper[sl] < 0))
    return WindowEffect(float(np.nanmean(c.mean[sl])), half, significant)


def sparkline_svg(
    c: Comparison,
    window: tuple[int, int],
    pal: Palette,
    width: int = 220,
    height: int = 46,
    pre: int = 4,
    post: int = 40,
) -> str:
    """เส้นผลต่าง Δ̄ ย่อ ๆ พร้อมแถบ CI 95% ตั้งแต่ `pre` ไตรมาสก่อน t₀ ถึง `post` ไตรมาสหลัง t₀
    (ช่วงเดียวกับที่รายงานสรุป: ยาวกว่านั้นเป็นการแกว่งของวัฏจักรที่อ่านเป็นภาพย่อไม่ได้)
    แถบเทาแนวตั้ง = ช่วงที่การ์ดสรุป เส้นประ = 0 (ไม่มีผล) เส้นจุด = t₀"""
    first, last = max(0, c.t0 - pre), min(c.mean.size, c.t0 + max(post, window[1]))
    rel = np.arange(first, last) - c.t0
    mean, low, high = (np.nan_to_num(a[first:last]) for a in (c.mean, c.lower, c.upper))
    y_max, y_min = max(float(high.max()), 0.0), min(float(low.min()), 0.0)
    span = (y_max - y_min) or 1.0
    pad = 4.0
    x_span = float(rel[-1] - rel[0]) or 1.0

    def px(t: float) -> float:
        return pad + (t - rel[0]) / x_span * (width - 2 * pad)

    def py(v: float) -> float:
        return pad + (y_max - v) / span * (height - 2 * pad)

    upper = [f"{px(t):.1f},{py(v):.1f}" for t, v in zip(rel, high, strict=True)]
    lower = [f"{px(t):.1f},{py(v):.1f}" for t, v in zip(rel[::-1], low[::-1], strict=True)]
    line = " ".join(f"{px(t):.1f},{py(v):.1f}" for t, v in zip(rel, mean, strict=True))
    w_lo, w_hi = max(window[0], float(rel[0])), min(window[1] - 1, float(rel[-1]))
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'preserveAspectRatio="none" role="img" aria-label="Difference over time">'
        f'<rect x="{px(w_lo):.1f}" y="0" width="{max(px(w_hi) - px(w_lo), 2):.1f}" '
        f'height="{height}" fill="{pal.gray_wash}"/>'
        f'<line x1="{px(0):.1f}" x2="{px(0):.1f}" y1="0" y2="{height}" stroke="{pal.muted}" '
        f'stroke-width="1" stroke-dasharray="1 3" vector-effect="non-scaling-stroke"/>'
        f'<line x1="0" x2="{width}" y1="{py(0):.1f}" y2="{py(0):.1f}" stroke="{pal.muted}" '
        f'stroke-width="1" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>'
        f'<polygon points="{" ".join(upper + lower)}" fill="{pal.blue_wash}"/>'
        f'<polyline points="{line}" fill="none" stroke="{pal.blue}" stroke-width="2" '
        f'stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>'
    )


def plain_summary(
    comparisons: Mapping[str, Comparison], window: tuple[int, int], metrics: Iterable[str]
) -> tuple[list[str], list[str]]:
    """(ผลที่มีนัยสำคัญเป็นข้อความสั้น, ชื่อ metric ที่ไม่มีนัยสำคัญ) ของช่วงที่เลือก

    ผลเรียงตามขนาดสัมพัทธ์กับความไม่แน่นอน (|ค่าเฉลี่ย| / ครึ่ง CI) จากมากไปน้อย"""
    found: list[tuple[float, str]] = []
    quiet: list[str] = []
    for metric in metrics:
        c = comparisons.get(metric)
        if c is None:
            continue
        effect = window_effect(c, window)
        if effect.significant:
            strength = abs(effect.mean) / (effect.half_width or 1e-12)
            text = f"{tagged_label(metric)} {describe_effect(effect.mean, metric, c.mode)}"
            found.append((strength, text))
        else:
            quiet.append(tagged_label(metric))
    return [text for _, text in sorted(found, reverse=True)], quiet


@dataclass(frozen=True)
class TimelineRow:
    """intervention หนึ่งรายการ: parameter, ค่าก่อน/หลัง, ไตรมาสเริ่มและสิ้นสุด (None = ถาวร)"""

    parameter: str
    before: object
    value: object
    start: int
    end: int | None = None


def _change_text(row: TimelineRow) -> str:
    return f"{row.before:g} → {row.value:g}" if _numeric(row) else f"{row.before} → {row.value}"


def _numeric(row: TimelineRow) -> bool:
    return all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in (row.before, row.value)
    )


def intervention_timeline(
    rows: Sequence[TimelineRow], t_end: int, pal: Palette, row_height: int = 34
) -> go.Figure:
    """แถบเวลาของ intervention: แต่ละแถว = parameter หนึ่งตัว ช่วงที่มีผลตั้งแต่ `start` ถึง `end`
    (ถาวร = ถึงท้าย run) ข้อความบนแถบ = ค่าเดิม → ค่าใหม่"""
    t_lo = min(r.start for r in rows)
    span = max(t_end - t_lo, 1)
    fig = go.Figure()
    for i, row in enumerate(rows):
        stop = t_end if row.end is None else row.end
        scope = "permanent" if row.end is None else f"temporary, until quarter {row.end}"
        fig.add_trace(
            go.Bar(
                y=[i],
                x=[max(stop - row.start, 0)],
                base=[row.start],
                orientation="h",
                width=0.55,
                marker={"color": pal.blue, "line": {"width": 0}},
                text=[_change_text(row)],
                textposition="inside",
                insidetextanchor="start",
                textfont={"color": "#ffffff", "size": 12},
                hovertemplate=(
                    f"<b>{escape(row.parameter)}</b><br>{escape(_change_text(row))}"
                    f"<br>from quarter {row.start} · {scope}<extra></extra>"
                ),
            )
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[t_lo - 0.08 * span, t_end + 0.02 * span], showgrid=True)
    fig.update_yaxes(
        tickvals=list(range(len(rows))),
        ticktext=[parameter_label(r.parameter).split(" (")[0] for r in rows],
        autorange="reversed",
        showgrid=False,
    )
    _base_layout(fig, pal, 70 + row_height * len(rows))
    return fig.update_layout(margin={"l": 8, "r": 8, "t": 8, "b": 8}, bargap=0.25)


# ภาคของโมเดล (ตำแหน่งกึ่งกลางใน viewBox 440 × 262) และกระแสเงินหลักระหว่างภาค (Plan.md §3.2)
_SECTORS: dict[str, tuple[str, str, float, float]] = {
    "government": ("Government", "", 96, 34),
    "central_bank": ("Central bank", "", 344, 34),
    "banks": ("Banks", "", 220, 130),
    "households": ("Households", "", 96, 226),
    "firms": ("Firms", "C-firm · K-firm", 344, 226),
}
# (ภาค a, ภาค b, ป้าย, x, y, anchor ของป้าย)
_FLOWS: tuple[tuple[str, str, str, float, float, str], ...] = (
    ("government", "central_bank", "bonds", 220, 28, "middle"),
    ("central_bank", "banks", "reserves", 288, 66, "end"),
    ("government", "banks", "taxes · bonds", 176, 86, "start"),
    ("households", "banks", "deposits · dividends", 182, 174, "start"),
    ("firms", "banks", "loans", 296, 198, "end"),
    ("households", "firms", "wages ⇄ consumption", 220, 220, "middle"),
    ("households", "government", "taxes ⇄ benefits", 90, 134, "end"),
)
_NODE_W, _NODE_H = 120.0, 44.0


def _border_point(
    cx: float, cy: float, dx: float, dy: float, gap: float = 3.0
) -> tuple[float, float]:
    """จุดบนขอบสี่เหลี่ยมของภาค (ศูนย์กลาง cx, cy) ในทิศ (dx, dy) ห่างจากขอบ `gap`"""
    scale = min(
        (_NODE_W / 2 + gap) / abs(dx) if dx else np.inf,
        (_NODE_H / 2 + gap) / abs(dy) if dy else np.inf,
    )
    return cx + dx * scale, cy + dy * scale


def sector_map_svg(touched: Mapping[str, int], pal: Palette) -> str:
    """แผนภาพ 5 ภาคของโมเดลกับกระแสเงินหลัก ภาคที่ถูกแตะ (section → จำนวน parameter ที่แก้)
    ถูกไฮไลต์เป็นสีฟ้าพร้อมจำนวน และเส้นที่ต่อกับภาคนั้นเข้มขึ้น"""
    parts = [
        '<svg viewBox="0 0 440 262" width="100%" role="img" '
        'aria-label="Model sectors touched by the scenario" '
        'style="max-width:520px;color:inherit">'
    ]
    for a, b, label, lx, ly, anchor in _FLOWS:
        (_, _, ax, ay), (_, _, bx, by) = _SECTORS[a], _SECTORS[b]
        dx, dy = bx - ax, by - ay
        x1, y1 = _border_point(ax, ay, dx, dy)
        x2, y2 = _border_point(bx, by, -dx, -dy)
        active = a in touched or b in touched
        stroke = pal.blue if active else pal.gray
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{2 if active else 1.2}" opacity="{0.85 if active else 0.5}"/>'
            f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-size="12" fill="currentColor" '
            f'opacity="0.8">{escape(label)}</text>'
        )
    for section, (name, sub, cx, cy) in _SECTORS.items():
        count = touched.get(section, 0)
        stroke, fill = (pal.blue, pal.blue_wash) if count else (pal.gray, pal.gray_wash)
        note = f"{count} parameter{'s' if count != 1 else ''} changed" if count else sub
        parts.append(
            f'<rect x="{cx - _NODE_W / 2}" y="{cy - _NODE_H / 2}" width="{_NODE_W:g}" '
            f'height="{_NODE_H:g}" rx="10" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{2 if count else 1.2}"/>'
            f'<text x="{cx}" y="{cy - (2 if note else -4)}" text-anchor="middle" font-size="15" '
            f'font-weight="600" fill="currentColor">{escape(name)}</text>'
            + (
                f'<text x="{cx}" y="{cy + 14}" text-anchor="middle" font-size="11" '
                f'fill="{pal.blue if count else "currentColor"}" '
                f'opacity="{1 if count else 0.65}">{escape(note)}</text>'
                if note
                else ""
            )
        )
    parts.append("</svg>")
    return "".join(parts)
