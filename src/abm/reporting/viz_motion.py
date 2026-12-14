"""กราฟเคลื่อนไหวและกราฟโครงสร้างของ dashboard (Plan.md §7.9): เครือข่ายกระแสเงินระหว่างภาค,
phase portrait และ tornado ของ sensitivity

ต่างจากกราฟเส้นใน `viz.py` ตรงที่ตอบคำถามเชิงโครงสร้าง: เงินไหลระหว่างภาคอย่างไรและช็อกส่งผ่านไปทางไหน
(ข้อมูลจากคอลัมน์ `flow_*` ที่ `observers/flow_matrix.py` บันทึก), เศรษฐกิจเดินผ่านความสัมพันธ์ของตัวแปรหลัก
(Phillips, Beveridge, Okun) อย่างไร และ parameter ไหนทำให้ผลเปลี่ยนมากที่สุด

animation ใช้ frame ของ plotly (ทำงานฝั่ง browser ไม่ต้องรัน Python ซ้ำ) แกนและสเกลความหนาล็อกไว้ทุก frame
เพื่อให้เทียบข้ามเวลาได้ ภาคการเงินวาดเป็นเส้นประเพราะผลด้านสินเชื่อ/เสถียรภาพการเงินติดป้าย "เชื่อถือไม่ได้"
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from abm._typing import F64
from abm.accounting.flows import FLOW_LABELS, FlowType, Sector
from abm.experiments.runner import Ensemble
from abm.observers.flow_matrix import (
    FLOW_PREFIX,
    NET_LENDING_PREFIX,
    PAIRS,
    flow_column,
    net_lending_column,
)
from abm.reporting.glossary import parameter_label
from abm.reporting.viz import Palette, _base_layout, metric_label

SECTOR_TEXT: dict[Sector, str] = {
    Sector.HOUSEHOLD: "Households",
    Sector.FIRM: "Firms",
    Sector.BANK: "Banks",
    Sector.GOVERNMENT: "Government",
    Sector.CENTRAL_BANK: "Central bank",
    Sector.REST_OF_WORLD: "Rest of world",
}
# ตำแหน่งของภาคในแผนภาพ (หน่วยเท่ากันทั้งสองแกน): รัฐ/CB ด้านบน ธนาคารตรงกลาง ครัวเรือน/บริษัทด้านล่าง
SECTOR_XY: dict[Sector, tuple[float, float]] = {
    Sector.GOVERNMENT: (14.0, 84.0),
    Sector.CENTRAL_BANK: (86.0, 84.0),
    Sector.BANK: (50.0, 56.0),
    Sector.HOUSEHOLD: (14.0, 14.0),
    Sector.FIRM: (86.0, 14.0),
    Sector.REST_OF_WORLD: (50.0, -18.0),
}
FLOW_TEXT: dict[FlowType, str] = {
    FlowType.CONSUMPTION: "Consumption",
    FlowType.GOVERNMENT_PURCHASES: "Government purchases",
    FlowType.INVESTMENT: "Investment",
    FlowType.WAGES: "Wages",
    FlowType.UNEMPLOYMENT_BENEFITS: "Unemployment benefits",
    FlowType.INCOME_TAX: "Income tax",
    FlowType.PROFIT_TAX: "Profit tax",
    FlowType.DIVIDENDS: "Dividends",
    FlowType.DEPOSIT_INTEREST: "Deposit interest",
    FlowType.LOAN_INTEREST: "Loan interest",
    FlowType.BOND_INTEREST: "Bond interest",
    FlowType.RESERVE_INTEREST: "Reserve interest",
    FlowType.ADVANCE_INTEREST: "Advance interest",
    FlowType.CB_PROFIT_TRANSFER: "Central bank profit transfer",
    FlowType.CAPITAL_TRANSFER_ENTRY: "Capital of new firms",
    FlowType.CAPITAL_TRANSFER_BAILOUT: "Bank bail-out",
    FlowType.EXPORTS: "Exports",
    FlowType.IMPORTS: "Imports",
}
assert set(FLOW_TEXT) == set(FLOW_LABELS)

FlowView = str  # "baseline" | "scenario" | "difference"
VIEW_LABELS: dict[FlowView, str] = {
    "difference": "Difference (scenario − baseline)",
    "scenario": "scenario",
    "baseline": "baseline",
}
# เส้นที่ต่อกับภาคเหล่านี้วาดเป็นเส้นประ (ผลด้านการเงินติดป้าย "เชื่อถือไม่ได้": reliability.py)
_FINANCIAL_SECTORS = frozenset({Sector.BANK, Sector.CENTRAL_BANK})
_MAX_WIDTH = 16.0  # ความหนาเส้นสูงสุด (px) = flow ที่ใหญ่ที่สุดในช่วงที่แสดง
_NODE_SIZE = 74


# --------------------------------------------------------------------------------------
# ข้อมูล


def _trailing_mean(values: F64, window: int) -> F64:
    """ค่าเฉลี่ยเลื่อนย้อนหลัง `window` ไตรมาสตามแกนสุดท้าย (period แรก ๆ ใช้เท่าที่มี)

    ข้าม NaN (เช่น inflation y/y ใน 4 ไตรมาสแรก) แทนที่จะให้ NaN ลามไปทั้งเส้น: หน้าต่างที่ไม่มีค่าเลยได้ NaN"""
    if window <= 1:
        return values
    finite = np.isfinite(values)
    pad = [(0, 0)] * (values.ndim - 1) + [(1, 0)]
    total = np.cumsum(np.pad(np.where(finite, values, 0.0), pad), axis=-1)
    count = np.cumsum(np.pad(finite.astype(np.float64), pad), axis=-1)
    hi = np.arange(1, values.shape[-1] + 1)
    lo = np.maximum(hi - window, 0)
    n = count[..., hi] - count[..., lo]
    return np.divide(total[..., hi] - total[..., lo], n, out=np.full(n.shape, np.nan), where=n > 0)


def is_flow_column(column: str) -> bool:
    """คอลัมน์ของกระแสเงินราย sector (ไม่ใช่ตัวชี้วัดที่เลือกดูเดี่ยว ๆ): ซ่อนจากรายการ metric ใน dashboard"""
    return column.startswith((FLOW_PREFIX, NET_LENDING_PREFIX))


def has_flow_data(ensemble: Ensemble) -> bool:
    """ผลชุดนี้บันทึกกระแสเงินราย sector ไว้ไหม (ผลที่รันก่อนมี `flow_matrix` ไม่มี)"""
    needed = {"gdp_nominal", *(flow_column(f, p, r) for f, p, r in PAIRS)}
    needed |= {net_lending_column(s) for s in Sector}
    return needed <= set(ensemble.columns)


@dataclass(frozen=True)
class FlowData:
    """กระแสเงินระหว่างภาค เป็นสัดส่วนของ GDP รายไตรมาส (เฉลี่ยข้าม seed แล้วเฉลี่ยเลื่อน)

    `edges[e]` = (ผู้จ่าย, ผู้รับ) รวมทุก flow ของคู่ภาคนั้น `parts[e]` = ส่วนประกอบ (ป้าย, baseline, scenario)
    `quarters` = ไตรมาสเทียบ t₀ (0 = ไตรมาสแรกที่มีนโยบาย)"""

    quarters: F64
    edges: tuple[tuple[Sector, Sector], ...]
    base: F64  # (T, E)
    scen: F64
    parts: tuple[tuple[tuple[str, F64, F64], ...], ...]
    base_balance: F64  # (T, n_sectors) ดุลของภาค (รายรับ − รายจ่าย) เป็นสัดส่วนของ GDP
    scen_balance: F64


def flow_data(base: Ensemble, scen: Ensemble, t0: int, smoothing: int = 4) -> FlowData:
    """เตรียมข้อมูลของเครือข่ายกระแสเงิน (ต้องผ่าน `has_flow_data` ก่อน)

    สัดส่วนต่อ GDP คำนวณราย seed ก่อนเฉลี่ย เพื่อลบผลของ nominal growth ที่ทำให้ flow โตตามเวลา"""

    def share(ensemble: Ensemble, column: str) -> F64:
        gdp = ensemble.metric("gdp_nominal")
        raw = ensemble.metric(column)
        ratio = np.divide(raw, gdp, out=np.zeros_like(raw), where=gdp > 0)
        return _trailing_mean(ratio.mean(axis=0), smoothing)

    grouped: dict[tuple[Sector, Sector], list[tuple[str, F64, F64]]] = {}
    for flow, payer, receiver in PAIRS:
        if payer == receiver:  # การลงทุนของ firm จ่ายให้ firm ด้วยกัน: ไม่มีเส้นระหว่างภาค
            continue
        column = flow_column(flow, payer, receiver)
        grouped.setdefault((payer, receiver), []).append(
            (FLOW_TEXT[flow], share(base, column), share(scen, column))
        )
    edges, parts = [], []
    for edge, items in grouped.items():
        if all(not (np.any(b) or np.any(s)) for _, b, s in items):
            continue  # ไม่เคยมีเงินไหล (เช่น RoW ในเศรษฐกิจปิด)
        edges.append(edge)
        parts.append(tuple(i for i in items if np.any(i[1]) or np.any(i[2])))
    n = base.n_periods
    return FlowData(
        quarters=np.arange(n, dtype=np.float64) - t0,
        edges=tuple(edges),
        base=np.stack([sum(b for _, b, _ in p) for p in parts], axis=1),
        scen=np.stack([sum(s for _, _, s in p) for p in parts], axis=1),
        parts=tuple(parts),
        base_balance=np.stack([share(base, net_lending_column(s)) for s in Sector], axis=1),
        scen_balance=np.stack([share(scen, net_lending_column(s)) for s in Sector], axis=1),
    )


# --------------------------------------------------------------------------------------
# ตัวควบคุม animation


def _animation_controls(
    fig: go.Figure,
    names: Sequence[str],
    labels: Sequence[str],
    pal: Palette,
    active: int,
    frame_ms: int,
    y: float = 0.0,
) -> None:
    """ปุ่ม play/pause และ slider ที่เลื่อนไปทีละ frame (กดค้างที่ slider เพื่อหยุดดูไตรมาสที่สนใจ)"""

    def args(frame: Sequence[str] | None, duration: int) -> list[object]:
        return [
            frame,
            {
                "mode": "immediate",
                "frame": {"duration": duration, "redraw": True},
                "transition": {"duration": 0},
            },
        ]

    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": y,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 34, "r": 8},
                "showactive": False,
                "font": {"color": pal.text, "size": 12},
                "buttons": [
                    {"label": "▶ Play", "method": "animate", "args": args(None, frame_ms)},
                    {"label": "⏸ Pause", "method": "animate", "args": args([None], 0)},
                ],
            }
        ],
        sliders=[
            {
                "active": active,
                "x": 0.16,
                "len": 0.84,
                "xanchor": "left",
                "y": y,
                "yanchor": "top",
                "pad": {"t": 30, "b": 0},
                "currentvalue": {"visible": False},
                "font": {"color": pal.muted, "size": 11},
                "tickcolor": pal.grid,
                "bgcolor": pal.grid,
                "bordercolor": pal.grid,
                "steps": [
                    {"label": label, "method": "animate", "args": args([name], 0)}
                    for name, label in zip(names, labels, strict=True)
                ],
            }
        ],
    )


def _note(
    text: str, pal: Palette, *, x: float, y: float, size: int, anchor: str, color: str
) -> dict:
    return {
        "text": text,
        "xref": "paper",
        "yref": "paper",
        "x": x,
        "y": y,
        "xanchor": anchor,
        "yanchor": "top",
        "showarrow": False,
        "font": {"size": size, "color": color},
    }


def _quarter_note(q: int, pal: Palette, *, y: float = 1.0) -> dict:
    """ข้อความไตรมาสขนาดใหญ่มุมซ้ายบนของภาพ (เปลี่ยนตามทุก frame)"""
    return _note(
        f"<b>{_quarter_text(q)}</b>", pal, x=0.0, y=y, size=16, anchor="left", color=pal.text
    )


def _quarter_text(q: int) -> str:
    if q < 0:
        return f"{-q} quarters before the policy"
    return "Policy starts" if q == 0 else f"{q} quarters after the start"


# --------------------------------------------------------------------------------------
# เครือข่ายกระแสเงิน


def _edge_geometry(
    payer: Sector, receiver: Sector, n_points: int = 9, lateral: float = 2.4, margin: float = 7.5
) -> tuple[F64, F64]:
    """จุดตามเส้นจากผู้จ่ายไปผู้รับ: ถอยจากขอบวงกลมของภาค และเลื่อนไปทางขวามือของทิศการไหล
    เพื่อให้เส้นสองทิศระหว่างภาคคู่เดียวกัน (ค่าจ้าง ⇄ บริโภค) ไม่ซ้อนกัน"""
    (ax, ay), (bx, by) = SECTOR_XY[payer], SECTOR_XY[receiver]
    dx, dy = bx - ax, by - ay
    length = float(np.hypot(dx, dy))
    ux, uy = dx / length, dy / length
    nx, ny = uy, -ux  # ขวามือของทิศการไหล
    t = np.linspace(margin, length - margin, n_points)
    return ax + ux * t + nx * lateral, ay + uy * t + ny * lateral


def _edge_style(
    value: float, vmax: float, view: FlowView, pal: Palette
) -> tuple[float, str, float]:
    """(ความหนา px, สี, ขนาดหัวลูกศร) ของเส้นหนึ่งใน frame หนึ่ง: ความหนา ∝ |ขนาด flow| ที่สเกลเดียวทุก frame"""
    magnitude = abs(value)
    if vmax <= 0 or magnitude < 0.02 * vmax:
        return 0.0, pal.gray, 0.0
    width = max(1.4, _MAX_WIDTH * magnitude / vmax)
    if view == "difference":
        color = pal.blue if value > 0 else pal.red
    else:
        color = pal.blue if view == "scenario" else pal.gray
    return width, color, 8.0 + 1.2 * width


def _signed_pct(value: float, decimals: int = 2) -> str:
    return f"{100 * value:+.{decimals}f}"


def flow_network_figure(
    data: FlowData,
    view: FlowView,
    pal: Palette,
    *,
    first: int = -8,
    last: int = 60,
    step: int = 2,
    start: int | None = None,
    frame_ms: int = 350,
    height: int = 560,
) -> go.Figure:
    """เครือข่ายกระแสเงินระหว่างภาคที่เล่นตามเวลา

    `view` = "baseline" | "scenario" (ระดับ flow) | "difference" (scenario − baseline)
    ความหนาเส้น = ขนาดของ flow เป็นสัดส่วนของ GDP รายไตรมาส สเกลเดียวกันทุก frame และทุก view ของระดับ
    (baseline เทียบ scenario ตรงกัน) ส่วน "difference" ใช้สเกลของตัวเอง ฟ้า = flow มากกว่า baseline,
    แดง = น้อยกว่า
    ตัวเลขที่ภาค = ดุล (รายรับ − รายจ่ายของภาคใน TFM) เป็น % ของ GDP รายไตรมาส (ผลต่างเป็นจุดเปอร์เซ็นต์)
    """
    if view not in VIEW_LABELS:
        msg = f"view ต้องเป็นหนึ่งใน {list(VIEW_LABELS)}"
        raise ValueError(msg)
    quarters = [
        int(q)
        for q in np.arange(first, last + 1, step)
        if data.quarters[0] <= q <= data.quarters[-1]
    ]
    if not quarters:
        msg = "ไม่มีไตรมาสในช่วงที่ขอ"
        raise ValueError(msg)
    offset = int(-data.quarters[0])  # index ของไตรมาส 0 (= t₀)
    rows = np.array([offset + q for q in quarters])
    diff = data.scen - data.base
    levels = {"baseline": data.base, "scenario": data.scen, "difference": diff}
    values = levels[view]
    vmax = (
        float(np.abs(diff[rows]).max())
        if view == "difference"
        else float(max(np.abs(data.base[rows]).max(), np.abs(data.scen[rows]).max()))
    )
    show_row = {q: i for i, q in enumerate(quarters)}
    start_q = (8 if view == "difference" else 0) if start is None else start
    start_q = min(quarters, key=lambda q: abs(q - start_q))

    sectors = [s for s in Sector if s is not Sector.REST_OF_WORLD or _uses_row(data)]
    geometry = [_edge_geometry(p, r) for p, r in data.edges]

    def part_value(base_part: F64, scen_part: F64, row: int) -> float:
        if view == "difference":
            return float(scen_part[row] - base_part[row])
        return float((scen_part if view == "scenario" else base_part)[row])

    def hover(e: int, row: int, q: int) -> str:
        payer, receiver = data.edges[e]
        title = f"<b>{SECTOR_TEXT[payer]} → {SECTOR_TEXT[receiver]}</b> · {_quarter_text(q)}"
        if view == "difference":
            head = (
                f"Changes by <b>{_signed_pct(diff[row, e])} pp</b> of GDP "
                f"(baseline {100 * data.base[row, e]:.2f}% → "
                f"scenario {100 * data.scen[row, e]:.2f}%)"
            )
        else:
            head = f"Total <b>{100 * values[row, e]:.2f}%</b> of quarterly GDP"
        shown = sorted(
            ((label, part_value(b, s, row)) for label, b, s in data.parts[e]),
            key=lambda item: -abs(item[1]),
        )
        lines = [
            f"&nbsp;&nbsp;{label}: "
            + (_signed_pct(v) if view == "difference" else f"{100 * v:.2f}")
            for label, v in shown[:5]
            if abs(100 * v) >= 0.005
        ]
        note = (
            "<br><i>Passes through the financial sector: this side is unreliable</i>"
            if _is_financial(data.edges[e])
            else ""
        )
        return "<br>".join([title, head, *lines]) + note

    def edge_update(e: int, row: int, q: int) -> dict[str, object]:
        width, color, head = _edge_style(values[row, e], vmax, view, pal)
        text = hover(e, row, q)
        sizes = [0.0] * (len(geometry[e][0]) - 1) + [head]
        return {
            "line": {"width": width, "color": color},
            "marker": {"size": sizes, "color": color},
            "hovertext": [text] * len(sizes),
        }

    balance = {
        "baseline": data.base_balance,
        "scenario": data.scen_balance,
        "difference": data.scen_balance - data.base_balance,
    }[view]

    def node_update(row: int) -> dict[str, object]:
        texts, colors = [], []
        for sector in sectors:
            v = float(balance[row, sector])
            sign = _signed_pct(v) if view == "difference" else _signed_pct(v, 1)
            texts.append(f"<b>{SECTOR_TEXT[sector]}</b><br>balance {sign}")
            if view != "difference" or abs(100 * v) < 0.005:
                colors.append(pal.cell_neutral)
            else:
                colors.append(pal.blue_cell_weak if v > 0 else pal.red_cell_weak)
        return {"text": texts, "marker": {"color": colors}}

    fig = go.Figure()
    row0 = int(rows[show_row[start_q]])
    for e, (xs, ys) in enumerate(geometry):
        update = edge_update(e, row0, start_q)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                line={"dash": "dot" if _is_financial(data.edges[e]) else "solid", **update["line"]},  # type: ignore[dict-item]
                marker={
                    "symbol": "arrow",
                    "angleref": "previous",
                    **update["marker"],  # type: ignore[dict-item]
                },
                hovertext=update["hovertext"],
                hoverinfo="text",
                showlegend=False,
            )
        )
    node_x = [SECTOR_XY[s][0] for s in sectors]
    node_y = [SECTOR_XY[s][1] for s in sectors]
    first_nodes = node_update(row0)
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            textposition="middle center",
            textfont={"size": 12, "color": pal.text},
            text=first_nodes["text"],
            marker={
                "size": _NODE_SIZE,
                "line": {"width": 1.2, "color": pal.gray},
                **first_nodes["marker"],  # type: ignore[dict-item]
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )
    indices = list(range(len(geometry) + 1))
    key = (
        (
            "Blue = flow above baseline · red = below baseline · thickness ∝ size of the difference"
            if view == "difference"
            else "Thickness ∝ flow as % of quarterly GDP (same scale in every quarter)"
        )
        + "<br>Dashed = passes through the financial sector (unreliable)"
        + " · number on a sector = balance, receipts − payments"
    )

    def notes(q: int) -> list[dict]:
        return [
            _quarter_note(q, pal, y=1.17),
            _note(key, pal, x=0.0, y=1.075, size=11, anchor="left", color=pal.muted),
        ]

    frames = []
    for q in quarters:
        row = int(rows[show_row[q]])
        updates = [go.Scatter(**edge_update(e, row, q)) for e in range(len(geometry))]
        updates.append(go.Scatter(**node_update(row)))
        frames.append(
            go.Frame(name=str(q), data=updates, traces=indices, layout={"annotations": notes(q)})
        )
    fig.frames = frames

    ys = [SECTOR_XY[s][1] for s in sectors]
    fig.update_xaxes(visible=False, range=[-8, 108], showgrid=False, fixedrange=True)
    fig.update_yaxes(
        visible=False,
        range=[min(ys) - 14, max(ys) + 12],
        showgrid=False,
        scaleanchor="x",
        scaleratio=1,
        fixedrange=True,
    )
    _base_layout(fig, pal, height)
    fig.update_layout(
        margin={"l": 8, "r": 8, "t": 70, "b": 78}, hovermode="closest", annotations=notes(start_q)
    )
    names = [str(q) for q in quarters]
    labels = [str(q) if q % 8 == 0 else "" for q in quarters]
    _animation_controls(
        fig,
        names,
        labels,
        pal,
        active=quarters.index(start_q),
        frame_ms=frame_ms,
    )
    return fig


def _is_financial(edge: tuple[Sector, Sector]) -> bool:
    return bool(_FINANCIAL_SECTORS & set(edge))


def _uses_row(data: FlowData) -> bool:
    return any(Sector.REST_OF_WORLD in edge for edge in data.edges)


# --------------------------------------------------------------------------------------
# Phase portrait

# (ชื่อ, metric แกน x, metric แกน y): แต่ละคู่เป็นความสัมพันธ์ที่ใช้ตรวจ stylized facts (Plan.md §7.2)
PHASE_PLANES: dict[str, tuple[str, str]] = {
    "Phillips curve (unemployment × inflation)": ("unemployment_rate", "inflation_yoy"),
    "Beveridge curve (unemployment × job vacancies)": ("unemployment_rate", "vacancy_rate"),
    "Okun (unemployment × real GDP growth)": ("unemployment_rate", "gdp_real_growth_yoy"),
}
# metric ที่คำนวณจากคอลัมน์อื่น: ชื่อ → (คอลัมน์ต้นทาง, ป้าย)
DERIVED_METRICS: dict[str, tuple[str, str]] = {
    "gdp_real_growth_yoy": ("gdp_real", "Real GDP growth y/y"),
}
_RATE_METRICS = frozenset(
    {"unemployment_rate", "vacancy_rate", "inflation_yoy", "inflation_qoq", "gdp_real_growth_yoy"}
)


def phase_metric_label(metric: str) -> str:
    if metric in DERIVED_METRICS:
        return DERIVED_METRICS[metric][1]
    return metric_label(metric)


def phase_series(ensemble: Ensemble, metric: str) -> F64:
    """(seed × t) ของ metric ที่ใช้ใน phase portrait รวมตัวที่คำนวณต่อ (growth y/y: NaN 4 ไตรมาสแรก)"""
    if metric not in DERIVED_METRICS:
        return ensemble.metric(metric)
    level = ensemble.metric(DERIVED_METRICS[metric][0])
    growth = np.full_like(level, np.nan)
    growth[:, 4:] = level[:, 4:] / level[:, :-4] - 1.0
    return growth


def _phase_path(values: F64, lo: int, hi: int, smoothing: int, scale: float) -> F64:
    """เส้นทางเฉลี่ยข้าม seed ในช่วง [lo, hi] เฉลี่ยเลื่อน `smoothing` ไตรมาส

    ตัดช่วงก่อนเฉลี่ย (เผื่อ `smoothing − 1` ไตรมาสก่อน `lo` สำหรับหน้าต่างแรก) เพราะ metric ที่เป็น y/y
    เป็น NaN ใน 4 ไตรมาสแรก และ NaN จะลามตลอดเส้นถ้าเฉลี่ยเลื่อนทั้งช่วง"""
    warm = min(smoothing - 1, lo)
    window = values[:, lo - warm : hi + 1]
    mean = window.mean(axis=0)  # NaN ที่ตรงกันทุก seed (growth y/y ปีแรก) ยังเป็น NaN
    return _trailing_mean(mean, smoothing)[warm:] * scale


def phase_figure(
    base: Ensemble,
    scen: Ensemble,
    t0: int,
    x_metric: str,
    y_metric: str,
    pal: Palette,
    *,
    first: int = -16,
    last: int = 60,
    step: int = 2,
    smoothing: int = 4,
    animate: bool = True,
    frame_ms: int = 300,
    height: int = 460,
) -> go.Figure:
    """เส้นทางของเศรษฐกิจบนระนาบของ metric สองตัว (ค่าเฉลี่ยข้าม seed เฉลี่ยเลื่อน `smoothing` ไตรมาส)

    เส้นประเทา = baseline (ถ้าไม่มีนโยบาย) เส้นฟ้า = scenario ตั้งแต่ไตรมาสที่เริ่มนโยบาย (ก่อนหน้านั้นสอง
    เส้นเป็นเส้นเดียวกันเพราะใช้เลขสุ่มชุดเดียวกัน) แกนล็อกตามเส้นทางทั้งหมด `animate=False` ได้ภาพนิ่งทั้งเส้น"""
    lo = max(0, t0 + first)
    hi = min(base.n_periods - 1, t0 + last)
    if hi <= lo:
        msg = "ช่วงที่ขอไม่มีข้อมูล"
        raise ValueError(msg)
    scale_x = 100.0 if x_metric in _RATE_METRICS else 1.0
    scale_y = 100.0 if y_metric in _RATE_METRICS else 1.0
    path = {
        (name, axis): _phase_path(phase_series(ens, metric), lo, hi, smoothing, scale)
        for name, ens in (("baseline", base), ("scenario", scen))
        for axis, metric, scale in (("x", x_metric, scale_x), ("y", y_metric, scale_y))
    }
    quarters = np.arange(lo, hi + 1) - t0
    unit_x, unit_y = (" %" if scale_x == 100 else ""), (" %" if scale_y == 100 else "")
    names = {"x": phase_metric_label(x_metric) + unit_x, "y": phase_metric_label(y_metric) + unit_y}

    def pad(values: F64) -> tuple[float, float]:
        finite = values[np.isfinite(values)]
        low, high = float(finite.min()), float(finite.max())
        margin = 0.08 * (high - low or 1.0)
        return low - margin, high + margin

    def trail(name: str, upto: int) -> tuple[F64, F64, F64]:
        """เส้นทางถึง index `upto` (scenario เริ่มที่ไตรมาส 0) พร้อมไตรมาสสำหรับ hover"""
        start = 0 if name == "baseline" else int(-quarters[0])
        sl = slice(start, upto + 1)
        return path[name, "x"][sl], path[name, "y"][sl], quarters[sl]

    hover = (
        f"<b>%{{fullData.name}}</b> · quarter %{{customdata:+d}}<br>{names['x']}: %{{x:.2f}}"
        f"<br>{names['y']}: %{{y:.2f}}<extra></extra>"
    )
    style = {
        "baseline": {"color": pal.gray, "dash": "dot"},
        "scenario": {"color": pal.blue, "dash": "solid"},
    }
    final = len(quarters) - 1
    fig = go.Figure()
    for name in ("baseline", "scenario"):
        x, y, q = trail(name, final if not animate else int(-quarters[0]))
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                customdata=q,
                mode="lines",
                name="baseline" if name == "baseline" else "scenario",
                line={"width": 2.2, **style[name]},
                hovertemplate=hover,
            )
        )
    for name in ("baseline", "scenario"):
        x, y, q = trail(name, final if not animate else int(-quarters[0]))
        fig.add_trace(
            go.Scatter(
                x=x[-1:],
                y=y[-1:],
                customdata=q[-1:],
                mode="markers",
                name=name,
                showlegend=False,
                marker={
                    "size": 11,
                    "color": style[name]["color"],
                    "line": {"width": 2, "color": pal.text},
                },
                hovertemplate=hover,
            )
        )
    origin = int(-quarters[0])
    fig.add_trace(
        go.Scatter(
            x=[path["scenario", "x"][origin]],
            y=[path["scenario", "y"][origin]],
            mode="markers+text",
            text=["Policy starts"],
            textposition="top center",
            textfont={"size": 11, "color": pal.muted},
            marker={"symbol": "diamond", "size": 9, "color": pal.muted},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    if animate:
        shown = [q for q in range(first, last + 1, step) if quarters[0] <= q <= quarters[-1]]
        frames = []
        for q in shown:
            k = int(q - quarters[0])
            updates = []
            for name in ("baseline", "scenario"):
                x, y, qs = trail(name, k)
                updates.append(go.Scatter(x=x, y=y, customdata=qs))
            for name in ("baseline", "scenario"):
                x, y, qs = trail(name, k)
                updates.append(go.Scatter(x=x[-1:], y=y[-1:], customdata=qs[-1:]))
            frames.append(
                go.Frame(
                    name=str(q),
                    data=updates,
                    traces=[0, 1, 2, 3],
                    layout={"annotations": [_quarter_note(q, pal, y=1.15)]},
                )
            )
        fig.frames = frames
    fig.update_xaxes(range=pad(np.concatenate([path["baseline", "x"], path["scenario", "x"]])))
    fig.update_yaxes(range=pad(np.concatenate([path["baseline", "y"], path["scenario", "y"]])))
    fig.update_xaxes(title={"text": names["x"], "font": {"size": 12}})
    fig.update_yaxes(title={"text": names["y"], "font": {"size": 12}})
    _base_layout(fig, pal, height)
    fig.update_layout(
        showlegend=True,
        legend={"orientation": "h", "y": 1.08, "x": 1.0, "xanchor": "right", "font": {"size": 12}},
        margin={"l": 8, "r": 8, "t": 52 if animate else 36, "b": 118 if animate else 8},
    )
    if animate:
        start_q = 0 if 0 in shown else shown[0]
        fig.update_layout(annotations=[_quarter_note(start_q, pal, y=1.15)])
        labels = [str(q) if q % 8 == 0 else "" for q in shown]
        _animation_controls(
            fig,
            [str(q) for q in shown],
            labels,
            pal,
            active=shown.index(0) if 0 in shown else 0,
            frame_ms=frame_ms,
            y=-0.2,
        )
    return fig


# --------------------------------------------------------------------------------------
# Tornado ของ sensitivity

_AGGREGATE_TEXT = {"mean": "Mean of", "median": "Median of", "moment": "moment"}


def sensitivity_kind(indices: pd.DataFrame) -> str | None:
    """ "morris" (มี μ*) | "sobol" (มี S1/ST) | None ถ้าไม่ใช่ตารางดัชนีที่รู้จัก"""
    if {"parameter", "output", "mu_star", "mu_star_conf", "mu"} <= set(indices.columns):
        return "morris"
    if {"parameter", "output", "S1", "ST"} <= set(indices.columns):
        return "sobol"
    return None


def output_label(output: str) -> str:
    """ "mean:unemployment_rate" → "Mean of Unemployment rate" """
    kind, _, name = output.partition(":")
    if kind in _AGGREGATE_TEXT and name:
        return f"{_AGGREGATE_TEXT[kind]} {metric_label(name)}"
    return output


def tornado_figure(
    indices: pd.DataFrame, output: str, pal: Palette, *, top: int = 12, row_height: int = 30
) -> go.Figure | None:
    """parameter ที่กระทบ `output` มากที่สุด เรียงจากมากไปน้อย (None ถ้าไม่มีข้อมูลของ output นั้น)

    Morris: แท่ง = μ* (ผลเฉลี่ยแบบสัมบูรณ์เมื่อ parameter เปลี่ยน) พร้อมแถบความไม่แน่นอน ฟ้า = เพิ่ม parameter
    แล้ว output เพิ่ม (μ > 0) แดง = ลดลง ตัวอักษร ↑/↓ บอกทิศด้วยเพื่อไม่พึ่งสีอย่างเดียว
    Sobol: แท่ง = ผลรวม (ST) พร้อมจุด S1 (ผลของ parameter เดี่ยว ๆ) ส่วนต่าง ST − S1 = ปฏิสัมพันธ์"""
    kind = sensitivity_kind(indices)
    if kind is None:
        return None
    frame = indices[indices["output"] == output]
    if frame.empty:
        return None
    if kind == "morris":
        frame = frame.sort_values("mu_star", ascending=False).head(top)
        score, conf = frame["mu_star"].to_numpy(), frame["mu_star_conf"].to_numpy()
        arrows = np.where(frame["mu"].to_numpy() >= 0, "↑", "↓")
        colors = [pal.blue if m >= 0 else pal.red for m in frame["mu"]]
        hover = [
            f"<b>{parameter_label(p)}</b><br>μ* = {s:.4g} ± {c:.2g}<br>"
            + (
                "raising the parameter raises the output"
                if a == "↑"
                else "raising it lowers the output"
            )
            for p, s, c, a in zip(frame["parameter"], score, conf, arrows, strict=True)
        ]
        text = [f"{a} {s:.3g}" for a, s in zip(arrows, score, strict=True)]
        axis_title = "μ* (mean absolute effect of changing the parameter)"
    else:
        frame = frame.sort_values("ST", ascending=False).head(top)
        score = frame["ST"].to_numpy()
        conf = frame["ST_conf"].to_numpy() if "ST_conf" in frame else np.zeros_like(score)
        colors = [pal.gray] * len(frame)
        hover = [
            f"<b>{parameter_label(p)}</b><br>ST = {s:.3f} · S1 = {s1:.3f}"
            for p, s, s1 in zip(frame["parameter"], score, frame["S1"], strict=True)
        ]
        text = [f"{s:.2f}" for s in score]
        axis_title = "ST (total effect of the parameter on output variance)"
    # ตัวเลขและทิศ (↑/↓) อยู่ในป้ายแกน: ข้อความบนแท่งโดนเส้นความไม่แน่นอนทับ
    labels = [
        f"{parameter_label(p).split(' (')[0]}  {t}"
        for p, t in zip(frame["parameter"], text, strict=True)
    ]
    fig = go.Figure(
        go.Bar(
            x=score,
            y=labels,
            orientation="h",
            marker={"color": colors},
            error_x={"type": "data", "array": conf, "color": pal.muted, "thickness": 1.2},
            hovertext=hover,
            hoverinfo="text",
        )
    )
    if kind == "sobol":
        fig.add_trace(
            go.Scatter(
                x=frame["S1"],
                y=labels,
                mode="markers",
                marker={"color": pal.blue, "size": 9, "symbol": "diamond"},
                hoverinfo="skip",
                name="S1",
            )
        )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title={"text": axis_title, "font": {"size": 12}}, rangemode="tozero")
    _base_layout(fig, pal, 80 + row_height * len(frame))
    return fig.update_layout(margin={"l": 8, "r": 8, "t": 8, "b": 8}, bargap=0.3)
