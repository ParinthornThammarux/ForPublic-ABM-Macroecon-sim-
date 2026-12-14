"""รายงานเปรียบเทียบ scenario กับ baseline เป็น Markdown (Plan.md §7.1, §7.5)"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from abm.experiments.compare import Comparison, Mode, Multiplier
from abm.experiments.runner import Ensemble

# metric มาตรฐานของ §7.1 ที่ตัวแปรระดับใช้ % ส่วน rate/สัดส่วนใช้ผลต่างตรง
STANDARD_METRICS: dict[str, tuple[Mode, str]] = {
    "gdp_real": ("percent", "GDP จริง"),
    "consumption_real": ("percent", "consumption จริง"),
    "investment_real": ("percent", "investment จริง"),
    "unemployment_rate": ("diff", "อัตราว่างงาน"),
    "inflation_yoy": ("diff", "inflation y/y"),
    "real_wage": ("percent", "ค่าจ้างจริง"),
    "loans_to_gdp": ("diff", "สินเชื่อ/GDP"),
    "government_debt_to_gdp": ("diff", "หนี้สาธารณะ/GDP"),
    "government_deficit_to_gdp": ("diff", "ดุลงบประมาณ/GDP"),
    "firm_failure_rate": ("diff", "อัตราล้มละลายของ firm"),
    "bank_capital_ratio_min": ("diff", "capital ratio ต่ำสุดของ bank"),
    "income_gini": ("diff", "Gini รายได้"),
}
# metric ที่เพิ่มเมื่อเปิด RoW (Phase 6: Plan.md §5.8) เศรษฐกิจปิดไม่มีความหมาย (ทุกค่าเป็น 0)
OPEN_ECONOMY_METRICS: dict[str, tuple[Mode, str]] = {
    "cpi": ("percent", "CPI (รวมสินค้านำเข้า)"),
    "exports_real": ("percent", "ส่งออกจริง"),
    "imports_real": ("percent", "นำเข้าจริง"),
    "trade_balance_to_gdp": ("diff", "ดุลการค้า/GDP"),
    "real_exchange_rate": ("percent", "อัตราแลกเปลี่ยนที่แท้จริง (q)"),
    "import_share": ("diff", "สัดส่วนนำเข้าในการบริโภค"),
}
WINDOWS = ((0, 4), (4, 12), (12, 40))  # ไตรมาสหลัง t₀ [เริ่ม, จบ)


def _significant(c: Comparison, lo: int, hi: int) -> bool:
    """CI ของ Δ̄ เฉลี่ยในช่วงไม่คร่อม 0 ทั้งช่วง (ทุกไตรมาสในช่วงมีเครื่องหมายเดียวกันและ CI ไม่คร่อม 0)"""
    sl = slice(c.t0 + lo, c.t0 + hi)
    return bool(np.all(c.lower[sl] > 0) or np.all(c.upper[sl] < 0))


def clip_windows(windows: Sequence[tuple[int, int]], horizon: int) -> list[tuple[int, int]]:
    """ตัดช่วงให้อยู่ในความยาวหลัง t₀ และทิ้งช่วงที่เริ่มเกินความยาว"""
    return [(lo, min(hi, horizon)) for lo, hi in windows if lo < horizon]


def window_table(
    comparisons: Mapping[str, Comparison],
    windows: Sequence[tuple[int, int]] = WINDOWS,
) -> pd.DataFrame:
    """ตารางผลต่อช่วงหลัง t₀: แถว = metric, คอลัมน์ `Qlo–Qhi` (ค่า Δ̄) และ `Qlo–Qhi significant`

    ตัวเลขชุดเดียวกับตารางใน report.md และ dashboard (Plan.md §7.6)"""
    t0 = next(iter(comparisons.values())).t0
    horizon = next(iter(comparisons.values())).mean.size - t0
    rows = []
    for metric, c in comparisons.items():
        row: dict[str, object] = {"metric": metric, "unit": "%" if c.mode == "percent" else "Δ"}
        for lo, hi in clip_windows(windows, horizon):
            row[f"Q{lo}–{hi - 1}"] = c.window_mean(lo, hi)
            row[f"Q{lo}–{hi - 1} significant"] = _significant(c, lo, hi)
        rows.append(row)
    return pd.DataFrame(rows)


def render_comparison_report(
    name: str,
    baseline: Ensemble,
    scenario: Ensemble,
    comparisons: Mapping[str, Comparison],
    labels: Mapping[str, str] | None = None,
    windows: Sequence[tuple[int, int]] = WINDOWS,
    multiplier: Multiplier | None = None,
    wall_seconds: float | None = None,
) -> str:
    """ตารางค่าเฉลี่ยของ Δ̄ ต่อช่วงหลัง t₀ (✱ = CI 95% ไม่คร่อม 0 ทุกไตรมาสในช่วง)"""
    labels = labels or {}
    t0 = next(iter(comparisons.values())).t0
    runs = baseline.n_seeds + scenario.n_seeds
    lines = [
        f"# Experiment: {name}",
        "",
        f"- baseline และ scenario ใช้ seed ชุดเดียวกัน {baseline.n_seeds} seed "
        f"({baseline.seeds[0]}–{baseline.seeds[-1]}) ไตรมาสที่ intervention เริ่ม t₀ = {t0} "
        f"จาก {baseline.n_periods} ไตรมาส",
        f"- ก่อน t₀ สองรันเหมือนกันทุกตัวเลข: max |Δ| = "
        f"{max(c.pre_t0_max_abs for c in comparisons.values()):.1e}",
    ]
    if baseline.elapsed_seconds and scenario.elapsed_seconds:
        mean = float(np.mean(baseline.elapsed_seconds + scenario.elapsed_seconds))
        wall = f", เวลารวม {wall_seconds / 60:.1f} นาที" if wall_seconds else ""
        lines.append(f"- {runs} runs เฉลี่ย {mean:.1f} วินาทีต่อ run{wall}")
    horizon = baseline.n_periods - t0
    windows = clip_windows(windows, horizon)
    header = " | ".join(f"Q{lo}–{hi - 1}" for lo, hi in windows)
    lines += [
        "",
        "ค่าเฉลี่ยของ Δ = scenario − baseline ในช่วงหลัง t₀ (% สำหรับตัวแปรระดับ, ผลต่างตรงสำหรับ"
        " rate และสัดส่วน) ✱ = CI 95% ไม่คร่อม 0 ทุกไตรมาสในช่วง",
        "",
        f"| metric | หน่วย | {header} |",
        "|---|---|" + "---|" * len(windows),
    ]
    for metric, c in comparisons.items():
        cells = []
        for lo, hi in windows:
            mark = "✱" if _significant(c, lo, hi) else ""
            cells.append(f"{c.window_mean(lo, hi):+.4f}{mark}")
        unit = "%" if c.mode == "percent" else "Δ"
        lines.append(f"| {labels.get(metric, metric)} | {unit} | " + " | ".join(cells) + " |")
    if multiplier is not None:
        lines += [
            "",
            f"## ตัวคูณสะสม M(h) = ΣΔ{multiplier.y} / ΣΔ{multiplier.x}",
            "",
            "| h (ไตรมาส) | M(h) | CI 95% (bootstrap) |",
            "|---|---|---|",
        ]
        for h in (1, 4, 8, 12, 20):
            if h <= multiplier.value.size:
                i = h - 1
                lines.append(
                    f"| {h} | {multiplier.value[i]:.3f} | "
                    f"[{multiplier.lower[i]:.3f}, {multiplier.upper[i]:.3f}] |"
                )
    return "\n".join(lines) + "\n"
