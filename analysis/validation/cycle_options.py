"""ทดสอบตัวเลือกที่ปิดไว้ (สินเชื่อครัวเรือน, กลุ่มเจ้าของหุ้น) กับความผันผวนเกินของวัฏจักรรวม

    uv run python analysis/validation/cycle_options.py --seeds 12 --jobs 8

ไม่แก้โค้ดโมเดล เปิดตัวเลือกที่มีอยู่ด้วย config เท่านั้น ผลเป็น **การสำรวจ** ไม่ใช่ calibrate
กฎอ่านผลที่ตั้งก่อนรัน (Plan.md §10.3 ขั้น 2) ตัวเลือกหนึ่งถือว่า
- "ช่วยได้": σ(GDP) ≤ 0.75 เท่าของฐาน ว่างงานเฉลี่ยขยับไม่เกิน 1.5 จุด และ (ความแปรปรวนของ cycle
  GDP ที่คาบ > 32 ไตรมาสเพิ่มถึง 10% หรือบริโภคอธิบาย Var(GDP) ≥ 30%)
- "ขยับถูกทิศบางส่วน": ได้เพียงข้อใดข้อหนึ่งของข้างบนโดยว่างงานเฉลี่ยขยับไม่เกิน 1.5 จุด
- นอกนั้น "ไม่ช่วย"; ถ้ารันไม่ได้ (SFC พัง, เศรษฐกิจล่ม) รายงานตามจริง
ผลข้างเคียงที่ต้องรายงานเสมอ: สินเชื่อ/GDP, CR มัธยฐาน, ว่างงานเฉลี่ย (ไม่ใช่เกณฑ์ผ่านแต่ผู้อ่านต้องเห็น)
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import WINDOW, WINDOW_STARTS, run
from cycle_sources import band_shares, level_cycle, model_windows, trial_stats

from abm.config import ModelConfig, load_config

MAX_SIGMA_RATIO = 0.75
MAX_U_SHIFT = 0.015
MIN_LOW_BAND = 0.10
MIN_CONSUMPTION_SHARE = 0.30


def variants() -> list[tuple[str, dict]]:
    return [
        ("ฐาน", {}),
        ("สินเชื่อครัวเรือน (ค่าเริ่มต้น)", {"household_credit": {"enabled": True}}),
        (
            "สินเชื่อครัวเรือน + DSTI 0.10",
            {"household_credit": {"enabled": True, "max_service_to_income": 0.10}},
        ),
        ("กลุ่มเจ้าของ 10% (ratio 1.0)", {"households": {"owner_fraction": 0.10}}),
        (
            "กลุ่มเจ้าของ 10% (ratio 0.75)",
            {"households": {"owner_fraction": 0.10, "owner_mpc_ratio": 0.75}},
        ),
    ]


def shares(ensemble: object) -> tuple[float, float]:
    """(ส่วนความแปรปรวนของ cycle log GDP ที่คาบ > 32 ไตรมาส, ส่วนของ Var(Y) ที่มาจากบริโภค)"""
    low = float(np.mean([band_shares(c)[2] for c in model_windows(ensemble, "gdp_real", log=True)]))
    cons = []
    for g, c in zip(ensemble.metric("gdp_real"), ensemble.metric("consumption_real"), strict=True):
        for start in WINDOW_STARTS:
            sl = slice(start, start + WINDOW)
            yw, cw = level_cycle(g[sl]), level_cycle(c[sl])
            cons.append(np.cov(yw, cw)[0, 1] / np.var(yw, ddof=1))
    return low, float(np.median(cons))


def verdict(stats: tuple, base: tuple, low: float, cons: float) -> str:
    if abs(stats[3] - base[3]) > MAX_U_SHIFT:
        return "เทียบไม่ได้ (ระดับเปลี่ยน)"
    sigma_ok = stats[0] <= MAX_SIGMA_RATIO * base[0]
    shape_ok = low >= MIN_LOW_BAND or cons >= MIN_CONSUMPTION_SHARE
    if sigma_ok and shape_ok:
        return "ช่วยได้"
    return "ขยับถูกทิศบางส่วน" if (sigma_ok or shape_ok) else "ไม่ช่วย"


def side_effects(ensemble: object) -> tuple[float, float]:
    loans = ensemble.metric("loans")[:, 300:]
    gdp = ensemble.metric("gdp_nominal")[:, 300:]
    return float(np.nanmedian(loans / gdp)), float(
        np.nanmedian(ensemble.metric("bank_capital_ratio_median")[:, 300:])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    base_cfg: ModelConfig = load_config(args.config)
    print(
        "| ตัวเลือก | σ(GDP) | σ(ลงทุน) | σ(ว่างงาน) | ว่างงานเฉลี่ย | var GDP คาบ>32q | "
        "บริโภค/Var(Y) | สินเชื่อ/GDP | CR | สรุปตามกฎ |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    base_stats: tuple | None = None
    for label, overrides in variants():
        try:
            ensemble = run(base_cfg, args.seeds, args.jobs, **overrides)
            stats = trial_stats(ensemble)
            low, cons = shares(ensemble)
            credit, cr = side_effects(ensemble)
        except Exception as error:  # noqa: BLE001  รายงานตามจริง ไม่ปิดบัง
            print(f"| {label} | รันไม่ได้: {str(error)[:70]} | | | | | | | | |", flush=True)
            continue
        base_stats = base_stats or stats
        v = "-" if label == "ฐาน" else verdict(stats, base_stats, low, cons)
        print(
            f"| {label} | {stats[0]:.4f} | {stats[1]:.4f} | {stats[2]:.4f} | {stats[3]:.3f} "
            f"| {low:.0%} | {cons:.0%} | {credit:.2f} | {cr:.3f} | {v} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
