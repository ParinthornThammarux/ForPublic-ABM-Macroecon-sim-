"""ทักษะ/ค่าจ้างต่างกันรายคน (Plan.md §5.18.6): ความเหลื่อมล้ำที่เกิดและผลข้างเคียงต่อวัฏจักร

    uv run python analysis/validation/skill_inequality.py --seeds 25 --jobs 8

เกณฑ์อ่านผลที่ตั้งก่อนรัน (Plan.md §5.18.6): (ก) SFC ผ่านทุกไตรมาสทุก seed (SFC พัง = EngineError)
(ข) ว่างงานเฉลี่ยขยับไม่เกิน 1.5 จุดจากฐาน และ stylized facts ยัง 10/10 (รันแยกด้วย stylized_facts.py)
(ค) "ความต่างปรากฏ" เมื่อ income Gini และ wealth Gini มัธยฐานข้ามไตรมาส 200+ ≥ 0.25
ค่าอ้างอิงที่ดูประกอบ: Gini รายได้ก่อนภาษีสหรัฐฯ 0.485 (Census, 2023) ไม่ใช่เป้าของการ calibrate
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import run

from abm.config import load_config

VARIANTS = (
    ("ฐาน (calibrated_no_subagents)", Path("configs/variants/calibrated_no_subagents.toml")),
    ("ทักษะ σ_k = 0.30", Path("configs/variants/sub_agents/household_skill_030.toml")),
    ("ทักษะ σ_k = 0.62", Path("configs/variants/sub_agents/household_skill.toml")),
)
FROM = 200
MAX_U_SHIFT = 0.015
GINI_FLOOR = 0.25


def seed_median(ensemble: object, name: str) -> np.ndarray:
    """มัธยฐานข้ามไตรมาส FROM+ ของแต่ละ seed"""
    return np.nanmedian(ensemble.metric(name)[:, FROM:], axis=1)


def show(label: str, values: np.ndarray, digits: int = 3) -> str:
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return f"{label} {values.mean():.{digits}f} ± {half:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    base_u = None
    for label, path in VARIANTS:
        ensemble = run(load_config(path), args.seeds, args.jobs)
        u = ensemble.metric("unemployment_rate")[:, FROM:].mean(axis=1)
        base_u = u.mean() if base_u is None else base_u
        print(f"\n== {label}  ({args.seeds} seed × 600 ไตรมาส: รันครบ = SFC ผ่าน)")
        print("  " + show("ว่างงานเฉลี่ย", u, 4), f"(ต่างจากฐาน {100 * (u.mean() - base_u):+.2f} จุด)")
        income, wealth = seed_median(ensemble, "income_gini"), seed_median(ensemble, "wealth_gini")
        print("  " + show("Gini รายได้", income), "|", show("Gini wealth (เงินฝาก)", wealth))
        print(
            f"  เกณฑ์ (ข) ขยับ ≤ 1.5 จุด: {abs(u.mean() - base_u) <= MAX_U_SHIFT} | "
            f"เกณฑ์ (ค) Gini ทั้งสอง ≥ {GINI_FLOOR}: "
            f"{income.mean() >= GINI_FLOOR and wealth.mean() >= GINI_FLOOR}"
        )
        for name in (
            "income_share_top10",
            "income_share_bottom50",
            "unemployment_rate_low_skill",
            "unemployment_rate_high_skill",
        ):
            if name in ensemble.columns:
                print("  " + show(name, seed_median(ensemble, name)))
        gdp = np.log(ensemble.metric("gdp_real")[:, FROM:]).std(axis=1, ddof=1)
        print("  " + show("σ(log GDP จริง) ภายใน run", gdp, 4))


if __name__ == "__main__":
    main()
