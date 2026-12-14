"""ผลของ sub-agent ของ household, firm, bank (Plan.md §5.18) ต่อวัฏจักรรวมและฝั่งการเงิน

    uv run python analysis/validation/sub_agent_options.py --seeds 12 --jobs 8

ไม่แก้โค้ดโมเดล: เปิดตัวเลือกด้วย config เท่านั้น (`configs/variants/sub_agents/*.toml`)
ผลเป็น **การสำรวจ** ค่าของ parameter ใหม่ทุกตัวเป็นค่าทดสอบความไว ไม่ได้ calibrate

กฎอ่านผลที่ตั้งก่อนรัน (Plan.md §5.18 ท้ายหัวข้อ) เทียบกับฐานด้วย seed ชุดเดียวกัน:
- "บัญชีสมดุลและไม่ล่ม": รันครบ 600 ไตรมาสทุก seed (SFC พัง = EngineError รายงานตามจริง)
- "ระดับเทียบได้": ว่างงานเฉลี่ยขยับไม่เกิน 1.5 จุดจากฐาน ถ้าเกิน = เทียบ σ ไม่ได้ (เหมือน cycle_options.py)
- "ขยับเข้าหาค่าจริง" ของ moment หนึ่ง = ค่าของ variant ใกล้ค่าจริงกว่าฐาน และระยะที่ใกล้ขึ้นมากกว่า
  ความคลาดเคลื่อนมาตรฐานของค่าเฉลี่ยข้าม seed ของฐาน (ไม่ใช่เมื่อเลขเปลี่ยนนิดเดียว)
ค่าจริง (สหรัฐฯ 1985–2019: configs/validation/united_states.toml, docs/validation/out_of_sample.md):
σ(GDP) = 0.0101, σ(ว่างงาน) = 0.0066 (จุดเป็นสัดส่วน) ส่วนที่เหลือพิมพ์ให้ดูโดยไม่ตัดสิน
ผลข้างเคียงที่ต้องรายงานเสมอ: สินเชื่อ/GDP, CR มัธยฐาน, firm ล้มต่อปี, leverage เฉลี่ยของ firm
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import WINDOW_STARTS, run
from cycle_options import shares, side_effects
from cycle_sources import model_windows, trial_stats

from abm.config import ModelConfig, load_config

REAL_SIGMA_GDP = 0.0101
REAL_SIGMA_UNEMPLOYMENT = 0.0066
MAX_U_SHIFT = 0.015
VARIANTS = (
    ("ฐาน (calibrated.toml)", Path("configs/calibrated.toml")),
    ("firm: ราคา Calvo θ_p=0.3", Path("configs/variants/sub_agents/firm_calvo_price.toml")),
    (
        "firm: ราคา θ_p=0.3 + ค่าจ้าง θ_w=0.18",
        Path("configs/variants/sub_agents/firm_calvo_both.toml"),
    ),
    ("firm: productivity σ_a=0.2", Path("configs/variants/sub_agents/firm_productivity.toml")),
    ("household: อัตราออม σ_s=0.5", Path("configs/variants/sub_agents/household_saving.toml")),
    ("bank: ขนาด σ_b=0.5", Path("configs/variants/sub_agents/bank_size.toml")),
    ("bank: ส่วนต่าง σ_μ=0.5%/ปี", Path("configs/variants/sub_agents/bank_spread.toml")),
    ("firm: หนี้/เงินฝากเริ่มต้น σ_L=σ_D=0.15", Path("configs/variants/sub_agents/firm_finance.toml")),
    ("ทุก sub-agent พร้อมกัน", Path("configs/variants/sub_agents/all.toml")),
)


def failures_per_year(ensemble: object) -> float:
    return float(np.nanmean(ensemble.metric("firm_failures")[:, 300:]) * 4)


def firm_leverage(ensemble: object) -> float:
    return float(np.nanmean(ensemble.metric("firm_leverage_mean")[:, 300:]))


def per_seed_sigma(ensemble: object) -> np.ndarray:
    """σ(GDP) ของแต่ละ seed (เฉลี่ยสองหน้าต่าง) ใช้ทำช่วงความเชื่อมั่นข้าม seed"""
    cycles = model_windows(ensemble, "gdp_real", log=True)
    sigma = np.array([np.std(c, ddof=1) for c in cycles])
    return sigma.reshape(-1, len(WINDOW_STARTS)).mean(axis=1)


def seed_ci(ensemble: object) -> str:
    """ค่าเฉลี่ย ± 1.96 SE ของ σ(GDP) ต่อ seed: เพิ่มหลังเห็นว่าเกณฑ์ที่ตั้งไว้ก่อนรันผ่านเฉียด (post hoc)"""
    sigma = per_seed_sigma(ensemble)
    return f"{sigma.mean():.4f} ± {1.96 * sigma.std(ddof=1) / np.sqrt(len(sigma)):.4f}"


def moved_toward(real: float, base: float, value: float, standard_error: float) -> bool:
    return abs(base - real) - abs(value - real) > standard_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--only", default="", help="รันเฉพาะแถวที่ชื่อมีข้อความนี้ (ฐานรันเสมอ)")
    args = parser.parse_args()
    print(
        "| ตัวเลือก | σ(GDP) | σ(ลงทุน) | σ(ว่างงาน) | ว่างงานเฉลี่ย | var GDP คาบ>32q | "
        "บริโภค/Var(Y) | สินเชื่อ/GDP | CR | firm ล้ม/ปี | firm leverage | σ(GDP) ขยับเข้าหาจริง? "
        "| σ(GDP) ต่อ seed ± CI95 (เพิ่มภายหลัง) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    base_stats: tuple | None = None
    for label, path in VARIANTS:
        if args.only and label != VARIANTS[0][0] and args.only not in label:
            continue
        config: ModelConfig = load_config(path)
        try:
            ensemble = run(config, args.seeds, args.jobs)
            stats = trial_stats(ensemble)
            low, cons = shares(ensemble)
            credit, cr = side_effects(ensemble)
        except Exception as error:  # noqa: BLE001  รายงานตามจริง ไม่ปิดบัง
            print(f"| {label} | รันไม่ได้: {str(error)[:90]} | | | | | | | | | | | |", flush=True)
            continue
        verdict = "-"
        if base_stats is None:
            base_stats = stats
        elif abs(stats[3] - base_stats[3]) > MAX_U_SHIFT:
            verdict = "เทียบไม่ได้ (ระดับว่างงานเปลี่ยน)"
        else:
            standard_error = float(base_stats[0]) / np.sqrt(args.seeds)
            moved = moved_toward(REAL_SIGMA_GDP, base_stats[0], stats[0], standard_error)
            verdict = "ใช่" if moved else "ไม่"
        print(
            f"| {label} | {stats[0]:.4f} | {stats[1]:.4f} | {stats[2]:.4f} | {stats[3]:.3f} "
            f"| {low:.0%} | {cons:.0%} | {credit:.2f} | {cr:.3f} "
            f"| {failures_per_year(ensemble):.2f} "
            f"| {firm_leverage(ensemble):.3f} | {verdict} | {seed_ci(ensemble)} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
