"""ปิดความต่างของ sub-agent ทีละตัว แล้วดูว่า firm ล้มเริ่มสัมพันธ์กับวัฏจักรเมื่อไร (งานข้อ 2)

    uv run python analysis/validation/failure_ablation.py --seeds 24 --jobs 10

ที่มา: ฐานปัจจุบันมี firm ล้ม ≈ 1.2% ต่อ firm-ไตรมาสแต่ไม่สัมพันธ์กับวัฏจักร (docs/validation/out_of_sample.md)
ฐานก่อนเปิด sub-agent ล้มสัมพันธ์ (GDP แย่สุด/ดีสุด 25% = 3.2 เท่า) จึงสงสัยว่าความต่างของ firm สร้างการล้ม
ที่ไม่เกี่ยวกับวัฏจักร สคริปต์นี้เปลี่ยน config ทีละตัวจาก `--config` (ไม่แก้โมเดล ไม่ใช่การ calibrate)
และรายงานทุกตัวที่ลอง: ตัวชี้วัดเดียวกับ `baseline_recheck.py` (อัตราล้ม, อัตราส่วนล้มเมื่อ cycle ต่ำสุด/สูงสุด 25%
ของ GDP และของ final sales, corr ที่ lag 0) + ว่างงานเฉลี่ยและ σ(GDP) เพื่อดูว่าระดับเศรษฐกิจเปลี่ยนไปไหม
(เทียบข้ามตัวเลือกได้เมื่อระดับใกล้กัน)
"""

import argparse
from pathlib import Path

import numpy as np
from baseline_recheck import final_sales_real, quartile_failure_rates
from credit_volatility import run

from abm.config import load_config
from abm.observers.moments import hp_filter

VARIANTS: dict[str, dict[str, dict[str, float | bool]]] = {
    "ฐานปัจจุบัน": {},
    "productivity เท่ากัน (σ_a = 0)": {"firms": {"productivity_dispersion": 0.0}},
    "productivity σ_a = 0.05": {"firms": {"productivity_dispersion": 0.05}},
    "productivity σ_a = 0.10": {"firms": {"productivity_dispersion": 0.10}},
    "productivity σ_a = 0.15": {"firms": {"productivity_dispersion": 0.15}},
    "ราคาปรับทุกไตรมาส (θ_p = 1)": {"firms": {"price_adjust_probability": 1.0}},
    "ค่าจ้างปรับทุกไตรมาส (θ_w = 1)": {"firms": {"wage_adjust_probability": 1.0}},
    "ราคาและค่าจ้างปรับทุกไตรมาส": {
        "firms": {"price_adjust_probability": 1.0, "wage_adjust_probability": 1.0}
    },
    "ทักษะครัวเรือนเท่ากัน (σ_k = 0)": {"households": {"skill_dispersion": 0.0}},
    "firm เหมือนกันหมด (σ_a = 0, θ_p = θ_w = 1)": {
        "firms": {
            "productivity_dispersion": 0.0,
            "price_adjust_probability": 1.0,
            "wage_adjust_probability": 1.0,
        }
    },
}


def measure(ensemble: object, n_firms: int) -> dict[str, float]:
    sl = slice(300, 600)
    failures = ensemble.metric("firm_failures")[:, sl]
    gdp = np.array([hp_filter(np.log(g))[1] for g in ensemble.metric("gdp_real")[:, sl]])
    final = np.array(
        [hp_filter(np.log(final_sales_real(ensemble, i)[sl]))[1] for i in range(failures.shape[0])]
    )
    corr0 = [np.corrcoef(f, c)[0, 1] for f, c in zip(failures, gdp, strict=True) if f.std() > 0]
    worst_g, best_g = quartile_failure_rates(failures, gdp)
    worst_f, best_f = quartile_failure_rates(failures, final)
    return {
        "rate": failures.mean() / n_firms,
        "ratio_gdp": worst_g / best_g,
        "ratio_final": worst_f / best_f,
        "corr0": float(np.mean(corr0)),
        "unemployment": float(np.nanmean(ensemble.metric("unemployment_rate")[:, sl])),
        "sigma_gdp": float(np.median(np.std(gdp, axis=1, ddof=1))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    base = load_config(args.config)
    n_firms = base.population.n_cfirms + base.population.n_kfirms
    print(f"config: {args.config}  seeds: {args.seeds}")
    print(
        "ตัวเลือก | ล้ม/firm-ไตรมาส | ล้มต่ำสุด÷สูงสุด 25% (GDP / final sales) | corr(ล้ม, GDP) lag 0 "
        "| ว่างงาน | σ(GDP cycle)"
    )
    for name, overrides in VARIANTS.items():
        m = measure(run(base, args.seeds, args.jobs, **overrides), n_firms)
        print(
            f"{name} | {m['rate']:.2%} | {m['ratio_gdp']:.2f} / {m['ratio_final']:.2f} "
            f"| {m['corr0']:+.2f} | {m['unemployment']:.1%} | {m['sigma_gdp']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
