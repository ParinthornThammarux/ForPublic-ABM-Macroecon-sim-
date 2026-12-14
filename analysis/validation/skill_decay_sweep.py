"""ทักษะเสื่อมเมื่อว่างงาน (Plan.md §5.21): กวาดค่า δ_k หาค่าที่ผ่านเกณฑ์ (ค)

    uv run python analysis/validation/skill_decay_sweep.py --seeds 12 --jobs 10

เกณฑ์ (ค) ที่ตั้งไว้ก่อนรัน (Plan.md §5.21): ว่างงานเฉลี่ยของฐานที่เปิดทักษะเสื่อม ขยับไม่เกิน 1.5 จุด
เทียบฐาน `calibrated.toml` (δ_k = 0) ที่ใช้ seed ชุดเดียวกัน ρ_k และ φ คงที่ตาม `skill_decay.toml`
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import run

from abm.config import load_config

FROM = 200
MAX_U_SHIFT = 0.015
DECAYS = (0.0, 0.003, 0.006, 0.01, 0.015, 0.03)


def show(values: np.ndarray, digits: int = 4) -> str:
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return f"{values.mean():.{digits}f} ± {half:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--recovery", type=float, default=0.05)
    parser.add_argument("--floor", type=float, default=0.5)
    args = parser.parse_args()
    base = load_config(args.config)
    base_u: np.ndarray | None = None
    for delta in DECAYS:
        overrides = {
            "households": {
                "skill_decay_rate": delta,
                "skill_recovery_rate": args.recovery,
                "skill_floor": args.floor,
            }
        }
        ens = run(base, args.seeds, args.jobs, **overrides)
        u = ens.metric("unemployment_rate")[:, FROM:].mean(axis=1)
        base_u = u if base_u is None else base_u
        diff = u - base_u
        ok = abs(diff.mean()) <= MAX_U_SHIFT
        print(f"\n== δ_k = {delta}  (ρ_k {args.recovery}, φ {args.floor}; {args.seeds} seed × 600)")
        print(f"  ว่างงานเฉลี่ย Q{FROM}+ {show(u)}  ต่างจากฐาน {100 * diff.mean():+.2f} จุด -> (ค) {ok}")
        for name in ("skill_loss", "income_gini", "wealth_gini"):
            if name in ens.columns:
                series = np.nanmedian(ens.metric(name)[:, FROM:], axis=1)
                print(f"  {name} {show(series)}")
        gdp = np.log(ens.metric("gdp_real")[:, FROM:]).std(axis=1, ddof=1)
        print(f"  σ(log GDP จริง) {show(gdp)}")


if __name__ == "__main__":
    main()
