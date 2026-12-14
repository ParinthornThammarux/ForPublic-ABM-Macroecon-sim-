"""สรุปผลของ `aggregate_closures.py`: ตาราง C2/C5 ต่อ N_f พร้อม SE ข้าม seed (Plan.md §10.1 ข้อ 3)

uv run python analysis/aggregate/closures_report.py [--burn 300]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import load_config

ROOT = Path(__file__).parents[2]
CONFIG = ROOT / "configs" / "test" / "aggregate_level_a.toml"
DATA = ROOT / "outputs" / "aggregate_closures"


def per_seed(frame: pd.DataFrame, burn: int, nu: float, a: float, delta: float, n_f: int) -> dict:
    d = frame[frame["t"] >= burn]
    s = d["sales"]
    excess = d["workers_desired_ceil"] - d["workers_desired_cont"]
    slope = np.polyfit(d["t"], np.log(d["markup_mean"]), 1)[0]
    return {
        "inv_over_s": (d["inventory"] / s).mean(),
        "g_mean": d["g_mean"].mean(),
        "g_markup_w": d["g_markup_weighted"].mean(),
        "g_rep": d["g_rep"].mean(),
        "g_at_mean_ratio": (1 - (d["inventory"] / s).mean() / nu),  # g ที่ inv/s เฉลี่ย (ไม่ clip)
        "share_below": d["share_below_target"].mean(),
        # C5: ส่วนเกินจากการปัดขึ้นเทียบยอดขาย และเป็นหน่วยแรงงานต่อ firm
        "ceil_excess_per_firm": (excess / n_f).mean(),
        "ceil_excess_over_s": (a * excess / s).mean(),
        # C1: จ้างได้ไม่ครบที่ต้องการ (หลังปัดขึ้น)
        "labor_shortfall_over_s": (a * (d["workers_desired_ceil"] - d["workers"]) / s).mean(),
        "prod_minus_desired_over_s": ((d["production"] - d["desired_output"]) / s).mean(),
        "unemployment": d["unemployment"].mean(),
        "drift_obs": slope,  # d ln(μ̄)/dt ต่อไตรมาส
        "drift_pred": delta / 2 * d["g_markup_weighted"].mean(),  # δ_μ/2 · ḡ_μ (ข้อ 6 ของ §10.1)
        "drift_pred_rep": delta / 2 * d["g_rep"].mean(),  # ถ้าใช้ representative firm
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--burn", type=int, default=300)
    parser.add_argument("--data", default="main", help="โฟลเดอร์ย่อยใต้ outputs/aggregate_closures/")
    ns = parser.parse_args()
    cfg = load_config(CONFIG)
    nu, a, delta = (
        cfg.firms.inventory_target,
        cfg.firms.labor_productivity,
        cfg.firms.markup_shock_max,
    )
    pd.set_option("display.width", 250)
    rows = {}
    for folder in sorted((DATA / ns.data).glob("nf*"), key=lambda p: -int(p.name[2:])):
        n_f = int(folder.name[2:])
        per = pd.DataFrame(
            [
                per_seed(pd.read_parquet(f), ns.burn, nu, a, delta, n_f)
                for f in sorted(folder.glob("seed*.parquet"))
            ]
        )
        rows[n_f] = (per.mean(), per.sem(), len(per))
    names = list(next(iter(rows.values()))[0].index)
    print(f"ν = {nu}, a = {a}, δ_μ = {delta}, t ≥ {ns.burn}; ค่าเฉลี่ยข้าม seed (± SE)")
    table = pd.DataFrame(
        {
            f"N_f={n_f} (n={n})": [f"{m[k]:+.5f} ±{s[k]:.5f}" for k in names]
            for n_f, (m, s, n) in rows.items()
        },
        index=names,
    )
    print(table.to_string())


if __name__ == "__main__":
    main()
