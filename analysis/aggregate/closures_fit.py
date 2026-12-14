"""ประมาณ closure ของโมเดล aggregate ระดับ A จากผลของ `aggregate_closures.py` (Plan.md §10.1 ข้อ 3)

ใช้ run ยาว (`--out long`, N_f = 100) ช่วง t ≥ --burn (ค่าเริ่มต้น 900: นิ่งแล้วตามที่วัดได้) เขียน
`outputs/aggregate_closures/closures.json` ซึ่ง Julia อ่าน ค่าที่ประมาณ:
  kappa    C2: ḡ_μ = g(inv/s) + κ โดย g(·) คือ g ของ representative firm (clip ตามกฎ) และ
           κ = E[ḡ_μ − g_rep] (ช่องว่าง Jensen + น้ำหนักของ firm; ถ่วงด้วย markup ตามที่ markup ใช้จริง)
  u_f      C1: การว่างงานเชิงเสียดทาน (ค่าเฉลี่ยช่วงนิ่ง): จ้างงานเป้าหมาย e* = min(e^d, 1 − g_N − u_f)
  theta    ความเร็วที่จ้างงานดึงกลับเข้า e*: e_p,t − e_p,t−1 = θ (ē − e_p,t−1)
  pi_w     C4: ln w_t − ln w_{t−1} เฉลี่ย
ความไม่แน่นอน: bootstrap ข้าม seed (SE) ไม่ใช่ข้าม period (period ใน seed เดียวกันสัมพันธ์กัน)

    uv run python analysis/aggregate/closures_fit.py --burn 900 --boot 1000 --seed 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import load_config

ROOT = Path(__file__).parents[2]
DATA = ROOT / "outputs" / "aggregate_closures"
CONFIG = ROOT / "configs" / "test" / "aggregate_level_a.toml"


def estimates(seeds: list[pd.DataFrame], n_h: int) -> dict[str, float]:
    d = pd.concat(seeds)
    x = d["workers_desired_cont"] / n_h
    y = d["workers"] / n_h
    delta = float((x - y).mean())  # δ = e^d − e_p ที่จุดนิ่ง
    # θ: Δe_t = θ (e^d_t − δ − e_{t−1}) (ปรับตัวบางส่วนของตลาดแรงงาน)
    theta = float(
        np.polyfit(x - delta - d["workers_prev"] / n_h, y - d["workers_prev"] / n_h, 1)[0]
    )
    return {
        "kappa": float((d["g_markup_weighted"] - d["g_rep"]).mean()),
        # C4: การเปลี่ยนค่าจ้างเฉลี่ยต่อไตรมาส (ln w_t − ln w_{t−1} เฉลี่ย; ติดลบ = ค่าจ้างลดลง)
        "pi_w": float(d["dln_wage"].mean()),
        "u_f": float(d["unemployment"].mean()),
        "theta": theta,
        "share_demand_below_ceiling": float((x < y.mean()).mean()),
        "markup_mean": float(d["markup_mean"].mean()),
        "unemployment": float(d["unemployment"].mean()),
        "inventory_to_sales": float((d["inventory"] / d["sales"]).mean()),
        "employment_private": float(y.mean()),
        "desired_employment": float(x.mean()),
        "deposits_per_wage": float((d["household_deposits"] / (n_h * d["wage_mean"])).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--burn", type=int, default=900)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="seed ของ bootstrap (ไม่ใช่ของ ABM)")
    parser.add_argument("--data", default="long/nf100")
    parser.add_argument("--nh", type=int, default=None)
    parser.add_argument(
        "--out", default="closures.json", help="ชื่อไฟล์ผลใต้ outputs/aggregate_closures/"
    )
    ns = parser.parse_args()
    n_h = load_config(CONFIG).population.n_households if ns.nh is None else ns.nh
    files = sorted((DATA / ns.data).glob("seed*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    for frame in frames:
        frame["dln_wage"] = np.log(frame["wage_mean"]).diff()
    seeds = [frame.query("t >= @ns.burn") for frame in frames]
    point = estimates(seeds, n_h)
    rng = np.random.default_rng(ns.seed)
    draws = [
        estimates([seeds[i] for i in rng.integers(0, len(seeds), len(seeds))], n_h)
        for _ in range(ns.boot)
    ]
    se = {k: float(np.std([d[k] for d in draws], ddof=1)) for k in point}
    out = {
        "source": f"{ns.data}, t >= {ns.burn}, {len(seeds)} seeds, bootstrap {ns.boot}",
        "estimates": point,
        "se": se,
        # ค่าประมาณทุกรอบของ bootstrap (ใช้ propagate ความไม่แน่นอนผ่าน Julia: propagate_se.jl)
        "draws": [{k: d[k] for k in ("kappa", "u_f", "theta", "pi_w")} for d in draws],
    }
    path = DATA / ns.out
    path.write_text(json.dumps(out, indent=2) + "\n")
    for k in point:
        print(f"{k:22s} {point[k]:+.5f}  (SE {se[k]:.5f})")


if __name__ == "__main__":
    main()
