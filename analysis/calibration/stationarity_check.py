"""ขั้นสองของการ calibrate แบบสองขั้น: ยืนยันว่าจุดที่ดีที่สุดนิ่งจริงเมื่อรันยาว 1,200 ไตรมาส

    uv run python analysis/calibration/stationarity_check.py \
        configs/calibration/hhcredit_r4.toml outputs/calibration-hhcredit-r4 --top 15 --jobs 10

ทำไม (2026-12-11): calibrate hhcredit_r3 ได้จุดที่เป้าการเงินเข้าในช่วงที่ calibrator วัด (ไตรมาส 300–600)
แต่รันต่อถึง 1,200 ไตรมาสแล้ว CR ของ bank ไต่ 0.14 → 0.20 และอัตราล้มของ firm ลด 1.4% → 0.3% ต่อ
firm-ไตรมาส ขณะที่ฐานทรงตัว ขั้นแรก (calibrate.py + เกณฑ์ drift ใน loss) คัดจุดที่ไหลออกได้ส่วนหนึ่ง สคริปต์นี้
ตรวจส่วนที่เหลือด้วย run ยาวบน seed ที่การค้นหาไม่ได้ใช้

สำหรับแต่ละจุด (เรียงตาม loss) และฐานของ spec: รัน 1,200 ไตรมาส (ไม่มี intervention) แล้วเทียบค่าเฉลี่ยช่วง
300–600 (ช่วงที่ scenario ใช้) กับ 900–1,200 ของหนี้รัฐ/GDP, สินเชื่อ firm/GDP, สินเชื่อครัวเรือน/GDP,
CR มัธยฐาน, ว่างงาน และอัตราล้มของ firm ต่อ firm-ไตรมาส ผ่านเมื่อ CR เปลี่ยน ≤ 15%, อัตราล้มเปลี่ยน
≤ 30% และหนี้รัฐ/GDP เปลี่ยน ≤ 0.05 (เกณฑ์ตั้งก่อนรัน: ฐานปัจจุบันเปลี่ยน CR +4%, ล้ม −14%, หนี้ +0.04
ที่ 6 seed) SFC ผ่านทุกไตรมาสเพราะ engine หยุดด้วย EngineError ถ้าพัง

ผลบันทึกที่ <out>/stationarity.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia_many
from abm.experiments.calibration import load_calibration_spec
from abm.experiments.sensitivity import build_config

PERIODS = 1200
EARLY = (300, 600)
LATE = (900, 1200)
SERIES = {
    "debt": "government_debt_to_gdp",
    "firm_credit": "loans_to_gdp",
    "hh_credit": "household_loans_to_gdp",
    "cr": "bank_capital_ratio_median",
    "u": "unemployment_rate",
}
MAX_CR_CHANGE = 0.15  # สัดส่วนเทียบช่วงแรก
MAX_FAILURE_CHANGE = 0.30
MAX_DEBT_CHANGE = 0.05  # หน่วยของ หนี้/GDP


def long_config(config: ModelConfig) -> ModelConfig:
    data = config.model_dump()
    data["simulation"] = {**data["simulation"], "periods": PERIODS}
    data["interventions"] = []
    return ModelConfig.model_validate(data)


def window_means(config: ModelConfig, seeds: list[int], jobs: int) -> dict[str, float]:
    runs = run_julia_many(long_config(config), seeds, jobs)
    n_firms = config.population.n_cfirms + config.population.n_kfirms
    out: dict[str, float] = {}
    for label, (a, b) in (("early", EARLY), ("late", LATE)):
        for key, column in SERIES.items():
            out[f"{key}_{label}"] = float(
                np.mean([np.nanmean(r.result.macro[column].iloc[a:b]) for r in runs])
            )
        out[f"fail_{label}"] = float(
            np.mean([r.result.macro["firm_failures"].iloc[a:b].mean() / n_firms for r in runs])
        )
    cr_change = out["cr_late"] / out["cr_early"] - 1
    fail_change = out["fail_late"] / out["fail_early"] - 1 if out["fail_early"] > 0 else np.nan
    debt_change = out["debt_late"] - out["debt_early"]
    out |= {"cr_change": cr_change, "fail_change": fail_change, "debt_change": debt_change}
    out["stationary"] = bool(
        abs(cr_change) <= MAX_CR_CHANGE
        and abs(fail_change) <= MAX_FAILURE_CHANGE
        and abs(debt_change) <= MAX_DEBT_CHANGE
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path, help="โฟลเดอร์ผลของ calibrate.py (มี points.csv)")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument(
        "--points", type=int, nargs="+", help="index ของจุดใน points.csv ที่จะตรวจ (แทน --top)"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204])
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()

    spec = load_calibration_spec(args.spec)
    base = load_config(spec.base)
    points = pd.read_csv(args.out / "points.csv")
    names = [p.name for p in spec.parameters]
    best = (
        points.loc[args.points]
        if args.points
        else points[points["loss"].notna()].sort_values("loss").head(args.top)
    )

    rows = [{"point": "base", "loss": np.nan} | window_means(base, args.seeds, args.jobs)]
    print(f"base: {rows[0]}", flush=True)
    for index, point in best.iterrows():
        config = build_config(base, spec.overrides, {n: float(point[n]) for n in names})
        row = {"point": index, "loss": point["loss"]} | window_means(config, args.seeds, args.jobs)
        rows.append(row)
        print(
            f"{index}: loss {point['loss']:.3f} นิ่ง {row['stationary']} "
            f"CR {row['cr_early']:.3f}→{row['cr_late']:.3f} "
            f"ล้ม {row['fail_early']:.4f}→{row['fail_late']:.4f} "
            f"หนี้ {row['debt_early']:.3f}→{row['debt_late']:.3f} "
            f"สินเชื่อ firm {row['firm_credit_early']:.3f} ครัวเรือน {row['hh_credit_early']:.3f} "
            f"u {row['u_early']:.3f}",
            flush=True,
        )
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "stationarity.csv", index=False)
    print(f"บันทึกที่ {args.out / 'stationarity.csv'}")


if __name__ == "__main__":
    main()
