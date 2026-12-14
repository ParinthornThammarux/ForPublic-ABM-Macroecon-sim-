"""วินิจฉัยว่าทำไมสินเชื่อของโมเดลผันผวนน้อยกว่าข้อมูลจริง (σ(สินเชื่อ)/σ(GDP) ≈ 3.3 เทียบ 5.97)

    uv run python analysis/validation/credit_volatility.py --seeds 12 --jobs 8

ไม่แก้โค้ดโมเดล ส่วน 3 เปลี่ยนเฉพาะ parameter ใน config ทีละตัว (ไม่ใช่การ calibrate: ดูทิศทางของผลเท่านั้น)
ส่วน 1: อัตราส่วนต่ำเพราะตัวตั้ง (สินเชื่อ) เบา หรือตัวหาร (GDP) ผันผวนเกิน
ส่วน 2: เทียบ σ ของสินเชื่อ (stock) กับของ flow ที่สร้างมัน (credit_granted) และของการลงทุน
ส่วน 3: ความไวต่ออายุเงินกู้ (loan_term, investment_loan_term)
"""

import argparse
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
from fetch_validation_moments import END, START, fred, quarter_start, quarterly_mean

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble
from abm.observers.moments import hp_filter

WINDOW = 140
WINDOW_STARTS = (300, 440)


def cycle_sigma(series: np.ndarray) -> float:
    """σ ของ cycle HP (λ = 1600) ของ log series"""
    return float(np.std(hp_filter(np.log(series))[1], ddof=1))


def windows(ensemble: object, name: str, fn: Callable[[np.ndarray], float]) -> np.ndarray:
    out = []
    values = ensemble.metric(name)
    for row in values:
        for start in WINDOW_STARTS:
            window = row[start : start + WINDOW]
            out.append(fn(window) if np.all(window > 0) else np.nan)
    return np.array(out)


def summary(x: np.ndarray) -> str:
    lo, med, hi = np.nanpercentile(x, [5, 50, 95])
    return f"{med:.4f} [{lo:.4f}, {hi:.4f}]"


def real_sigmas() -> tuple[float, float]:
    gdp = {quarter_start(d): v for d, v in fred("GDPC1")}
    loans = quarterly_mean(fred("BUSLOANS"))
    keys = sorted(k for k in gdp if START <= k <= END and k in loans)
    return cycle_sigma(np.array([gdp[k] for k in keys])), cycle_sigma(
        np.array([loans[k] for k in keys])
    )


def run(base: ModelConfig, seeds: int, jobs: int, **overrides: dict) -> object:
    data = base.model_dump()
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    data["interventions"] = []
    data["simulation"] = {**data["simulation"], "periods": 600}
    return run_ensemble(ModelConfig.model_validate(data), range(1, seeds + 1), n_jobs=jobs)


def ratio_stats(ensemble: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sy = windows(ensemble, "gdp_real", cycle_sigma)
    sl = windows(ensemble, "loans", cycle_sigma)
    return sy, sl, sl / sy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--real", type=Path, default=Path("configs/validation/united_states.toml"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    base = load_config(args.config)
    real_ratio = next(
        m["value"]
        for m in tomllib.loads(args.real.read_text())["moment"]
        if m["name"] == "rel_sigma_loans"
    )

    ensemble = run(base, args.seeds, args.jobs)
    real_y, real_l = real_sigmas()
    sy, sl, ratio = ratio_stats(ensemble)
    print("== 1. ตัวตั้งหรือตัวหาร (σ ของ cycle HP ของ log; มัธยฐาน [p5, p95] ข้ามหน้าต่าง)")
    print("| | σ(GDP จริง) | σ(สินเชื่อ) | อัตราส่วน |\n|---|---|---|---|")
    print(
        f"| ข้อมูลสหรัฐฯ | {real_y:.4f} | {real_l:.4f} "
        f"| {real_l / real_y:.2f} (ไฟล์ moment {real_ratio:.2f}) |"
    )
    print(f"| โมเดล | {summary(sy)} | {summary(sl)} | {summary(ratio)} |")

    print("\n== 2. stock เทียบ flow ที่สร้างมัน (σ ของ cycle HP ของ log ต่อหน้าต่าง)")
    sg = windows(ensemble, "credit_granted", cycle_sigma)
    si = windows(ensemble, "investment_real", cycle_sigma)
    sd = windows(ensemble, "credit_demand", cycle_sigma)
    print(f"σ(สินเชื่อคงค้าง) {summary(sl)}")
    print(f"σ(สินเชื่อที่ปล่อยใหม่) {summary(sg)}  σ(ที่ขอกู้) {summary(sd)}  σ(ลงทุนจริง) {summary(si)}")
    print(f"σ(ลงทุน)/σ(GDP) = {summary(si / sy)}   σ(ปล่อยใหม่)/σ(GDP) = {summary(sg / sy)}")
    print(f"stock ต่อ flow: σ(คงค้าง)/σ(ปล่อยใหม่) = {summary(sl / sg)}")

    print("\n== 3. ความไวต่ออายุเงินกู้ (เปลี่ยนทีละ parameter จากฐาน; ไม่ใช่ calibrate)")
    print("| การเปลี่ยน | σ(GDP) | σ(สินเชื่อ) | อัตราส่วน (จริง 5.97) |\n|---|---|---|---|")
    trials = [
        ("ฐาน (loan_term 13, investment_loan_term 20)", {}),
        ("banks.loan_term = 6", {"banks": {"loan_term": 6}}),
        ("banks.loan_term = 20", {"banks": {"loan_term": 20}}),
        ("banks.investment_loan_term = 8", {"banks": {"investment_loan_term": 8}}),
        ("banks.investment_loan_term = 40", {"banks": {"investment_loan_term": 40}}),
    ]
    for label, overrides in trials:
        e = ensemble if not overrides else run(base, args.seeds, args.jobs, **overrides)
        sy_t, sl_t, r = ratio_stats(e)
        print(f"| {label} | {summary(sy_t)} | {summary(sl_t)} | {summary(r)} |", flush=True)


if __name__ == "__main__":
    main()
