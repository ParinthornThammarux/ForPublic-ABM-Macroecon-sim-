"""ขั้น 2 ของ Plan.md §10.6: คัดกรอง θ_I (`firms.investment_debt_share`, §5.24) ก่อน calibrate

    uv run python analysis/validation/investment_debt_screen.py --jobs 10
    uv run python analysis/validation/investment_debt_screen.py --analyse-only    # ใช้ผลที่เก็บแล้ว

ฐาน `calibrated.toml` (r6 จุด 0) + θ_I ∈ {0, 0.25, 0.5, 0.75} ×1 seed 101–124 600 ไตรมาส ที่
`government.public_employment_share` ∈ {0.14, 0.15, 0.16} เกณฑ์และวิธีวัดตั้งก่อนรันใน Plan.md §10.6 ขั้น 2
(ห้ามปรับหลังเห็นผล):

- (2-ก) elasticity |ln x(0.16) − ln x(0.14)| / 0.02 ของสินเชื่อ firm/GDP
  (`loans_to_gdp` เฉลี่ยหลัง burn-in)
  **ลดลง ≥ 50%** เทียบ θ_I = 0 (ค่าจุด; CI bootstrap ข้าม seed ประกอบ)
- (2-ข) อัตราล้มต่อ firm-ไตรมาสที่ share 0.15 **≤ 1.0%** และ SFC ผ่าน 1,200 ไตรมาส seed 201–203

**ไม่แก้โมเดล** ผล: outputs/investment_debt_screen/result.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError, run_julia_many

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "investment_debt_screen"
BASE = ROOT / "configs" / "calibrated.toml"
THETAS = (0.0, 0.25, 0.5, 0.75)
SHARES = (0.14, 0.15, 0.16)
SEEDS = list(range(101, 125))
LONG_SEEDS = [201, 202, 203]
LONG_PERIODS = 1200
REDUCTION_THRESHOLD = 0.50
FAILURE_MAX = 0.010
BOOTSTRAP = 2000
COLUMNS = (
    "loans_to_gdp",
    "firm_failures",
    "unemployment_rate",
    "bank_capital_ratio_median",
    "government_debt_to_gdp",
)


def config_for(theta: float, share: float, periods: int | None = None) -> ModelConfig:
    data = load_config(BASE).model_dump()
    data["firms"] = {**data["firms"], "investment_debt_share": theta}
    data["government"] = {**data["government"], "public_employment_share": share}
    if periods is not None:
        data["simulation"] = {**data["simulation"], "periods": periods}
    return ModelConfig.model_validate(data)


def summarize(macro: pd.DataFrame, burn: int, n_firms: int) -> dict[str, float]:
    late = macro.iloc[burn:]
    row = {c: float(np.nanmean(late[c].to_numpy(dtype=float))) for c in COLUMNS}
    row["failure_rate"] = row.pop("firm_failures") / n_firms
    return row


def run_panel(n_jobs: int) -> pd.DataFrame:
    rows = []
    for theta in THETAS:
        for share in SHARES:
            config = config_for(theta, share)
            n_firms = config.population.n_cfirms + config.population.n_kfirms
            burn = config.simulation.burn_in
            for seed, run in zip(SEEDS, run_julia_many(config, SEEDS, n_jobs=n_jobs), strict=True):
                rows.append(
                    {"theta": theta, "share": share, "seed": seed}
                    | summarize(run.result.macro, burn, n_firms)
                )
            print(f"θ_I = {theta}, share = {share}: ครบ {len(SEEDS)} seed", flush=True)
    return pd.DataFrame(rows)


def run_long(n_jobs: int) -> dict[str, str]:
    """SFC ผ่าน 1,200 ไตรมาส (Julia ตรวจทุกไตรมาส: พัง = EngineError)"""
    status = {}
    for theta in THETAS[1:]:
        try:
            run_julia_many(config_for(theta, 0.15, LONG_PERIODS), LONG_SEEDS, n_jobs=n_jobs)
            status[str(theta)] = "ok"
        except EngineError as error:
            status[str(theta)] = f"{error.kind}: {str(error)[:300]}"
        print(f"θ_I = {theta}: 1,200 ไตรมาส {status[str(theta)]}", flush=True)
    return status


def elasticity(panel: pd.DataFrame, theta: float, seeds: np.ndarray) -> float:
    sub = panel[panel["theta"] == theta].set_index(["share", "seed"])["loans_to_gdp"]
    low = sub.loc[SHARES[0]].loc[seeds].mean()
    high = sub.loc[SHARES[-1]].loc[seeds].mean()
    return float(abs(np.log(high) - np.log(low)) / (SHARES[-1] - SHARES[0]))


def analyse(panel: pd.DataFrame, long: dict[str, str]) -> dict[str, object]:
    seeds = np.array(SEEDS)
    rng = np.random.default_rng(0)
    draws = [rng.choice(seeds, size=seeds.size) for _ in range(BOOTSTRAP)]
    base = elasticity(panel, 0.0, seeds)
    base_draws = np.array([elasticity(panel, 0.0, d) for d in draws])
    result: dict[str, object] = {"elasticity_theta0": base, "thetas": {}}
    for theta in THETAS:
        mean = panel[panel["theta"] == theta].groupby("share").mean(numeric_only=True)
        entry: dict[str, object] = {
            "by_share": {
                str(share): {c: float(mean.loc[share, c]) for c in mean.columns if c != "seed"}
                for share in SHARES
            },
            "elasticity": elasticity(panel, theta, seeds),
        }
        if theta > 0.0:
            reduction = 1.0 - entry["elasticity"] / base
            boot = 1.0 - np.array([elasticity(panel, theta, d) for d in draws]) / base_draws
            failure = float(mean.loc[0.15, "failure_rate"])
            entry |= {
                "reduction": reduction,
                "reduction_ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                "failure_rate": failure,
                "long_run": long.get(str(theta), "not run"),
                "pass_2a": bool(reduction >= REDUCTION_THRESHOLD),
                "pass_2b": bool(failure <= FAILURE_MAX and long.get(str(theta)) == "ok"),
            }
        result["thetas"][str(theta)] = entry
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.analyse_only:
        panel = pd.read_csv(OUT / "panel.csv")
        long = json.loads((OUT / "long.json").read_text())
    else:
        panel = run_panel(args.jobs)
        panel.to_csv(OUT / "panel.csv", index=False)
        long = run_long(args.jobs)
        (OUT / "long.json").write_text(json.dumps(long, indent=2, ensure_ascii=False))
    result = analyse(panel, long)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
