"""ขั้น A ของ Plan.md §10.8: อายุเงินกู้ส่วนค่าจ้างสั้นลง (η = 4) ลดการผูกของสินเชื่อ firm กับขนาดภาครัฐไหม

    uv run python analysis/validation/working_capital_term_check.py --jobs 10

ไม่แก้ engine: ใช้ `banks.loan_term` (อายุส่วนค่าจ้าง) ที่มีอยู่ วิธีวัดและเกณฑ์ของ §10.6 ขั้น 2 ทุกประการ
e₀ = ฐาน η = 17, θ_I = 0 จาก outputs/investment_debt_screen/panel.csv (seed และวิธีเดียวกัน)
ผล: outputs/working_capital_term_check/result.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig
from abm.engine.run import EngineError, run_julia_many

sys.path.insert(0, str(Path(__file__).parent))
import investment_debt_screen as screen  # noqa: E402

OUT = screen.ROOT / "outputs" / "working_capital_term_check"
TERM = 4
THETAS = (0.0, 0.75)


def config_for(theta: float, share: float, periods: int | None = None) -> ModelConfig:
    data = screen.config_for(theta, share, periods).model_dump()
    data["banks"] = {**data["banks"], "loan_term": TERM}
    return ModelConfig.model_validate(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for theta in THETAS:
        for share in screen.SHARES:
            config = config_for(theta, share)
            n_firms = config.population.n_cfirms + config.population.n_kfirms
            runs = run_julia_many(config, screen.SEEDS, n_jobs=args.jobs)
            for seed, run in zip(screen.SEEDS, runs, strict=True):
                rows.append(
                    {"theta": theta, "share": share, "seed": seed}
                    | screen.summarize(run.result.macro, config.simulation.burn_in, n_firms)
                )
            print(f"η = {TERM}, θ_I = {theta}, share = {share}: ครบ", flush=True)
    panel = pd.DataFrame(rows)
    panel.to_csv(OUT / "panel.csv", index=False)
    base_panel = pd.read_csv(screen.OUT / "panel.csv")
    seeds = np.array(screen.SEEDS)
    rng = np.random.default_rng(0)
    draws = [rng.choice(seeds, size=seeds.size) for _ in range(screen.BOOTSTRAP)]
    e0 = screen.elasticity(base_panel, 0.0, seeds)
    e0_draws = np.array([screen.elasticity(base_panel, 0.0, d) for d in draws])
    result: dict[str, object] = {"term": TERM, "elasticity_base": e0, "thetas": {}}
    for theta in THETAS:
        try:
            run_julia_many(
                config_for(theta, 0.15, screen.LONG_PERIODS), screen.LONG_SEEDS, n_jobs=args.jobs
            )
            long = "ok"
        except EngineError as error:
            long = f"{error.kind}: {str(error)[:300]}"
        mean = panel[panel["theta"] == theta].groupby("share").mean(numeric_only=True)
        e = screen.elasticity(panel, theta, seeds)
        boot = 1.0 - np.array([screen.elasticity(panel, theta, d) for d in draws]) / e0_draws
        failure = float(mean.loc[0.15, "failure_rate"])
        result["thetas"][str(theta)] = {
            "by_share": {
                str(s): {c: float(mean.loc[s, c]) for c in mean.columns if c != "seed"}
                for s in screen.SHARES
            },
            "elasticity": e,
            "reduction": 1.0 - e / e0,
            "reduction_ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "failure_rate": failure,
            "long_run": long,
            "pass_2a": bool(1.0 - e / e0 >= screen.REDUCTION_THRESHOLD),
            "pass_2b": bool(failure <= screen.FAILURE_MAX and long == "ok"),
        }
        print(f"θ_I = {theta}: 1,200 ไตรมาส {long}", flush=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
