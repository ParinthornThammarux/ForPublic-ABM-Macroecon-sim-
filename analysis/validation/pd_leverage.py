"""ขั้น 1-P ของ Plan.md §10.5: PD ที่รวม leverage หลังกู้ (§5.17.1) แยกการล้มออกจากสินเชื่อได้ดีกว่า
การเข้มแบบสม่ำเสมอหรือไม่

    uv run python analysis/validation/pd_leverage.py --jobs 10
    uv run python analysis/validation/pd_leverage.py --analyse-only

เกณฑ์ตั้งก่อนรันใน Plan.md §10.5 "ขั้น 1-P" (ห้ามปรับหลังเห็นผล): calibrated.toml ที่
banks.pd_leverage_weight γ ∈ {0.5, 1, 2, 4, 8, 16} เทียบ control γ = 0 และ
banks.pd_steady_state_probability ∈ {0.015, 0.02, 0.03, 0.05} seed 101–124 ×1

- (ก) มี γ ที่อัตราล้ม ≤ 0.80 × ของ γ = 0 (ขอบบน CI 95% ของอัตราส่วนจาก bootstrap จับคู่ seed < 1),
  สินเชื่อ firm/GDP ≥ 0.90 × ของ γ = 0, ว่างงาน 6–10% และทุก run จบ
- (ข) γ นั้นมีอัตราล้มต่ำกว่าเส้น control (เส้นตรงต่อจุด control 5 จุดเรียงตามสินเชื่อ/GDP; นอกช่วงใช้จุดปลาย)
ผล: outputs/pd_leverage/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig, load_config
from abm.engine.pool import get_pool
from abm.engine.run import EngineError

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pd_leverage"
SEEDS = list(range(101, 125))
WEIGHTS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
STEADY_PD = [0.015, 0.02, 0.03, 0.05]
BOOTSTRAP = 2000
STATS = ("failure_rate", "loans_to_gdp", "unemployment", "illiquid_share", "gdp_real")


def variants() -> list[tuple[str, float, float]]:
    """(ชนิด, γ, pr⁰): control γ = 0 ที่ pr⁰ ฐาน (0.01) ก่อน"""
    rows = [("control", 0.0, 0.01)] + [("control", 0.0, p) for p in STEADY_PD]
    return rows + [("leverage", w, 0.01) for w in WEIGHTS]


def run_stats(config: ModelConfig, macro: pd.DataFrame, n_firms: int) -> list[float]:
    late = macro.iloc[config.simulation.burn_in :]
    failures = float(late["firm_failures"].sum())
    illiquid = float(late["firm_failures_illiquid"].sum())
    return [
        failures / (len(late) * n_firms),
        float(late["loans_to_gdp"].mean()),
        float(late["unemployment_rate"].mean()),
        illiquid / failures if failures > 0 else np.nan,
        float(late["gdp_real"].mean()),
    ]


def collect(jobs: int) -> pd.DataFrame:
    base = load_config(ROOT / "configs" / "calibrated.toml")
    rows = []
    for kind, weight, steady in variants():
        data = base.model_dump()
        data["banks"] = {
            **data["banks"],
            "pd_leverage_weight": weight,
            "pd_steady_state_probability": steady,
        }
        config = ModelConfig.model_validate(data)
        outcomes = get_pool(jobs).run([(config, seed) for seed in SEEDS])
        for seed, outcome in zip(SEEDS, outcomes, strict=True):
            try:
                run = outcome.unwrap()
            except (EngineError, ValueError) as error:  # run ที่ไม่จบนับเป็น run ที่หาย (เกณฑ์ (ก))
                print(f"run พัง γ={weight} pr0={steady} seed {seed}: {error}", flush=True)
                continue
            stats = run_stats(config, run.result.macro, run.units_sold.size)
            rows.append(
                {"kind": kind, "weight": weight, "steady_pd": steady, "seed": seed}
                | dict(zip(STATS, stats, strict=True))
            )
        print(kind, weight, steady, flush=True)
    return pd.DataFrame(rows)


def frontier(control: pd.DataFrame, credit: float) -> float:
    """อัตราล้มของเส้น control ที่สินเชื่อ/GDP = credit (เส้นตรงต่อจุด; นอกช่วงใช้จุดปลาย)"""
    ordered = control.sort_values("loans_to_gdp")
    return float(np.interp(credit, ordered["loans_to_gdp"], ordered["failure_rate"]))


def analyse(table: pd.DataFrame) -> dict[str, object]:
    key = ["kind", "weight", "steady_pd"]
    means = table.groupby(key, as_index=False)[list(STATS)].mean()
    runs = table.groupby(key)["seed"].count().reset_index(name="runs")
    means = means.merge(runs, on=key)
    base = table[(table["weight"] == 0.0) & (table["steady_pd"] == 0.01)].set_index("seed")
    base_mean = means[(means["weight"] == 0.0) & (means["steady_pd"] == 0.01)].iloc[0]
    control = means[means["kind"] == "control"]
    rng = np.random.default_rng(20261211)
    results = []
    for weight in WEIGHTS:
        arm = table[(table["kind"] == "leverage") & (table["weight"] == weight)].set_index("seed")
        seeds = arm.index.intersection(base.index).to_numpy()
        draws = rng.integers(0, seeds.size, size=(BOOTSTRAP, seeds.size))
        fail_arm = arm.loc[seeds, "failure_rate"].to_numpy()
        fail_base = base.loc[seeds, "failure_rate"].to_numpy()
        ratios = fail_arm[draws].mean(axis=1) / fail_base[draws].mean(axis=1)
        row = means[(means["kind"] == "leverage") & (means["weight"] == weight)].iloc[0]
        failure_ratio = row["failure_rate"] / base_mean["failure_rate"]
        credit_ratio = row["loans_to_gdp"] / base_mean["loans_to_gdp"]
        line = frontier(control, row["loans_to_gdp"])
        a = bool(
            failure_ratio <= 0.80
            and np.quantile(ratios, 0.975) < 1.0
            and credit_ratio >= 0.90
            and 0.06 <= row["unemployment"] <= 0.10
            and row["runs"] == len(SEEDS)
        )
        results.append(
            {
                "weight": weight,
                "failure_ratio": failure_ratio,
                "failure_ratio_ci": [float(np.quantile(ratios, q)) for q in (0.025, 0.975)],
                "credit_ratio": credit_ratio,
                "unemployment": row["unemployment"],
                "frontier_failure": line,
                "A": a,
                "B": bool(row["failure_rate"] < line),
            }
        )
    passing = [r["weight"] for r in results if r["A"] and r["B"]]
    return {
        "means": means.to_dict(orient="records"),
        "weights": results,
        "verdict": {"pass": bool(passing), "weights": passing},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs_file = OUT / "runs.csv"
    if not args.analyse_only:
        collect(args.jobs).to_csv(runs_file, index=False)
    result = analyse(pd.read_csv(runs_file))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(result["means"]).round(4).to_string(index=False))
    print(pd.DataFrame(result["weights"]).round(4).to_string(index=False))
    print("ผลตามเกณฑ์ (Plan.md §10.5 ขั้น 1-P):", result["verdict"])
    text = json.dumps(result, indent=2, ensure_ascii=False, default=float)
    (OUT / "result.json").write_text(text)


if __name__ == "__main__":
    main()
