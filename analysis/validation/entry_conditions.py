"""ขั้น 1-E ของ Plan.md §10.5: เงื่อนไขการเข้าตลาดของ firm ใหม่ลดการล้มละลายโดยไม่ลดสินเชื่อ firm ได้ดีกว่า
การเข้มแบบสม่ำเสมอหรือไม่

    uv run python analysis/validation/entry_conditions.py --jobs 10
    uv run python analysis/validation/entry_conditions.py --analyse-only

เกณฑ์ตั้งก่อนรันใน Plan.md §10.5 "ขั้น 1-E" (ห้ามปรับหลังเห็นผล): calibrated.toml เปลี่ยนทีละตัว
firms.entry_size_ratio ∈ {0.5, 0.25, 0.1}, firms.entry_capital_to_wage_bill ∈ {2, 4},
firms.productivity_dispersion ∈ {0.1, 0.05} เทียบ control 5 จุดของขั้น 1-P
(banks.pd_steady_state_probability ∈ {0.01, 0.015, 0.02, 0.03, 0.05}) seed 101–124 ×1

- (ก) มีแขนที่อัตราล้มละลาย ≤ 0.80 × ของฐาน (ขอบบน CI 95% ของอัตราส่วนจาก bootstrap จับคู่ seed < 1),
  สินเชื่อ firm/GDP ≥ 0.90 × ของฐาน, ว่างงาน 6–10% และทุก run จบ
- (ข) แขนนั้นมีอัตราล้มละลายต่ำกว่าเส้น control ที่สินเชื่อ/GDP เดียวกัน
ผล: outputs/entry_conditions/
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
OUT = ROOT / "outputs" / "entry_conditions"
SEEDS = list(range(101, 125))
BASE_PD = 0.01
STEADY_PD = [0.015, 0.02, 0.03, 0.05]
ARMS = [
    ("firms.entry_size_ratio", 0.5),
    ("firms.entry_size_ratio", 0.25),
    ("firms.entry_size_ratio", 0.1),
    ("firms.entry_capital_to_wage_bill", 2.0),
    ("firms.entry_capital_to_wage_bill", 4.0),
    ("firms.productivity_dispersion", 0.1),
    ("firms.productivity_dispersion", 0.05),
]
BOOTSTRAP = 2000
STATS = (
    "failure_rate",
    "loans_to_gdp",
    "unemployment",
    "illiquid_share",
    "gdp_real",
    "loss_given_default",
)


def variants() -> list[tuple[str, str, float]]:
    """(ชนิด, parameter, ค่า): ฐาน (pr⁰ = 0.01) ก่อน"""
    pd_name = "banks.pd_steady_state_probability"
    rows = [("control", pd_name, BASE_PD)] + [("control", pd_name, p) for p in STEADY_PD]
    return rows + [("arm", name, value) for name, value in ARMS]


def run_stats(config: ModelConfig, macro: pd.DataFrame, n_firms: int) -> list[float]:
    late = macro.iloc[config.simulation.burn_in :]
    failures = float(late["firm_failures"].sum())
    exposure = float(late["firm_default_exposure"].sum())
    return [
        failures / (len(late) * n_firms),
        float(late["loans_to_gdp"].mean()),
        float(late["unemployment_rate"].mean()),
        float(late["firm_failures_illiquid"].sum()) / failures if failures > 0 else np.nan,
        float(late["gdp_real"].mean()),
        float(late["firm_default_loss"].sum()) / exposure if exposure > 0 else np.nan,
    ]


def collect(jobs: int) -> pd.DataFrame:
    base = load_config(ROOT / "configs" / "calibrated.toml")
    rows = []
    for kind, name, value in variants():
        section, field = name.split(".")
        data = base.model_dump()
        data[section] = {**data[section], field: value}
        config = ModelConfig.model_validate(data)
        outcomes = get_pool(jobs).run([(config, seed) for seed in SEEDS])
        for seed, outcome in zip(SEEDS, outcomes, strict=True):
            try:
                run = outcome.unwrap()
            except (EngineError, ValueError) as error:  # run ที่ไม่จบนับเป็น run ที่หาย (เกณฑ์ (ก))
                print(f"run พัง {name}={value} seed {seed}: {error}", flush=True)
                continue
            stats = run_stats(config, run.result.macro, run.units_sold.size)
            rows.append(
                {"kind": kind, "parameter": name, "value": value, "seed": seed}
                | dict(zip(STATS, stats, strict=True))
            )
        print(kind, name, value, flush=True)
    return pd.DataFrame(rows)


def frontier(control: pd.DataFrame, credit: float) -> float:
    """อัตราล้มของเส้น control ที่สินเชื่อ/GDP = credit (เส้นตรงต่อจุด; นอกช่วงใช้จุดปลาย)"""
    ordered = control.sort_values("loans_to_gdp")
    return float(np.interp(credit, ordered["loans_to_gdp"], ordered["failure_rate"]))


def analyse(table: pd.DataFrame) -> dict[str, object]:
    key = ["kind", "parameter", "value"]
    means = table.groupby(key, as_index=False, sort=False)[list(STATS)].mean()
    runs = table.groupby(key, sort=False)["seed"].count().reset_index(name="runs")
    means = means.merge(runs, on=key)
    is_base = (table["kind"] == "control") & (table["value"] == BASE_PD)
    base = table[is_base].set_index("seed")
    base_mean = means[(means["kind"] == "control") & (means["value"] == BASE_PD)].iloc[0]
    control = means[means["kind"] == "control"]
    rng = np.random.default_rng(20261211)
    results = []
    for name, value in ARMS:
        chosen = (table["kind"] == "arm") & (table["parameter"] == name) & (table["value"] == value)
        arm = table[chosen].set_index("seed")
        seeds = arm.index.intersection(base.index).to_numpy()
        draws = rng.integers(0, seeds.size, size=(BOOTSTRAP, seeds.size))
        fail_arm = arm.loc[seeds, "failure_rate"].to_numpy()
        fail_base = base.loc[seeds, "failure_rate"].to_numpy()
        ratios = fail_arm[draws].mean(axis=1) / fail_base[draws].mean(axis=1)
        row = means[
            (means["kind"] == "arm") & (means["parameter"] == name) & (means["value"] == value)
        ].iloc[0]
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
                "parameter": name,
                "value": value,
                "failure_ratio": failure_ratio,
                "failure_ratio_ci": [float(np.quantile(ratios, q)) for q in (0.025, 0.975)],
                "credit_ratio": credit_ratio,
                "unemployment": row["unemployment"],
                "runs": int(row["runs"]),
                "frontier_failure": line,
                "A": a,
                "B": bool(row["failure_rate"] < line),
            }
        )
    passing = [f"{r['parameter']}={r['value']}" for r in results if r["A"] and r["B"]]
    return {
        "means": means.to_dict(orient="records"),
        "arms": results,
        "verdict": {"pass": bool(passing), "arms": passing},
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
    pd.set_option("display.width", 220)
    print(pd.DataFrame(result["means"]).round(4).to_string(index=False))
    print(pd.DataFrame(result["arms"]).round(4).to_string(index=False))
    print("ผลตามเกณฑ์ (Plan.md §10.5 ขั้น 1-E):", result["verdict"])
    text = json.dumps(result, indent=2, ensure_ascii=False, default=float)
    (OUT / "result.json").write_text(text)


if __name__ == "__main__":
    main()
