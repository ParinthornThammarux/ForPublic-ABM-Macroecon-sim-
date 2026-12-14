"""calibrate β (`firms.investment_leverage_interest_weight`, Plan.md §5.12.1)
จากผลของนโยบายการเงินต่อการลงทุนในข้อมูลจริง (Plan.md §10.7)

    uv run python analysis/calibration/calibrate_beta.py --jobs 10
    uv run python analysis/calibration/calibrate_beta.py --analyse-only    # ใช้ผลที่เก็บแล้ว

ดอกเบี้ยนโยบายตามเส้นทางของ Jordà, Schularick & Taylor (2020): +1.00 / +1.50 / +0.75 จุด
ที่ปี 0 / 1 / 2 แล้วกลับค่าเดิม
เทียบ baseline ด้วย seed เดียวกัน เป้า = การลงทุนจริงปี 4 −3.5% ตรวจ GDP ปี 4 ใน [−3.93, −1.81]
กฎเลือกตั้งก่อนรันใน Plan.md §10.7 (ห้ามปรับหลังเห็นผล) ผล: outputs/calibrate_beta/result.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia_many

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "calibrate_beta"
BASE = ROOT / "configs" / "calibrated.toml"
RATE_HIKE = ROOT / "configs" / "scenarios" / "rate_hike.toml"
T0 = 300
PATH = (1.00, 1.50, 0.75)  # จุดต่อปี ที่ปี 0, 1, 2 (JST 2020 หน้า 24)
YEARS = 6  # ปี 0–5
PERIODS = T0 + 4 * YEARS
SEEDS = list(range(1, 49))
BETAS = (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0)
TARGET_INVESTMENT = -3.5
GDP_BAND = (-2.87 - 1.96 * 0.54, -2.87 + 1.96 * 0.54)
METRICS = ("investment_real", "gdp_real", "unemployment_rate")
LONG_SEEDS = list(range(1, 21))
LONG_WINDOW = (12, 40)
BOOTSTRAP = 2000


def config_for(beta: float, shocked: bool) -> ModelConfig:
    data = load_config(BASE).model_dump()
    data["simulation"] = {**data["simulation"], "periods": PERIODS}
    data["firms"] = {**data["firms"], "investment_leverage_interest_weight": beta}
    rate = data["central_bank"]["policy_rate_annual"]
    data["interventions"] = (
        [
            {
                "parameter": "central_bank.policy_rate_annual",
                "start": T0 + 4 * year,
                "end": T0 + 4 * (year + 1),
                "value": rate + step / 100.0,
            }
            for year, step in enumerate(PATH)
        ]
        if shocked
        else []
    )
    return ModelConfig.model_validate(data)


def responses(base: list[pd.DataFrame], shocked: list[pd.DataFrame]) -> dict[str, np.ndarray]:
    """metric → array (seed, ปี) ของค่าเฉลี่ยรายปีของ 100 × ln(scenario / baseline)"""
    out = {}
    for metric in METRICS:
        rows = []
        for b, s in zip(base, shocked, strict=True):
            x, y = b[metric].to_numpy(dtype=float), s[metric].to_numpy(dtype=float)
            # ว่างงาน: ส่วนต่างเป็นจุดร้อยละ; ตัวอื่น: 100 × ln
            gap = 100.0 * (y - x) if metric == "unemployment_rate" else 100.0 * np.log(y / x)
            rows.append([gap[T0 + 4 * k : T0 + 4 * k + 4].mean() for k in range(YEARS)])
        out[metric] = np.array(rows)
    return out


def rate_hike_effect(beta: float, jobs: int) -> list[float]:
    """rate_hike ถาวร (+2 จุด): ผลต่อ GDP Q12–39 (%) ต่อ seed (วิธีเดียวกับ §10.6 ขั้น 0-ข)"""
    data = load_config(RATE_HIKE).model_dump()
    data["firms"] = {**data["firms"], "investment_leverage_interest_weight": beta}
    horizon = T0 + LONG_WINDOW[1]
    data["simulation"] = {**data["simulation"], "periods": horizon}
    scenario = ModelConfig.model_validate(data)
    baseline = ModelConfig.model_validate({**data, "interventions": []})
    s = run_julia_many(scenario, LONG_SEEDS, n_jobs=jobs)
    b = run_julia_many(baseline, LONG_SEEDS, n_jobs=jobs)
    window = slice(T0 + LONG_WINDOW[0], T0 + LONG_WINDOW[1])
    return [
        float(
            100.0
            * (
                x.result.macro["gdp_real"].iloc[window].mean()
                / y.result.macro["gdp_real"].iloc[window].mean()
                - 1.0
            )
        )
        for x, y in zip(s, b, strict=True)
    ]


def run_all(jobs: int) -> dict[str, object]:
    base = [r.result.macro for r in run_julia_many(config_for(0.0, False), SEEDS, n_jobs=jobs)]
    panel = {}
    for beta in BETAS:
        shocked = [
            r.result.macro for r in run_julia_many(config_for(beta, True), SEEDS, n_jobs=jobs)
        ]
        panel[str(beta)] = {k: v.tolist() for k, v in responses(base, shocked).items()}
        print(f"β = {beta}: ครบ {len(SEEDS)} seed", flush=True)
    return panel


def ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = [values[rng.integers(0, values.size, values.size)].mean() for _ in range(BOOTSTRAP)]
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def analyse(panel: dict[str, dict[str, list[list[float]]]]) -> dict[str, object]:
    rng = np.random.default_rng(0)
    table = {}
    for beta, metrics in panel.items():
        entry = {}
        for metric, rows in metrics.items():
            arr = np.array(rows)
            entry[metric] = {
                "by_year": arr.mean(axis=0).round(3).tolist(),
                "year4_ci": ci(arr[:, 4], rng),
            }
        table[beta] = entry
    betas = np.array([float(b) for b in table])
    inv4 = np.array([table[b]["investment_real"]["by_year"][4] for b in table])
    chosen = str(float(betas[np.argmin(np.abs(inv4 - TARGET_INVESTMENT))]))
    interp = None
    order = np.argsort(betas)
    for lo, hi in zip(order[:-1], order[1:], strict=True):
        a, b = inv4[lo], inv4[hi]
        if (a - TARGET_INVESTMENT) * (b - TARGET_INVESTMENT) <= 0 and a != b:
            interp = float(betas[lo] + (TARGET_INVESTMENT - a) / (b - a) * (betas[hi] - betas[lo]))
            break
    gdp4 = table[chosen]["gdp_real"]["by_year"][4]
    return {
        "table": table,
        "target_investment_year4": TARGET_INVESTMENT,
        "gdp_band": list(GDP_BAND),
        "beta_chosen": float(chosen),
        "beta_interpolated": interp,
        "gdp_year4_at_chosen": gdp4,
        "pass_gdp": bool(GDP_BAND[0] <= gdp4 <= GDP_BAND[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.analyse_only:
        panel = json.loads((OUT / "panel.json").read_text())
    else:
        panel = run_all(args.jobs)
        (OUT / "panel.json").write_text(json.dumps(panel))
    result = analyse(panel)
    long_file = OUT / "rate_hike.json"
    if args.analyse_only and long_file.exists():
        long = json.loads(long_file.read_text())
    else:
        long = {
            str(b): rate_hike_effect(b, args.jobs) for b in sorted({10.0, result["beta_chosen"]})
        }
        long_file.write_text(json.dumps(long))
    result["rate_hike_gdp_q12_39"] = {b: float(np.mean(v)) for b, v in long.items()}
    (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(
        json.dumps({k: v for k, v in result.items() if k != "table"}, indent=2, ensure_ascii=False)
    )
    for beta, entry in result["table"].items():
        print(beta, {m: entry[m]["by_year"] for m in METRICS})


if __name__ == "__main__":
    main()
