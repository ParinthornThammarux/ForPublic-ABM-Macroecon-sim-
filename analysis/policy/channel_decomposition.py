"""รายงาน decomposition ของผลนโยบายการเงินตามช่องทางส่งผ่าน (Plan.md §5.7, §8 Phase 4)

    uv run python analysis/policy/channel_decomposition.py \
        configs/scenarios/rate_hike.toml --seeds 3

วิธี: รัน scenario (มี intervention) กับ baseline ด้วย seed ชุดเดียวกัน (CRN: Plan.md §7.1) ภายใต้ชุด
การตั้งค่าช่องทางที่ต่างกัน แล้วหา Δ = scenario − baseline เฉลี่ยข้าม seed ในแต่ละช่วงหลัง t₀

- `all`: ทุกช่องทางเปิด
- `no_cost` (χ = 0), `no_saving` (ι = 0), `no_credit` (dscr^min = φ_lev = φ_CR = 0): ปิดทีละช่องทาง
- `only_interest_income`: ปิดทั้งสามช่องทาง เหลือเฉพาะ interest income (ปิดไม่ได้เพราะเกิดจากบัญชี) กับ
  การส่งผ่านผ่านส่วนต่างอัตราดอกเบี้ยและทุนของ bank

ส่วนที่ช่องทาง k อธิบาย = Δ(all) − Δ(ปิด k)
interaction = Δ(all) − Σ ส่วนที่อธิบาย − Δ(only_interest_income)
**ผลสุทธิต่อ GDP/inflation ไม่บังคับทิศ** (interest income ทำงานสวนทาง: Plan.md §5.7) สคริปต์นี้เป็นรูปแบบเบื้องต้น
ของ `abm experiment` (Phase 7)
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from abm.config import ModelConfig, load_config
from abm.engine.pool import get_pool

CHANNEL_SWITCHES: dict[str, dict[str, dict[str, float]]] = {
    "cost": {"firms": {"cost_channel_share": 0.0}},
    "saving": {"households": {"saving_interest_sensitivity": 0.0}},
    "credit": {
        "banks": {
            "dscr_min": 0.0,
            "leverage_premium_annual": 0.0,
            "capital_shortfall_premium_annual": 0.0,
        }
    },
}
METRICS = ("gdp_real", "unemployment_rate", "inflation_yoy", "cpi", "loans", "credit_granted")
WINDOWS = ((0, 4), (4, 12), (12, 40))  # ไตรมาสหลัง t₀ [เริ่ม, จบ)


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def variants() -> dict[str, dict[str, Any]]:
    """ชื่อชุดการตั้งค่า → overrides ที่ใช้กับทั้ง baseline และ scenario ของชุดนั้น"""
    result: dict[str, dict[str, Any]] = {"all": {}}
    for name, switch in CHANNEL_SWITCHES.items():
        result[f"no_{name}"] = switch
    off: dict[str, Any] = {}
    for switch in CHANNEL_SWITCHES.values():
        off = _merge(off, switch)
    result["only_interest_income"] = off
    return result


def start_of_intervention(config: ModelConfig) -> int:
    if not config.interventions:
        msg = "config ไม่มี intervention ให้เทียบกับ baseline"
        raise ValueError(msg)
    return min(item.start for item in config.interventions)


def pair_configs(
    scenario: ModelConfig, overrides: Mapping[str, Any], horizon: int
) -> tuple[ModelConfig, ModelConfig]:
    """(config ของ baseline, config ของ scenario) ภายใต้ overrides ของชุดช่องทาง"""
    t0 = start_of_intervention(scenario)
    data = _merge(scenario.model_dump(), overrides)
    periods = t0 + horizon
    data["simulation"] = {**data["simulation"], "periods": periods}
    data["simulation"]["burn_in"] = min(data["simulation"]["burn_in"], periods - 1)
    return (
        ModelConfig.model_validate({**data, "interventions": []}),
        ModelConfig.model_validate(data),
    )


def mean_difference(
    pairs: Sequence[tuple[pd.DataFrame, pd.DataFrame]],
    t0: int,
    metric: str,
    window: tuple[int, int],
) -> float:
    """Δ เฉลี่ยข้าม seed ของ metric ในช่วง [t₀ + เริ่ม, t₀ + จบ)"""
    lo, hi = t0 + window[0], t0 + window[1]
    return float(
        np.mean([s[metric].iloc[lo:hi].mean() - b[metric].iloc[lo:hi].mean() for b, s in pairs])
    )


def decompose(
    scenario: ModelConfig, seeds: Sequence[int], horizon: int = 80, jobs: int = 1
) -> pd.DataFrame:
    """ตาราง (ชุด, metric, ช่วง) → Δ ของ scenario เทียบ baseline เฉลี่ยข้าม seed"""
    t0 = start_of_intervention(scenario)
    names = variants()
    tasks = [(name, seed) for name in names for seed in seeds]

    jobs_list = []
    for name, seed in tasks:
        without_policy, with_policy = pair_configs(scenario, names[name], horizon)
        jobs_list += [(without_policy, seed), (with_policy, seed)]
    outcomes = get_pool(jobs).run(jobs_list)
    macros = [outcome.unwrap().result.macro for outcome in outcomes]
    results = list(zip(macros[0::2], macros[1::2], strict=True))
    by_variant: dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]] = {n: [] for n in names}
    for (name, _), pair in zip(tasks, results, strict=True):
        by_variant[name].append(pair)
    rows = [
        {
            "variant": name,
            "metric": metric,
            "window": f"+{window[0]}..{window[1]}",
            "delta": mean_difference(pairs, t0, metric, window),
        }
        for name, pairs in by_variant.items()
        for metric in METRICS
        for window in WINDOWS
    ]
    return pd.DataFrame(rows)


def attribute(table: pd.DataFrame) -> pd.DataFrame:
    """แยก Δ(all) เป็นส่วนที่แต่ละช่องทางอธิบาย + only_interest_income + interaction"""
    wide = table.pivot_table(index=["metric", "window"], columns="variant", values="delta")
    order = [(m, f"+{lo}..{hi}") for m in METRICS for lo, hi in WINDOWS]  # ไม่เรียงตามตัวอักษร
    wide = wide.loc[order]
    out = pd.DataFrame(index=wide.index)
    out["total (all channels on)"] = wide["all"]
    explained = 0.0
    for name in CHANNEL_SWITCHES:
        out[f"via {name}"] = wide["all"] - wide[f"no_{name}"]
        explained = explained + out[f"via {name}"]
    out["only interest income"] = wide["only_interest_income"]
    out["interaction"] = wide["all"] - explained - wide["only_interest_income"]
    return out


def format_report(table: pd.DataFrame) -> str:
    return attribute(table).to_string(float_format=lambda x: f"{x:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenario", type=Path, help="ไฟล์ scenario TOML ที่มี intervention")
    parser.add_argument("--seeds", type=int, default=3, help="จำนวน seed (1..N)")
    parser.add_argument("--horizon", type=int, default=80, help="จำนวนไตรมาสหลัง t₀ ที่จำลอง")
    parser.add_argument("--jobs", type=int, default=-1, help="process ขนาน (-1 = ทุก core)")
    args = parser.parse_args()
    scenario = load_config(args.scenario)
    table = decompose(scenario, range(1, args.seeds + 1), args.horizon, args.jobs)
    print(
        f"scenario: {args.scenario}  (t0 = {start_of_intervention(scenario)}, {args.seeds} seeds)"
    )
    print(format_report(table))


if __name__ == "__main__":
    main()
