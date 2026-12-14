"""เส้นตอบสนองระยะยาวของ rate_hike แยกตามช่วงไตรมาส และผลต่างของ flow (% ของ GDP nominal ฐาน)

    uv run abm experiment configs/scenarios/rate_hike.toml --runs 48 -o outputs/rh
    uv run python analysis/policy/rate_hike_longrun.py outputs/rh

ใช้หาที่มาของผลระยะยาวที่ "ผิดทิศ" (docs/features/rate_hike_longrun.md): ✱ = CI 95% ข้าม seed ไม่คร่อม 0
"""

import sys
from pathlib import Path

import numpy as np

from abm.experiments.runner import Ensemble

WINDOWS = ((0, 4), (4, 12), (12, 40), (40, 100), (100, 200), (200, 300))
LEVELS = (
    "gdp_real", "consumption_real", "investment_real", "capital_units", "real_wage", "cpi",
    "firm_deposits", "household_deposits", "profit_total", "dividends_total", "loans",
    "government_debt", "employment_private",
)  # fmt: skip
DIFFS = (
    "unemployment_rate", "utilization_mean", "markup_mean", "loan_rate", "deposit_rate",
    "loans_to_gdp", "government_debt_to_gdp", "firm_leverage_mean",
)  # fmt: skip


def cell(x: np.ndarray, t0: int, lo: int, hi: int) -> str:
    m = np.nanmean(x[:, t0 + lo : t0 + hi], axis=1)
    half = 1.96 * np.nanstd(m, ddof=1) / np.sqrt(len(m))
    return f" {np.nanmean(m):+9.3f}{'✱' if abs(np.nanmean(m)) > half else ' '} "


def main() -> None:
    directory = Path(sys.argv[1])
    t0 = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    base = Ensemble.load(directory / "baseline")
    scen = Ensemble.load(directory / "scenario")
    header = "".join(f"  Q{a}-{b - 1}".ljust(13) for a, b in WINDOWS)
    print(f"{'metric':<52}{header}")
    for name in LEVELS + DIFFS:
        b, s = base.metric(name), scen.metric(name)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = (np.log(s) - np.log(b)) * 100 if name in LEVELS else s - b
        print(f"{name:<52}" + "".join(cell(x, t0, a, c) for a, c in WINDOWS))
    gdp = base.metric("gdp_nominal")
    print("\nflow: ผลต่างเป็น % ของ GDP nominal ฐาน")
    for name in [c for c in base.columns if c.startswith(("flow_", "net_lending"))]:
        x = (scen.metric(name) - base.metric(name)) / gdp * 100
        if np.nanmax(np.abs(x[:, t0:])) > 0.02:
            print(f"{name:<52}" + "".join(cell(x, t0, a, c) for a, c in WINDOWS))


if __name__ == "__main__":
    main()
