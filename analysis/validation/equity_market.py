"""ตลาดหุ้นของ firm (Plan.md §5.19): ผลต่อวัฏจักร และผลของ rate_hike/tax_cut เทียบแขนที่ปิดตลาดหุ้น

    uv run python analysis/validation/equity_market.py --seeds 25 --jobs 8 --runs 24

เกณฑ์อ่านผลที่ตั้งก่อนรัน (Plan.md §5.19): (ก) SFC ผ่าน (รันครบ = ผ่าน)
(ข) ว่างงานเฉลี่ยขยับไม่เกิน 1.5 จุด และ σ(log GDP) ใน run ไม่เกิน 1.2 เท่าของฐาน
(ค) rate_hike ทำให้ q ลด ≥ 10% ใน 8 ไตรมาสแรกหลัง t₀
(ง) GDP จริงไตรมาส 25–150 ของ rate_hike ต่างจากแขนที่ปิดตลาดหุ้นเกิน CI 95% ในทิศลบ
(CI ของผลต่างรวมจาก CI ของสองแขนแบบอิสระ: อนุรักษ์นิยม)
stylized facts 10/10 ตรวจแยกด้วย analysis/calibration/stylized_facts.py
หมายเหตุ: `equity_q` ใน comparison.csv เป็นผลต่างสัมบูรณ์ จึงหารด้วย q ของแขนฐานก่อน t₀
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from credit_volatility import run

from abm.config import load_config

VARIANTS = (
    ("ฐาน (ปิดตลาดหุ้น)", Path("configs/variants/calibrated_no_subagents.toml")),
    ("ตลาดหุ้น ε = 0.15", Path("configs/variants/equity/market.toml")),
    ("ตลาดหุ้น ε = 0.5", Path("configs/variants/equity/market_eps05.toml")),
)
FROM = 200
OUT = Path("outputs/equity_market")
WINDOWS = {"Q1-4": (0, 3), "Q5-12": (4, 11), "Q13-24": (12, 23), "Q25-150": (24, 149)}


def half_width(values: np.ndarray) -> float:
    return float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def cycle_summary(seeds: int, jobs: int) -> None:
    base_u = base_sigma = None
    for label, path in VARIANTS:
        ensemble = run(load_config(path), seeds, jobs)
        u = ensemble.metric("unemployment_rate")[:, FROM:].mean(axis=1)
        sigma = np.log(ensemble.metric("gdp_real")[:, FROM:]).std(axis=1, ddof=1)
        base_u = u.mean() if base_u is None else base_u
        base_sigma = sigma.mean() if base_sigma is None else base_sigma
        print(f"\n== {label} ({seeds} seed × 600 ไตรมาส: รันครบ = SFC ผ่าน)")
        shift = 100 * (u.mean() - base_u)
        ratio = sigma.mean() / base_sigma
        print(f"  ว่างงานเฉลี่ย {u.mean():.4f} ± {half_width(u):.4f} (ต่างจากฐาน {shift:+.2f} จุด)")
        print(f"  σ(log GDP) {sigma.mean():.4f} ± {half_width(sigma):.4f} (เทียบฐาน ×{ratio:.2f})")
        ok = abs(u.mean() - base_u) <= 0.015 and sigma.mean() <= 1.2 * base_sigma
        print(f"  เกณฑ์ (ข): {ok}")
        if "equity_q" in ensemble.columns:
            q = np.nanmedian(ensemble.metric("equity_q")[:, FROM:], axis=1)
            prem = np.nanmedian(ensemble.metric("equity_premium_annual")[:, FROM:], axis=1)
            val = np.nanmedian(ensemble.metric("equity_value_to_gdp")[:, FROM:], axis=1)
            print(f"  q มัธยฐาน {q.mean():.3f} ± {half_width(q):.3f} | ρ รายปี {prem.mean():.3f}")
            print(f"  หุ้น/GDP {val.mean():.3f}")


def experiment(name: str, config: Path, runs: int, jobs: int) -> pd.DataFrame:
    out = OUT / name
    if not (out / "comparison.csv").exists():
        subprocess.run(
            [
                str(Path(sys.executable).parent / "abm"),
                "experiment",
                str(config),
                "--runs",
                str(runs),
                "--jobs",
                str(jobs),
                "-o",
                str(out),
                "--metric",
                "wealth_gini",
                *(["--metric", "equity_q"] if "eps" in config.name else []),
            ],
            check=True,
            capture_output=True,
        )
    return pd.read_csv(out / "comparison.csv")


def window(table: pd.DataFrame, metric: str, lo: int, hi: int) -> tuple[float, float]:
    x = table[(table.metric == metric) & (table.period >= lo) & (table.period <= hi)]
    return float(x["mean"].mean()), float(((x.upper - x.lower) / 2).mean())


def policy(runs: int, jobs: int) -> None:
    arms = {
        "rate_hike": {
            "ปิด": Path("configs/scenarios/skill/rate_hike_base.toml"),
            "ε=0.15": Path("configs/scenarios/equity/rate_hike_eps015.toml"),
            "ε=0.5": Path("configs/scenarios/equity/rate_hike_eps05.toml"),
        },
        "tax_cut": {
            "ปิด": Path("configs/scenarios/skill/tax_cut_base.toml"),
            "ε=0.15": Path("configs/scenarios/equity/tax_cut_eps015.toml"),
            "ε=0.5": Path("configs/scenarios/equity/tax_cut_eps05.toml"),
        },
    }
    for scenario, paths in arms.items():
        print(f"\n### {scenario} ({runs} seed จับคู่, Δ ± ครึ่งความกว้าง CI 95%)")
        tables = {
            arm: experiment(f"{scenario}_{arm}".replace("=", ""), p, runs, jobs)
            for arm, p in paths.items()
        }
        for metric, unit in (("gdp_real", "%"), ("unemployment_rate", "จุด")):
            for arm, table in tables.items():
                cells = []
                for name, (lo, hi) in WINDOWS.items():
                    mean, half = window(table, metric, lo, hi)
                    scale = 1.0 if unit == "%" else 100.0
                    cells.append(f"{name}: {scale * mean:+.2f}±{scale * half:.2f}")
                print(f"  {metric:18s}{arm:8s}" + " | ".join(cells))
        for arm in ("ε=0.15", "ε=0.5"):
            mean, half = window(tables["ปิด"], "gdp_real", 24, 149)
            mean_e, half_e = window(tables[arm], "gdp_real", 24, 149)
            diff, hw = mean_e - mean, float(np.hypot(half, half_e))
            print(
                f"  ผลต่าง GDP Q25-150 ({arm} − ปิด) = {diff:+.2f} ± {hw:.2f}% "
                f"{'(เกิน CI ทิศลบ)' if diff + hw < 0 else '(ไม่เกิน CI ในทิศลบ)'}"
            )
        if scenario == "rate_hike":
            for arm in ("ε=0.15", "ε=0.5"):
                table = tables[arm]
                name = f"{scenario}_{arm}".replace("=", "")
                base_q = pd.read_parquet(OUT / name / "baseline" / "ensemble.parquet")["equity_q"]
                level = float(base_q.xs(299, level="t").mean())
                q = table[(table.metric == "equity_q") & table.period.between(1, 8)]
                relative = 100.0 * float(q["mean"].min()) / level
                print(
                    f"  q หลัง rate_hike ({arm}): q ฐาน {level:.3f}, ต่ำสุดใน 8 ไตรมาสแรก "
                    f"{relative:+.1f}% (เกณฑ์ (ค): ≤ −10% → {relative <= -10.0})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--runs", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--skip-cycle", action="store_true")
    args = parser.parse_args()
    if not args.skip_cycle:
        cycle_summary(args.seeds, args.jobs)
    policy(args.runs, args.jobs)


if __name__ == "__main__":
    main()
