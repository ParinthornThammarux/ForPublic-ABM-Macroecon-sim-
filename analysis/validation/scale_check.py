"""ข้อ 3 ของ Plan.md §10.3: validate ที่ประชากรมากขึ้นโดยไม่เปลี่ยน config

    uv run python analysis/validation/scale_check.py --scales 1 5 10 20 --jobs 8

เกณฑ์และคำทำนายตั้งไว้ใน docs/validation/out_of_sample.md ก่อนรัน
1. ค่าเฉลี่ยไตรมาส 300–600 ของว่างงาน เงินเฟ้อ สินเชื่อ/GDP และอัตราล้มต่อ firm-ไตรมาสที่ ×s ต้องอยู่ใน ±10% ของ ×1
2. CV ของ loss ที่ W = 1 คาด ∝ 1/√s และ autocorrelation ไม่ขยับ
3. รายงานจำนวนข้อที่ผ่านชุดตรวจต่อ kernel (ไม่เลือก kernel)
"""

import argparse
import tomllib
from pathlib import Path

import numpy as np
from out_of_sample import (
    PERIODS,
    WINDOW_STARTS,
    check_matches_engine,
    compare,
    fdic_kernels,
    window_moments,
)

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble
from abm.observers.validation_moments import uniform_kernel

LEVEL_METRICS = ("unemployment_rate", "inflation_yoy", "loans_to_gdp", "firm_failure_rate")
TOLERANCE = 0.10


def level_stats(ensemble: object) -> dict[str, float]:
    """ค่าเฉลี่ยไตรมาส 300–600 ข้าม seed ของตัวชี้วัดระดับ (มัธยฐานข้าม seed)"""
    return {
        name: float(np.median(np.nanmean(ensemble.metric(name)[:, 300:], axis=1)))
        for name in LEVEL_METRICS
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--real", type=Path, default=Path("configs/validation/united_states.toml"))
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 5, 10, 20])
    parser.add_argument(
        "--seeds", type=int, default=24, help="seed ต่อขนาด (ขนาด ≥ 10 ใช้ --big-seeds)"
    )
    parser.add_argument("--big-seeds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    real = tomllib.loads(args.real.read_text())["moment"]
    base = load_config(args.config)
    kernels = {"W=1": uniform_kernel(1), "W=8": uniform_kernel(8)}
    kernels.update(fdic_kernels(Path("configs/validation/chargeoff_timing.toml")))
    levels: dict[int, dict[str, float]] = {}
    passes: dict[int, dict[str, int]] = {}
    inside: dict[int, dict[str, int]] = {}
    moment_rows: dict[int, dict[str, list[dict]]] = {}
    for scale in args.scales:
        population = {k: v * scale for k, v in base.population.model_dump().items()}
        config = ModelConfig.model_validate(
            {
                **base.model_dump(),
                "interventions": [],
                "population": population,
                "simulation": {**base.simulation.model_dump(), "periods": PERIODS},
            }
        )
        n_seeds = args.seeds if scale < 10 else args.big_seeds
        ensemble = run_ensemble(config, range(1, n_seeds + 1), n_jobs=args.jobs)
        check_matches_engine(ensemble)
        levels[scale] = level_stats(ensemble)
        passes[scale], moment_rows[scale], inside[scale] = {}, {}, {}
        for label, kernel in kernels.items():
            samples = [m for s in WINDOW_STARTS for m in window_moments(ensemble, s, kernel)]
            rows = compare(real, samples)
            moment_rows[scale][label] = rows
            passes[scale][label] = sum(r["pass"] for r in rows)
            inside[scale][label] = sum(
                r["real_ci"][0] <= r["model_median"] <= r["real_ci"][1] for r in rows
            )
        print(f"ขนาด x{scale}: {n_seeds} seed เสร็จ", flush=True)

    ref = levels[args.scales[0]]
    print(
        "\n## ตัวชี้วัดระดับ (มัธยฐานข้าม seed ของค่าเฉลี่ยไตรมาส 300–600; "
        f"✗ = เกิน ±{TOLERANCE:.0%} จาก x{args.scales[0]})"
    )
    print("| ตัวชี้วัด | " + " | ".join(f"x{s}" for s in args.scales) + " |")
    print("|---|" + "---|" * len(args.scales))
    for name in LEVEL_METRICS:
        cells = []
        for s in args.scales:
            value = levels[s][name]
            off = abs(value - ref[name]) > TOLERANCE * abs(ref[name])
            cells.append(f"{value:.4f}{' ✗' if off and s != args.scales[0] else ''}")
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\n## moment ของ loss ที่ W = 1 (คำทำนาย: CV ∝ 1/√s, autocorr ไม่ขยับ)")
    print("| moment (จริง) | " + " | ".join(f"x{s}" for s in args.scales) + " |")
    print("|---|" + "---|" * len(args.scales))
    for name in ("cv_loss_rate", "autocorr_loss_cycle", "corr_loss_y_lag0", "rel_sigma_loans"):
        real_value = next(m["value"] for m in real if m["name"] == name)
        cells = []
        for s in args.scales:
            row = next(r for r in moment_rows[s]["W=1"] if r["name"] == name)
            cells.append(f"{row['model_median']:.2f}")
        print(f"| {name} ({real_value:.2f}) | " + " | ".join(cells) + " |")
    cv1 = next(r for r in moment_rows[args.scales[0]]["W=1"] if r["name"] == "cv_loss_rate")
    print(
        "คาด CV: "
        + ", ".join(
            f"x{s} = {cv1['model_median'] / np.sqrt(s / args.scales[0]):.2f}" for s in args.scales
        )
    )

    print("\n## จำนวนข้อที่ผ่านชุดตรวจจาก 8")
    print("| kernel | " + " | ".join(f"x{s}" for s in args.scales) + " |")
    print("|---|" + "---|" * len(args.scales))
    for label in kernels:
        print(f"| {label} | " + " | ".join(str(passes[s][label]) for s in args.scales) + " |")

    print(
        "\n## ตัวชี้วัดเสริม (**post-hoc ไม่ใช่เกณฑ์ที่ตั้งไว้**): มัธยฐานของโมเดลอยู่ใน CI 95% ของข้อมูลจริง กี่ข้อจาก 8"
    )
    print("เกณฑ์ p5–p95 ของโมเดลเสื่อมเมื่อ N มาก (แถบแคบจน noise หาย ค่าจริงซึ่งเป็นตัวอย่างสั้นเดียวหลุดแถบได้)")
    print("| kernel | " + " | ".join(f"x{s}" for s in args.scales) + " |")
    print("|---|" + "---|" * len(args.scales))
    for label in kernels:
        print(f"| {label} | " + " | ".join(str(inside[s][label]) for s in args.scales) + " |")


if __name__ == "__main__":
    main()
