"""Validation นอกตัวอย่าง: เทียบ moment ของวัฏจักรสินเชื่อ/ความสูญเสียกับข้อมูลจริง

    uv run python analysis/validation/out_of_sample.py \
        --config configs/calibrated.toml --seeds 24 --jobs 8

เกณฑ์ **ตั้งก่อนรันโมเดล** (docs/validation/out_of_sample.md) และไม่ปรับตามผล:
- ค่าของโมเดล = moment ของแต่ละ "หน้าต่าง" ยาวเท่าข้อมูลจริง (140 ไตรมาส) จากไตรมาส [300, 440) และ
  [440, 580) ของทุก seed (ความแปรปรวนจากการสุ่มตัวอย่างของข้อมูลสั้นจึงเทียบกันได้)
- ผ่าน = ค่าจริงอยู่ใน percentile 5–95 ของ moment ข้ามหน้าต่าง และ moment นิยามได้ ≥ 90% ของหน้าต่าง
- moment ที่นิยามไม่ได้ (เช่น ไม่มีความสูญเสียเลยในหน้าต่าง) ไม่ผ่าน ไม่ตัดทิ้ง
- ความสูญเสียคือ charge-off ที่ทยอยรับรู้ W ไตรมาส (`chargeoff_rate`: Plan.md §10.3 ชั้น 0) รายงานทุก W ที่ขอ
  (ค่าเริ่มต้น 1, 4, 8, 12) ไม่เลือก W เพราะยังไม่มีแหล่งข้อมูลอิสระ W = 1 ตรงกับ `loan_loss_rate` เดิมทุกค่า
ชุด moment นี้ไม่อยู่ใน loss ของ calibrator ห้ามนำไปใส่ใน loss (ถ้า calibrate เพื่อให้ผ่านชุดนี้
ต้องหาชุดตรวจชุดใหม่ เช่นประเทศอื่น หรือช่วงเวลาอื่น)
"""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble
from abm.observers.validation_moments import (
    chargeoff_rate,
    chargeoff_rate_kernel,
    credit_loss_moments,
    kernel_from_bins,
    uniform_kernel,
)

WINDOW = 140
WINDOW_STARTS = (300, 440)
PERIODS = 600
LOW_PERCENTILE, HIGH_PERCENTILE = 5, 95
MIN_DEFINED = 0.9


def window_moments(ensemble: object, start: int, kernel: np.ndarray) -> list[dict[str, float]]:
    """moment ของทุก seed ในหน้าต่าง [start, start + WINDOW) โดย charge-off ตาม `kernel`

    charge-off คิดจากอนุกรมทั้ง run แล้วค่อยตัดหน้าต่าง (loss ก่อนหน้าต่างยังไหลเข้ามา)"""
    sl = slice(start, start + WINDOW)
    gdp = ensemble.metric("gdp_real")
    loans = ensemble.metric("loans")
    exposure = ensemble.metric("firm_default_exposure")
    loss = ensemble.metric("firm_default_loss")
    out = []
    for g, ln, ex, ls in zip(gdp, loans, exposure, loss, strict=True):
        if np.any(g[sl] <= 0) or np.any(ln[sl] <= 0):
            out.append({})  # เศรษฐกิจล่มหรือไม่มีสินเชื่อ: ทุก moment นิยามไม่ได้
            continue
        rate = chargeoff_rate_kernel(ls, ln, ex, kernel)
        out.append(credit_loss_moments(np.log(g[sl]), np.log(ln[sl]), rate[sl]))
    return out


def fdic_kernels(path: Path) -> dict[str, np.ndarray]:
    """kernel low/high จากตาราง FDIC (`configs/validation/chargeoff_timing.toml`) ถ่วงด้วย loss"""
    spec = tomllib.loads(path.read_text())
    bins = spec["bin"]
    weights = [b["n"] * b["avg_size"] * b["weighted_lgd"] for b in bins]
    kernels = {
        f"fdic_{which}": kernel_from_bins(weights, [b[f"delay_{which}"] for b in bins])
        for which in spec["kernel"]["variants"]
    }
    if "spread" in spec["kernel"].get("post_hoc_variants", []):
        # แก้หลังเห็นผล: กระจายสม่ำเสมอภายในแต่ละช่วง (กัน kernel รูปหวี) ติดป้าย post-hoc ในชื่อ
        spread_weights, spread_delays = [], []
        for b, w in zip(bins, weights, strict=True):
            delays = range(b["delay_low"], b["delay_high"])
            spread_weights += [w / len(delays)] * len(delays)
            spread_delays += list(delays)
        kernels["fdic_spread(post-hoc)"] = kernel_from_bins(spread_weights, spread_delays)
    return kernels


def check_matches_engine(ensemble: object) -> None:
    """charge-off ที่ W = 1 ต้องเท่ากับ `loan_loss_rate` ของ engine ทุกค่า (กันนิยามเพี้ยน)"""
    for i in range(ensemble.n_seeds):
        mine = chargeoff_rate(
            ensemble.metric("firm_default_loss")[i],
            ensemble.metric("loans")[i],
            ensemble.metric("firm_default_exposure")[i],
            1,
        )
        if not np.allclose(mine, ensemble.metric("loan_loss_rate")[i], rtol=1e-9, atol=1e-15):
            msg = f"chargeoff_rate(W=1) ไม่ตรง loan_loss_rate ที่ seed {ensemble.seeds[i]}"
            raise AssertionError(msg)


def compare(real: list[dict], samples: list[dict[str, float]]) -> list[dict]:
    rows = []
    for moment in real:
        name = moment["name"]
        values = np.array([s.get(name, np.nan) for s in samples], dtype=float)
        finite = values[np.isfinite(values)]
        defined = len(finite) / len(values)
        lo = hi = median = float("nan")
        if len(finite):
            lo, median, hi = np.percentile(finite, [LOW_PERCENTILE, 50, HIGH_PERCENTILE])
        inside = defined >= MIN_DEFINED and lo <= moment["value"] <= hi
        same_sign = (
            float(np.mean(np.sign(finite) == np.sign(moment["value"]))) if len(finite) else 0.0
        )
        rows.append(
            {
                "name": name,
                "real": moment["value"],
                "real_ci": (moment["ci_lo"], moment["ci_hi"]),
                "model_median": float(median),
                "model_p05": float(lo),
                "model_p95": float(hi),
                "defined": defined,
                "same_sign": same_sign,
                "pass": bool(inside),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--real", type=Path, default=Path("configs/validation/united_states.toml"))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--chargeoff-quarters",
        type=int,
        nargs="+",
        default=[1, 4, 8, 12],
        help="W: charge-off ทยอยกี่ไตรมาส (1 = loss ทันที = loan_loss_rate เดิม) รายงานทุกค่า "
        "ไม่เลือก: ยังไม่มีแหล่งข้อมูลอิสระของ W (Plan.md §10.3)",
    )
    parser.add_argument(
        "--chargeoff-timing",
        type=Path,
        default=Path("configs/validation/chargeoff_timing.toml"),
        help="kernel ของเวลาหน่วงจากหลักฐานอิสระ (FDIC) รายงานควบคู่กับ W; ใส่ none เพื่อข้าม",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="คูณจำนวน household/firm/bank (ตรวจว่าผลเกิดจากประชากรน้อยหรือจากกลไก)",
    )
    args = parser.parse_args()

    real = tomllib.loads(args.real.read_text())
    base = load_config(args.config)
    population = {k: v * args.scale for k, v in base.population.model_dump().items()}
    config = ModelConfig.model_validate(
        {
            **base.model_dump(),
            "interventions": [],
            "population": population,
            "simulation": {**base.simulation.model_dump(), "periods": PERIODS},
        }
    )
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    ensemble = run_ensemble(config, seeds, n_jobs=args.jobs)
    check_matches_engine(ensemble)
    print(f"config: {args.config}  seeds: {args.seeds}  scale: x{args.scale}")
    print(f"ข้อมูลจริง: {real['meta']['country']} {real['meta']['window']}")
    kernels: dict[str, np.ndarray] = {f"W={q}": uniform_kernel(q) for q in args.chargeoff_quarters}
    if str(args.chargeoff_timing) != "none":
        kernels.update(fdic_kernels(args.chargeoff_timing))
    results: dict[str, list[dict]] = {}
    for label, kernel in kernels.items():
        samples = [m for start in WINDOW_STARTS for m in window_moments(ensemble, start, kernel)]
        rows = compare(real["moment"], samples)
        results[label] = rows
        mean_delay = float(np.dot(np.arange(len(kernel)), kernel))
        print(
            f"\n### charge-off {label} (เวลาหน่วงเฉลี่ย {mean_delay:.1f} ไตรมาส; "
            f"{len(samples)} หน้าต่าง x {WINDOW})"
        )
        print("| moment | จริง [CI 95%] | โมเดล มัธยฐาน [p5, p95] | นิยามได้ | เครื่องหมายตรง | ผล |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            print(
                f"| {r['name']} | {r['real']:.3f} [{r['real_ci'][0]:.2f}, {r['real_ci'][1]:.2f}] "
                f"| {r['model_median']:.3f} [{r['model_p05']:.2f}, {r['model_p95']:.2f}] "
                f"| {r['defined']:.0%} | {r['same_sign']:.0%} "
                f"| {'ผ่าน' if r['pass'] else 'ไม่ผ่าน'} |"
            )
        print(f"ผ่าน {sum(r['pass'] for r in rows)}/{len(rows)}")
    print(
        "\nสรุป: "
        + ", ".join(f"{k}: {sum(r['pass'] for r in v)}/{len(v)}" for k, v in results.items())
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"config": str(args.config), "scale": args.scale, "results": results}
        args.out.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
