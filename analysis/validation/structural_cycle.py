"""แยก noise ของจำนวน agent ออกจากวัฏจักรรวมเชิงโครงสร้าง (Plan.md §10.3; ขั้น 1 ของแผน 2026-12-09)

    uv run python analysis/validation/structural_cycle.py collect --jobs 10  # รัน + เก็บผล
    uv run python analysis/validation/structural_cycle.py analyze            # fit + ตาราง

เกณฑ์ตั้งก่อนรันอยู่ใน docs/validation/out_of_sample.md หัวข้อ "วัฏจักรรวมเชิงโครงสร้าง"
ไม่แก้โมเดล ไม่เปลี่ยน configs/calibrated.toml

- ขนาด ×s คูณประชากรทุกกลุ่มยกเว้น bank (`baseline_recheck.scaled`)
- σ² ต่อหน้าต่าง 140 ไตรมาส (เริ่ม 300 และ 440) ของ cycle HP λ = 1600 ของ log (ว่างงาน: ระดับ)
- fit σ²(s) = a + b/s ด้วย WLS ถ่วงน้ำหนัก 1/Var ของค่าเฉลี่ย σ² ต่อขนาด (น้ำหนักคงที่จากตัวอย่างจริง
  ไม่คำนวณใหม่ในแต่ละ bootstrap) a ถูกตัดที่ 0; CI 95% bootstrap ข้าม seed 2000 ครั้ง
"""

import argparse
import json
from pathlib import Path

import numpy as np
from baseline_recheck import scaled
from cycle_sources import band_shares
from fetch_validation_moments import END, START, fred, quarter_start
from real_cycle_volatility import real_series, sigma

from abm.config import load_config
from abm.experiments.runner import Ensemble, run_ensemble
from abm.observers.moments import autocorrelation, hp_filter

WINDOW = 140
WINDOW_STARTS = (300, 440)
SCALES = {1: 24, 2: 24, 5: 16, 10: 12, 20: 8}  # ขนาด: จำนวน seed (seed = 1..n)
OUT = Path("outputs/structural_cycle")
VARIABLES = (
    ("gdp", "gdp_real", True),
    ("consumption", "consumption_real", True),
    ("investment", "investment_real", True),
    ("unemployment", "unemployment_rate", False),
)
N_BOOT = 2000
NOISE_TARGET = 0.25  # ส่วน noise ของ GDP ที่ยอมรับเพื่อเลือก N*
RATIO_LOW, RATIO_HIGH = 0.7, 1.4
BOOT_SEED = 20261209


def collect(scales: list[int], jobs: int, config_path: Path) -> None:
    base = load_config(config_path)
    for scale in scales:
        directory = OUT / f"x{scale}"
        if (directory / "ensemble.parquet").exists():
            print(f"×{scale}: มีผลแล้ว ข้าม", flush=True)
            continue
        seeds = range(1, SCALES[scale] + 1)
        ensemble = run_ensemble(scaled(base, scale), seeds, n_jobs=jobs)
        ensemble.save(directory)
        print(f"×{scale}: เสร็จ {len(seeds)} seed", flush=True)


def cycle_of(series: np.ndarray, *, log: bool) -> np.ndarray | None:
    if log and np.any(series <= 0):
        return None
    return hp_filter(np.log(series) if log else series)[1]


def window_stats(ens: Ensemble, seed: int, start: int) -> dict[str, float] | None:
    """สถิติของหน้าต่างเดียว คืน None ถ้าเศรษฐกิจล่ม (GDP ≤ 0 ในหน้าต่าง)"""
    sl = slice(start, start + WINDOW)
    m = ens.metric
    out: dict[str, float] = {}
    cycles: dict[str, np.ndarray] = {}
    for name, column, log in VARIABLES:
        cycle = cycle_of(m(column)[seed][sl], log=log)
        if cycle is None:
            return None
        cycles[name] = cycle
        out[f"var_{name}"] = float(np.var(cycle, ddof=1))
    for name in ("gdp", "investment", "unemployment"):
        for label, share in zip(("lt6", "mid", "gt32"), band_shares(cycles[name]), strict=True):
            out[f"band_{name}_{label}"] = share
    out["autocorr_gdp"] = float(autocorrelation(cycles["gdp"], 1))
    out["rel_c"] = float(np.std(cycles["consumption"], ddof=1) / np.std(cycles["gdp"], ddof=1))
    out["rel_i"] = float(np.std(cycles["investment"], ddof=1) / np.std(cycles["gdp"], ddof=1))
    out["unemployment_mean"] = float(np.mean(m("unemployment_rate")[seed][sl]))
    # ส่วนของ Var(cycle GDP) ที่มาจาก ΔInventory (เหมือน baseline_recheck.part_inventory)
    exports = m("exports_real")[seed] if "exports_real" in ens.columns else 0.0
    sales = (
        m("consumption_real")[seed]
        + m("government_purchases_real")[seed]
        + m("investment_real")[seed]
        + exports
    )
    inventory = m("production_real")[seed] - sales
    gdp_level_cycle = hp_filter(m("gdp_real")[seed][sl])[1]
    out["inventory_share"] = float(
        np.cov(hp_filter(inventory[sl])[1], gdp_level_cycle)[0, 1] / np.var(gdp_level_cycle, ddof=1)
    )
    final = m("gdp_real")[seed] - inventory
    final_cycle = cycle_of(final[sl], log=True)
    out["var_final_sales"] = (
        float(np.var(final_cycle, ddof=1)) if final_cycle is not None else np.nan
    )
    return out


def seed_table(ens: Ensemble) -> tuple[list[dict[str, float]], int]:
    """สถิติต่อ seed (เฉลี่ยข้ามหน้าต่างของ seed นั้น) และจำนวนหน้าต่างที่ล่ม"""
    rows, collapsed = [], 0
    for seed in range(ens.n_seeds):
        windows = [window_stats(ens, seed, s) for s in WINDOW_STARTS]
        good = [w for w in windows if w is not None]
        collapsed += len(windows) - len(good)
        if good:
            rows.append({k: float(np.nanmean([w[k] for w in good])) for k in good[0]})
    return rows, collapsed


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """WLS ของ y = a + b x คืน (a ตัดที่ 0, b) ถ้า a < 0 fit ใหม่ผ่านจุดกำเนิด y = b x"""
    design = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(weight)
    (a, b), *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    if a < 0:
        b = float(np.sum(weight * x * y) / np.sum(weight * x * x))
        a = 0.0
    return float(a), float(b)


def us_reference() -> dict[str, float]:
    real = real_series()
    ref = {
        f"sigma_{name}": sigma(real[key], log=(name != "unemployment"))
        for name, key in (
            ("gdp", "gdp"),
            ("consumption", "consumption"),
            ("investment", "investment"),
            ("unemployment", "unemployment"),
        )
    }
    for name, key in (
        ("gdp", "gdp"),
        ("investment", "investment"),
        ("unemployment", "unemployment"),
    ):
        cycle = hp_filter(np.log(real[key]) if name != "unemployment" else real[key])[1]
        for label, share in zip(("lt6", "mid", "gt32"), band_shares(cycle), strict=True):
            ref[f"band_{name}_{label}"] = share
    gdp_cycle = hp_filter(np.log(real["gdp"]))[1]
    ref["autocorr_gdp"] = float(autocorrelation(gdp_cycle, 1))
    ref["rel_c"] = ref["sigma_consumption"] / ref["sigma_gdp"]
    ref["rel_i"] = ref["sigma_investment"] / ref["sigma_gdp"]
    # ส่วนของ ΔInventory ใน Var(cycle GDP) สหรัฐฯ (FRED CBIC1/GDPC1)
    series = {n: {quarter_start(d): v for d, v in fred(n)} for n in ("GDPC1", "CBIC1")}
    keys = sorted(k for k in series["GDPC1"] if START <= k <= END and k in series["CBIC1"])
    gdp = hp_filter(np.array([series["GDPC1"][k] for k in keys]))[1]
    inv = hp_filter(np.array([series["CBIC1"][k] for k in keys]))[1]
    ref["inventory_share"] = float(np.cov(inv, gdp)[0, 1] / np.var(gdp, ddof=1))
    return ref


def analyze(scales: list[int]) -> None:
    ref = us_reference()
    tables, collapsed = {}, {}
    for scale in scales:
        tables[scale], collapsed[scale] = seed_table(Ensemble.load(OUT / f"x{scale}"))
    rng = np.random.default_rng(BOOT_SEED)
    inv_scale = np.array([1.0 / s for s in scales])
    result: dict[str, dict] = {}

    print("## σ ของ cycle ต่อขนาด (มัธยฐานข้าม seed; หน่วยเดียวกับ σ สหรัฐฯ)\n")
    header = "| ขนาด | seed ที่ใช้ | หน้าต่างล่ม | " + " | ".join(v[0] for v in VARIABLES) + " |"
    print(header + "\n|" + "---|" * (3 + len(VARIABLES)))
    for scale in scales:
        cells = [
            f"{np.median(np.sqrt([r[f'var_{n}'] for r in tables[scale]])):.4f}"
            for n, _, _ in VARIABLES
        ]
        print(
            f"| ×{scale} | {len(tables[scale])} | {collapsed[scale]} | " + " | ".join(cells) + " |"
        )
    print(
        "| สหรัฐฯ | | | " + " | ".join(f"{ref[f'sigma_{n}']:.4f}" for n, _, _ in VARIABLES) + " |\n"
    )

    print("## ส่วนโครงสร้าง a^½ จาก fit σ²(s) = a + b/s\n")
    print("| ตัวแปร | a^½ [CI 95%] | a^½ ÷ σ สหรัฐฯ [CI] | b^½ (σ ของ noise ที่ ×1) | คำตัดสิน |")
    print("|---|---|---|---|---|")
    noise_share: dict[str, np.ndarray] = {}
    for name, _, _ in VARIABLES:
        data = [np.array([r[f"var_{name}"] for r in tables[s]]) for s in scales]
        mean = np.array([d.mean() for d in data])
        var_mean = np.array([d.var(ddof=1) / len(d) for d in data])
        weight = 1.0 / var_mean
        a, b = fit(inv_scale, mean, weight)
        boots = []
        for _ in range(N_BOOT):
            resampled = np.array([rng.choice(d, size=len(d), replace=True).mean() for d in data])
            boots.append(fit(inv_scale, resampled, weight))
        a_boot = np.sqrt(np.array([x[0] for x in boots]))
        lo, hi = np.percentile(a_boot, [2.5, 97.5])
        ratio = np.sqrt(a) / ref[f"sigma_{name}"]
        r_lo, r_hi = lo / ref[f"sigma_{name}"], hi / ref[f"sigma_{name}"]
        if name == "gdp":
            verdict = (
                "ยืนยัน (อ่อน)" if r_hi < RATIO_LOW else "ปฏิเสธ" if r_lo >= RATIO_LOW else "สรุปไม่ได้"
            )
        else:
            verdict = "-"
        noise_share[name] = (b * inv_scale) / (a + b * inv_scale)
        result[name] = {
            "a_sqrt": float(np.sqrt(a)), "a_sqrt_ci": [float(lo), float(hi)],
            "ratio_to_us": float(ratio), "ratio_ci": [float(r_lo), float(r_hi)],
            "b_sqrt": float(np.sqrt(b)), "noise_share": noise_share[name].tolist(),
            "verdict": verdict,
        }  # fmt: skip
        print(
            f"| {name} | {np.sqrt(a):.4f} [{lo:.4f}, {hi:.4f}] "
            f"| {ratio:.2f} [{r_lo:.2f}, {r_hi:.2f}] "
            f"| {np.sqrt(b):.4f} | {verdict} |"
        )

    print("\n## ส่วน noise ของ σ² ตาม fit (b/s)/(a + b/s)\n")
    print("| ตัวแปร | " + " | ".join(f"×{s}" for s in scales) + " |\n|" + "---|" * (1 + len(scales)))
    for name, _, _ in VARIABLES:
        print(f"| {name} | " + " | ".join(f"{x:.0%}" for x in noise_share[name]) + " |")
    candidates = [s for s, x in zip(scales, noise_share["gdp"], strict=True) if x <= NOISE_TARGET]
    n_star = min(candidates) if candidates else 10
    print(
        f"\nN\\* ตามกฎที่ตั้งไว้ (noise ของ GDP ≤ {NOISE_TARGET:.0%}): "
        + (f"×{n_star}" if candidates else "ไม่มีขนาดใดถึง ใช้ ×10")
    )
    result["n_star"] = {"scale": n_star, "reached": bool(candidates)}

    print("\n## รูปร่างของวัฏจักรต่อขนาด (ค่าเฉลี่ยข้าม seed) เทียบสหรัฐฯ\n")
    keys = (
        ("band_gdp_lt6", "GDP คาบ<6"), ("band_gdp_mid", "GDP 6–32"), ("band_gdp_gt32", "GDP >32"),
        ("band_investment_lt6", "ลงทุน <6"), ("band_unemployment_lt6", "ว่างงาน <6"),
        ("inventory_share", "ส่วน ΔInv"), ("autocorr_gdp", "autocorr GDP"),
        ("rel_c", "σC/σY"), ("rel_i", "σI/σY"), ("unemployment_mean", "ว่างงานเฉลี่ย"),
    )  # fmt: skip
    print("| ขนาด | " + " | ".join(label for _, label in keys) + " |\n|" + "---|" * (1 + len(keys)))
    for scale in scales:
        cells = [f"{np.mean([r[k] for r in tables[scale]]):.2f}" for k, _ in keys]
        print(f"| ×{scale} | " + " | ".join(cells) + " |")
    print("| สหรัฐฯ | " + " | ".join(f"{ref[k]:.2f}" if k in ref else "-" for k, _ in keys) + " |")
    (OUT / "summary.json").write_text(
        json.dumps({"reference": ref, "result": result}, indent=2, ensure_ascii=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "analyze"))
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--scales", type=int, nargs="+", default=list(SCALES))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.scales, args.jobs, args.config)
    else:
        analyze(args.scales)


if __name__ == "__main__":
    main()
