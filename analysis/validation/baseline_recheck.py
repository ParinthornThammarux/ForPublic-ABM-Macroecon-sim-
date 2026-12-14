"""ตรวจฐานปัจจุบันซ้ำหลังเปิด sub-agent (งานข้อ 2 ขั้น 1: ล้มละลาย / loss / ความผันผวน)

    uv run python analysis/validation/baseline_recheck.py --seeds 24 --jobs 10
    uv run python analysis/validation/baseline_recheck.py --part scale --scales 1 5 10 \
        --scale-seeds 12 6 4

ตัวเลขใน Plan.md §10.3 วัดบนฐานก่อนเปิด sub-agent (firm ล้ม 12.5 ครั้ง/run)
สคริปต์นี้วัดซ้ำบนฐานที่ระบุ เป็นการวัดอย่างเดียว (ไม่แก้โมเดล ไม่ใช่การ calibrate)
ผลของรอบ 2026-12-08: docs/validation/out_of_sample.md ท้ายไฟล์

ส่วน `failure`: อัตราล้ม (ต่อ firm-ไตรมาส ไม่ใช่ต่อปี), สัดส่วน C-firm และ
  corr(firm ล้มที่ t+k, cycle ของ GDP ที่ t): k < 0 = ล้มนำ GDP, k > 0 = ล้มตามหลัง GDP
  (cycle = HP λ = 1600 ของ log GDP จริง ไตรมาส 300–600)
ส่วน `bands`: สัดส่วนความแปรปรวนของ cycle ตามย่านความถี่ (< 6 / 6–32 / > 32 ไตรมาส)
  ใช้หน้าต่าง 140 ไตรมาสเท่ากับ `cycle_sources.py` และข้อมูลจริง (เทียบกับฐานเดิมได้ตรงๆ)
ส่วน `profit`: กำไร firm รวม ÷ GDP ตามวัฏจักรไหม: corr(cycle ของสัดส่วนกำไร, cycle ของ log GDP จริง)
  เทียบสหรัฐฯ (FRED: CP = กำไรหลังภาษีของบริษัท, GDP, GDPC1; 1985Q1–2019Q4)
  ถ้ากำไรไม่ขยับตามวัฏจักร firm ก็ไม่ล้มตามวัฏจักร
ส่วน `inventory`: GDP ของโมเดลนับจากการผลิต (รวมการเปลี่ยน inventory) วัดว่าวัฏจักร GDP มาจาก
  การเปลี่ยน inventory กี่ส่วน (Cov(cycle ΔInv, cycle GDP)/Var(cycle GDP)) เทียบสหรัฐฯ
  (FRED CBIC1/GDPC1) และ corr ของกำไร ÷ GDP เมื่อตัด inventory ออก (final sales; CBI = Δ ตัวเงิน)
ส่วน `scale`: คูณจำนวน agent (ยกเว้น bank) แล้วดูว่า σ ของ cycle ลดตาม 1/√N หรือไม่
  (ถ้าลด = noise รายตัวจากประชากรเล็ก ไม่ใช่วัฏจักรรวม) พร้อมอัตราล้มต่อ firm-ไตรมาส
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import WINDOW, WINDOW_STARTS
from cycle_sources import band_shares, model_windows

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble
from abm.observers.moments import hp_filter

LAGS = range(-4, 9)
SERIES = (("gdp_real", True), ("investment_real", True), ("unemployment_rate", False))
US_BANDS = {"gdp_real": "6/64/30", "investment_real": "5/67/28", "unemployment_rate": "1/52/47"}


def scaled(base: ModelConfig, scale: int) -> ModelConfig:
    """คูณประชากรทุกกลุ่มยกเว้น bank (จำนวน bank ไม่ใช่ส่วนของ noise ที่ลดตามขนาด) และตัด intervention"""
    data = base.model_dump()
    population = {
        key: value if key == "n_banks" else value * scale
        for key, value in base.population.model_dump().items()
    }
    data["population"] = {**data["population"], **population}
    data["interventions"] = []
    data["simulation"] = {**data["simulation"], "periods": 600}
    return ModelConfig.model_validate(data)


def lagged_corr(failures: np.ndarray, cycle: np.ndarray, lag: int) -> float | None:
    if lag >= 0:
        a, b = failures[lag:], cycle[: len(cycle) - lag]
    else:
        a, b = failures[:lag], cycle[-lag:]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def part_failure(ensemble: object, n_firms: int) -> None:
    sl = slice(300, 600)
    failures = ensemble.metric("firm_failures")[:, sl]
    consumption = ensemble.metric("firm_failures_consumption")[:, sl]
    rate = failures.mean() / n_firms
    print("== อัตราล้ม (ไตรมาส 300–600)")
    print(
        f"ล้ม {failures.sum(1).mean():.1f} ครั้ง/run = {rate:.2%} ต่อ firm-ไตรมาส "
        f"(≈ {4 * rate:.1%} ต่อปี), C-firm {consumption.sum() / failures.sum():.0%}"
    )
    cycles = np.array([hp_filter(np.log(g))[1] for g in ensemble.metric("gdp_real")[:, sl]])
    print("== corr(ล้ม ที่ t+k, cycle GDP ที่ t) เฉลี่ยข้าม seed (k > 0: ล้มตามหลัง GDP)")
    for lag in LAGS:
        values = [lagged_corr(f, c, lag) for f, c in zip(failures, cycles, strict=True)]
        values = np.array([v for v in values if v is not None])
        negative = np.mean(values < 0)
        print(f"k={lag:+d}: {values.mean():+.3f} (ติดลบ {negative:.0%} ของ seed)")
    final_cycles = np.array(
        [hp_filter(np.log(final_sales_real(ensemble, i)[sl]))[1] for i in range(failures.shape[0])]
    )
    print("== corr(ล้ม ที่ t+k, cycle ของ final sales จริง ที่ t) (GDP ตัด Δ inventory)")
    for lag in LAGS:
        values = [lagged_corr(f, c, lag) for f, c in zip(failures, final_cycles, strict=True)]
        values = np.array([v for v in values if v is not None])
        print(f"k={lag:+d}: {values.mean():+.3f} (ติดลบ {np.mean(values < 0):.0%} ของ seed)")


def part_bands(ensemble: object) -> None:
    print("== สัดส่วนความแปรปรวนของ cycle < 6 / 6–32 / > 32 ไตรมาส (มัธยฐานข้ามหน้าต่าง 140 ไตรมาส)")
    for name, log in SERIES:
        shares = np.median([band_shares(w) for w in model_windows(ensemble, name, log=log)], axis=0)
        print(f"{name}: {np.round(shares, 2)}  (สหรัฐฯ % {US_BANDS[name]})")


def part_profit(ensemble: object) -> None:
    from fetch_validation_moments import END, START, fred, quarter_start

    print("== กำไร firm รวม ÷ GDP ตามวัฏจักรไหม: corr(cycle สัดส่วนกำไร, cycle log GDP จริง)")
    values = []
    for profit, nominal, real in zip(
        ensemble.metric("profit_total"),
        ensemble.metric("gdp_nominal"),
        ensemble.metric("gdp_real"),
        strict=True,
    ):
        for start in WINDOW_STARTS:
            window = slice(start, start + WINDOW)
            share = hp_filter(profit[window] / nominal[window])[1]
            values.append(np.corrcoef(share, hp_filter(np.log(real[window]))[1])[0, 1])
    low, mid, high = np.percentile(values, [5, 50, 95])
    print(f"โมเดล: มัธยฐาน {mid:+.2f} [p5 {low:+.2f}, p95 {high:+.2f}] ({len(values)} หน้าต่าง)")
    series = {n: {quarter_start(d): v for d, v in fred(n)} for n in ("CP", "GDP", "GDPC1")}
    keys = sorted(
        k for k in series["CP"] if START <= k <= END and all(k in s for s in series.values())
    )
    share = np.array([series["CP"][k] / series["GDP"][k] for k in keys])
    log_gdp = np.log([series["GDPC1"][k] for k in keys])
    print(f"สหรัฐฯ 1985–2019: {np.corrcoef(hp_filter(share)[1], hp_filter(log_gdp)[1])[0, 1]:+.2f}")


def final_sales_real(ensemble: object, seed: int) -> np.ndarray:
    """GDP จริงที่ตัดการเปลี่ยน inventory (= ยอดขายสุดท้ายจริง + ค่าจ้างภาครัฐจริง)"""
    metric = ensemble.metric
    exports = metric("exports_real")[seed] if "exports_real" in ensemble.columns else 0.0
    sales = (
        metric("consumption_real")[seed]
        + metric("government_purchases_real")[seed]
        + metric("investment_real")[seed]
        + exports
    )
    inventory = metric("production_real")[seed] - sales
    return metric("gdp_real")[seed] - inventory


def quartile_failure_rates(failures: np.ndarray, cycles: np.ndarray) -> tuple[float, float]:
    """จำนวนล้มเฉลี่ยต่อไตรมาสในไตรมาสที่ cycle ต่ำสุด/สูงสุด 25% (จัดอันดับภายในแต่ละ seed)"""
    n = failures.shape[1] // 4
    order = np.argsort(cycles, axis=1)
    worst = np.take_along_axis(failures, order[:, :n], axis=1).mean()
    best = np.take_along_axis(failures, order[:, -n:], axis=1).mean()
    return float(worst), float(best)


def spread(values: list[float]) -> str:
    low, mid, high = np.percentile(values, [5, 50, 95])
    return f"{mid:+.2f} [p5 {low:+.2f}, p95 {high:+.2f}]"


def part_inventory(ensemble: object) -> None:
    from fetch_validation_moments import END, START, fred, quarter_start

    print("== วัฏจักร GDP มาจากการเปลี่ยน inventory กี่ส่วน และกำไรเมื่อตัด inventory ออก")
    metric = ensemble.metric
    exports = metric("exports_real") if "exports_real" in ensemble.columns else 0.0
    shares, profit_all, profit_final, sigma_gdp, sigma_final = [], [], [], [], []
    for seed in range(metric("gdp_real").shape[0]):
        row = {
            name: metric(name)[seed]
            for name in (
                "gdp_real",
                "gdp_nominal",
                "production_real",
                "consumption_real",
                "government_purchases_real",
                "investment_real",
                "profit_total",
                "price_domestic",
                "consumption_nominal",
                "government_purchases_nominal",
                "investment_nominal",
            )
        }
        sales_real = (
            row["consumption_real"] + row["government_purchases_real"] + row["investment_real"]
        )
        sales_real = sales_real + (exports[seed] if not np.isscalar(exports) else exports)
        inventory_real = row["production_real"] - sales_real
        final_real = row["gdp_real"] - inventory_real
        public_wages = (row["gdp_real"] - row["production_real"]) * row["price_domestic"]
        final_nominal = (
            row["consumption_nominal"]
            + row["government_purchases_nominal"]
            + row["investment_nominal"]
            + public_wages
        )
        for start in WINDOW_STARTS:
            w = slice(start, start + WINDOW)
            gdp_cycle = hp_filter(row["gdp_real"][w])[1]
            shares.append(
                np.cov(hp_filter(inventory_real[w])[1], gdp_cycle)[0, 1] / np.var(gdp_cycle, ddof=1)
            )
            y_all = hp_filter(np.log(row["gdp_real"][w]))[1]
            profit_all.append(
                np.corrcoef(hp_filter(row["profit_total"][w] / row["gdp_nominal"][w])[1], y_all)[
                    0, 1
                ]
            )
            y_final = hp_filter(np.log(final_real[w]))[1]
            sigma_gdp.append(np.std(y_all, ddof=1))
            sigma_final.append(np.std(y_final, ddof=1))
            profit_final.append(
                np.corrcoef(hp_filter(row["profit_total"][w] / final_nominal[w])[1], y_final)[0, 1]
            )
    print(f"โมเดล: ส่วนของ Var(cycle GDP) ที่มาจาก ΔInventory = {spread(shares)}")
    print(f"โมเดล: corr(กำไร ÷ GDP, GDP) = {spread(profit_all)}")
    print(f"โมเดล: corr(กำไร ÷ final sales, final sales) = {spread(profit_final)}")
    print(
        f"โมเดล: σ(cycle log GDP) = {np.median(sigma_gdp):.4f}, "
        f"σ(cycle log final sales) = {np.median(sigma_final):.4f}"
    )
    series = {
        n: {quarter_start(d): v for d, v in fred(n)} for n in ("CP", "GDP", "GDPC1", "CBI", "CBIC1")
    }
    keys = sorted(
        k for k in series["CP"] if START <= k <= END and all(k in s for s in series.values())
    )

    def get(name: str) -> np.ndarray:
        return np.array([series[name][k] for k in keys])

    gdp_cycle = hp_filter(get("GDPC1"))[1]
    share = np.cov(hp_filter(get("CBIC1"))[1], gdp_cycle)[0, 1] / np.var(gdp_cycle, ddof=1)
    final_real, final_nominal = get("GDPC1") - get("CBIC1"), get("GDP") - get("CBI")
    all_corr = np.corrcoef(
        hp_filter(get("CP") / get("GDP"))[1], hp_filter(np.log(get("GDPC1")))[1]
    )[0, 1]
    final_corr = np.corrcoef(
        hp_filter(get("CP") / final_nominal)[1], hp_filter(np.log(final_real))[1]
    )[0, 1]
    print(f"สหรัฐฯ: ส่วนของ Var(cycle GDP) ที่มาจาก ΔInventory = {share:+.2f}")
    print(f"สหรัฐฯ: corr(กำไร ÷ GDP, GDP) = {all_corr:+.2f}")
    print(f"สหรัฐฯ: corr(กำไร ÷ final sales, final sales) = {final_corr:+.2f}")
    sigma_us_gdp = np.std(hp_filter(np.log(get("GDPC1")))[1], ddof=1)
    sigma_us_final = np.std(hp_filter(np.log(final_real))[1], ddof=1)
    print(f"สหรัฐฯ: σ(cycle log GDP) = {sigma_us_gdp:.4f}, σ(final sales) = {sigma_us_final:.4f}")


def part_scale(base: ModelConfig, scales: list[int], seeds: list[int], jobs: int) -> None:
    print("== σ ของ cycle และย่านความถี่เมื่อคูณประชากร (σ ∝ 1/√N = noise รายตัว)")
    first_sigma: dict[str, float] = {}
    for scale, n_seeds in zip(scales, seeds, strict=True):
        config = scaled(base, scale)
        ensemble = run_ensemble(config, range(1, n_seeds + 1), n_jobs=jobs)
        n_firms = config.population.n_cfirms + config.population.n_kfirms
        rate = ensemble.metric("firm_failures")[:, 300:].mean() / n_firms
        print(f"x{scale} ({n_seeds} seed, {n_firms} firm): ล้ม {rate:.2%} ต่อ firm-ไตรมาส")
        failures = ensemble.metric("firm_failures")[:, 300:600]
        cycles = np.array(
            [hp_filter(np.log(g))[1] for g in ensemble.metric("gdp_real")[:, 300:600]]
        )
        by_lag = []
        for lag in range(-2, 5):
            values = [lagged_corr(f, c, lag) for f, c in zip(failures, cycles, strict=True)]
            by_lag.append(np.mean([v for v in values if v is not None]))
        print("  corr(ล้ม ที่ t+k, cycle GDP ที่ t) k=-2..4: " + " ".join(f"{v:+.2f}" for v in by_lag))
        final_cycles = np.array(
            [
                hp_filter(np.log(final_sales_real(ensemble, i)[300:600]))[1]
                for i in range(failures.shape[0])
            ]
        )
        for label, series in (("GDP", cycles), ("final sales", final_cycles)):
            worst, best = quartile_failure_rates(failures, series)
            print(
                f"  อัตราล้มเมื่อ cycle {label} ต่ำสุด 25% / สูงสุด 25%: "
                f"{worst:.3f} / {best:.3f} ต่อไตรมาส (อัตราส่วน {worst / best:.2f})"
            )
        for name, log in SERIES:
            windows = model_windows(ensemble, name, log=log)
            sigma = float(np.median([np.std(w, ddof=1) for w in windows]))
            shares = np.median([band_shares(w) for w in windows], axis=0)
            first_sigma.setdefault(name, sigma)
            expected = first_sigma[name] / np.sqrt(scale / scales[0])
            bands = np.round(shares, 2)
            print(f"  {name}: σ {sigma:.4f} (คาด 1/√N {expected:.4f}) ย่านความถี่ {bands}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument(
        "--part", choices=("all", "failure", "bands", "profit", "inventory", "scale"), default="all"
    )
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--scale-seeds", type=int, nargs="+", default=[12, 6, 4])
    args = parser.parse_args()
    base = load_config(args.config)
    print(f"config: {args.config}")
    if args.part in ("all", "failure", "bands", "profit", "inventory"):
        config = scaled(base, 1)
        ensemble = run_ensemble(config, range(1, args.seeds + 1), n_jobs=args.jobs)
        if args.part in ("all", "failure"):
            part_failure(ensemble, config.population.n_cfirms + config.population.n_kfirms)
        if args.part in ("all", "bands"):
            part_bands(ensemble)
        if args.part in ("all", "profit"):
            part_profit(ensemble)
        if args.part in ("all", "inventory"):
            part_inventory(ensemble)
    if args.part in ("all", "scale"):
        part_scale(base, args.scales, args.scale_seeds, args.jobs)


if __name__ == "__main__":
    main()
