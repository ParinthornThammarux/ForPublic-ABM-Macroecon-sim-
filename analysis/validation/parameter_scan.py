"""สำรวจ parameter ที่มีอยู่: ได้ facts สูงพร้อมการล้มที่ตอบสนองวัฏจักรหรือไม่ (งานข้อ 2, 2026-12-08)

    uv run python analysis/validation/parameter_scan.py --seeds 25 --jobs 10

เป็น **การสำรวจ ไม่ใช่การ calibrate รอบสุดท้าย** (ผู้ใช้สั่ง calibrate รอบเดียวหลังแก้กลไก) รายงานทุกจุดที่ลอง
ไม่ปรับเกณฑ์หลังเห็นผล ไม่เปลี่ยน `calibrated.toml`

**เกณฑ์ที่ตั้งก่อนรัน** จุดเป็น "candidate" ต่อเมื่อผ่านครบทุกข้อ:
 1. stylized facts (Plan.md §7.2) ≥ 9 จาก 10 ข้อ (ค่าเฉลี่ยข้าม 25 seed: `stylized.evaluate`)
 2. ทุก run จบโดย SFC ผ่าน
 3. ว่างงานเฉลี่ยไตรมาส 300–600 อยู่ใน 3.5–8%
 4. อัตราล้ม ≥ 0.10% ต่อ firm-ไตรมาส (ฐานก่อนเปิด sub-agent 0.035%: ต้องมีการล้มพอให้เห็นความสัมพันธ์)
 5. จำนวนล้มเมื่อ cycle ต่ำสุด 25% ÷ สูงสุด 25% ≥ 1.5 ทั้ง cycle ของ GDP จริงและของ final sales จริง
    (เกณฑ์ภายในของการสำรวจ ไม่ได้มาจากข้อมูลจริง: ยังไม่มีเป้าความเป็นวัฏจักรของการล้มที่ดึงจากต้นทาง)
รายงานเสริมที่ไม่ใช้คัด: corr(ล้ม, GDP) lag 0, σ(GDP cycle) เทียบสหรัฐฯ 0.0101, สินเชื่อ/GDP, CR มัธยฐาน (ดูว่า
โครงสร้างการเงินไม่พัง: Calvo ค่าจ้างเคยทำให้สินเชื่อ/GDP 0.26 → 0.14 และ CR 0.18 → 0.89)

**ขั้น 1 (กริด 27 จุด):** σ_a (`productivity_dispersion`) ∈ {0, 0.05, 0.10} ×
 θ_p (`price_adjust_probability`) ∈ {0.3, 0.6, 1.0} ×
 θ_w (`wage_adjust_probability`) ∈ {0.18, 0.5, 1.0} จาก `--config`
**ขั้น 2 (ทำเฉพาะเมื่อ `--stage2`):** ทุกจุดของขั้น 1 ที่ผ่านเกณฑ์ 1–3 (ถ้าน้อยกว่า 3 จุด เพิ่มจุดที่ facts สูงสุด
 ตามลำดับจนครบ 3) คูณ γ1 (`investment_profit_weight`) ∈ {0.5, 1, 1.5} ×
 `expectation_speed` ∈ {0.5, 1, 1.5}
 (ไม่เกิน 1) จุดอ้างอิง 2 จุด (ฐานปัจจุบัน และฐานก่อนเปิด sub-agent) รันด้วยเสมอ
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from baseline_recheck import quartile_failure_rates

from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError, run_julia_many
from abm.observers.moments import hp_filter
from abm.observers.stylized import evaluate, stylized_statistics

SIGMA_A = (0.0, 0.05, 0.10)
THETA_P = (0.3, 0.6, 1.0)
THETA_W = (0.18, 0.5, 1.0)
GAMMA_MULTIPLIERS = (0.5, 1.0, 1.5)
EXPECTATION_MULTIPLIERS = (0.5, 1.0, 1.5)
SIGMA_GDP_US = 0.0101
MIN_FACTS, UNEMPLOYMENT_BAND, MIN_FAILURE_RATE, MIN_RATIO = 9, (0.035, 0.08), 0.001, 1.5


def configured(base: ModelConfig, overrides: dict[str, dict[str, float]]) -> ModelConfig:
    data = base.model_dump()
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    data["interventions"] = []
    return ModelConfig.model_validate(data)


def final_sales(macro: pd.DataFrame) -> np.ndarray:
    """GDP จริงที่ตัดการเปลี่ยน inventory ออก (production − ยอดขายจริง)"""
    sales = macro.consumption_real + macro.government_purchases_real + macro.investment_real
    if "exports_real" in macro.columns:
        sales = sales + macro.exports_real
    return (macro.gdp_real - (macro.production_real - sales)).to_numpy()


def evaluate_facts(config: ModelConfig, runs: list, seeds: list[int]) -> tuple[int, list[int]]:
    """จำนวนข้อที่ผ่านจาก 10 และเลขข้อที่ตก (ค่าเฉลี่ยข้าม seed เหมือน stylized_facts.py)"""
    rows = []
    for run in runs:
        macro, burn_in = run.result.macro, config.simulation.burn_in
        stats = stylized_statistics(macro, burn_in, run.units_sold, run.is_capital_firm)
        stats["firm_failure_rate"] = float(
            macro.iloc[burn_in:].firm_failures.sum()
            / ((len(macro) - burn_in) * run.units_sold.size)
        )
        rows.append(stats)
    table = evaluate(pd.DataFrame(rows, index=seeds))
    return int(table["ผ่าน"].sum()), [int(n) for n in table.loc[~table["ผ่าน"], "#"]]


def evaluate_point(base: ModelConfig, overrides: dict, seeds: list[int], jobs: int) -> dict:
    config = configured(base, overrides)
    n_firms = config.population.n_cfirms + config.population.n_kfirms
    try:
        runs = run_julia_many(config, seeds, jobs)
    except EngineError as error:
        return {"ok": False, "error": str(error)[:60]}
    macros = [r.result.macro for r in runs]
    facts_passed, failed = evaluate_facts(config, runs, seeds)
    late = [m.iloc[300:] for m in macros]
    failures = np.array([m.firm_failures.to_numpy() for m in late])
    gdp = np.array([hp_filter(np.log(m.gdp_real.to_numpy()))[1] for m in late])
    final = np.array([hp_filter(np.log(final_sales(m)[300:]))[1] for m in macros])
    worst_g, best_g = quartile_failure_rates(failures, gdp)
    worst_f, best_f = quartile_failure_rates(failures, final)
    corr0 = [np.corrcoef(f, c)[0, 1] for f, c in zip(failures, gdp, strict=True) if f.std() > 0]
    result = {
        "ok": True,
        "facts": facts_passed,
        "failed": failed,
        "unemployment": float(np.mean([m.unemployment_rate.mean() for m in late])),
        "failure_rate": float(failures.mean() / n_firms),
        "ratio_gdp": worst_g / best_g,
        "ratio_final": worst_f / best_f,
        "corr0": float(np.mean(corr0)),
        "sigma_gdp": float(np.median(gdp.std(axis=1, ddof=1)) / SIGMA_GDP_US),
        "loans_to_gdp": float(np.mean([m.loans_to_gdp.mean() for m in late])),
        "cr_median": float(np.mean([m.bank_capital_ratio_median.mean() for m in late])),
    }
    result["criteria"] = (
        result["facts"] >= MIN_FACTS,
        UNEMPLOYMENT_BAND[0] <= result["unemployment"] <= UNEMPLOYMENT_BAND[1],
        result["failure_rate"] >= MIN_FAILURE_RATE,
        result["ratio_gdp"] >= MIN_RATIO and result["ratio_final"] >= MIN_RATIO,
    )
    return result


def row(label: str, r: dict) -> str:
    if not r["ok"]:
        return f"{label} | ไม่จบ: {r['error']}"
    marks = "".join("✓" if c else "✗" for c in r["criteria"])
    candidate = "CANDIDATE" if all(r["criteria"]) else ""
    return (
        f"{label} | {r['facts']}/10 (ตก {r['failed']}) | {r['unemployment']:.1%} | "
        f"{r['failure_rate']:.2%} | {r['ratio_gdp']:.2f} / {r['ratio_final']:.2f} | "
        f"{r['corr0']:+.2f} | {r['sigma_gdp']:.2f} | {r['loans_to_gdp']:.3f} | "
        f"{r['cr_median']:.2f} | {marks} {candidate}"
    )


HEADER = (
    "จุด | facts (ข้อที่ตก) | ว่างงาน | ล้ม/firm-ไตรมาส | ล้มแย่÷ดี GDP / final sales | corr(ล้ม, GDP) "
    "| σ(GDP)/สหรัฐฯ | สินเชื่อ/GDP | CR มัธยฐาน | เกณฑ์ facts/ว่างงาน/ล้ม/วัฏจักร"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument(
        "--legacy", type=Path, default=Path("configs/variants/calibrated_no_subagents.toml")
    )
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--stage2", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/parameter_scan"))
    args = parser.parse_args()
    base = load_config(args.config)
    seeds = list(range(1, args.seeds + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    def record(label: str, config: ModelConfig, overrides: dict) -> dict:
        r = evaluate_point(config, overrides, seeds, args.jobs)
        print(row(label, r), flush=True)
        records.append({"label": label, **{k: v for k, v in r.items() if k != "criteria"}})
        return r

    print(f"config: {args.config}  seeds: {args.seeds}")
    print(HEADER)
    record("ref: ฐานปัจจุบัน", base, {})
    record("ref: ฐานก่อนเปิด sub-agent", load_config(args.legacy), {})
    print("-- ขั้น 1: σ_a × θ_p × θ_w")
    stage1 = {}
    for sigma, tp, tw in itertools.product(SIGMA_A, THETA_P, THETA_W):
        overrides = {
            "firms": {
                "productivity_dispersion": sigma,
                "price_adjust_probability": tp,
                "wage_adjust_probability": tw,
            }
        }
        stage1[(sigma, tp, tw)] = record(f"σ_a={sigma} θ_p={tp} θ_w={tw}", base, overrides)
    pd.DataFrame(records).to_csv(args.out / "stage1.csv", index=False)
    if not args.stage2:
        return

    ok = {k: v for k, v in stage1.items() if v["ok"]}
    chosen = [k for k, v in ok.items() if all(v["criteria"][:2])]
    for k in sorted(ok, key=lambda key: -ok[key]["facts"]):
        if len(chosen) >= 3:
            break
        if k not in chosen:
            chosen.append(k)
    print(f"-- ขั้น 2: γ1 × expectation_speed บน {len(chosen)} จุดของขั้น 1")
    f = base.firms
    for sigma, tp, tw in chosen:
        for g, e in itertools.product(GAMMA_MULTIPLIERS, EXPECTATION_MULTIPLIERS):
            overrides = {
                "firms": {
                    "productivity_dispersion": sigma,
                    "price_adjust_probability": tp,
                    "wage_adjust_probability": tw,
                    "investment_profit_weight": f.investment_profit_weight * g,
                    "expectation_speed": min(1.0, f.expectation_speed * e),
                }
            }
            record(f"σ_a={sigma} θ_p={tp} θ_w={tw} γ1×{g} E×{e}", base, overrides)
    pd.DataFrame(records).to_csv(args.out / "stage2.csv", index=False)


if __name__ == "__main__":
    main()
