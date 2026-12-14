"""ผลข้างเคียงของบริเวณ candidate จากการสแกน parameter (งานข้อ 2, 2026-12-08)

    uv run python analysis/validation/side_effects.py --part replicate --jobs 10
    uv run python analysis/validation/side_effects.py --part policy --jobs 10

ที่มา: `parameter_scan.py` พบ candidate 5 จุดบนฐาน σ_a = 0, θ_p = 1.0, θ_w = 0.18 ทั้งที่ θ_p = 1 และ
σ_a = 0 คือปิดราคาหนืดกับ productivity dispersion (docs/validation/out_of_sample.md ท้ายไฟล์)
สคริปต์นี้ **ไม่แก้โมเดลและไม่ใช่การ calibrate** ไม่เปลี่ยน `calibrated.toml` รายงานทุกจุดที่ลอง

**เกณฑ์ที่ตั้งก่อนรัน** (ไม่ปรับหลังเห็นผล)

ส่วน A (`--part replicate`) ซ้ำบน seed ใหม่ 101–150 (สแกนใช้ seed 1–25) พร้อม CI
 จุดที่ทดสอบ: 5 candidate ของสแกน และ θ_p ∈ {0.6, 0.7, 0.8, 0.9} ที่ γ1 ×1, expectation_speed ×0.5
 (σ_a = 0, θ_w = 0.18 ทุกจุด) รวมจุดอ้างอิง 2 จุด (ฐานปัจจุบัน, ฐานก่อนเปิด sub-agent)
 "ผ่าน A" = เกณฑ์ 1–4 ของสแกนครบ (facts ≥ 9, ว่างงาน 3.5–8%, ล้ม ≥ 0.10% ต่อ firm-ไตรมาส,
 ล้มแย่÷ดี ≥ 1.5 ทั้ง GDP และ final sales) **และ** ขอบล่าง CI 95% (bootstrap ข้าม seed 2000 ครั้ง)
 ของอัตราส่วนทั้งสองตัว > 1.0

ส่วน B (รายงานเสริม ไม่ใช้คัด) facts รายข้อ, moment ของ inflation และความผันผวนของจุดเดียวกัน

ส่วน C (`--part policy`) ผลนโยบายเทียบฐานปัจจุบัน ทำเฉพาะจุดที่ผ่าน A (อ่านจาก replicate.json)
 rate_hike และ tax_cut ตาม `configs/scenarios/` (t₀ = 300) seed 1–40
 baseline/scenario ใช้ seed ชุดเดียวกัน ช่วง Q0–3, Q4–11, Q12–39 (ตาม configs/robustness/policy.toml)
 และ Q40–99 (เพิ่มเอง: ผลระยะยาวของ rate_hike)
 metric ฝั่งเศรษฐกิจจริง 6 ตัว: gdp_real, consumption_real, investment_real, unemployment_rate,
 inflation_yoy, real_wage นับเฉพาะ cell ที่ผลของฐานปัจจุบันมีนัยสำคัญ (CI 95% ไม่คร่อม 0)
 จัดประเภทด้วย `robustness.classify` (confirmed / weak / unclear / reversed เทียบฐานปัจจุบัน)
 ผ่าน C = ไม่มี cell reversed **และ** confirmed ≥ 75% ของ cell ที่นับ (`min_confirmed_share` เดิม)
 รายงานทุก cell ที่ไม่ confirmed และอัตราส่วนขนาด (ผลจุดใหม่ ÷ ผลฐานปัจจุบัน)

ส่วน D (`--part decompose`, เพิ่มหลังเห็นผล A–C: diagnostic ไม่มีเกณฑ์ผ่านตก) ปิดทีละตัวบนฐานปัจจุบัน
 (σ_a = 0, θ_p = 1, expectation_speed ×0.5 และคู่/ชุดสาม; θ_w = 0.18 คงเดิม) ดูว่าตัวไหนทำให้เงินเฟ้อนิ่ง
 ขนาด firm สมมาตร และล้มเป็นวัฏจักร seed 101–150 เหมือนส่วน A

ส่วน E (`--part scale`, ตั้งเกณฑ์ก่อนรัน 2026-12-08) SD ของ inflation y/y (ไตรมาส 300–600)
 ที่ประชากร ×1, ×5, ×10
 (คูณทุกกลุ่มยกเว้น bank; seed 101–150 / 101–112 / 101–108) ของ 2 config: ฐานปัจจุบัน และ candidate
 (σ_a = 0, θ_p = 1, θ_w = 0.18, E ×0.5) สมมติฐาน: SD ของฐานปัจจุบันเป็น noise ของ N = 120 firm
 ตัดสิน: noise เป็นส่วนใหญ่ถ้า SD(×10) ≤ 0.5 × SD(×1) (ลดตาม 1/√N ได้ 0.32); เป็นโครงสร้างถ้า ≥ 0.8 ×;
 อยู่ระหว่างนั้น = ผสม รายงานเสริม: ค่าที่ fit SD²(N) = a + b/N (a = ส่วนโครงสร้าง; 3 จุด 2 parameter)

ส่วน F (`--part pd`, ตั้งเกณฑ์ก่อนรัน 2026-12-08) ตัวเลือกคัดสินเชื่อด้วย PD (Plan.md §5.17)
 บนฐานปัจจุบัน (σ_a = 0.2 คงเดิม)
 3 ชุดที่เคยทดลองบนฐานก่อนเปิด sub-agent ยกเฉพาะส่วน [banks]/[firms] ของ variant มาทับ:
 (1) `pd_consumption` (2) `pd` + OCF ที่คาดของ K-firm (3) `pd_consumption` + หลักประกัน + slope β = 20 +
 ไม่นับดอกเบี้ยเงินฝากใน OCF (calibrated_credit_pd_slope_ocf) × expectation_speed ×1 และ ×0.5 = 6 จุด
 seed 101–150 "ผ่าน F" = เกณฑ์ A ครบ (facts ≥ 9, ว่างงาน 3.5–8%, ล้ม ≥ 0.10%, อัตราส่วนล้มแย่÷ดี ≥ 1.5 ทั้งสอง,
 ขอบล่าง CI > 1.0) **และ** ไม่มี seed ที่ล่ม (ว่างงานเฉลี่ย 100 ไตรมาสสุดท้ายของ run > 10%: นิยามเดียวกับ
 docs/features/credit_pd.md) รายงานเสริม: inflation SD, skew ขนาด firm, สินเชื่อ/GDP, CR
 (PD เคยเปลี่ยนโครงสร้างสินเชื่อ)
 ถ้าเริ่มต้นเศรษฐกิจไม่ได้ (ValueError) รายงานว่าเริ่มไม่ได้ ไม่นับว่าผ่าน ไม่ปรับ parameter ของ PD เพิ่ม

ข้อจำกัดที่ตั้งใจ: C ตรวจว่าการเปลี่ยนฐานเปลี่ยนผลนโยบายหรือไม่ ไม่ได้ตรวจว่าฐานไหนถูก (ฐานปัจจุบันเอง
มีผลที่ FRAGILE บางช่วง: docs/robustness/robustness_policy_beta10.md) และ loss ของ bank (ชุด held-out
สหรัฐฯ 1985–2019) ไม่ได้อยู่ในสคริปต์นี้ เพราะต้องใช้ตรวจจุดที่เลือกแล้วเท่านั้น
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from baseline_recheck import scaled
from parameter_scan import (
    MIN_FACTS,
    MIN_FAILURE_RATE,
    MIN_RATIO,
    SIGMA_GDP_US,
    UNEMPLOYMENT_BAND,
    configured,
    final_sales,
)

from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError, run_julia_many
from abm.experiments.robustness import classify, is_significant, window_effects
from abm.experiments.runner import baseline_of, run_ensemble
from abm.observers.moments import hp_filter
from abm.observers.stylized import evaluate, stylized_statistics

FROM = 300
REPLICATE_SEEDS = list(range(101, 151))
POLICY_SEEDS = list(range(1, 41))
SHARED = {"productivity_dispersion": 0.0, "wage_adjust_probability": 0.18}
# (θ_p, ตัวคูณ γ1, ตัวคูณ expectation_speed)
POINTS = (
    (1.0, 0.5, 0.5),
    (1.0, 0.5, 1.0),
    (1.0, 1.0, 0.5),
    (1.0, 1.0, 1.0),
    (1.0, 1.5, 0.5),
    (0.6, 1.0, 0.5),
    (0.7, 1.0, 0.5),
    (0.8, 1.0, 0.5),
    (0.9, 1.0, 0.5),
)
BOOTSTRAP = 2000
POLICY_SCENARIOS = ("tax_cut", "rate_hike")
POLICY_METRICS = (
    "gdp_real",
    "consumption_real",
    "investment_real",
    "unemployment_rate",
    "inflation_yoy",
    "real_wage",
)
POLICY_WINDOWS = ((0, 4), (4, 12), (12, 40), (40, 100))
POLICY_PERIODS = FROM + 100
MIN_CONFIRMED_SHARE = 0.75
STAT_COLUMNS = (
    "autocorr_gdp",
    "sigma_c_rel",
    "sigma_i_rel",
    "corr_pi_u",
    "corr_okun",
    "corr_beveridge",
    "corr_credit_y",
    "corr_bankruptcy_y",
    "skew_firm_size",
    "kurtosis_firm_growth",
    "unemployment_mean",
    "inflation_mean",
)


def label(theta_p: float, g: float, e: float) -> str:
    return f"θ_p={theta_p} γ1×{g} E×{e}"


def point_overrides(base: ModelConfig, theta_p: float, g: float, e: float) -> dict:
    f = base.firms
    return {
        "firms": {
            **SHARED,
            "price_adjust_probability": theta_p,
            "investment_profit_weight": f.investment_profit_weight * g,
            "expectation_speed": min(1.0, f.expectation_speed * e),
        }
    }


def quartile_means(failures: np.ndarray, cycles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """จำนวนล้มเฉลี่ยต่อไตรมาสของแต่ละ seed ในไตรมาสที่ cycle ต่ำสุด/สูงสุด 25%"""
    n = failures.shape[1] // 4
    order = np.argsort(cycles, axis=1)
    worst = np.take_along_axis(failures, order[:, :n], axis=1).mean(axis=1)
    best = np.take_along_axis(failures, order[:, -n:], axis=1).mean(axis=1)
    return worst, best


def ratio_with_interval(worst: np.ndarray, best: np.ndarray) -> tuple[float, float, float]:
    """อัตราส่วนล้มแย่÷ดี (เฉลี่ยข้าม seed) และ CI 95% แบบ bootstrap ข้าม seed"""
    rng = np.random.default_rng(0)
    index = rng.integers(0, worst.size, size=(BOOTSTRAP, worst.size))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = worst[index].mean(axis=1) / best[index].mean(axis=1)
    boot = boot[np.isfinite(boot)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(worst.mean() / best.mean()), float(low), float(high)


def measure(config: ModelConfig, seeds: list[int], jobs: int) -> dict:
    n_firms = config.population.n_cfirms + config.population.n_kfirms
    try:
        runs = run_julia_many(config, seeds, jobs)
    except (EngineError, ValueError) as error:
        return {"ok": False, "error": str(error).splitlines()[0][:60]}
    macros = [r.result.macro for r in runs]
    burn_in = config.simulation.burn_in
    stats = []
    for run, macro in zip(runs, macros, strict=True):
        row = stylized_statistics(macro, burn_in, run.units_sold, run.is_capital_firm)
        row["firm_failure_rate"] = float(
            macro.iloc[burn_in:].firm_failures.sum() / ((len(macro) - burn_in) * n_firms)
        )
        row["inflation_sd"] = float(macro.iloc[burn_in:].inflation_yoy.std())
        stats.append(row)
    per_seed = pd.DataFrame(stats, index=seeds)
    table = evaluate(per_seed)
    late = [m.iloc[FROM:] for m in macros]
    failures = np.array([m.firm_failures.to_numpy() for m in late])
    gdp = np.array([hp_filter(np.log(m.gdp_real.to_numpy()))[1] for m in late])
    final = np.array([hp_filter(np.log(final_sales(m)[FROM:]))[1] for m in macros])
    ratio_gdp = ratio_with_interval(*quartile_means(failures, gdp))
    ratio_final = ratio_with_interval(*quartile_means(failures, final))
    corr0 = [np.corrcoef(f, c)[0, 1] for f, c in zip(failures, gdp, strict=True) if f.std() > 0]
    result = {
        "ok": True,
        "facts": int(table["ผ่าน"].sum()),
        "failed": [int(n) for n in table.loc[~table["ผ่าน"], "#"]],
        "unemployment": float(np.mean([m.unemployment_rate.mean() for m in late])),
        "failure_rate": float(failures.mean() / n_firms),
        "ratio_gdp": ratio_gdp,
        "ratio_final": ratio_final,
        "corr0": float(np.mean(corr0)),
        "sigma_gdp": float(np.median(gdp.std(axis=1, ddof=1)) / SIGMA_GDP_US),
        "loans_to_gdp": float(np.mean([m.loans_to_gdp.mean() for m in late])),
        "cr_median": float(np.mean([m.bank_capital_ratio_median.mean() for m in late])),
        "stats": per_seed.mean().to_dict(),
        "collapsed": int(sum(m.unemployment_rate.iloc[-100:].mean() > 0.10 for m in macros)),
    }
    result["criteria"] = (
        result["facts"] >= MIN_FACTS,
        UNEMPLOYMENT_BAND[0] <= result["unemployment"] <= UNEMPLOYMENT_BAND[1],
        result["failure_rate"] >= MIN_FAILURE_RATE,
        ratio_gdp[0] >= MIN_RATIO and ratio_final[0] >= MIN_RATIO,
        ratio_gdp[1] > 1.0 and ratio_final[1] > 1.0,
    )
    return result


def replicate_row(name: str, r: dict) -> str:
    if not r["ok"]:
        return f"{name} | ไม่จบ: {r['error']}"
    marks = "".join("✓" if c else "✗" for c in r["criteria"])
    verdict = "ผ่าน A" if all(r["criteria"]) else ""
    g, f = r["ratio_gdp"], r["ratio_final"]
    return (
        f"{name} | {r['facts']}/10 (ตก {r['failed']}) | {r['unemployment']:.1%} | "
        f"{r['failure_rate']:.2%} | {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}] | "
        f"{f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}] | {r['corr0']:+.2f} | {r['sigma_gdp']:.2f} | "
        f"{r['loans_to_gdp']:.3f} | {r['cr_median']:.2f} | {marks} {verdict}"
    )


def part_replicate(args: argparse.Namespace) -> None:
    base = load_config(args.config)
    print(
        f"== ส่วน A: ซ้ำบน seed {REPLICATE_SEEDS[0]}–{REPLICATE_SEEDS[-1]} ({len(REPLICATE_SEEDS)})"
    )
    print(
        "จุด | facts (ข้อที่ตก) | ว่างงาน | ล้ม/firm-ไตรมาส | ล้มแย่÷ดี GDP [CI 95%] | "
        "ล้มแย่÷ดี final sales [CI 95%] | corr(ล้ม, GDP) | σ(GDP)/สหรัฐฯ | สินเชื่อ/GDP | "
        "CR มัธยฐาน | เกณฑ์ facts/ว่างงาน/ล้ม/อัตราส่วน/CI"
    )
    results: dict[str, dict] = {}
    references = (("ref: ฐานปัจจุบัน", base), ("ref: ฐานก่อนเปิด sub-agent", load_config(args.legacy)))
    for name, config in references:
        results[name] = measure(configured(config, {}), REPLICATE_SEEDS, args.jobs)
        print(replicate_row(name, results[name]), flush=True)
    passed = []
    for theta_p, g, e in POINTS:
        name = label(theta_p, g, e)
        config = configured(base, point_overrides(base, theta_p, g, e))
        results[name] = measure(config, REPLICATE_SEEDS, args.jobs)
        print(replicate_row(name, results[name]), flush=True)
        if results[name]["ok"] and all(results[name]["criteria"]):
            passed.append(name)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replicate.json").write_text(json.dumps({"passed": passed}, ensure_ascii=False))
    print(f"\nผ่าน A: {len(passed)} จุด {passed}")
    print("\n== ส่วน B: facts (ค่าเฉลี่ยข้าม seed) และ moment ของ inflation (รายงานเสริม ไม่ใช้คัด)")
    columns = [*STAT_COLUMNS, "inflation_sd", "firm_failure_rate"]
    frame = pd.DataFrame({n: r["stats"] for n, r in results.items() if r["ok"]}).T[columns]
    print(frame.round(4).to_string())


def policy_config(scenario: str, overrides: dict) -> ModelConfig:
    config = load_config(Path("configs/scenarios") / f"{scenario}.toml")
    data = config.model_dump()
    data["simulation"]["periods"] = POLICY_PERIODS
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    return ModelConfig.model_validate(data)


def policy_effects(overrides: dict, jobs: int) -> dict[str, list[dict]]:
    """{scenario: window_effects} ของ config ที่ทับด้วย `overrides` (baseline รันครั้งเดียวร่วมกัน)"""
    configs = {s: policy_config(s, overrides) for s in POLICY_SCENARIOS}
    t0 = min(i.start for i in next(iter(configs.values())).interventions)
    base = run_ensemble(baseline_of(next(iter(configs.values()))), POLICY_SEEDS, jobs)
    return {
        scenario: window_effects(
            base, run_ensemble(config, POLICY_SEEDS, jobs), POLICY_METRICS, t0, POLICY_WINDOWS
        )
        for scenario, config in configs.items()
    }


def part_policy(args: argparse.Namespace) -> None:
    base = load_config(args.config)
    passed = json.loads((args.out / "replicate.json").read_text())["passed"]
    print(f"== ส่วน C: ผลนโยบายของจุดที่ผ่าน A ({len(passed)}) เทียบฐานปัจจุบัน seed 1–{POLICY_SEEDS[-1]}")
    if not passed:
        print("ไม่มีจุดที่ผ่าน A จึงไม่รันส่วน C ตามเกณฑ์ที่ตั้งไว้")
        return
    reference = policy_effects({}, args.jobs)
    by_label = {label(*p): p for p in POINTS}
    for name in passed:
        overrides = point_overrides(base, *by_label[name])
        candidate = policy_effects(overrides, args.jobs)
        counts = {"confirmed": 0, "weak": 0, "unclear": 0, "reversed": 0}
        skipped = 0
        lines = []
        for scenario in POLICY_SCENARIOS:
            for ref, cand in zip(reference[scenario], candidate[scenario], strict=True):
                if not is_significant(ref):
                    skipped += 1
                    continue
                verdict = classify(ref, cand)
                counts[verdict] += 1
                size = cand["mean"] / ref["mean"] if ref["mean"] else float("nan")
                lines.append(
                    f"{scenario:<9} {ref['metric']:<18} {ref['window']:<7} "
                    f"ฐานปัจจุบัน {ref['mean']:+9.4f} | จุดใหม่ {cand['mean']:+9.4f} "
                    f"[{cand['lower']:+.4f}, {cand['upper']:+.4f}] | ×{size:5.2f} | {verdict}"
                )
        total = sum(counts.values())
        share = counts["confirmed"] / total if total else float("nan")
        ok = counts["reversed"] == 0 and share >= MIN_CONFIRMED_SHARE
        print(f"\n--- {name}: {counts} (ผลฐานไม่มีนัยสำคัญ ไม่นับ {skipped} cell)")
        print(f"confirmed {share:.0%} ของ {total} cell → {'ผ่าน C' if ok else 'ไม่ผ่าน C'}")
        print("\n".join(lines))


DECOMPOSE = (
    ("ฐานปัจจุบัน", {}),
    ("σ_a = 0", {"productivity_dispersion": 0.0}),
    ("θ_p = 1", {"price_adjust_probability": 1.0}),
    ("E ×0.5", {"expectation_speed": "x0.5"}),
    ("σ_a = 0 + θ_p = 1", {"productivity_dispersion": 0.0, "price_adjust_probability": 1.0}),
    ("σ_a = 0 + E ×0.5", {"productivity_dispersion": 0.0, "expectation_speed": "x0.5"}),
    ("θ_p = 1 + E ×0.5", {"price_adjust_probability": 1.0, "expectation_speed": "x0.5"}),
    (
        "σ_a = 0 + θ_p = 1 + E ×0.5",
        {
            "productivity_dispersion": 0.0,
            "price_adjust_probability": 1.0,
            "expectation_speed": "x0.5",
        },
    ),
    (
        "σ_a = 0.1 + θ_p = 1 + E ×0.5",
        {
            "productivity_dispersion": 0.1,
            "price_adjust_probability": 1.0,
            "expectation_speed": "x0.5",
        },
    ),
)


def part_decompose(args: argparse.Namespace) -> None:
    base = load_config(args.config)
    print(f"== ส่วน D: ปิดทีละตัวบนฐานปัจจุบัน seed {REPLICATE_SEEDS[0]}–{REPLICATE_SEEDS[-1]}")
    print(
        "ตัวเลือก | ว่างงาน | inflation เฉลี่ย | inflation SD | skew ขนาด firm | kurtosis growth | "
        "ล้ม/firm-ไตรมาส | ล้มแย่÷ดี GDP [CI] | σ(GDP)/สหรัฐฯ | facts"
    )
    for name, firm_values in DECOMPOSE:
        values = {
            k: base.firms.expectation_speed * 0.5 if v == "x0.5" else v
            for k, v in firm_values.items()
        }
        r = measure(configured(base, {"firms": values}), REPLICATE_SEEDS, args.jobs)
        if not r["ok"]:
            print(f"{name} | ไม่จบ: {r['error']}")
            continue
        s, g = r["stats"], r["ratio_gdp"]
        print(
            f"{name} | {r['unemployment']:.1%} | {s['inflation_mean']:.4f} | "
            f"{s['inflation_sd']:.4f} | {s['skew_firm_size']:.2f} | "
            f"{s['kurtosis_firm_growth']:.1f} | {r['failure_rate']:.2%} | "
            f"{g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}] | {r['sigma_gdp']:.2f} | {r['facts']}/10",
            flush=True,
        )


SCALE_SEEDS = {1: REPLICATE_SEEDS, 5: REPLICATE_SEEDS[:12], 10: REPLICATE_SEEDS[:8]}
CANDIDATE_OVERRIDES = (
    ("ฐานปัจจุบัน", {}),
    (
        "candidate (σ_a=0, θ_p=1, E×0.5)",
        {
            "productivity_dispersion": 0.0,
            "price_adjust_probability": 1.0,
            "expectation_speed": "x0.5",
        },
    ),
)


def part_scale(args: argparse.Namespace) -> None:
    base = load_config(args.config)
    print("== ส่วน E: SD ของ inflation y/y เทียบจำนวน firm (ไตรมาส 300–600; ข้อมูลจริงสหรัฐฯ 0.0128)")
    print("config | ×N | seed | firm | inflation SD เฉลี่ย [p5, p95 ข้าม seed] | SD(×N)/SD(×1) | 1/√N")
    for name, firm_values in CANDIDATE_OVERRIDES:
        values = {
            k: base.firms.expectation_speed * 0.5 if v == "x0.5" else v
            for k, v in firm_values.items()
        }
        variance: dict[int, float] = {}
        first = float("nan")
        for scale, seeds in SCALE_SEEDS.items():
            config = scaled(configured(base, {"firms": values}), scale)
            runs = run_julia_many(config, seeds, args.jobs)
            sd = np.array([r.result.macro.iloc[FROM:].inflation_yoy.std() for r in runs])
            n_firms = config.population.n_cfirms + config.population.n_kfirms
            first = float(sd.mean()) if scale == 1 else first
            low, high = np.percentile(sd, [5, 95])
            variance[scale] = float(np.mean(sd**2))
            print(
                f"{name} | ×{scale} | {len(seeds)} | {n_firms} | {sd.mean():.4f} "
                f"[{low:.4f}, {high:.4f}] | {sd.mean() / first:.2f} | {1 / np.sqrt(scale):.2f}",
                flush=True,
            )
        design = np.array([[1.0, 1.0 / n] for n in variance])
        coef, *_ = np.linalg.lstsq(design, np.array(list(variance.values())), rcond=None)
        structural = float(np.sqrt(max(coef[0], 0.0)))
        ratio = np.sqrt(variance[10]) / np.sqrt(variance[1])
        verdict = "noise เป็นส่วนใหญ่" if ratio <= 0.5 else "โครงสร้าง" if ratio >= 0.8 else "ผสม"
        print(
            f"  → SD(×10)/SD(×1) ≈ {ratio:.2f}: {verdict}; fit ส่วนโครงสร้าง a^½ = {structural:.4f}"
        )


PD_VARIANTS = (
    ("PD pd_consumption", {"banks": {"credit_rationing": "pd_consumption"}}),
    (
        "PD pd + OCF ที่คาด",
        {"banks": {"credit_rationing": "pd", "pd_capital_expected_cash_flow": True}},
    ),
    (
        "PD collateral+slope20+OCF ไม่นับดอกเบี้ยฝาก",
        {
            "banks": {
                "credit_rationing": "pd_consumption",
                "pd_steady_state_probability": 0.015,
                "pd_ocf_slope": 20.0,
                "pd_ocf_excludes_deposit_interest": True,
            },
            "firms": {"fire_sale": True, "markup_reversion": 0.01},
        },
    ),
)


def part_pd(args: argparse.Namespace) -> None:
    base = load_config(args.config)
    print(f"== ส่วน F: คัดสินเชื่อด้วย PD บนฐานปัจจุบัน seed {REPLICATE_SEEDS[0]}–{REPLICATE_SEEDS[-1]}")
    print(
        "จุด | facts (ข้อที่ตก) | ว่างงาน | ล้ม/firm-ไตรมาส | ล้มแย่÷ดี GDP [CI] | "
        "ล้มแย่÷ดี final sales [CI] | ล่ม | σ(GDP)/สหรัฐฯ | สินเชื่อ/GDP | CR | inflation SD | "
        "skew ขนาด firm | ผ่าน F"
    )
    points: list[tuple[str, dict]] = [("ref: ฐานปัจจุบัน", {})]
    for name, sections in PD_VARIANTS:
        for e in (1.0, 0.5):
            merged = {k: dict(v) for k, v in sections.items()}
            merged.setdefault("firms", {})["expectation_speed"] = min(
                1.0, base.firms.expectation_speed * e
            )
            points.append((f"{name} E×{e}", merged))
    for name, overrides in points:
        r = measure(configured(base, overrides), REPLICATE_SEEDS, args.jobs)
        if not r["ok"]:
            print(f"{name} | เริ่มต้น/รันไม่ได้: {r['error']}", flush=True)
            continue
        verdict = "ผ่าน F" if all(r["criteria"]) and r["collapsed"] == 0 else ""
        g, f = r["ratio_gdp"], r["ratio_final"]
        print(
            f"{name} | {r['facts']}/10 (ตก {r['failed']}) | {r['unemployment']:.1%} | "
            f"{r['failure_rate']:.2%} | {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}] | "
            f"{f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}] | {r['collapsed']}/{len(REPLICATE_SEEDS)} | "
            f"{r['sigma_gdp']:.2f} | {r['loans_to_gdp']:.3f} | {r['cr_median']:.2f} | "
            f"{r['stats']['inflation_sd']:.4f} | {r['stats']['skew_firm_size']:.2f} | {verdict}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument(
        "--legacy", type=Path, default=Path("configs/variants/calibrated_no_subagents.toml")
    )
    parser.add_argument(
        "--part", choices=("replicate", "policy", "decompose", "scale", "pd"), required=True
    )
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("outputs/side_effects"))
    args = parser.parse_args()
    {
        "replicate": part_replicate,
        "policy": part_policy,
        "decompose": part_decompose,
        "scale": part_scale,
        "pd": part_pd,
    }[args.part](args)


if __name__ == "__main__":
    main()
