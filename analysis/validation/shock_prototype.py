"""ต้นแบบ shock ร่วมของการบริโภค (Plan.md §10.4 ข้อ 1) โดยไม่แตะ engine

    uv run python analysis/validation/shock_prototype.py selftest
    uv run python analysis/validation/shock_prototype.py run --jobs 10
    uv run python analysis/validation/shock_prototype.py report

เกณฑ์ตั้งก่อนรันใน docs/validation/out_of_sample.md หัวข้อ "ต้นแบบ shock ร่วม" กริดตายตัว รายงานทุกช่อง
shock = AR(1) z_t บวกเข้า α₁₀ ทุกไตรมาสผ่าน intervention (เส้นทางสร้างจาก numpy เหมือนกันทุกขนาด N ต่อ seed)
นอกโมเดล (กฎข้อ 5 ใช้กับโค้ดโมเดล; โมเดลจริงจะใช้ stream ใหม่) ไม่แก้ config ในไฟล์
"""

import argparse
import json

import numpy as np
from real_cycle_volatility import real_series, sigma
from structural_ablation import BASE
from structural_addback import a_hat
from structural_cycle import BOOT_SEED, N_BOOT, OUT, seed_table

from abm.config import ModelConfig, load_config
from abm.engine.pool import get_pool
from abm.engine.run import run_julia
from abm.experiments.runner import Ensemble, _julia_array
from abm.observers.moments import (
    autocorrelation,
    correlation,
    cyclical_component,
    hp_filter,
    relative_std,
)

DIR = OUT / "shock"
SHOCK_SEED = 20261209
PARAMETER = "households.propensity_to_consume_income"
PERIODS = 600
BURN_IN = 300
GRID = [(rho, sd) for rho in (0.5, 0.9) for sd in (0.005, 0.01, 0.02)]
SEEDS = {1: 24, 2: 12, 5: 10, 10: 12}
SMALL, LARGE = 2, 5
XL = 10  # ขั้นเสริม (docs/validation/out_of_sample.md "ขั้นเสริมที่ ×10")
RATIO_LOW, RATIO_HIGH = 0.7, 1.4
COMPARABLE_SHIFT = 0.015
SHAPE_LIMITS = {"band_gdp_lt6": 0.20, "inventory_share": 0.36}
AUTOCORR_MIN = 0.6


def cell_name(rho: float, sd: float) -> str:
    return f"rho{rho}_sd{sd}"


def shock_path(seed: int, rho: float, sd: float) -> np.ndarray:
    """z_t (t = 0..599), z_0 = 0, sd(z) = sd ที่สถานะนิ่ง (σ_z = sd √(1 − ρ²)) ไม่ขึ้นกับขนาดประชากร"""
    rng = np.random.default_rng([SHOCK_SEED, seed])
    eps = rng.standard_normal(PERIODS)
    z = np.zeros(PERIODS)
    innovation = sd * np.sqrt(1.0 - rho**2)
    for t in range(1, PERIODS):
        z[t] = rho * z[t - 1] + innovation * eps[t]
    return z


def shocked_config(base: ModelConfig, seed: int, rho: float, sd: float, scale: int) -> tuple:
    """(config ที่ขยายประชากร ×scale พร้อม shock ของ seed นี้, สัดส่วนไตรมาสที่ถูก clip)"""
    alpha = base.households.propensity_to_consume_income
    raw = alpha + shock_path(seed, rho, sd)
    values = np.clip(raw, 0.0, 1.0)
    interventions = [
        {"parameter": PARAMETER, "start": t, "end": t + 1, "value": float(values[t])}
        for t in range(1, PERIODS)
    ]
    data = base.model_dump()
    population = {
        key: value if key == "n_banks" else value * scale
        for key, value in base.population.model_dump().items()
    }
    data["population"] = {**data["population"], **population}
    data["interventions"] = interventions
    data["simulation"] = {**data["simulation"], "periods": PERIODS}
    return ModelConfig.model_validate(data), float(np.mean(raw != values))


def run_cell_scale(base: ModelConfig, rho: float, sd: float, scale: int, jobs: int) -> tuple:
    seeds = list(range(1, SEEDS[scale] + 1))
    built = [shocked_config(base, s, rho, sd, scale) for s in seeds]
    runs = get_pool(jobs).run(
        [(cfg, s) for (cfg, _), s in zip(built, seeds, strict=True)],
        progress=None,
        finalize=lambda _, outcome: _julia_array(outcome),
    )
    ens = Ensemble(
        seeds=tuple(seeds),
        columns=runs[0][1],
        values=np.stack([values for values, _, _ in runs]),
        config_hash="",
        elapsed_seconds=tuple(e for _, _, e in runs),
    )
    return ens, float(np.mean([clip for _, clip in built]))


def facts_row(ens: Ensemble, seed: int) -> dict[str, float]:
    """สถิติของ facts ที่วัดได้จากอนุกรมรวมของ 1 run (ตรรกะเดียวกับ stylized_statistics; ข้อ 8–9 ไม่วัด)"""
    macro = ens.frame().loc[ens.seeds[seed]].iloc[BURN_IN:]
    y = cyclical_component(macro["gdp_real"])
    return {
        "autocorr_gdp": float(autocorrelation(y, 1)),
        "sigma_c_rel": float(relative_std(cyclical_component(macro["consumption_real"]), y)),
        "sigma_i_rel": float(relative_std(cyclical_component(macro["investment_real"]), y)),
        "corr_pi_u": float(
            correlation(
                hp_filter(macro["inflation_yoy"].fillna(0.0))[1],
                hp_filter(macro["unemployment_rate"])[1],
            )
        ),
        "corr_okun": float(
            correlation(
                macro["unemployment_rate"].diff().dropna().to_numpy(),
                np.log(macro["gdp_real"]).diff().dropna().to_numpy(),
            )
        ),
        "corr_beveridge": float(
            correlation(
                hp_filter(macro["vacancy_rate"])[1], hp_filter(macro["unemployment_rate"])[1]
            )
        ),
        "corr_credit_y": float(correlation(cyclical_component(macro["loans"].clip(lower=1e-6)), y)),
        "corr_bankruptcy_y": float(correlation(hp_filter(macro["firm_failures"])[1], y)),
        "unemployment_mean": float(macro["unemployment_rate"].mean()),
        "inflation_mean": float(macro["inflation_yoy"].mean()),
    }


def facts_pass(mean: dict[str, float]) -> dict[int, bool]:
    return {
        1: mean["autocorr_gdp"] > 0.6,
        2: mean["sigma_c_rel"] < 1.0 < mean["sigma_i_rel"],
        3: mean["corr_pi_u"] < 0,
        4: mean["corr_okun"] < 0,
        5: mean["corr_beveridge"] < 0,
        6: mean["corr_credit_y"] > 0,
        7: mean["corr_bankruptcy_y"] < 0,
        10: 0.02 <= mean["unemployment_mean"] <= 0.15 and -0.02 <= mean["inflation_mean"] <= 0.10,
    }


def summarize(ens: Ensemble, clipped: float) -> dict:
    rows, collapsed = seed_table(ens)
    out = {key: [r[key] for r in rows] for key in rows[0]} if rows else {}
    out["collapsed_windows"] = collapsed
    out["clipped_fraction"] = clipped
    out["facts"] = [facts_row(ens, i) for i in range(ens.n_seeds)]
    return out


def selftest() -> None:
    """sd = 0 (intervention ที่ค่าเท่าเดิม) ต้องตรง run ที่ไม่มี intervention ทุกบิต"""
    base = load_config(BASE)
    plain = ModelConfig.model_validate(
        {
            **base.model_dump(),
            "interventions": [],
            "simulation": {**base.simulation.model_dump(), "periods": PERIODS},
        }
    )
    reference = run_julia(plain, 1).macro
    cfg, _ = shocked_config(base, 1, 0.9, 0.0, 1)
    shocked = run_julia(cfg, 1).macro
    same = bool(np.array_equal(reference["gdp_real"].to_numpy(), shocked["gdp_real"].to_numpy()))
    print(f"selftest: sd = 0 ตรงกับ run ที่ไม่มี intervention ทุกบิต (gdp_real): {same}")
    shifted, clip = shocked_config(base, 1, 0.9, 0.01, 1)
    on = run_julia(shifted, 1).macro
    print(
        "selftest: sd = 0.01 ต่างจากฐาน:",
        not np.array_equal(reference["gdp_real"].to_numpy(), on["gdp_real"].to_numpy()),
        f"(clip {clip:.1%})",
    )
    if not same:
        raise SystemExit("ต้นแบบเปลี่ยนโมเดลโดยไม่ตั้งใจ: หยุด")


def run(jobs: int) -> None:
    base = load_config(BASE)
    DIR.mkdir(parents=True, exist_ok=True)
    for rho, sd in GRID:
        path = DIR / f"{cell_name(rho, sd)}.json"
        if path.exists():
            print(f"{cell_name(rho, sd)}: มีผลแล้ว ข้าม", flush=True)
            continue
        result = {}
        for scale in (1, SMALL, LARGE):
            ens, clipped = run_cell_scale(base, rho, sd, scale, jobs)
            result[str(scale)] = summarize(ens, clipped)
            print(
                f"{cell_name(rho, sd)} ×{scale}: เสร็จ {SEEDS[scale]} seed (clip {clipped:.2%})",
                flush=True,
            )
        path.write_text(json.dumps(result))


def run10(jobs: int) -> None:
    """ขั้นเสริม: รันทุกช่องที่ ×10 (12 seed) แยกไฟล์ `x10_<ช่อง>.json` ไม่แตะผลเดิมของ ×1/×2/×5"""
    base = load_config(BASE)
    DIR.mkdir(parents=True, exist_ok=True)
    for rho, sd in GRID:
        path = DIR / f"x10_{cell_name(rho, sd)}.json"
        if path.exists():
            print(f"{cell_name(rho, sd)} ×{XL}: มีผลแล้ว ข้าม", flush=True)
            continue
        ens, clipped = run_cell_scale(base, rho, sd, XL, jobs)
        path.write_text(json.dumps(summarize(ens, clipped)))
        print(f"{cell_name(rho, sd)} ×{XL}: เสร็จ {SEEDS[XL]} seed (clip {clipped:.2%})", flush=True)


def v0_reference() -> dict:
    """ฐานปัจจุบัน (ไม่มี shock) ที่ ×1 และ ×5 จากข้อมูลขั้น 1 ด้วยฟังก์ชันเดียวกัน"""
    out = {}
    for scale in (1, LARGE):
        ens = Ensemble.load(OUT / f"x{scale}")
        out[str(scale)] = summarize(ens, 0.0)
    return out


def mean_facts(block: dict) -> dict[str, float]:
    keys = block["facts"][0].keys()
    return {k: float(np.mean([f[k] for f in block["facts"]])) for k in keys}


def report() -> None:
    sigma_us = sigma(real_series()["gdp"], log=True)
    v0 = v0_reference()
    v0_facts = facts_pass(mean_facts(v0["1"]))
    reference_unemployment = float(np.mean(v0[str(LARGE)]["unemployment_mean"]))
    print(
        f"ฐานปัจจุบัน: facts ที่ผ่าน (วัดได้ 8 ข้อ) = {sum(v0_facts.values())}/8 "
        f"ตก: {[k for k, v in v0_facts.items() if not v]}"
    )
    print(f"ว่างงาน ×5 = {reference_unemployment:.1%}; σ สหรัฐฯ (GDP) = {sigma_us:.4f}\n")
    rng = np.random.default_rng(BOOT_SEED)
    print(
        "| ρ_z | sd(z) | clip | â^½ ÷ σ สหรัฐฯ [CI â>0] | P1 | คาบ<6 | ΔInv | autocorr | P2 "
        "| ว่างงาน ×5 | P3 | facts ×1 ผ่าน | ตก | P4 | ผ่านครบ |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rho, sd in GRID:
        path = DIR / f"{cell_name(rho, sd)}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        small = np.array(data[str(SMALL)]["var_gdp"])
        large = np.array(data[str(LARGE)]["var_gdp"])
        point = a_hat(small, large)
        boots = [
            a_hat(rng.choice(small, small.size), rng.choice(large, large.size))
            for _ in range(N_BOOT)
        ]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ratio = np.sqrt(max(point, 0.0)) / sigma_us
        p1 = RATIO_LOW <= ratio <= RATIO_HIGH and lo > 0
        shape = {
            k: float(np.mean(data[str(LARGE)][k]))
            for k in ("band_gdp_lt6", "inventory_share", "autocorr_gdp")
        }
        p2 = (
            shape["band_gdp_lt6"] <= SHAPE_LIMITS["band_gdp_lt6"]
            and shape["inventory_share"] <= SHAPE_LIMITS["inventory_share"]
            and shape["autocorr_gdp"] > AUTOCORR_MIN
        )
        unemployment = float(np.mean(data[str(LARGE)]["unemployment_mean"]))
        p3 = abs(unemployment - reference_unemployment) <= COMPARABLE_SHIFT
        passed = facts_pass(mean_facts(data["1"]))
        failed = [k for k, v in passed.items() if not v]
        p4 = sum(passed.values()) >= sum(v0_facts.values())
        clip = float(data[str(LARGE)]["clipped_fraction"])
        ok = p1 and p2 and p3 and p4
        print(
            f"| {rho} | {sd} | {clip:.1%} | {ratio:.2f} [{lo:+.1e}, {hi:+.1e}] "
            f"| {'ใช่' if p1 else 'ไม่'} | {shape['band_gdp_lt6']:.2f} "
            f"| {shape['inventory_share']:.2f} | {shape['autocorr_gdp']:.2f} "
            f"| {'ใช่' if p2 else 'ไม่'} | {unemployment:.1%} | {'ใช่' if p3 else 'ไม่'} "
            f"| {sum(passed.values())}/8 | {failed} | {'ใช่' if p4 else 'ไม่'} "
            f"| {'**ผ่าน**' if ok else 'ไม่'} |"
        )


def a_hat_two(small: np.ndarray, large: np.ndarray, s_small: int, s_large: int) -> float:
    """ตัวประมาณสองขนาด: σ²(s) = a + b/s → â = (s_L σ̄²_L − s_S σ̄²_S)/(s_L − s_S)"""
    return float((s_large * large.mean() - s_small * small.mean()) / (s_large - s_small))


def report10() -> None:
    """ตารางของขั้นเสริมที่ ×10 ตามเกณฑ์ P1′–P3′ (P4 ใช้ผลเดิมที่ ×1)"""
    sigma_us = sigma(real_series()["gdp"], log=True)
    v0 = v0_reference()
    v0_facts = facts_pass(mean_facts(v0["1"]))
    base10 = summarize(Ensemble.load(OUT / f"x{XL}"), 0.0)
    shape_keys = ("band_gdp_lt6", "inventory_share", "autocorr_gdp")
    base_shape = {k: float(np.mean(base10[k])) for k in shape_keys}
    base_unemployment = float(np.mean(base10["unemployment_mean"]))
    print(
        f"ฐาน (ไม่มี shock) ที่ ×{XL} ({len(base10['var_gdp'])} seed): "
        + ", ".join(f"{k} = {v:.2f}" for k, v in base_shape.items())
        + f", ว่างงาน {base_unemployment:.1%}; σ สหรัฐฯ (GDP) = {sigma_us:.4f}\n"
    )
    rng = np.random.default_rng(BOOT_SEED)
    print(
        "| ρ_z | sd(z) | clip | â^½ ÷ σ สหรัฐฯ [CI â] | P1′ | noise ×10 | คาบ<6 | ΔInv | autocorr "
        "| P2′ | ว่างงาน ×10 | P3′ | P4 (เดิม) | ผ่านที่ ×10 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    trends = []
    for rho, sd in GRID:
        old = json.loads((DIR / f"{cell_name(rho, sd)}.json").read_text())
        new_path = DIR / f"x10_{cell_name(rho, sd)}.json"
        if not new_path.exists():
            continue
        new = json.loads(new_path.read_text())
        small = np.array(old[str(SMALL)]["var_gdp"])
        large = np.array(new["var_gdp"])
        point = a_hat_two(small, large, SMALL, XL)
        boots = [
            a_hat_two(rng.choice(small, small.size), rng.choice(large, large.size), SMALL, XL)
            for _ in range(N_BOOT)
        ]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ratio = np.sqrt(max(point, 0.0)) / sigma_us
        p1 = RATIO_LOW <= ratio <= RATIO_HIGH and lo > 0
        a = max(point, 0.0)
        b = (small.mean() - a) * SMALL
        noise = (b / XL) / (a + b / XL)
        shape = {k: float(np.mean(new[k])) for k in shape_keys}
        p2 = (
            shape["band_gdp_lt6"] <= SHAPE_LIMITS["band_gdp_lt6"]
            and shape["inventory_share"] <= SHAPE_LIMITS["inventory_share"]
            and shape["autocorr_gdp"] > AUTOCORR_MIN
        )
        unemployment = float(np.mean(new["unemployment_mean"]))
        p3 = abs(unemployment - base_unemployment) <= COMPARABLE_SHIFT
        p4 = sum(facts_pass(mean_facts(old["1"])).values()) >= sum(v0_facts.values())
        ok = p1 and p2 and p3 and p4
        print(
            f"| {rho} | {sd} | {new['clipped_fraction']:.1%} "
            f"| {ratio:.2f} [{lo:+.1e}, {hi:+.1e}] | {'ใช่' if p1 else 'ไม่'} | {noise:.0%} "
            f"| {shape['band_gdp_lt6']:.2f} | {shape['inventory_share']:.2f} "
            f"| {shape['autocorr_gdp']:.2f} | {'ใช่' if p2 else 'ไม่'} "
            f"| {unemployment:.1%} | {'ใช่' if p3 else 'ไม่'} | {'ใช่' if p4 else 'ไม่'} "
            f"| {'**ผ่าน**' if ok else 'ไม่'} |"
        )
        trends.append(
            (
                rho,
                sd,
                {
                    scale: {k: float(np.mean(block[k])) for k in shape_keys}
                    for scale, block in (
                        (1, old["1"]),
                        (2, old["2"]),
                        (5, old["5"]),
                        (XL, new),
                    )
                },
                new["collapsed_windows"],
            )
        )
    print("\nแนวโน้มของรูปร่างตามขนาด (คาบ<6 / ΔInv / autocorr; สหรัฐฯ 0.06 / 0.18 / 0.88)\n")
    print("| ρ_z | sd(z) | ×1 | ×2 | ×5 | ×10 | หน้าต่างล่มที่ ×10 |\n|---|---|---|---|---|---|---|")
    for rho, sd, by_scale, collapsed in trends:
        cells = [" / ".join(f"{by_scale[s][k]:.2f}" for k in shape_keys) for s in (1, 2, 5, XL)]
        print(f"| {rho} | {sd} | " + " | ".join(cells) + f" | {collapsed} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("selftest", "run", "report", "run10", "report10"))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    {
        "selftest": selftest,
        "run": lambda: run(args.jobs),
        "report": report,
        "run10": lambda: run10(args.jobs),
        "report10": report10,
    }[args.command]()


if __name__ == "__main__":
    main()
