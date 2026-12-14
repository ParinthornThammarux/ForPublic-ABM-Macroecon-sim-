"""calibrate shock 2 ตัว (การบริโภค σ_C + แผนลงทุน σ_I) ขั้นที่ 2 ของ Plan.md §5.22.1

    S=analysis/validation/aggregate_shock_calibration2.py
    uv run python $S pilot --jobs 12          # ×2 เลือกช่วงกริด
    uv run python $S pilot-report
    uv run python $S collect --jobs 12        # ×2 และ ×10 ของกริดจริง
    uv run python $S report
    uv run python $S confirm --jobs 12        # O4

เกณฑ์ตั้งก่อนรัน ×10 และห้ามปรับตามผลอยู่ใน docs/features/aggregate_shock.md หัวข้อ
"ขั้นที่ 2: เพิ่ม shock ของแผนลงทุน" (script ขั้นที่ 1 `aggregate_shock_calibration.py` ยังทำซ้ำตามเกณฑ์เดิมได้)

- ฐาน = `configs/calibrated.toml` ขยายประชากร ×s (`baseline_recheck.scaled`) 600 ไตรมาส
- ρ ร่วมของ shock ทั้งสอง (ρ_C = ρ_I); σ = sd × √(1 − ρ²) ทั้งคู่
- pilot ที่ ×2 ใช้เลือก "ช่วงของกริด" เท่านั้น ไม่ใช้ตัดสิน; ผลตัดสินมาจากกริดที่ลงทะเบียนไว้ที่ ×2 และ ×10
  อย่างละ 12 seed (seed 1–12) ด้วยตัวประมาณสองขนาดเดียวกับขั้นที่ 1
- ฐานเทียบ (ไม่มี shock) ที่ ×10 = `outputs/structural_cycle/x10`
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from aggregate_shock_calibration import (
    AUTOCORR_TARGET,
    COMPARABLE_SHIFT,
    LARGE,
    N_SEEDS,
    NOISE_LIMIT,
    RATIO_HIGH,
    RATIO_LOW,
    SHAPE_LIMITS,
    SMALL,
    a_hat,
    block,
    mark,
    run_facts_cli,
)
from baseline_recheck import scaled
from real_cycle_volatility import real_series, sigma
from shock_prototype import facts_pass, mean_facts
from structural_ablation import BASE
from structural_cycle import BOOT_SEED, N_BOOT, us_reference
from structural_cycle import OUT as STRUCT_OUT

from abm.config import ModelConfig, load_config
from abm.experiments.runner import Ensemble, run_ensemble

OUT = Path("outputs/aggregate_shock2")
VARIANT = Path("configs/variants/calibrated_aggregate_shock_investment.toml")
RHO = 0.9
# pilot: เลือกช่วงของกริดเท่านั้น (ไม่ใช้ตัดสิน) (sd_C, sd_I) = ส่วนเบี่ยงเบนที่สถานะนิ่งของ z และ ζ
PILOT = [
    (0.01, 0.0),
    (0.01, 0.02),
    (0.01, 0.04),
    (0.01, 0.06),
    (0.015, 0.03),
    (0.0, 0.04),
    # รอบสอง: รอบแรกพบว่า sd_I ≤ 0.06 ขยับยอดลงทุนจริงแค่ ~2% (ถูกจำกัดด้วยเงินทุน) จึงลองช่วงใหญ่ขึ้น
    (0.01, 0.10),
    (0.01, 0.15),
    (0.01, 0.20),
    (0.005, 0.15),
    (0.0, 0.15),
]
# กริดจริง ลงทะเบียนใน docs/features/aggregate_shock.md ก่อนรัน ×10 (2026-12-10) ห้ามแก้ตามผล
GRID: list[tuple[float, float]] = [(c, i) for c in (0.005, 0.0075, 0.01) for i in (0.15, 0.20)]
# เกณฑ์ขั้นที่ 2 (ลงทะเบียนไว้ใน docs/features/aggregate_shock.md ก่อนรัน ×10)
REL_C_TARGET, REL_I_TARGET = 0.83, 5.2  # สหรัฐฯ: σ(C)/σ(Y), σ(I)/σ(Y) (`us_reference`)
REL_C_RANGE = (0.58, 1.0)  # ใช้ได้: ไม่เกิน 30% ต่ำกว่าเป้า และยังเป็น σ(C)/σ(Y) < 1 ของ facts ข้อ 2
REL_I_RANGE = (3.64, 7.28)  # ใช้ได้: ±30% ของ 5.2


def cell_name(sd_c: float, sd_i: float) -> str:
    return f"rho{RHO}_c{sd_c}_i{sd_i}"


def innovation_sigma(sd: float) -> float:
    """σ จาก sd ที่สถานะนิ่ง: sd = σ / √(1 − ρ²)"""
    return float(sd * np.sqrt(1.0 - RHO**2))


def shock_section(sd_c: float, sd_i: float) -> dict[str, float]:
    return {
        "consumption_sigma": innovation_sigma(sd_c),
        "consumption_persistence": RHO,
        "investment_sigma": innovation_sigma(sd_i),
        "investment_persistence": RHO,
    }


def cell_config(base: ModelConfig, sd_c: float, sd_i: float, scale: int) -> ModelConfig:
    data = scaled(base, scale).model_dump()
    data["aggregate_shock"] = shock_section(sd_c, sd_i)
    return ModelConfig.model_validate(data)


def run_cells(cells: list[tuple[float, float]], scales: tuple[int, ...], jobs: int) -> None:
    base = load_config(BASE)
    start = time.time()
    for scale in scales:
        for sd_c, sd_i in cells:
            directory = OUT / cell_name(sd_c, sd_i) / f"x{scale}"
            if (directory / "ensemble.parquet").exists():
                print(f"{cell_name(sd_c, sd_i)} ×{scale}: มีผลแล้ว ข้าม", flush=True)
                continue
            ensemble = run_ensemble(
                cell_config(base, sd_c, sd_i, scale), range(1, N_SEEDS + 1), n_jobs=jobs
            )
            ensemble.save(directory)
            print(
                f"{cell_name(sd_c, sd_i)} ×{scale}: เสร็จ {N_SEEDS} seed "
                f"(ผ่านไป {(time.time() - start) / 60:.1f} นาที)",
                flush=True,
            )


def pilot_report() -> None:
    """ตัวเลขที่ ×2 ของช่อง pilot (ไม่ใช่ผลตัดสิน: ที่ ×2 noise ของจำนวน agent ยังสูง ใช้ดูทิศทางเท่านั้น)"""
    sigma_us = sigma(real_series()["gdp"], log=True)
    print(f"σ(GDP) สหรัฐฯ = {sigma_us:.4f}; เป้า σC/σY {REL_C_TARGET}, σI/σY {REL_I_TARGET}\n")
    print("| sd_C | sd_I | σ(GDP) ×2 ÷ สหรัฐฯ | σC/σY | σI/σY | autocorr | ว่างงาน |")
    print("|---|---|---|---|---|---|---|")
    for sd_c, sd_i in PILOT:
        directory = OUT / cell_name(sd_c, sd_i) / f"x{SMALL}"
        if not (directory / "ensemble.parquet").exists():
            continue
        data = block(Ensemble.load(directory))
        facts = mean_facts(data)
        total = float(np.sqrt(np.mean(data["var_gdp"])) / sigma_us)
        print(
            f"| {sd_c} | {sd_i} | {total:.2f} | {facts['sigma_c_rel']:.2f} "
            f"| {facts['sigma_i_rel']:.2f} | {facts['autocorr_gdp']:.2f} "
            f"| {facts['unemployment_mean']:.1%} |"
        )


def load_blocks() -> dict:
    blocks = {}
    for sd_c, sd_i in GRID:
        directory = OUT / cell_name(sd_c, sd_i)
        if not (directory / f"x{LARGE}" / "ensemble.parquet").exists():
            continue
        blocks[(sd_c, sd_i)] = {
            scale: block(Ensemble.load(directory / f"x{scale}")) for scale in (SMALL, LARGE)
        }
    return blocks


def report() -> None:
    sigma_us = sigma(real_series()["gdp"], log=True)
    ref = us_reference()
    base10 = block(Ensemble.load(STRUCT_OUT / f"x{LARGE}"))
    base_unemployment = float(np.mean(base10["unemployment_mean"]))
    base_shape = {k: float(np.mean(base10[k])) for k in ("band_gdp_lt6", "inventory_share")}
    blocks = load_blocks()
    rng = np.random.default_rng(BOOT_SEED)
    print(
        f"ฐาน (ไม่มี shock) ที่ ×{LARGE}: "
        + ", ".join(f"{k} = {v:.2f}" for k, v in base_shape.items())
        + f", ว่างงาน {base_unemployment:.1%}; σ สหรัฐฯ (GDP) = {sigma_us:.4f}; "
        f"autocorr สหรัฐฯ = {ref['autocorr_gdp']:.2f}, σC/σY = {ref['rel_c']:.2f}, "
        f"σI/σY = {ref['rel_i']:.2f}\n"
    )

    print("## ขั้นที่ 1: เป้า T1–T4 และเกณฑ์ใช้ได้\n")
    print(
        "| ρ | sd_C | sd_I | â^½ ÷ σ สหรัฐฯ [CI â] | autocorr ×10 | σC/σY ×10 | σI/σY ×10 "
        "| ใช้ได้ | ระยะห่าง |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    table = {}
    for (sd_c, sd_i), data in blocks.items():
        small = np.array(data[SMALL]["var_gdp"])
        large = np.array(data[LARGE]["var_gdp"])
        point = a_hat(small, large)
        boots = [
            a_hat(rng.choice(small, small.size), rng.choice(large, large.size))
            for _ in range(N_BOOT)
        ]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ratio = float(np.sqrt(max(point, 0.0)) / sigma_us)
        facts = mean_facts(data[LARGE])
        ac = facts["autocorr_gdp"]
        rc, ri = facts["sigma_c_rel"], facts["sigma_i_rel"]
        usable = (
            RATIO_LOW <= ratio <= RATIO_HIGH
            and lo > 0
            and REL_C_RANGE[0] <= rc < REL_C_RANGE[1]
            and REL_I_RANGE[0] <= ri <= REL_I_RANGE[1]
        )
        distance = (
            (ratio - 1.0) ** 2
            + ((ac - AUTOCORR_TARGET) / AUTOCORR_TARGET) ** 2
            + ((rc - REL_C_TARGET) / REL_C_TARGET) ** 2
            + ((ri - REL_I_TARGET) / REL_I_TARGET) ** 2
        )
        table[(sd_c, sd_i)] = {
            "ratio": ratio, "lo": float(lo), "hi": float(hi), "usable": bool(usable),
            "autocorr": ac, "rel_c": rc, "rel_i": ri, "distance": float(distance), "a": point,
        }  # fmt: skip
        print(
            f"| {RHO} | {sd_c} | {sd_i} | {ratio:.2f} [{lo:+.1e}, {hi:+.1e}] | {ac:.2f} "
            f"| {rc:.2f} | {ri:.2f} | {mark(usable)} | {distance:.3f} |"
        )
    usable_cells = {k: v for k, v in table.items() if v["usable"]}
    if not usable_cells:
        print("\nไม่มีช่องที่ใช้ได้ = ไม่ calibrate (ตามกฎที่ตั้งไว้)")
        selected = None
    else:
        selected = min(usable_cells, key=lambda k: usable_cells[k]["distance"])
        print(f"\nช่องที่เลือก (ระยะห่างต่ำสุดในช่องที่ใช้ได้): sd_C = {selected[0]}, sd_I = {selected[1]}")

    print("\n## ขั้นที่ 2: ตรวจนอกตัวอย่างที่ ×10 (รายงานทุกช่อง ตัดสินเฉพาะช่องที่เลือก)\n")
    print(
        "| sd_C | sd_I | คาบ<6 | ΔInv | O1 | ว่างงาน | O2 | Okun | Beveridge | corr(สินเชื่อ,GDP) "
        "| Phillips | O3' | noise ×10 | O5 | skew | σ(u) ÷ สหรัฐฯ |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    verdict = {}
    for (sd_c, sd_i), data in blocks.items():
        large = data[LARGE]
        shape = {k: float(np.mean(large[k])) for k in ("band_gdp_lt6", "inventory_share")}
        o1 = (
            shape["band_gdp_lt6"] <= SHAPE_LIMITS["band_gdp_lt6"]
            and shape["inventory_share"] <= SHAPE_LIMITS["inventory_share"]
        )
        unemployment = float(np.mean(large["unemployment_mean"]))
        o2 = abs(unemployment - base_unemployment) <= COMPARABLE_SHIFT
        facts = mean_facts(large)
        passed = facts_pass(facts)
        o3 = facts["corr_okun"] < 0 and facts["corr_beveridge"] < 0 and facts["corr_credit_y"] > 0
        a = max(table[(sd_c, sd_i)]["a"], 0.0)
        b = (np.mean(data[SMALL]["var_gdp"]) - a) * SMALL
        noise = float((b / LARGE) / (a + b / LARGE)) if a + b > 0 else 1.0
        o5 = noise <= NOISE_LIMIT
        sigma_u = float(np.median(np.sqrt(large["var_unemployment"])))
        verdict[(sd_c, sd_i)] = {"o1": o1, "o2": o2, "o3": o3, "o5": o5, "phillips": passed[3]}
        print(
            f"| {sd_c} | {sd_i} | {shape['band_gdp_lt6']:.2f} | {shape['inventory_share']:.2f} "
            f"| {mark(o1)} | {unemployment:.1%} | {mark(o2)} | {facts['corr_okun']:+.2f} "
            f"| {facts['corr_beveridge']:+.2f} | {facts['corr_credit_y']:+.2f} "
            f"| {facts['corr_pi_u']:+.2f} | {mark(o3)} | {noise:.0%} | {mark(o5)} "
            f"| {large['skewness']:+.2f} | {sigma_u / ref['sigma_unemployment']:.2f} |"
        )
    print(
        f"\n(สหรัฐฯ: คาบ<6 {ref['band_gdp_lt6']:.2f}, ΔInv {ref['inventory_share']:.2f}; "
        f"ฐานไม่มี shock ที่ ×10: คาบ<6 {base_shape['band_gdp_lt6']:.2f}, "
        f"ΔInv {base_shape['inventory_share']:.2f})"
    )
    if selected is not None:
        v = verdict[selected]
        print(
            f"\nช่องที่เลือก: O1 {'ผ่าน' if v['o1'] else 'ตก'}, O2 {'ผ่าน' if v['o2'] else 'ตก'}, "
            f"O3' {'ผ่าน' if v['o3'] else 'ตก'}, O5 {'ผ่าน' if v['o5'] else 'ตก'} "
            "(O4: รัน `confirm`)"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "selected": None
                if selected is None
                else {"sd_c": selected[0], "sd_i": selected[1]},
                "table": {cell_name(*k): v for k, v in table.items()},
                "verdict": {cell_name(*k): v for k, v in verdict.items()},
            },
            indent=2,
        )
    )


def confirm(jobs: int) -> None:
    """O4 ของช่องที่เลือก: facts 10 ข้อที่ ×1 (25 seed) เทียบฐานเดียวกัน และ SFC ผ่าน 1,200 ไตรมาส (3 seed)"""
    summary = json.loads((OUT / "summary.json").read_text())
    if summary["selected"] is None:
        raise SystemExit("ไม่มีช่องที่เลือก: ไม่มี O4 ให้ตรวจ")
    sd_c, sd_i = summary["selected"]["sd_c"], summary["selected"]["sd_i"]
    section = shock_section(sd_c, sd_i)
    VARIANT.write_text(
        f"# ผู้สมัคร calibrate shock ร่วม 2 ตัว (Plan.md §5.22, §5.22.1): ρ = {RHO}, "
        f"sd(z) = {sd_c}, sd(ζ) = {sd_i}\n"
        "# เลือกด้วย analysis/validation/aggregate_shock_calibration2.py\n"
        "# (เกณฑ์: docs/features/aggregate_shock.md ขั้นที่ 2)\n"
        "# ยังไม่ใช่ฐานของ scenario: ผลตรวจครบอยู่ใน docs/validation/out_of_sample.md ท้ายไฟล์\n"
        'extends = "../calibrated.toml"\n\n[aggregate_shock]\n'
        f"consumption_sigma = {section['consumption_sigma']:.6f}\n"
        f"consumption_persistence = {RHO}\n"
        f"investment_sigma = {section['investment_sigma']:.6f}\n"
        f"investment_persistence = {RHO}\n"
    )
    print(f"เขียน {VARIANT} (sd_C = {sd_c}, sd_I = {sd_i})")
    base_pass, _ = run_facts_cli(Path("configs/calibrated.toml"), jobs)
    shock_pass, text = run_facts_cli(VARIANT, jobs)
    print(f"stylized facts (×1, 25 seed): ฐาน {base_pass}/10, เปิด shock {shock_pass}/10")
    print(text)
    config = load_config(VARIANT)
    data = config.model_dump()
    data["simulation"] = {**data["simulation"], "periods": 1200}
    run_ensemble(ModelConfig.model_validate(data), [1, 2, 3], n_jobs=3)
    print(
        "SFC ผ่านทุกไตรมาส 1,200 ไตรมาส × 3 seed (ถ้า invariant พัง จะ raise EngineError ก่อนถึงบรรทัดนี้)"
    )
    print(
        f"O4: {'ผ่าน' if shock_pass >= base_pass else 'ตก'} (facts {shock_pass} เทียบฐาน {base_pass})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("pilot", "pilot-report", "collect", "report", "confirm")
    )
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.command == "collect" and not GRID:
        raise SystemExit("GRID ว่าง: ลงทะเบียนกริดใน docs/features/aggregate_shock.md ก่อนรัน")
    {
        "pilot": lambda: run_cells(PILOT, (SMALL,), args.jobs),
        "pilot-report": pilot_report,
        "collect": lambda: run_cells(GRID, (SMALL, LARGE), args.jobs),
        "report": report,
        "confirm": lambda: confirm(args.jobs),
    }[args.command]()


if __name__ == "__main__":
    main()
