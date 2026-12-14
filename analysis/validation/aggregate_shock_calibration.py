"""calibrate σ_z, ρ_z ของ shock ร่วมของการบริโภคและตรวจนอกตัวอย่าง (Plan.md §5.22, §10.4 ข้อ 2–5)

    uv run python analysis/validation/aggregate_shock_calibration.py collect --jobs 12
    uv run python analysis/validation/aggregate_shock_calibration.py report
    uv run python analysis/validation/aggregate_shock_calibration.py confirm --jobs 12  # O4

เกณฑ์ตั้งก่อนรันและห้ามปรับตามผลอยู่ใน docs/features/aggregate_shock.md หัวข้อ "ที่ยังไม่ทำ (ร่าง รอผู้ใช้เห็นชอบก่อนรัน)"
(ผู้ใช้สั่งรัน 2026-12-09) กริดตายตัว 6 ช่อง รายงานทุกช่อง ไม่แก้ `configs/calibrated.toml`

- ฐาน = `configs/calibrated.toml` ขยายประชากร ×s (คูณทุกกลุ่มยกเว้น bank:
  `baseline_recheck.scaled`) 600 ไตรมาส
- (ρ_z, sd(z)) ∈ {0.9, 0.95} × {0.015, 0.02, 0.025}; σ_z = sd(z) √(1 − ρ_z²)
- ×2 และ ×10 อย่างละ 12 seed (seed 1–12); σ² ของ cycle ต่อหน้าต่าง 140 ไตรมาส
  เริ่ม 300 และ 440 (`structural_cycle.seed_table`)
- ฐานเทียบ (ไม่มี shock) ที่ ×10 = `outputs/structural_cycle/x10` (12 seed ฟังก์ชันเดียวกัน)
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from baseline_recheck import scaled
from real_cycle_volatility import real_series, sigma
from shock_prototype import facts_pass, facts_row, mean_facts
from structural_ablation import BASE
from structural_cycle import BOOT_SEED, N_BOOT, seed_table, us_reference
from structural_cycle import OUT as STRUCT_OUT

from abm.config import ModelConfig, load_config
from abm.experiments.runner import Ensemble, run_ensemble
from abm.observers.moments import cyclical_component

OUT = Path("outputs/aggregate_shock")
VARIANT = Path("configs/variants/calibrated_aggregate_shock.toml")
GRID = [(rho, sd) for rho in (0.9, 0.95) for sd in (0.015, 0.02, 0.025)]
SMALL, LARGE = 2, 10
N_SEEDS = 12
BURN_IN = 300
RATIO_LOW, RATIO_HIGH = 0.7, 1.4
AUTOCORR_TARGET = 0.88
SHAPE_LIMITS = {"band_gdp_lt6": 0.20, "inventory_share": 0.36}
AUTOCORR_MIN = 0.6
COMPARABLE_SHIFT = 0.015
NOISE_LIMIT = 0.25


def cell_name(rho: float, sd: float) -> str:
    return f"rho{rho}_sd{sd}"


def innovation_sigma(rho: float, sd: float) -> float:
    """σ_z จาก sd(z) ที่สถานะนิ่ง: sd(z) = σ_z / √(1 − ρ_z²)"""
    return float(sd * np.sqrt(1.0 - rho**2))


def cell_config(base: ModelConfig, rho: float, sd: float, scale: int) -> ModelConfig:
    """ฐานขยายประชากร ×scale (ไม่มี intervention, 600 ไตรมาส) พร้อมเปิด shock ของช่องนี้"""
    data = scaled(base, scale).model_dump()
    data["aggregate_shock"] = {
        "consumption_sigma": innovation_sigma(rho, sd),
        "consumption_persistence": rho,
    }
    return ModelConfig.model_validate(data)


def collect(jobs: int) -> None:
    base = load_config(BASE)
    start = time.time()
    for scale in (SMALL, LARGE):
        for rho, sd in GRID:
            directory = OUT / cell_name(rho, sd) / f"x{scale}"
            if (directory / "ensemble.parquet").exists():
                print(f"{cell_name(rho, sd)} ×{scale}: มีผลแล้ว ข้าม", flush=True)
                continue
            ensemble = run_ensemble(
                cell_config(base, rho, sd, scale), range(1, N_SEEDS + 1), n_jobs=jobs
            )
            ensemble.save(directory)
            print(
                f"{cell_name(rho, sd)} ×{scale}: เสร็จ {N_SEEDS} seed "
                f"(ผ่านไป {(time.time() - start) / 60:.1f} นาที)",
                flush=True,
            )


def skewness(ens: Ensemble) -> float:
    """skewness ของ cycle GDP (HP λ = 1600 ของ log) ต่อ seed หลัง burn-in เฉลี่ยข้าม seed"""
    out = []
    for i in range(ens.n_seeds):
        y = cyclical_component(ens.frame().loc[ens.seeds[i]].iloc[BURN_IN:]["gdp_real"])
        y = np.asarray(y, dtype=float)
        centered = y - y.mean()
        out.append(float(np.mean(centered**3) / np.mean(centered**2) ** 1.5))
    return float(np.mean(out))


def block(ens: Ensemble) -> dict:
    rows, collapsed = seed_table(ens)
    out = {key: [r[key] for r in rows] for key in rows[0]}
    out["collapsed_windows"] = collapsed
    out["facts"] = [facts_row(ens, i) for i in range(ens.n_seeds)]
    out["skewness"] = skewness(ens)
    return out


def mark(flag: bool) -> str:
    return "ใช่" if flag else "ไม่"


def a_hat(small: np.ndarray, large: np.ndarray) -> float:
    """σ²(s) = a + b/s: â = (s_L σ̄²_L − s_S σ̄²_S)/(s_L − s_S)"""
    return float((LARGE * large.mean() - SMALL * small.mean()) / (LARGE - SMALL))


def load_blocks() -> dict:
    blocks = {}
    for rho, sd in GRID:
        directory = OUT / cell_name(rho, sd)
        if not (directory / f"x{LARGE}" / "ensemble.parquet").exists():
            continue
        blocks[(rho, sd)] = {
            scale: block(Ensemble.load(directory / f"x{scale}")) for scale in (SMALL, LARGE)
        }
    return blocks


def report() -> None:
    sigma_us = sigma(real_series()["gdp"], log=True)
    ref = us_reference()
    base10 = block(Ensemble.load(STRUCT_OUT / f"x{LARGE}"))
    base_unemployment = float(np.mean(base10["unemployment_mean"]))
    base_shape = {
        k: float(np.mean(base10[k])) for k in ("band_gdp_lt6", "inventory_share", "autocorr_gdp")
    }
    blocks = load_blocks()
    rng = np.random.default_rng(BOOT_SEED)
    print(
        f"ฐาน (ไม่มี shock) ที่ ×{LARGE} ({len(base10['var_gdp'])} seed): "
        + ", ".join(f"{k} = {v:.2f}" for k, v in base_shape.items())
        + f", ว่างงาน {base_unemployment:.1%}; σ สหรัฐฯ (GDP) = {sigma_us:.4f}; "
        f"autocorr สหรัฐฯ = {ref['autocorr_gdp']:.2f}\n"
    )

    print("## ขั้นที่ 1: เป้า T1 (แอมพลิจูด) และ T2 (autocorr) ที่ไม่ขึ้นกับ N\n")
    print("| ρ_z | sd(z) | σ_z | â^½ ÷ σ สหรัฐฯ [CI â] | ใช้ได้ | autocorr ×10 | ระยะห่าง |")
    print("|---|---|---|---|---|---|---|")
    table = {}
    for (rho, sd), data in blocks.items():
        small = np.array(data[SMALL]["var_gdp"])
        large = np.array(data[LARGE]["var_gdp"])
        point = a_hat(small, large)
        boots = [
            a_hat(rng.choice(small, small.size), rng.choice(large, large.size))
            for _ in range(N_BOOT)
        ]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ratio = float(np.sqrt(max(point, 0.0)) / sigma_us)
        usable = RATIO_LOW <= ratio <= RATIO_HIGH and lo > 0
        ac = float(np.mean(data[LARGE]["autocorr_gdp"]))
        distance = (ratio - 1.0) ** 2 + ((ac - AUTOCORR_TARGET) / AUTOCORR_TARGET) ** 2
        table[(rho, sd)] = {
            "ratio": ratio, "lo": float(lo), "hi": float(hi), "usable": bool(usable),
            "autocorr": ac, "distance": float(distance), "a": point,
        }  # fmt: skip
        print(
            f"| {rho} | {sd} | {innovation_sigma(rho, sd):.5f} | {ratio:.2f} "
            f"[{lo:+.1e}, {hi:+.1e}] | {mark(usable)} | {ac:.2f} | {distance:.3f} |"
        )
    usable_cells = {k: v for k, v in table.items() if v["usable"]}
    if not usable_cells:
        print("\nไม่มีช่องที่ใช้ได้ = ไม่ calibrate (ตามกฎที่ตั้งไว้)")
        selected = None
    else:
        selected = min(usable_cells, key=lambda k: usable_cells[k]["distance"])
        print(
            f"\nช่องที่เลือก (ระยะห่างต่ำสุดในช่องที่ใช้ได้): ρ_z = {selected[0]}, sd(z) = {selected[1]} "
            f"(σ_z = {innovation_sigma(*selected):.5f})"
        )

    print("\n## ขั้นที่ 2: ตรวจนอกตัวอย่างที่ ×10 (ตารางนี้รายงานทุกช่องเพื่อดู ตัดสินเฉพาะช่องที่เลือก)\n")
    print(
        "| ρ_z | sd(z) | คาบ<6 | ΔInv | O1 | ว่างงาน | O2 | σC/σY | σI/σY | Okun | Beveridge "
        "| corr(สินเชื่อ,GDP) | O3 | noise ×10 | O5 | skew | σ(u) ÷ สหรัฐฯ |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    verdict = {}
    for (rho, sd), data in blocks.items():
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
        o3 = (
            passed[2]
            and facts["corr_okun"] < 0
            and facts["corr_beveridge"] < 0
            and facts["corr_credit_y"] > 0
        )
        a = max(table[(rho, sd)]["a"], 0.0)
        b = (np.mean(data[SMALL]["var_gdp"]) - a) * SMALL
        noise = float((b / LARGE) / (a + b / LARGE)) if a + b > 0 else 1.0
        o5 = noise <= NOISE_LIMIT
        sigma_u = float(np.median(np.sqrt(large["var_unemployment"])))
        verdict[(rho, sd)] = {"o1": o1, "o2": o2, "o3": o3, "o5": o5}
        print(
            f"| {rho} | {sd} | {shape['band_gdp_lt6']:.2f} | {shape['inventory_share']:.2f} "
            f"| {mark(o1)} | {unemployment:.1%} | {mark(o2)} | {facts['sigma_c_rel']:.2f} "
            f"| {facts['sigma_i_rel']:.2f} | {facts['corr_okun']:+.2f} "
            f"| {facts['corr_beveridge']:+.2f} "
            f"| {facts['corr_credit_y']:+.2f} | {mark(o3)} | {noise:.0%} | {mark(o5)} "
            f"| {large['skewness']:+.2f} | {sigma_u / ref['sigma_unemployment']:.2f} |"
        )
    print(
        f"\n(สหรัฐฯ: คาบ<6 {ref['band_gdp_lt6']:.2f}, ΔInv {ref['inventory_share']:.2f}, "
        f"σC/σY {ref['rel_c']:.2f}, σI/σY {ref['rel_i']:.2f}; ฐานไม่มี shock ที่ ×10: "
        f"คาบ<6 {base_shape['band_gdp_lt6']:.2f}, ΔInv {base_shape['inventory_share']:.2f})"
    )
    if selected is not None:
        v = verdict[selected]
        print(
            f"\nช่องที่เลือก: O1 {'ผ่าน' if v['o1'] else 'ตก'}, O2 {'ผ่าน' if v['o2'] else 'ตก'}, "
            f"O3 {'ผ่าน' if v['o3'] else 'ตก'}, O5 {'ผ่าน' if v['o5'] else 'ตก'} "
            "(O4: รัน `confirm`)"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "selected": None if selected is None else {"rho": selected[0], "sd": selected[1]},
                "table": {cell_name(*k): v for k, v in table.items()},
                "verdict": {cell_name(*k): v for k, v in verdict.items()},
            },
            indent=2,
        )
    )


def run_facts_cli(config: Path, jobs: int) -> tuple[int, str]:
    """stylized facts 10 ข้อ ที่ ×1, 25 seed (สคริปต์เดิม) คืน (จำนวนข้อที่ผ่าน, ตารางทั้งหมด)"""
    result = subprocess.run(
        [
            sys.executable,
            "analysis/calibration/stylized_facts.py",
            "--config",
            str(config),
            "--seeds",
            "25",
            "--jobs",
            str(jobs),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    text = result.stdout
    line = [x for x in text.splitlines() if x.startswith("ผ่าน ")][-1]
    return int(line.split()[1]), text


def confirm(jobs: int) -> None:
    """O4 ของช่องที่เลือก: facts 10 ข้อที่ ×1 (25 seed) เทียบฐานเดียวกัน และ SFC ผ่าน 1,200 ไตรมาส (3 seed)"""
    summary = json.loads((OUT / "summary.json").read_text())
    if summary["selected"] is None:
        raise SystemExit("ไม่มีช่องที่เลือก: ไม่มี O4 ให้ตรวจ")
    rho, sd = summary["selected"]["rho"], summary["selected"]["sd"]
    VARIANT.write_text(
        f"# ผู้สมัคร calibrate shock ร่วมของการบริโภค (Plan.md §5.22): ρ_z = {rho}, sd(z) = {sd}\n"
        "# เลือกด้วย analysis/validation/aggregate_shock_calibration.py\n"
        "# (เกณฑ์: docs/features/aggregate_shock.md)\n"
        "# ยังไม่ใช่ฐานของ scenario: ผลตรวจครบอยู่ใน docs/validation/out_of_sample.md ท้ายไฟล์\n"
        'extends = "../calibrated.toml"\n\n[aggregate_shock]\n'
        f"consumption_sigma = {innovation_sigma(rho, sd):.6f}\n"
        f"consumption_persistence = {rho}\n"
    )
    print(f"เขียน {VARIANT} (ρ_z = {rho}, sd(z) = {sd}, σ_z = {innovation_sigma(rho, sd):.6f})")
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
    parser.add_argument("command", choices=("collect", "report", "confirm"))
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    {
        "collect": lambda: collect(args.jobs),
        "report": report,
        "confirm": lambda: confirm(args.jobs),
    }[args.command]()


if __name__ == "__main__":
    main()
