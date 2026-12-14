"""ขั้น 3 ทาง (ก): dose–response ของความหนืดราคา/ค่าจ้างต่อส่วนโครงสร้างของวัฏจักรรวม

    uv run python analysis/validation/structural_grid.py run --jobs 10
    uv run python analysis/validation/structural_grid.py report

เกณฑ์ตั้งก่อนรันใน docs/validation/out_of_sample.md หัวข้อ "ขั้น 3 ทาง (ก)" กริดตายตัว รายงานทุกช่อง
ตัวประมาณ ×2 (12 seed) / ×5 (10 seed) เหมือน structural_addback.py; ช่อง control และ B2 ใช้ผลของ addback
ไม่แก้โมเดล ไม่เปลี่ยน config ในไฟล์
"""

import argparse
import json
from pathlib import Path

import numpy as np
from baseline_recheck import scaled
from real_cycle_volatility import real_series, sigma
from structural_ablation import BASE, CONTROL
from structural_addback import LARGE, SEEDS, SMALL, a_hat
from structural_cycle import BOOT_SEED, N_BOOT, OUT, seed_table

from abm.config import ModelConfig, load_config
from abm.experiments.runner import Ensemble, run_ensemble

DIR = OUT / "grid"
ADDBACK = OUT / "addback"
COMPARABLE_SHIFT = 0.015
RATIO_LOW, RATIO_HIGH = 0.7, 1.4
SHAPE_KEYS = ("band_gdp_lt6", "inventory_share", "autocorr_gdp")

# ชื่อ: (ฐาน, override, คำอธิบาย) ส่วน 1–2 ปรับบน control; ส่วน 3 ปรับบน calibrated.toml
CELLS: dict[str, tuple[Path, dict[str, dict], str]] = {
    "P1a": (CONTROL, {"firms": {"price_adjust_probability": 0.3}}, "control: θ_p 0.3, θ_w 1"),
    "P1b": (CONTROL, {"firms": {"wage_adjust_probability": 0.18}}, "control: θ_p 1, θ_w 0.18"),
    "P2a": (CONTROL, {"firms": {"price_adjust_probability": 0.9}}, "control: θ_p 0.9"),
    "P2b": (CONTROL, {"firms": {"price_adjust_probability": 0.7}}, "control: θ_p 0.7"),
    "P2c": (CONTROL, {"firms": {"price_adjust_probability": 0.5}}, "control: θ_p 0.5"),
    "W2a": (CONTROL, {"firms": {"wage_adjust_probability": 0.9}}, "control: θ_w 0.9"),
    "W2b": (CONTROL, {"firms": {"wage_adjust_probability": 0.6}}, "control: θ_w 0.6"),
    "W2c": (CONTROL, {"firms": {"wage_adjust_probability": 0.35}}, "control: θ_w 0.35"),
    "C1": (
        BASE,
        {"firms": {"price_adjust_probability": 1.0, "productivity_dispersion": 0.0}},
        "ฐานปัจจุบัน: θ_p 1 + σ_a 0",
    ),
    "C2": (
        BASE,
        {
            "firms": {"price_adjust_probability": 1.0, "productivity_dispersion": 0.0},
            "banks": {"credit_rationing": "leverage"},
        },
        "C1 + leverage (ไม่มี PD)",
    ),
    "C3": (
        BASE,
        {
            "firms": {"productivity_dispersion": 0.0},
            "banks": {"credit_rationing": "leverage"},
        },
        "ฐานปัจจุบัน: σ_a 0 + leverage",
    ),
    "C4": (
        BASE,
        {
            "firms": {
                "price_adjust_probability": 1.0,
                "wage_adjust_probability": 1.0,
                "productivity_dispersion": 0.0,
            },
            "banks": {"credit_rationing": "leverage"},
        },
        "ฐานปัจจุบัน: θ 1/1 + σ_a 0 + leverage",
    ),
}
REUSED = {"control": "control (θ_p 1, θ_w 1)", "B2": "control: θ_p 0.3, θ_w 0.18 (B2)"}


def build(name: str) -> ModelConfig:
    path, overrides, _ = CELLS[name]
    data = load_config(path).model_dump()
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    return ModelConfig.model_validate(data)


def summarize(ens: Ensemble) -> dict[str, list[float]]:
    rows, collapsed = seed_table(ens)
    out = {key: [r[key] for r in rows] for key in rows[0]} if rows else {}
    out["collapsed_windows"] = [float(collapsed)]
    return out


def run_cell(name: str, jobs: int) -> None:
    path = DIR / f"{name}.json"
    if path.exists():
        print(f"{name}: มีผลแล้ว ข้าม", flush=True)
        return
    config = build(name)
    result: dict[str, dict] = {}
    for scale in (SMALL, LARGE):
        ens = run_ensemble(scaled(config, scale), range(1, SEEDS[scale] + 1), n_jobs=jobs)
        result[str(scale)] = summarize(ens)
        print(f"{name} ×{scale}: เสร็จ {SEEDS[scale]} seed", flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


def load_cell(name: str) -> dict | None:
    path = (ADDBACK if name in REUSED else DIR) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def v0_unemployment() -> float:
    """ว่างงานเฉลี่ยของฐานปัจจุบันที่ ×5 (ข้อมูลขั้น 1)"""
    rows, _ = seed_table(Ensemble.load(OUT / f"x{LARGE}"))
    return float(np.mean([r["unemployment_mean"] for r in rows]))


def report() -> None:
    sigma_us = sigma(real_series()["gdp"], log=True)
    reference = v0_unemployment()
    rng = np.random.default_rng(BOOT_SEED)
    names = [*REUSED, *CELLS]
    print(f"ฐานปัจจุบัน ×5: ว่างงานเฉลี่ย {reference:.1%}; σ สหรัฐฯ (GDP) = {sigma_us:.4f}\n")
    print(
        "| ช่อง | ว่างงาน (×5) | S2 เทียบได้ | â [CI 95%] | â^½ ÷ σ สหรัฐฯ "
        "| S1 | คาบ<6 | ส่วน ΔInv | autocorr |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for name in names:
        data = load_cell(name)
        if data is None:
            continue
        small = np.array(data[str(SMALL)]["var_gdp"])
        large = np.array(data[str(LARGE)]["var_gdp"])
        point = a_hat(small, large)
        boots = [
            a_hat(rng.choice(small, small.size), rng.choice(large, large.size))
            for _ in range(N_BOOT)
        ]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ratio = np.sqrt(max(point, 0.0)) / sigma_us
        unemployment = float(np.mean(data[str(LARGE)]["unemployment_mean"]))
        comparable = abs(unemployment - reference) <= COMPARABLE_SHIFT
        s1 = RATIO_LOW <= ratio <= RATIO_HIGH and lo > 0
        shape = [
            f"{np.mean(data[str(LARGE)][k]):.2f}" if k in data[str(LARGE)] else "-"
            for k in SHAPE_KEYS
        ]
        label = REUSED.get(name) or CELLS[name][2]
        print(
            f"| {name}: {label} | {unemployment:.1%} | {'ใช่' if comparable else 'ไม่'} "
            f"| {point:+.2e} [{lo:+.2e}, {hi:+.2e}] | {ratio:.2f} "
            f"| {'**ผ่าน**' if s1 else 'ไม่'}{' (คู่ควรตรวจต่อ)' if s1 and comparable else ''} "
            f"| {shape[0]} | {shape[1]} | {shape[2]} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--only", nargs="+", choices=list(CELLS))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.command == "run":
        for name in args.only or CELLS:
            run_cell(name, args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
