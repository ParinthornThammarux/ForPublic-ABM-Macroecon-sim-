"""ขั้น 2: ฟีเจอร์ไหนทำให้ส่วนโครงสร้างของวัฏจักรรวมหายไป (ต่อจาก structural_cycle.py)

    uv run python analysis/validation/structural_ablation.py run --jobs 10  # ทุก variant
    uv run python analysis/validation/structural_ablation.py run --only control A1 --jobs 10
    uv run python analysis/validation/structural_ablation.py report

เกณฑ์ตั้งก่อนรันใน docs/validation/out_of_sample.md หัวข้อ "ขั้น 2" (ปรับแผนหลังผลขั้น 1)
ตัวประมาณสองขนาด: â = (10·σ̄²₁₀ − 2·σ̄²₂)/8 ที่ ×2 (20 seed) และ ×10 (10 seed); CI bootstrap ข้าม seed
V0 (ฐานปัจจุบัน) ใช้ข้อมูลของ structural_cycle.py (×2: 24 seed, ×10: 12 seed)
ไม่แก้โมเดล ไม่เปลี่ยน config ในไฟล์
"""

import argparse
import json
from pathlib import Path

import numpy as np
from baseline_recheck import scaled
from real_cycle_volatility import real_series, sigma
from structural_cycle import BOOT_SEED, N_BOOT, OUT, seed_table

from abm.config import ModelConfig, load_config
from abm.experiments.runner import Ensemble, run_ensemble

BASE = Path("configs/calibrated.toml")
CONTROL = Path("configs/variants/calibrated_no_subagents.toml")
SMALL, LARGE = 2, 10
SEEDS = {SMALL: 20, LARGE: 10}
DIR = OUT / "ablation"
COMPARABLE_SHIFT = 0.015  # ว่างงานเฉลี่ยขยับจากฐานได้ไม่เกิน 1.5 จุด
VARIANTS: dict[str, tuple[Path, dict[str, dict]]] = {
    "control": (CONTROL, {}),
    "A1": (BASE, {"firms": {"calvo_wage_trend_indexation": False}}),
    "A2": (BASE, {"firms": {"price_adjust_probability": 1.0, "wage_adjust_probability": 1.0}}),
    "A3": (BASE, {"firms": {"productivity_dispersion": 0.0}}),
    "A4": (BASE, {"households": {"skill_dispersion": 0.0, "saving_dispersion": 0.0}}),
    "A5": (BASE, {"banks": {"size_dispersion": 0.0, "loan_spread_dispersion_annual": 0.0}}),
    "A6": (BASE, {"household_credit": {"enabled": False}}),
    "A7": (BASE, {"banks": {"credit_rationing": "leverage"}}),
    "A8": (BASE, {"equity_market": {"enabled": False}, "households": {"owner_fraction": 0.0}}),
    "A9": (
        BASE,
        {
            "firms": {
                "investment_excludes_deposit_interest": False,
                "investment_leverage_interest_weight": 0.0,
            }
        },
    ),
}
LABELS = {
    "V0": "ฐานปัจจุบัน",
    "control": "control บวก (ก่อนเปิด sub-agent)",
    "A1": "ไม่มี Calvo trend indexation",
    "A2": "ไม่มี Calvo timing (θ = 1)",
    "A3": "σ_a = 0",
    "A4": "ไม่มีความต่างของ household",
    "A5": "ไม่มีความต่างของ bank",
    "A6": "ไม่มีสินเชื่อครัวเรือน",
    "A7": "ไม่มี PD (leverage)",
    "A8": "ไม่มีตลาดหุ้น/กลุ่มเจ้าของ",
    "A9": "ไม่มี β (internal funds)",
}
METRICS = ("var_gdp", "var_investment", "var_unemployment", "unemployment_mean")


def build(path: Path, overrides: dict[str, dict]) -> ModelConfig:
    base = load_config(path)
    data = base.model_dump()
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    return ModelConfig.model_validate(data)


def summarize(ens: Ensemble) -> dict[str, list[float]]:
    rows, collapsed = seed_table(ens)
    out = {name: [r[name] for r in rows] for name in METRICS}
    out["collapsed_windows"] = [float(collapsed)]
    return out


def run_variant(name: str, jobs: int) -> None:
    path = DIR / f"{name}.json"
    if path.exists():
        print(f"{name}: มีผลแล้ว ข้าม", flush=True)
        return
    config_path, overrides = VARIANTS[name]
    config = build(config_path, overrides)
    result: dict[str, dict] = {}
    for scale in (SMALL, LARGE):
        ens = run_ensemble(scaled(config, scale), range(1, SEEDS[scale] + 1), n_jobs=jobs)
        result[str(scale)] = summarize(ens)
        print(f"{name} ×{scale}: เสร็จ {SEEDS[scale]} seed", flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


def v0_summary() -> dict[str, dict]:
    return {str(scale): summarize(Ensemble.load(OUT / f"x{scale}")) for scale in (SMALL, LARGE)}


def estimate(
    data: dict[str, dict], metric: str, rng: np.random.Generator
) -> tuple[float, float, float]:
    """(â, CI ต่ำ, CI สูง) ของ metric ความแปรปรวน (var_*) ด้วยตัวประมาณสองขนาด"""
    small = np.array(data[str(SMALL)][metric])
    large = np.array(data[str(LARGE)][metric])

    def a_hat(s: np.ndarray, lg: np.ndarray) -> float:
        return float((LARGE * lg.mean() - SMALL * s.mean()) / (LARGE - SMALL))

    boots = [
        a_hat(rng.choice(small, small.size), rng.choice(large, large.size)) for _ in range(N_BOOT)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return a_hat(small, large), float(lo), float(hi)


def report() -> None:
    sigma_us = {
        "var_gdp": sigma(real_series()["gdp"], log=True),
        "var_investment": sigma(real_series()["investment"], log=True),
        "var_unemployment": sigma(real_series()["unemployment"], log=False),
    }
    results = {"V0": v0_summary()}
    for name in VARIANTS:
        path = DIR / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text())
    rng = np.random.default_rng(BOOT_SEED)
    base_unemployment = np.mean(results["V0"][str(LARGE)]["unemployment_mean"])
    print(
        "| variant | seed ×2/×10 | ว่างงานเฉลี่ย (×10) | เทียบได้ | â (GDP) [CI 95%] "
        "| â^½ ÷ σ สหรัฐฯ | มีส่วนโครงสร้าง |"
    )
    print("|---|---|---|---|---|---|---|")
    summary = {}
    for name, data in results.items():
        a, lo, hi = estimate(data, "var_gdp", rng)
        unemployment = float(np.mean(data[str(LARGE)]["unemployment_mean"]))
        comparable = bool(abs(unemployment - base_unemployment) <= COMPARABLE_SHIFT)
        ratio = np.sqrt(max(a, 0.0)) / sigma_us["var_gdp"]
        has = bool(lo > 0)
        summary[name] = {
            "a": a,
            "ci": [lo, hi],
            "ratio": float(ratio),
            "has": has,
            "comparable": comparable,
        }
        n_small, n_large = len(data[str(SMALL)]["var_gdp"]), len(data[str(LARGE)]["var_gdp"])
        print(
            f"| {name}: {LABELS[name]} | {n_small}/{n_large} | {unemployment:.1%} "
            f"| {'ใช่' if comparable else 'ไม่ (ระดับเปลี่ยน)'} | {a:+.2e} [{lo:+.2e}, {hi:+.2e}] "
            f"| {ratio:.2f} | {'**ใช่**' if has else 'ไม่'} |"
        )
    print("\n| variant | ลงทุน: â [CI] ÷ σ² สหรัฐฯ | ว่างงาน: â [CI] ÷ σ² สหรัฐฯ |\n|---|---|---|")
    for name, data in results.items():
        cells = []
        for metric in ("var_investment", "var_unemployment"):
            a, lo, hi = estimate(data, metric, rng)
            ref = sigma_us[metric] ** 2
            cells.append(f"{a / ref:+.2f} [{lo / ref:+.2f}, {hi / ref:+.2f}]")
        print(f"| {name}: {LABELS[name]} | " + " | ".join(cells) + " |")
    (DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--only", nargs="+", choices=list(VARIANTS))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.command == "run":
        for name in args.only or VARIANTS:
            run_variant(name, args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
