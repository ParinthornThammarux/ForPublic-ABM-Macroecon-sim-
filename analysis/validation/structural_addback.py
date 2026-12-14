"""ขั้น 2 รอบสอง: เติมทีละฟีเจอร์ลงบน control บวก (ฐานก่อนเปิด sub-agent) แล้ววัดว่าส่วนโครงสร้างหายไปไหม

    uv run python analysis/validation/structural_addback.py run --jobs 10
    uv run python analysis/validation/structural_addback.py report

เกณฑ์ตั้งก่อนรันใน docs/validation/out_of_sample.md หัวข้อ "ขั้น 2 รอบสอง"
ตัวประมาณสองขนาด ×2 (12 seed) และ ×5 (10 seed): â = (5σ̄²₅ − 2σ̄²₂)/3; ρ = â(variant) ÷ â(control)
ค่าของแต่ละฟีเจอร์อ่านจาก configs/calibrated.toml (ไม่พิมพ์ซ้ำ) ไม่แก้โมเดล ไม่เปลี่ยน config ในไฟล์
"""

import argparse
import json

import numpy as np
from baseline_recheck import scaled
from structural_ablation import BASE, CONTROL, LABELS, summarize
from structural_cycle import BOOT_SEED, N_BOOT, OUT

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble

SMALL, LARGE = 2, 5
SEEDS = {SMALL: 12, LARGE: 10}
DIR = OUT / "addback"
COMPARABLE_SHIFT = 0.015
KILL_UPPER, KEEP_LOWER = 0.25, 0.75
# ชื่อ variant: {section: [field, ...] หรือ None = ทั้ง section} ที่คัดลอกจาก calibrated.toml ลงบน control
FEATURES: dict[str, dict[str, list[str] | None]] = {
    "control": {},
    "B2": {"firms": ["price_adjust_probability", "wage_adjust_probability"]},
    "B2b": {
        "firms": [
            "price_adjust_probability",
            "wage_adjust_probability",
            "calvo_wage_trend_indexation",
        ]
    },
    "B3": {"firms": ["productivity_dispersion"]},
    "B4": {"households": ["saving_dispersion", "skill_dispersion"]},
    "B5": {"banks": ["size_dispersion", "loan_spread_dispersion_annual"]},
    "B6": {"household_credit": None},
    "B7": {"banks": ["credit_rationing"]},
    "B8": {"equity_market": None, "households": ["owner_fraction"]},
    "B9": {
        "firms": [
            "investment_excludes_deposit_interest",
            "investment_leverage_interest_weight",
            "investment_interest_multiplier",
        ]
    },
}
LABELS = {
    **LABELS,
    "B2": "+ Calvo timing",
    "B2b": "+ Calvo timing + trend indexation",
    "B3": "+ σ_a",
    "B4": "+ ความต่างของ household",
    "B5": "+ ความต่างของ bank",
    "B6": "+ สินเชื่อครัวเรือน",
    "B7": "+ PD",
    "B8": "+ ตลาดหุ้น/กลุ่มเจ้าของ",
    "B9": "+ β (internal funds)",
}


def build(name: str) -> ModelConfig:
    data = load_config(CONTROL).model_dump()
    base = load_config(BASE).model_dump()
    for section, fields in FEATURES[name].items():
        if fields is None:
            data[section] = base[section]
        else:
            data[section] = {**data[section], **{f: base[section][f] for f in fields}}
    return ModelConfig.model_validate(data)


def run_variant(name: str, jobs: int) -> None:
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


def a_hat(small: np.ndarray, large: np.ndarray) -> float:
    return float((LARGE * large.mean() - SMALL * small.mean()) / (LARGE - SMALL))


def report() -> None:
    results = {
        n: json.loads((DIR / f"{n}.json").read_text())
        for n in FEATURES
        if (DIR / f"{n}.json").exists()
    }
    rng = np.random.default_rng(BOOT_SEED)

    def arrays(name: str) -> tuple[np.ndarray, np.ndarray]:
        d = results[name]
        return np.array(d[str(SMALL)]["var_gdp"]), np.array(d[str(LARGE)]["var_gdp"])

    c_small, c_large = arrays("control")
    c_boot = np.array(
        [
            a_hat(rng.choice(c_small, c_small.size), rng.choice(c_large, c_large.size))
            for _ in range(N_BOOT)
        ]
    )
    c_point = a_hat(c_small, c_large)
    c_lo, c_hi = np.percentile(c_boot, [2.5, 97.5])
    print(f"สอบเทียบ control (×{SMALL}/×{LARGE}): â = {c_point:+.2e} [{c_lo:+.2e}, {c_hi:+.2e}]")
    print("ผ่านสอบเทียบ" if c_lo > 0 else "**ไม่ผ่านสอบเทียบ: ห้ามอ่านผลอื่น**")
    base_unemployment = float(np.mean(results["control"][str(LARGE)]["unemployment_mean"]))
    print(
        "\n| variant | ว่างงาน (×5) | เทียบได้ | â [CI 95%] | ρ = â ÷ â(control) [CI 95%] | คำตัดสิน |"
    )
    print("|---|---|---|---|---|---|")
    for name in results:
        small, large = arrays(name)
        point = a_hat(small, large)
        boots, rhos = [], []
        for _ in range(N_BOOT):
            v = a_hat(rng.choice(small, small.size), rng.choice(large, large.size))
            c = a_hat(rng.choice(c_small, c_small.size), rng.choice(c_large, c_large.size))
            boots.append(v)
            rhos.append(v / c)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rlo, rhi = np.percentile(rhos, [2.5, 97.5])
        unemployment = float(np.mean(results[name][str(LARGE)]["unemployment_mean"]))
        comparable = abs(unemployment - base_unemployment) <= COMPARABLE_SHIFT
        if name == "control":
            verdict = "-"
        elif not comparable:
            verdict = "เทียบไม่ได้ (ระดับเปลี่ยน)"
        elif rhi < KILL_UPPER:
            verdict = "**damp (ฆ่า)**"
        elif rlo > KEEP_LOWER:
            verdict = "ไม่กระทบ"
        else:
            verdict = "ลดบางส่วน/สรุปไม่ได้"
        print(
            f"| {name}: {LABELS[name]} | {unemployment:.1%} | {'ใช่' if comparable else 'ไม่'} "
            f"| {point:+.2e} [{lo:+.2e}, {hi:+.2e}] "
            f"| {point / c_point:.2f} [{rlo:.2f}, {rhi:.2f}] | {verdict} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--only", nargs="+", choices=list(FEATURES))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.command == "run":
        for name in args.only or FEATURES:
            run_variant(name, args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
