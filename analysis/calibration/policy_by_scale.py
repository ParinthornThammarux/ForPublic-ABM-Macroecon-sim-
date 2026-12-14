"""ผลนโยบาย (tax_cut, rate_hike) ที่ประชากร ×1 เทียบขนาดใหญ่ขึ้น: ผลขึ้นกับ N หรือไม่

    uv run python analysis/calibration/policy_by_scale.py --scales 1 5 --seeds 40 20 --jobs 10
    uv run python analysis/calibration/policy_by_scale.py --report

คู่กับ facts_by_scale.py (2026-12-11): facts ข้อ 1, 3 ตกที่ ×1 แต่ผ่านครบที่ ×5–×10 (noise ของ N)
สคริปต์นี้ตอบคำถามต่อ: ผลนโยบายที่รายงาน (ซึ่งรันที่ ×1) ต่างจากที่ N ใหญ่หรือไม่ ถ้าต่างอย่างมีนัยสำคัญ
ต้องย้ายขนาดของการทดลอง ถ้าไม่ต่าง ×1 ใช้รายงานผลนโยบายได้ (แค่ CI กว้างกว่า)

ประชากรคูณทุกกลุ่มยกเว้น bank (เหมือน baseline_recheck.scaled) เก็บ intervention ไว้ และตัด run ที่ t₀ + 40
(ผลก่อนไตรมาส 340 ไม่ขึ้นกับความยาว run) baseline กับ scenario ใช้ seed เดียวกัน (CRN)
ensemble บันทึกที่ outputs/policy_by_scale/<scenario>/x{s}/{baseline,scenario}
"""

import argparse
from pathlib import Path

import numpy as np

from abm.config import ModelConfig, load_config
from abm.experiments.compare import compare
from abm.experiments.runner import Ensemble, baseline_of, run_ensemble

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "policy_by_scale"
SCENARIOS = ("tax_cut", "rate_hike")
T0 = 300
HORIZON = 40
WINDOWS = ((0, 4), (4, 12), (12, 40))
METRICS = {  # ชื่อ metric → โหมด (percent = % ของ baseline, diff = ผลต่างตรง ×100 = จุด)
    "gdp_real": "percent",
    "consumption_real": "percent",
    "investment_real": "percent",
    "unemployment_rate": "diff",
    "inflation_yoy": "diff",
    "real_wage": "percent",
}


def scaled_scenario(config: ModelConfig, scale: int) -> ModelConfig:
    data = config.model_dump()
    population = {
        key: value if key == "n_banks" else value * scale
        for key, value in config.population.model_dump().items()
    }
    data["population"] = {**data["population"], **population}
    data["simulation"] = {**data["simulation"], "periods": T0 + HORIZON}
    return ModelConfig.model_validate(data)


def collect(scales: list[int], seeds: list[int], jobs: int) -> None:
    for name in SCENARIOS:
        scenario = load_config(ROOT / "configs" / "scenarios" / f"{name}.toml")
        for scale, n_seeds in zip(scales, seeds, strict=True):
            directory = OUT / name / f"x{scale}"
            if (directory / "scenario").exists():
                print(f"{name} ×{scale}: มีผลแล้ว ข้าม", flush=True)
                continue
            config = scaled_scenario(scenario, scale)
            ids = range(1, n_seeds + 1)
            run_ensemble(baseline_of(config), ids, jobs).save(directory / "baseline")
            run_ensemble(config, ids, jobs).save(directory / "scenario")
            print(f"{name} ×{scale}: เสร็จ {n_seeds} seed", flush=True)


def window_effects(directory: Path) -> dict[tuple[str, int], tuple[float, float]]:
    """(metric, หน้าต่าง) → (ผลเฉลี่ย, SE) ของค่าเฉลี่ยในหน้าต่าง (หน่วย: % หรือ จุด)"""
    baseline = Ensemble.load(directory / "baseline")
    scenario = Ensemble.load(directory / "scenario")
    comparisons = compare(baseline, scenario, list(METRICS), T0, mode=METRICS)  # type: ignore[arg-type]
    out = {}
    for metric, mode in METRICS.items():
        b, s = baseline.metric(metric), scenario.metric(metric)
        delta = 100.0 * (s / b - 1.0) if mode == "percent" else 100.0 * (s - b)
        for i, (start, stop) in enumerate(WINDOWS):
            per_seed = np.nanmean(delta[:, T0 + start : T0 + stop], axis=1)
            out[(metric, i)] = (
                float(per_seed.mean()),
                float(per_seed.std(ddof=1) / np.sqrt(len(per_seed))),
            )
        assert comparisons[metric].pre_t0_max_abs == 0.0
    return out


def report() -> None:
    for name in SCENARIOS:
        dirs = sorted((OUT / name).glob("x*"), key=lambda p: int(p.name[1:]))
        if len(dirs) < 2:
            continue
        effects = {d.name: window_effects(d) for d in dirs}
        small, large = dirs[0].name, dirs[-1].name
        print(f"\n## {name}: ผลเฉลี่ยในหน้าต่าง ± CI 95% (% ของ baseline; ว่างงาน/เงินเฟ้อเป็นจุด)")
        print("   คอลัมน์ z = (×ใหญ่ − ×เล็ก) ÷ SE รวม (|z| > 2 ≈ ต่างอย่างมีนัยสำคัญ)\n")
        header = "| metric | หน้าต่าง | " + " | ".join(effects) + " | z |"
        print(header)
        print("|" + "---|" * (header.count("|") - 1))
        for metric in METRICS:
            for i, (start, stop) in enumerate(WINDOWS):
                cells = []
                for d in effects:
                    mean, se = effects[d][(metric, i)]
                    cells.append(f"{mean:+.2f} ± {1.96 * se:.2f}")
                (m1, s1), (m2, s2) = effects[small][(metric, i)], effects[large][(metric, i)]
                z = (m2 - m1) / np.hypot(s1, s2)
                print(f"| {metric} | Q{start}–{stop - 1} | " + " | ".join(cells) + f" | {z:+.1f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[40, 20])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        collect(args.scales, args.seeds, args.jobs)
    report()


if __name__ == "__main__":
    main()
