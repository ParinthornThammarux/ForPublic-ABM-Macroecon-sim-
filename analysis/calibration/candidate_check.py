"""ขั้นสามของการ calibrate: ตรวจจุดที่นิ่งบน seed ที่การค้นหาไม่ได้ใช้ ที่ ×1 และ ×5

    uv run python analysis/calibration/candidate_check.py configs/calibration/hhcredit_r5.toml \
        outputs/calibration-hhcredit-r5 --points 12 40 --jobs 10

ทำไม (2026-12-11): calibrate ทำที่ ×1 บน seed 1–4 และตัด fact 1, 3 ออกจาก loss (noise ของจำนวน agent:
facts_by_scale.py) จุดที่ได้จึงต้องตรวจ (1) ระดับการเงิน อัตราล้ม และ facts บน seed 101–125 ที่ ×1 และ
(2) facts ที่ ×5 บน seed 101–112 ว่าข้อ 1, 3 ผ่านจริงเมื่อ N ใหญ่ และ initialization ยังทำได้
(hhcredit_r4: จุดที่ α₁ ต่ำรันที่ ×5 ไม่ได้เพราะอัตราออมของบางคนเกิน 1) เกณฑ์รับจุดอยู่ในหัวไฟล์ spec ของแต่ละรอบ
(docs/calibration/recalibration_2026-12-11.md)

เขียน candidate_<i>.toml ของแต่ละจุดในโฟลเดอร์ผล (extends calibrated.toml) และผลต่อ seed ใน <out>/check/
(รันซ้ำจะข้ามที่มีผลแล้ว) `--base` รวมฐานของ spec ไว้เทียบ
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stylized_facts import facts_of_run, scale_population  # noqa: E402

from abm.config import ModelConfig, load_config  # noqa: E402
from abm.engine.run import run_julia_many  # noqa: E402
from abm.experiments.calibration import load_calibration_spec  # noqa: E402
from abm.experiments.sensitivity import build_config  # noqa: E402
from abm.observers.stylized import evaluate  # noqa: E402

SEEDS_X1 = list(range(101, 126))
SEEDS_X5 = list(range(101, 113))
LEVELS = {
    "firm_credit": "loans_to_gdp",
    "hh_credit": "household_loans_to_gdp",
    "cr": "bank_capital_ratio_median",
    "debt": "government_debt_to_gdp",
}
SHOWN = (
    "firm_credit",
    "hh_credit",
    "cr",
    "debt",
    "unemployment_mean",
    "firm_failure_rate",
    "autocorr_gdp",
    "sigma_c_rel",
    "sigma_i_rel",
    "corr_pi_u",
    "corr_bankruptcy_y",
)


def write_candidate(out: Path, spec_path: Path, index: int) -> Path:
    """candidate_<index>.toml: ค่าของ parameter ที่ calibrate ของจุดนั้นบน calibrated.toml"""
    spec = load_calibration_spec(spec_path)
    base = load_config(spec.base)
    points = pd.read_csv(out / "points.csv")
    names = [p.name for p in spec.parameters]
    config = build_config(base, spec.overrides, {n: float(points.loc[index, n]) for n in names})
    sections: dict[str, list[str]] = defaultdict(list)
    for name in names:
        section, key = name.split(".")
        value = getattr(getattr(config, section), key)
        sections[section].append(f"{key} = {value if isinstance(value, int) else f'{value:.6g}'}")
    lines = [
        f"# candidate: จุด {index} ของ {spec.name} (analysis/calibration/candidate_check.py)",
        'extends = "../../configs/calibrated.toml"',
        "",
    ]
    for section, items in sections.items():
        lines += [f"[{section}]", *items, ""]
    path = out / f"candidate_{index}.toml"
    path.write_text("\n".join(lines).rstrip() + "\n")
    return path


def per_seed(config: ModelConfig, seeds: list[int], jobs: int) -> pd.DataFrame:
    runs = run_julia_many(config, seeds, jobs)
    rows = []
    for r in runs:
        stats = facts_of_run(config, r.result.macro, r.units_sold, r.is_capital_firm)
        late = r.result.macro.iloc[config.simulation.burn_in :]
        stats |= {key: float(np.nanmean(late[col])) for key, col in LEVELS.items()}
        rows.append(stats)
    return pd.DataFrame(rows, index=seeds)


def summary(table: pd.DataFrame) -> dict[str, object]:
    facts = evaluate(table)
    failing = [str(i + 1) for i, ok in enumerate(facts["ผ่าน"]) if not ok]
    out: dict[str, object] = {
        "facts": int(facts["ผ่าน"].sum()),
        "failing": " ".join(failing) or "-",
    }
    out |= {key: round(float(table[key].mean()), 4) for key in SHOWN if key in table}
    out["autocorr_seed_pass"] = round(float((table["autocorr_gdp"] > 0.6).mean()), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path, help="โฟลเดอร์ผลของ calibrate.py (มี points.csv)")
    parser.add_argument("--points", type=int, nargs="+", required=True)
    parser.add_argument("--base", action="store_true", help="ตรวจฐานของ spec ด้วย")
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()

    check = args.out / "check"
    check.mkdir(parents=True, exist_ok=True)
    configs = {"base": load_calibration_spec(args.spec).base} if args.base else {}
    configs |= {f"p{i}": write_candidate(args.out, args.spec, i) for i in args.points}
    rows: dict[str, dict[str, object]] = {}
    for name, path in configs.items():
        config = load_config(path)
        for scale, seeds in ((1, SEEDS_X1), (5, SEEDS_X5)):
            file = check / f"x{scale}_{name}.csv"
            if not file.exists():
                try:
                    per_seed(scale_population(config, scale), seeds, args.jobs).to_csv(file)
                except ValueError as error:  # initialization ทำไม่ได้ (เช่นอัตราออมเกิน 1)
                    print(f"{name} ×{scale}: รันไม่ได้: {error}", flush=True)
                    rows[f"{name} ×{scale}"] = {"facts": "รันไม่ได้"}
                    continue
            rows[f"{name} ×{scale}"] = summary(pd.read_csv(file, index_col=0))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
