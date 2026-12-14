"""Stylized facts 10 ข้อ (Plan.md §7.2) ของฐานเดียวกันที่ประชากรหลายขนาด

    uv run python analysis/calibration/facts_by_scale.py --scales 1 2 5 10 \
        --seeds 25 12 12 12 --jobs 10
    uv run python analysis/calibration/facts_by_scale.py --report        # อ่านผลที่บันทึกไว้อย่างเดียว

ขั้นแรกของการ calibrate ฐานใหม่ (2026-12-11): แยกว่าข้อที่ตก (ข้อ 1 autocorr GDP, ข้อ 3 Phillips)
ตกเพราะ noise ของจำนวน agent จำกัด (ดีขึ้นตาม N) หรือเพราะโครงสร้าง (ไม่ขึ้นกับ N)
ความผันผวนของฐานส่วนหนึ่งเป็น noise ∝ 1/√N (docs/validation/out_of_sample.md ท้ายไฟล์) จึงต้องรู้ก่อนว่า
จะ calibrate ที่ N ไหน

ขยายประชากรทุกกลุ่มยกเว้น bank (`baseline_recheck.scaled`: n_banks คงที่ 10, ตัด intervention, 600 ไตรมาส)
ผลต่อ seed บันทึกที่ outputs/facts_by_scale/x{s}.csv (รันซ้ำจะข้ามขนาดที่มีผลแล้ว)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "validation"))
sys.path.insert(0, str(ROOT / "analysis" / "calibration"))

from baseline_recheck import scaled  # noqa: E402
from stylized_facts import run_facts  # noqa: E402

from abm.config import load_config  # noqa: E402
from abm.observers.stylized import FACTS, evaluate  # noqa: E402

OUT = ROOT / "outputs" / "facts_by_scale"
KEY_STATS = ("autocorr_gdp", "sigma_c_rel", "sigma_i_rel", "corr_pi_u", "corr_bankruptcy_y")


def collect(config_path: Path, scales: list[int], seeds: list[int], jobs: int) -> None:
    base = load_config(config_path)
    OUT.mkdir(parents=True, exist_ok=True)
    for scale, n_seeds in zip(scales, seeds, strict=True):
        path = OUT / f"x{scale}.csv"
        if path.exists():
            print(f"×{scale}: มีผลแล้ว ข้าม", flush=True)
            continue
        per_seed = run_facts(scaled(base, scale), list(range(1, n_seeds + 1)), jobs)
        per_seed.to_csv(path, index_label="seed")
        print(f"×{scale}: เสร็จ {n_seeds} seed", flush=True)


def report() -> None:
    rows, stats = [], []
    for path in sorted(OUT.glob("x*.csv"), key=lambda p: int(p.stem[1:])):
        scale = int(path.stem[1:])
        per_seed = pd.read_csv(path, index_col="seed")
        table = evaluate(per_seed)
        rows.append(
            {"ขนาด": f"×{scale}", "seed": len(per_seed), "ผ่าน": int(table["ผ่าน"].sum())}
            | {
                f"{r['#']}": f"{'✓' if r['ผ่าน'] else '✗'} {r['ผ่านรายseed']:.2f}"
                for _, r in table.iterrows()
            }
        )
        n = len(per_seed)
        line = {"ขนาด": f"×{scale}"}
        for name in (*KEY_STATS, "unemployment_mean", "inflation_mean", "firm_failure_rate"):
            values = per_seed[name].to_numpy()
            half = 1.96 * values.std(ddof=1) / np.sqrt(n)
            line[name] = f"{values.mean():.3f} ± {half:.3f}"
        stats.append(line)
    print("ผ่าน/ไม่ผ่าน (จากค่าเฉลี่ย) และสัดส่วน seed ที่ผ่าน ต่อข้อ:")
    print(", ".join(f"{f.number} = {f.name}" for f in FACTS))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nค่าเฉลี่ย ± CI 95% ข้าม seed:")
    print(pd.DataFrame(stats).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "calibrated.toml")
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[25, 12, 12, 12])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        collect(args.config, args.scales, args.seeds, args.jobs)
    report()


if __name__ == "__main__":
    main()
