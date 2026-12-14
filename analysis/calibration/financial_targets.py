"""เทียบโมเดลกับเป้าฝั่งการเงินรายประเทศ (`configs/targets/*.toml`: Plan.md §7.3.2)

    uv run python analysis/calibration/financial_targets.py \
        --config configs/variants/calibrated_credit_pd_slope.toml --seeds 24 --jobs 8

เกณฑ์ตั้งไว้ในไฟล์เป้าก่อนรัน: ค่าของโมเดล = ค่ามัธยฐานข้าม seed ของค่าเฉลี่ยในช่วงไตรมาส [`--start`, `--periods`)
ของ (ตัวชี้วัด × scale) ผ่านเมื่ออยู่ใน [lo, hi] ของ target ที่ `scored = true` ส่วน `[[reference]]`/`[[gap]]`
แสดงไว้เป็นข้อมูลประกอบ ไม่นับคะแนน
"""

import argparse
import tomllib
from pathlib import Path

import numpy as np

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--targets", type=Path, default=Path("configs/targets"))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--periods", type=int, default=600)
    parser.add_argument("--start", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()

    base = load_config(args.config)
    config = ModelConfig.model_validate(
        {
            **base.model_dump(),
            "interventions": [],
            "simulation": {**base.simulation.model_dump(), "periods": args.periods},
        }
    )
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    ensemble = run_ensemble(config, seeds, n_jobs=args.jobs)
    print(f"config: {args.config}  seeds: {args.seeds}  window: [{args.start}, {args.periods})")
    for path in sorted(args.targets.glob("*.toml")):
        spec = tomllib.loads(path.read_text())
        print(f"\n== {spec['meta']['country']} (ดึงข้อมูล {spec['meta']['retrieved']})")
        scored_pass = scored_total = 0
        for item in spec.get("target", []):
            per_seed = ensemble.metric(item["metric"])[:, args.start :].mean(axis=1) * item["scale"]
            value = float(np.median(per_seed))
            inside = float(np.mean((per_seed >= item["lo"]) & (per_seed <= item["hi"])))
            ok = item["lo"] <= value <= item["hi"]
            if item["scored"]:
                scored_total += 1
                scored_pass += int(ok)
            tag = ("PASS" if ok else "FAIL") if item["scored"] else "info"
            print(
                f"  [{tag}] {item['metric']:<24} โมเดล {value:8.4f}  "
                f"ช่วง [{item['lo']:.4f}, {item['hi']:.4f}] ({item['window']}) "
                f"ค่าเฉลี่ยจริง {item['mean']:.4f}  seed ในช่วง {inside:4.0%}"
            )
        for ref in spec.get("reference", []):
            reason = ref["not_scored_because"]
            print(f"  [ref ] {ref['metric']:<24} {ref['value']}  ไม่นับคะแนน: {reason}")
        for missing in spec.get("gap", []):
            print(f"  [gap ] {missing['item']}: {missing['why']}")
        print(f"  ผ่าน {scored_pass}/{scored_total} ข้อที่นับคะแนน")


if __name__ == "__main__":
    main()
