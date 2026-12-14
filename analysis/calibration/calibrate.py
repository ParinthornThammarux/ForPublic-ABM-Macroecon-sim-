"""Calibration ให้ผ่าน stylized facts (Plan.md §7.3.1)

    uv run python analysis/calibration/calibrate.py configs/calibration/phase8.toml [--jobs 12]

ค้นหาด้วย Latin hypercube แล้วปรับรอบตัวที่ดีที่สุด บันทึกทุกจุดที่ประเมิน (`points.csv`) และเขียน
`best.toml` (extends baseline) ของจุดที่ loss ต่ำสุด ผลที่ขนาดลดลงต้องตรวจซ้ำที่ขนาดเป้าหมายก่อนใช้
"""

import argparse
from pathlib import Path

from abm.config import load_config
from abm.experiments.calibration import (
    load_calibration_spec,
    render_calibrated_config,
    run_calibration,
)
from abm.experiments.sensitivity import scale_ranges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=Path("outputs/calibration"))
    parser.add_argument(
        "--extends",
        default="../../configs/baseline.toml",
        help="ไฟล์ที่ best.toml สืบทอด (ค่าเริ่มต้น baseline; ใช้ base ของ spec ถ้า spec ไม่ได้ใช้ baseline)",
    )
    args = parser.parse_args()
    spec = load_calibration_spec(args.spec)
    result = run_calibration(spec, args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "points.csv", index=False)
    base = load_config(spec.base)
    names = [p.name for p in scale_ranges(spec.parameters, base, spec.range_scale)]
    best = result.iloc[0]
    header = (
        f"# ผล calibration {spec.name}: loss {best['loss']:.4f} (baseline "
        f"{result[result.stage == 'baseline'].iloc[0]['loss']:.4f}) ข้อที่ยังไม่ผ่าน margin: "
        f"{best['failing'] or 'ไม่มี'}\n"
        f"# สร้างโดย analysis/calibration/calibrate.py จาก {args.spec.name}"
        " ที่ขนาดลดลง ต้องตรวจซ้ำที่ขนาดเป้าหมายก่อนใช้ (Plan.md §7.3.1 ขั้น 3–4)\n"
    )
    (args.out / "best.toml").write_text(
        render_calibrated_config({n: best[n] for n in names}, base, args.extends, header)
    )
    print(result.head(10)[["stage", "loss", "n_failing", "failing"]].to_string())
    print(f"บันทึกที่ {args.out}")


if __name__ == "__main__":
    main()
