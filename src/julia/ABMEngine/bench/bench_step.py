"""จุดวัดผลกลางของ M3 (Plan.md §1.5): เวลาของ step เดียวบน Python เทียบกับ Julia จาก state เดียวกัน

    uv run python src/julia/ABMEngine/bench/bench_step.py OUT_DIR [--step 7] [--config CONFIG.toml]
    julia --project=src/julia/ABMEngine src/julia/ABMEngine/bench/bench_step.jl OUT_DIR

Python รันโมเดลถึงไตรมาสที่กำหนด dump state ก่อน step เป็น bundle แล้ววัดเวลา step จากสำเนาของ
state นั้นซ้ำหลายรอบ (สำเนาทำนอกช่วงจับเวลา) Julia โหลด bundle เดียวกันแล้ววัดแบบเดียวกัน
การโหลด/สำเนาไม่นับ เวลา JIT ไม่นับ (รอบแรกทิ้ง) ผลเขียนลง `python_times.txt`:
ชื่อ | t | median วินาที | min วินาที
"""

import argparse
import copy
import statistics
from pathlib import Path
from time import perf_counter

from abm.model import Model
from abm.schedule import STEPS

from abm.config import load_config
from abm.engine.export import write_model

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--step", type=int, default=7)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "calibrated.toml")
    parser.add_argument("--periods", type=int, nargs="*", default=[50, 200, 400])
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    step = next(s for s in STEPS if s.number == args.step)
    model = Model(load_config(args.config), 1)
    rows = []
    for t in range(max(args.periods) + 1):
        model.ledger.begin_period()
        for s in STEPS:
            if s.number == args.step and t in args.periods:
                name = f"{args.config.stem}_t{t}_s{args.step}"
                write_model(args.out / f"{name}.bundle", model)
                times = []
                for rep in range(args.reps + 1):
                    clone = copy.deepcopy(model)
                    start = perf_counter()
                    step.run(clone)
                    elapsed = perf_counter() - start
                    if rep:  # รอบแรกทิ้ง (อุ่นเครื่อง numba / cache)
                        times.append(elapsed)
                rows.append(f"{name}|{t}|{statistics.median(times):.6e}|{min(times):.6e}")
            s.run(model)
        model.t += 1
    (args.out / "python_times.txt").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
