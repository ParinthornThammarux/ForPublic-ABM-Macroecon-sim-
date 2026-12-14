"""Benchmark ของ Julia engine (Plan.md §1.3, §1.5 M7): เวลาต่อ run ที่ขนาดเป้าหมายและการขนาน

    uv run python analysis/tools/benchmark.py [--config configs/baseline.toml] [--jobs 1 6 12]

วัดบนเครื่องที่รัน (รายงานจำนวน core ด้วย) เวลาต่อ run ของ worker ขนานช้ากว่า run เดี่ยวเพราะ hyperthread
และ memory bandwidth ร่วมกัน ตัวเลขที่ใช้ตัดสิน §1.3 คือ wall time ต่อ run ที่ขนานเต็ม core

เวลาเป็นของ worker ที่อุ่นเครื่องแล้ว (precompile/JIT จ่ายไปก่อนจับเวลา) สัดส่วนเวลาต่อ step
ดูด้วย profiler ของ Julia (`Profile` ใน `src/julia/ABMEngine`) ส่วนตัวเลขของ Python core เดิม
(cProfile ต่อ step) อยู่ที่ tag `python-core-final`
"""

import argparse
import os
from pathlib import Path
from time import perf_counter

from abm.config import load_config
from abm.engine.run import run_julia_many
from abm.experiments import run_ensemble

ROOT = Path(__file__).resolve().parents[2]


def sized(config_path: Path, periods: int | None):  # noqa: ANN201
    config = load_config(config_path)
    if periods:
        sim = config.simulation.model_copy(
            update={"periods": periods, "burn_in": min(config.simulation.burn_in, periods - 1)}
        )
        config = config.model_copy(update={"simulation": sim})
    return config


def time_single(config_path: Path, periods: int | None) -> float:
    """เวลา (วินาที) ของ run เดี่ยวบน worker ที่อุ่นเครื่องแล้ว (นับเฉพาะ run: ไม่รวมสร้างไฟล์และสตาร์ท Julia)"""
    config = sized(config_path, periods)
    run_julia_many(config, [0], n_jobs=1)  # รอบอุ่นเครื่อง: JIT ของ worker
    run = run_julia_many(config, [1], n_jobs=1)[0]
    return float(run.result.meta["elapsed_seconds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.toml")
    parser.add_argument(
        "--periods", type=int, default=None, help="จำนวนไตรมาส (ค่าเริ่มต้น = ใน config)"
    )
    parser.add_argument("--jobs", type=int, nargs="*", default=[1, 6, 12])
    args = parser.parse_args()
    config = sized(args.config, args.periods)
    print(f"เครื่อง: {os.cpu_count()} logical core; ขนาด: {config.population.model_dump()}")
    print(
        f"run เดี่ยว {config.simulation.periods} ไตรมาส: "
        f"{time_single(args.config, args.periods):.1f} วินาที"
    )
    for jobs in args.jobs:
        start = perf_counter()
        ensemble = run_ensemble(config, list(range(1, jobs + 1)), n_jobs=jobs)
        wall = perf_counter() - start
        mean = sum(ensemble.elapsed_seconds) / jobs
        print(
            f"{jobs:>2} run พร้อมกัน: wall {wall:.1f} s, เฉลี่ย {mean:.1f} s ต่อ run, "
            f"throughput {jobs / wall * 3600:.0f} run/ชั่วโมง"
        )


if __name__ == "__main__":
    main()
