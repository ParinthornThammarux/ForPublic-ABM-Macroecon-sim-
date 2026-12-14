"""Stylized facts 10 ข้อ (Plan.md §7.2) ของ config หนึ่งข้ามหลาย seed

    uv run python analysis/calibration/stylized_facts.py [--config configs/baseline.toml] --seeds 25
    uv run python analysis/calibration/stylized_facts.py --config configs/calibrated.toml \
        --scale 5 --seeds 12

`--scale s` คูณประชากรทุกกลุ่มยกเว้น bank (ข้อ 1 autocorr และ 3 Phillips ของฐานปัจจุบันถูก noise ของ
จำนวน agent กลบที่ ×1 แต่ผ่านครบที่ ×5: analysis/calibration/facts_by_scale.py) ค่าเริ่มต้น 1 = ขนาดใน config
รันแต่ละ seed (joblib) คำนวณสถิติด้วย `abm.observers.stylized` แล้วรายงานตามเกณฑ์ใน Plan.md §7.2
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from abm._typing import F64
from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia_many
from abm.observers.stylized import evaluate, stylized_statistics

ROOT = Path(__file__).resolve().parents[2]


def facts_of_run(
    config: ModelConfig,
    macro: pd.DataFrame,
    units_sold: F64,
    is_capital_firm: NDArray[np.bool_],
    burn_in: int | None = None,
) -> dict[str, float]:
    """สถิติของ 1 run จาก macro และขนาด firm ตอนจบ"""
    stats = stylized_statistics(
        macro,
        config.simulation.burn_in if burn_in is None else burn_in,
        units_sold,
        is_capital_firm,
    )
    late = macro.iloc[config.simulation.burn_in :]
    stats["firm_failure_rate"] = float(late.firm_failures.sum() / (len(late) * units_sold.size))
    return stats


def scale_population(config: ModelConfig, scale: int) -> ModelConfig:
    """config เดียวกันที่ประชากร ×scale ยกเว้นจำนวน bank (intervention และความยาว run เดิม)"""
    if scale == 1:
        return config
    population = {
        key: value if key == "n_banks" else value * scale
        for key, value in config.population.model_dump().items()
    }
    return ModelConfig.model_validate(config.model_dump() | {"population": population})


def run_facts(config: ModelConfig, seeds: list[int], jobs: int = -1) -> pd.DataFrame:
    runs = run_julia_many(config, seeds, jobs)  # worker Julia ขนานกัน ผลเรียงตาม seed
    rows = [facts_of_run(config, r.result.macro, r.units_sold, r.is_capital_firm) for r in runs]
    return pd.DataFrame(rows, index=seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.toml")
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--scale", type=int, default=1, help="คูณประชากรทุกกลุ่มยกเว้น bank")
    args = parser.parse_args()
    config = scale_population(load_config(args.config), args.scale)
    per_seed = run_facts(config, list(range(1, args.seeds + 1)), args.jobs)
    table = evaluate(per_seed)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nสถิติเฉลี่ยข้าม seed:")
    print(per_seed.mean().round(4).to_string())
    print(f"\nผ่าน {int(table['ผ่าน'].sum())} จาก {len(table)} ข้อ")


if __name__ == "__main__":
    main()
