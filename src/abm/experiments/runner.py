"""รันโมเดล (Julia engine) หลาย seed แล้วเก็บผลเป็น array เดียว (Plan.md §6.6, §7.5)

ผลของแต่ละ seed ไม่ขึ้นกับ `n_jobs` หรือลำดับของ seed: RNG ผูกกับ seed ของ run (Plan.md §6.1 ข้อ 7)
จึงใช้ seed ชุดเดียวกันรัน baseline กับ scenario เพื่อเปรียบเทียบแบบจับคู่ (common random numbers)
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from abm._typing import F64
from abm.config import ModelConfig
from abm.engine.pool import JobOutcome
from abm.engine.run import run_julia
from abm.observers.recorder import config_hash

ENSEMBLE_FILE = "ensemble.parquet"


@dataclass(frozen=True)
class Ensemble:
    """ผลของ config เดียวกันหลาย seed: `values[s, t, m]` = seed ที่ s, ไตรมาส t, metric ที่ m"""

    seeds: tuple[int, ...]
    columns: tuple[str, ...]
    values: F64
    config_hash: str
    elapsed_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        expected = (len(self.seeds), self.values.shape[1], len(self.columns))
        if self.values.ndim != 3 or self.values.shape != expected:
            msg = f"values ต้องมี shape (seed, t, metric) = {expected} ได้ {self.values.shape}"
            raise ValueError(msg)
        if len(set(self.seeds)) != len(self.seeds):
            msg = "seed ซ้ำกันใน ensemble"
            raise ValueError(msg)

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)

    @property
    def n_periods(self) -> int:
        return int(self.values.shape[1])

    def metric(self, name: str) -> F64:
        """array (seed × t) ของ metric ที่ขอ"""
        if name not in self.columns:
            msg = f"ไม่มี metric {name!r} (มี {len(self.columns)} ตัว เช่น {list(self.columns[:5])})"
            raise KeyError(msg)
        return self.values[:, :, self.columns.index(name)]

    def frame(self) -> pd.DataFrame:
        """ตารางยาว index = (seed, t) คอลัมน์ = metric (รูปแบบเดียวกับที่บันทึกลง Parquet)"""
        index = pd.MultiIndex.from_product([self.seeds, range(self.n_periods)], names=["seed", "t"])
        return pd.DataFrame(
            self.values.reshape(-1, len(self.columns)), index=index, columns=list(self.columns)
        )

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ENSEMBLE_FILE
        frame = self.frame()
        frame.attrs = {}
        frame.to_parquet(path)
        return path

    @classmethod
    def load(cls, directory: Path) -> Ensemble:
        frame = pd.read_parquet(directory / ENSEMBLE_FILE)
        seeds = tuple(int(s) for s in frame.index.get_level_values("seed").unique())
        values = frame.to_numpy(dtype=np.float64).reshape(len(seeds), -1, frame.shape[1])
        return cls(seeds, tuple(frame.columns), values, "", ())


def baseline_of(config: ModelConfig) -> ModelConfig:
    """config เดียวกันแต่ไม่มี intervention (baseline ของ scenario ตาม §7.1)"""
    return ModelConfig.model_validate({**config.model_dump(), "interventions": []})


def run_single(config: ModelConfig, seed: int) -> tuple[pd.DataFrame, float]:
    """(macro, เวลาที่ใช้เป็นวินาที) ของ 1 run บน Julia engine"""
    result = run_julia(config, seed)
    return result.macro, float(result.meta["elapsed_seconds"])


def _julia_array(outcome: JobOutcome) -> tuple[F64, tuple[str, ...], float]:
    run = outcome.unwrap()
    macro = run.result.macro
    return (
        macro.to_numpy(dtype=np.float64),
        tuple(macro.columns),
        float(run.result.meta["elapsed_seconds"]),
    )


def run_ensemble(
    config: ModelConfig,
    seeds: Sequence[int],
    n_jobs: int = -1,
    progress: Callable[[int], object] | None = None,
) -> Ensemble:
    """รัน `config` ด้วยทุก seed ผลเรียงตามลำดับ `seeds` บน worker Julia ค้างอยู่ `n_jobs` ตัว
    (`abm.engine.pool`)

    run ใดพัง (SFC ไม่ผ่าน, ตัวเลือกที่ engine ไม่รู้จัก) raise `EngineError`; เศรษฐกิจเริ่มต้นไม่ได้ raise
    `ValueError`  `progress(n)` ถูกเรียกเมื่อ run ที่ n เสร็จ (นับตามลำดับที่เสร็จ) ไม่มีผลต่อค่าที่คำนวณ"""
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        msg = "ต้องมี seed อย่างน้อย 1 ตัว"
        raise ValueError(msg)
    from abm.engine.pool import get_pool

    runs = get_pool(n_jobs).run(
        [(config, seed) for seed in seeds],
        progress=progress,
        finalize=lambda _, outcome: _julia_array(outcome),
    )
    columns = runs[0][1]
    return Ensemble(
        seeds=seeds,
        columns=columns,
        values=np.stack([values for values, _, _ in runs]),
        config_hash=config_hash(config),
        elapsed_seconds=tuple(elapsed for _, _, elapsed in runs),
    )
