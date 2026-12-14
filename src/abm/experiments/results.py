"""โหลดผลของ `abm experiment` กลับมาอ่าน (Plan.md §7.6)

โฟลเดอร์ผล = `baseline/ensemble.parquet`, `scenario/ensemble.parquet`, `comparison.csv`,
`experiment.json` และ `multiplier.csv` (ถ้ามี) ชั้นนี้ไม่รัน model: dashboard และรายงาน HTML อ่านผ่านที่นี่ทั้งคู่
"""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig
from abm.experiments.compare import Comparison, Mode, Multiplier
from abm.experiments.runner import Ensemble
from abm.observers.recorder import config_hash

META_FILE = "experiment.json"
COMPARISON_FILE = "comparison.csv"
MULTIPLIER_FILE = "multiplier.csv"


@dataclass(frozen=True)
class InterventionInfo:
    """intervention หนึ่งรายการ: `before` คือค่าใน config ก่อนถูกเปลี่ยน"""

    parameter: str
    start: int
    end: int | None
    value: bool | int | float | str
    before: bool | int | float | str | None


@dataclass(frozen=True)
class ExperimentMeta:
    name: str
    config: str
    t0: int
    seeds: tuple[int, ...]
    n_periods: int
    interventions: tuple[InterventionInfo, ...]
    config_hash: str
    multiplier: tuple[str, str] | None = None  # (y, x)
    wall_seconds: float | None = None
    pre_t0_max_abs: float = 0.0  # max |Δ| ก่อน t₀ ของทุก metric (ต้องเป็น 0: CRN)
    created: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def to_json(self) -> str:
        text = json.dumps(asdict(self), ensure_ascii=False, indent=2)
        # รายการ seed ยาวหลายร้อยบรรทัด: รวม array ของตัวเลขให้อยู่บรรทัดเดียว
        return re.sub(
            r"\[\s*([-\d.,\s]+?)\s*\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text
        )

    @classmethod
    def from_json(cls, text: str) -> ExperimentMeta:
        data = json.loads(text)
        data["seeds"] = tuple(data["seeds"])
        data["interventions"] = tuple(InterventionInfo(**i) for i in data["interventions"])
        if data.get("multiplier") is not None:
            data["multiplier"] = tuple(data["multiplier"])
        return cls(**data)


def describe_interventions(config: ModelConfig) -> tuple[InterventionInfo, ...]:
    """รายการ intervention ของ scenario พร้อมค่าก่อนเปลี่ยน (ค่าใน config)"""
    items = []
    for item in config.interventions:
        section, _, name = item.parameter.partition(".")
        before = getattr(getattr(config, section, None), name, None)
        items.append(InterventionInfo(item.parameter, item.start, item.end, item.value, before))
    return tuple(items)


def build_meta(
    name: str,
    config_path: Path,
    config: ModelConfig,
    base: Ensemble,
    comparisons: Mapping[str, Comparison],
    multiplier: tuple[str, str] | None = None,
    wall_seconds: float | None = None,
) -> ExperimentMeta:
    return ExperimentMeta(
        name=name,
        config=str(config_path),
        t0=min(item.start for item in config.interventions),
        seeds=base.seeds,
        n_periods=base.n_periods,
        interventions=describe_interventions(config),
        config_hash=config_hash(config),
        multiplier=multiplier,
        wall_seconds=wall_seconds,
        pre_t0_max_abs=max(c.pre_t0_max_abs for c in comparisons.values()),
    )


def pre_t0_difference(baseline: Ensemble, scenario: Ensemble, t0: int) -> float:
    """max |scenario − baseline| ก่อน t₀ ของทุก metric (NaN ที่ตรงกันนับเป็น 0) ต้องเป็น 0 ถ้า CRN ถูกต้อง"""
    b, s = baseline.values[:, :t0], scenario.values[:, :t0]
    diff = np.where(np.isnan(b) & np.isnan(s), 0.0, np.abs(s - b))
    return float(np.max(np.nan_to_num(diff, nan=np.inf)))


def save_multiplier(multiplier: Multiplier, directory: Path) -> Path:
    path = directory / MULTIPLIER_FILE
    pd.DataFrame(
        {
            "h": multiplier.horizons,
            "value": multiplier.value,
            "lower": multiplier.lower,
            "upper": multiplier.upper,
        }
    ).to_csv(path, index=False)
    return path


@dataclass(frozen=True)
class ExperimentResult:
    directory: Path
    meta: ExperimentMeta
    comparisons: dict[str, Comparison]
    multiplier: Multiplier | None

    @property
    def name(self) -> str:
        return self.meta.name

    def load_ensembles(self) -> tuple[Ensemble, Ensemble]:
        """(baseline, scenario) ensemble จาก Parquet"""
        return (
            Ensemble.load(self.directory / "baseline"),
            Ensemble.load(self.directory / "scenario"),
        )


def _comparisons_from_csv(
    path: Path, t0: int, n_seeds: int, pre_t0_max_abs: float
) -> dict[str, Comparison]:
    frame = pd.read_csv(path)
    result: dict[str, Comparison] = {}
    for metric, group in frame.groupby("metric", sort=False):
        group = group.sort_values("period")
        periods = group["period"].to_numpy()
        if periods[0] != -t0:
            msg = f"{path}: t₀ ใน experiment.json ({t0}) ไม่ตรงกับ comparison.csv ({-periods[0]})"
            raise ValueError(msg)
        mode: Mode = group["mode"].iloc[0]
        result[str(metric)] = Comparison(
            metric=str(metric),
            mode=mode,
            t0=t0,
            n_seeds=n_seeds,
            mean=group["mean"].to_numpy(),
            sd=group["sd"].to_numpy(),
            lower=group["lower"].to_numpy(),
            upper=group["upper"].to_numpy(),
            pre_t0_max_abs=pre_t0_max_abs,
        )
    return result


def load_experiment(directory: Path) -> ExperimentResult:
    """โหลดผลของโฟลเดอร์ที่ `abm experiment` สร้าง (ต้องมี `experiment.json` และ `comparison.csv`)

    Raises:
        FileNotFoundError: ไม่มี `experiment.json` (ผลก่อน Phase 9: สร้างด้วย `abm report --config`)
    """
    meta_path = directory / META_FILE
    if not meta_path.exists():
        msg = (
            f"{directory} ไม่มี {META_FILE} (ผลก่อน Phase 9): "
            f"สร้างด้วย `abm report {directory} --config <scenario.toml>`"
        )
        raise FileNotFoundError(msg)
    meta = ExperimentMeta.from_json(meta_path.read_text())
    comparisons = _comparisons_from_csv(
        directory / COMPARISON_FILE, meta.t0, len(meta.seeds), meta.pre_t0_max_abs
    )
    multiplier = None
    path = directory / MULTIPLIER_FILE
    if path.exists() and meta.multiplier is not None:
        table = pd.read_csv(path)
        multiplier = Multiplier(
            meta.multiplier[0],
            meta.multiplier[1],
            table["h"].to_numpy(),
            table["value"].to_numpy(),
            table["lower"].to_numpy(),
            table["upper"].to_numpy(),
        )
    return ExperimentResult(directory, meta, comparisons, multiplier)


def discover(root: Path) -> list[Path]:
    """โฟลเดอร์ผลที่โหลดได้ใต้ `root` (มี `experiment.json` และ `comparison.csv`) เรียงตามชื่อ"""
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.iterdir() if (p / META_FILE).is_file() and (p / COMPARISON_FILE).is_file()
    )
