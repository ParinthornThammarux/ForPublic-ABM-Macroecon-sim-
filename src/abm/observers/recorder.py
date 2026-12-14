"""บันทึกผลการรัน: time series เป็น Parquet และ metadata เป็น JSON (Plan.md §6.1 ข้อ 7)

interface กลางของโมเดลกับ experiment layer และภาษาอื่น (เช่น Julia ใน Plan.md §1.3) คือ
TOML (input) และ Parquet (output) ไม่มี pickle
"""

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from abm.config import ModelConfig

MACRO_FILE = "macro.parquet"
META_FILE = "meta.json"
_TRACKED_PACKAGES = ("abm", "numpy", "pandas", "pyarrow", "pydantic", "scipy")


@dataclass(frozen=True)
class RunResult:
    """ผลของ 1 run: time series ราย period (index = t) และ metadata"""

    macro: pd.DataFrame
    meta: dict[str, Any]


class Recorder:
    """สะสมค่า scalar ราย period แล้วแปลงเป็น DataFrame ตอนจบ"""

    def __init__(self) -> None:
        self._rows: list[dict[str, float]] = []

    def append(self, row: dict[str, float]) -> None:
        self._rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self._rows, dtype=np.float64)
        frame.index.name = "t"
        return frame


def config_hash(config: ModelConfig) -> str:
    """hash ของ config ทั้งหมด (ใช้ระบุว่า run สองรอบใช้ parameter ชุดเดียวกัน)"""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def git_commit() -> str | None:
    """commit ของโค้ดที่รัน (None ถ้าไม่ใช่ git repo หรือยังไม่มี commit)"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip() or None


def build_meta(config: ModelConfig, seed: int, elapsed_seconds: float) -> dict[str, Any]:
    return {
        "seed": seed,
        "config_hash": config_hash(config),
        "config": config.model_dump(mode="json"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in _TRACKED_PACKAGES},
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def write_run(result: RunResult, directory: Path) -> Path:
    """เขียน `macro.parquet` และ `meta.json` ลงใน directory (สร้างถ้ายังไม่มี)"""
    directory.mkdir(parents=True, exist_ok=True)
    result.macro.to_parquet(directory / MACRO_FILE)
    (directory / META_FILE).write_text(json.dumps(result.meta, indent=2, ensure_ascii=False))
    return directory


def read_run(directory: Path) -> RunResult:
    macro = pd.read_parquet(directory / MACRO_FILE)
    meta = json.loads((directory / META_FILE).read_text())
    return RunResult(macro=macro, meta=meta)
