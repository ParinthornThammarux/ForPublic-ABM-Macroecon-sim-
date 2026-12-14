"""observers/recorder.py: ผลลัพธ์เป็น Parquet + meta.json (Plan.md §6.1 ข้อ 7)"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abm.config import ModelConfig
from abm.engine.run import run_julia
from abm.observers.recorder import (
    META_FILE,
    Recorder,
    RunResult,
    config_hash,
    git_commit,
    read_run,
    write_run,
)


@pytest.fixture(scope="module")
def result() -> RunResult:
    config = ModelConfig.model_validate(
        {
            "population": {"n_households": 200, "n_cfirms": 10},
            "simulation": {"periods": 12, "burn_in": 4},
        }
    )
    return run_julia(config, 3)


def test_config_hash_is_stable_and_changes_with_any_parameter() -> None:
    base = ModelConfig()
    assert config_hash(base) == config_hash(ModelConfig())
    changed = ModelConfig.model_validate({"firms": {"inventory_target": 0.2}})
    assert config_hash(base) != config_hash(changed)


def test_recorder_builds_a_float_table_indexed_by_period() -> None:
    recorder = Recorder()
    recorder.append({"a": 1.0, "b": 2.0})
    recorder.append({"a": 3.0, "b": 4.0})
    frame = recorder.to_frame()
    assert frame.index.name == "t" and list(frame.index) == [0, 1]
    assert (frame.dtypes == np.float64).all()


def test_an_empty_recorder_gives_an_empty_table() -> None:
    assert Recorder().to_frame().empty


def test_parquet_round_trip_preserves_every_number(result: RunResult, tmp_path: Path) -> None:
    write_run(result, tmp_path / "run")
    loaded = read_run(tmp_path / "run")
    pd.testing.assert_frame_equal(loaded.macro, result.macro)
    assert loaded.meta == result.meta


def test_meta_records_what_is_needed_to_reproduce_the_run(result: RunResult) -> None:
    meta = result.meta
    assert meta["seed"] == 3
    assert meta["config_hash"] == config_hash(ModelConfig.model_validate(meta["config"]))
    assert {"abm", "numpy", "pandas"} <= set(meta["packages"])
    assert meta["python"].startswith("3.14")
    assert meta["elapsed_seconds"] >= 0


def test_meta_json_is_plain_json_that_other_languages_can_read(
    result: RunResult, tmp_path: Path
) -> None:
    write_run(result, tmp_path)
    parsed = json.loads((tmp_path / META_FILE).read_text())
    assert parsed["config"]["population"]["n_households"] == 200


def test_git_commit_is_none_or_a_full_hash() -> None:
    commit = git_commit()
    assert commit is None or re.fullmatch(r"[0-9a-f]{40}", commit)


def test_writing_creates_missing_directories(result: RunResult, tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c"
    write_run(result, target)
    assert (target / "macro.parquet").exists()
