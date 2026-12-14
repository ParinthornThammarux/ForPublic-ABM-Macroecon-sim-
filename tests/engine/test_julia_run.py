"""รันโมเดลบน Julia engine ผ่าน `abm.engine.run` และ `abm run` (Plan.md §1.5 M4, M7)

ทุก test เรียก process `julia` จริง จึงติด `slow` (ข้ามเมื่อไม่มี julia) ความถูกต้องของตัวเลขเทียบ Python core
เดิมอยู่ที่
`test_engine_golden.py` (macro) และ `src/julia/ABMEngine/test/run_parity.jl` (state ทั้งโมเดลต่อไตรมาส)
"""

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from abm.cli import app
from abm.config import ModelConfig, load_config
from abm.engine.run import ensure_warmup, run_julia_many
from abm.observers.recorder import read_run

ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("julia") is None, reason="ไม่มี julia ใน PATH"),
]


def short(config: str, periods: int) -> ModelConfig:
    """config ใน configs/ ที่ลดจำนวนไตรมาส"""
    values = load_config(ROOT / "configs" / config).model_dump()
    values["simulation"] = {**values["simulation"], "periods": periods, "burn_in": periods // 4}
    return ModelConfig.model_validate(values)


def test_many_seeds_run_in_one_call_and_keep_the_order_of_the_seeds() -> None:
    config = short("calibrated.toml", 40)
    runs = run_julia_many(config, [3, 1, 2])
    assert [r.result.meta["seed"] for r in runs] == [3, 1, 2]
    for run in runs:
        assert list(run.result.macro.columns)[0] == "unemployment_rate"
        assert run.result.macro.index.name == "t" and len(run.result.macro) == 40
        assert run.result.meta["engine"] == "julia"
        assert len(run.units_sold) == len(run.is_capital_firm)


def test_scenario_interventions_change_the_config_in_the_middle_of_the_run() -> None:
    """scenario ที่ intervention เริ่มที่ไตรมาส 300: ตั้ง t₀ ไว้ที่ไตรมาส 30 แล้วดู policy rate เปลี่ยนทันที"""
    values = load_config(ROOT / "configs" / "scenarios" / "rate_hike.toml").model_dump()
    values["simulation"] = {**values["simulation"], "periods": 40, "burn_in": 10}
    values["interventions"] = [{**item, "start": 30} for item in values["interventions"]]
    macro = run_julia_many(ModelConfig.model_validate(values), [3])[0].result.macro
    assert macro["policy_rate"].iloc[30] > macro["policy_rate"].iloc[29]


def test_ensure_warmup_rewrites_only_when_the_state_changes(tmp_path: Path) -> None:
    project = tmp_path / "ABMEngine"
    project.mkdir()
    target = ensure_warmup(project)
    assert target is not None
    assert (project / "warmup" / "options.bundle").is_file()  # ตัวเลือกที่ปิดไว้ (M6)
    first = target.stat().st_mtime_ns
    assert ensure_warmup(project) == target
    assert target.stat().st_mtime_ns == first  # ไม่แตะไฟล์ → Julia ไม่ precompile ซ้ำ
    target.write_bytes(b"stale")
    ensure_warmup(project)
    assert target.read_bytes() != b"stale"


def test_cli_run_writes_the_run_directory_and_records_the_engine(tmp_path: Path) -> None:
    config = tmp_path / "short.toml"
    config.write_text(
        f'extends = "{ROOT / "configs" / "calibrated.toml"}"\n'
        "[simulation]\nperiods = 40\nburn_in = 10\n"
    )
    directory = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["run", str(config), "--seed", "5", "--output", str(directory)]
    )
    assert result.exit_code == 0, result.output
    run = read_run(directory)
    assert run.meta["engine"] == "julia" and run.meta["seed"] == 5
    assert len(run.macro) == 40
