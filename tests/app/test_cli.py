"""cli.py: `abm run` (Phase 2) (`experiment` กับ `sensitivity` ทดสอบในไฟล์ของตัวเอง)"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import abm
from abm.cli import app
from abm.observers.recorder import read_run

BASELINE = Path(__file__).resolve().parents[2] / "configs" / "baseline.toml"
runner = CliRunner()


def test_help_lists_the_commands_in_plan_section_6_6() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "experiment", "sensitivity"):
        assert command in result.output


def test_running_without_arguments_shows_help_instead_of_failing_silently() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output


def test_version_flag_reports_the_installed_package_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert abm.__version__ in result.output


def small_config(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "small.toml"
    path.write_text(
        "[simulation]\nperiods = 12\nburn_in = 4\n"
        "[population]\nn_households = 200\nn_cfirms = 10\n" + extra
    )
    return path


def test_run_simulates_and_writes_the_time_series_and_metadata(tmp_path: Path) -> None:
    out = tmp_path / "result"
    result = runner.invoke(app, ["run", str(small_config(tmp_path)), "--seed", "7", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "macro.parquet").exists() and (out / "meta.json").exists()
    assert "รันครบ 12 ไตรมาส" in result.output
    assert "อัตราว่างงาน" in result.output and str(out) in result.output
    assert read_run(out).meta["seed"] == 7


def test_run_with_the_same_seed_writes_identical_results(tmp_path: Path) -> None:
    config = str(small_config(tmp_path))
    for name in ("a", "b"):
        runner.invoke(app, ["run", config, "--seed", "5", "-o", str(tmp_path / name)])
    a, b = read_run(tmp_path / "a").macro, read_run(tmp_path / "b").macro
    assert a.equals(b)


def test_run_defaults_the_output_folder_to_outputs_config_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = small_config(tmp_path)
    result = runner.invoke(app, ["run", str(config), "--seed", "3"])
    assert result.exit_code == 0
    assert (tmp_path / "outputs" / "small-seed3" / "macro.parquet").exists()


def test_run_reports_unknown_config_keys_as_a_usage_error(tmp_path: Path) -> None:
    config = small_config(tmp_path, "[firms]\ninventory_targett = 0.1\n")
    result = runner.invoke(app, ["run", str(config), "-o", str(tmp_path / "x")])
    assert result.exit_code == 2
    assert "inventory_targett" in result.output
    assert not (tmp_path / "x").exists()


def test_run_explains_when_the_economy_cannot_be_initialised(tmp_path: Path) -> None:
    config = small_config(tmp_path, "[government]\npublic_employment_share = 0.12\n")
    result = runner.invoke(app, ["run", str(config), "-o", str(tmp_path / "x")])
    assert result.exit_code == 1
    assert "markup" in result.output


def test_run_rejects_a_config_path_that_does_not_exist(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", str(tmp_path / "missing.toml")])
    assert result.exit_code == 2
