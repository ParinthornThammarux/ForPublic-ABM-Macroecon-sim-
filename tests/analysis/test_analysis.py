"""analysis/tools/plot_run.py: สคริปต์พล็อตต้องทำงานโดยไม่มี warning (เช่น ฟอนต์ไม่มีอักษรไทย)"""

import importlib.util
from pathlib import Path

import pytest

from abm.config import ModelConfig
from abm.engine.run import run_julia
from abm.observers.recorder import write_run

SCRIPT = Path(__file__).resolve().parents[2] / "analysis" / "tools" / "plot_run.py"


@pytest.fixture(scope="module")
def plot_run():  # noqa: ANN201
    spec = importlib.util.spec_from_file_location("plot_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plot_script_renders_a_run_to_a_png_without_warnings(plot_run, tmp_path: Path) -> None:  # noqa: ANN001
    config = ModelConfig.model_validate(
        {
            "population": {"n_households": 200, "n_cfirms": 10},
            "simulation": {"periods": 12, "burn_in": 4},
        }
    )
    write_run(run_julia(config, 1), tmp_path / "run")
    figure = plot_run.plot(tmp_path / "run", tmp_path / "run.png")
    assert figure.exists() and figure.stat().st_size > 10_000


BENCHMARK = Path(__file__).resolve().parents[2] / "analysis" / "tools" / "benchmark.py"


def test_benchmark_script_times_a_run_on_the_julia_engine(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("benchmark", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "tiny.toml"
    config.write_text(
        "[simulation]\nperiods = 12\nburn_in = 4\n"
        "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
    )
    assert module.time_single(config, 8) > 0.0


PARAMETER_TABLE = Path(__file__).resolve().parents[2] / "analysis" / "tools" / "parameter_table.py"


def test_parameter_table_lists_every_config_field_with_unit_and_source() -> None:
    spec = importlib.util.spec_from_file_location("parameter_table", PARAMETER_TABLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = module.rows(ModelConfig(), {"firms.dividend_payout": "ทั้งสอง"})
    names = {row["parameter"] for row in table}
    assert {"firms.dividend_payout", "banks.loan_term", "initial.wage"} <= names
    assert all(row["หน่วย"] and row["แหล่งที่มา"] for row in table)  # config.py บังคับอยู่แล้ว
    labelled = next(r for r in table if r["parameter"] == "firms.dividend_payout")
    assert labelled["Morris"] == "ทั้งสอง"
    pending = module.provisional(table)
    assert "banks.max_firm_leverage" in pending and "firms.dividend_payout" not in pending
    text = module.render(table)
    assert text.count("\n| firms.") == sum(r["parameter"].startswith("firms.") for r in table)
    assert f"({len(pending)} จาก {len(table)} ตัว)" in text


@pytest.fixture(scope="module")
def robustness_confirm():  # noqa: ANN201
    path = Path(__file__).resolve().parents[2] / "analysis" / "policy" / "robustness_confirm.py"
    spec = importlib.util.spec_from_file_location("robustness_confirm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_confirm_spec_selects_only_variants_reversed_in_reliable_metrics(  # noqa: ANN201
    robustness_confirm, tmp_path: Path
) -> None:
    import pandas as pd

    summary = pd.DataFrame(
        [
            {"scenario": "a", "metric": "gdp_real", "reversed": 2, "reversed_by": "v1, v2"},
            {"scenario": "a", "metric": "loans_to_gdp", "reversed": 1, "reversed_by": "v3"},
            {"scenario": "b", "metric": "loans_to_gdp", "reversed": 1, "reversed_by": "v4"},
            {"scenario": "b", "metric": "gdp_real", "reversed": 0, "reversed_by": ""},
        ]
    )
    assert robustness_confirm.flagged_variants(summary) == {"a": ["v1", "v2"]}
    source = tmp_path / "policy.toml"
    source.write_text('name = "policy"\nn_seeds = 20\nseed_start = 1\n\n[[variants]]\nname = "x"\n')
    text = robustness_confirm.make_spec(source, summary, seeds=100, seed_start=101)
    assert "n_seeds = 100" in text and "seed_start = 101" in text and 'name = "confirm"' in text
    assert text.index("[select]") < text.index("[[variants]]")
    assert 'a = ["v1", "v2"]' in text and "v3" not in text
