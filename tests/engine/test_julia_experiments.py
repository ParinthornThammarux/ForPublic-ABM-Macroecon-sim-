"""experiments/ เรียก Julia engine ผ่าน worker ค้างอยู่ (Plan.md §1.5 M5, M7)

ทุก test รัน process `julia` จริง จึงติด `slow` (ข้ามเมื่อไม่มี julia) ความถูกต้องของตัวเลขเทียบ Python core เดิม
อยู่ที่ `test_engine_golden.py` และ `src/julia/ABMEngine/test/run_parity.jl`
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from abm.cli import app
from abm.config import ModelConfig, load_config
from abm.engine.pool import JuliaPool, get_pool
from abm.experiments.calibration import STATISTICS, CalibrationEvaluator, CalibrationSpec
from abm.experiments.runner import run_ensemble
from abm.experiments.sensitivity import (
    ModelEvaluator,
    ParameterRange,
    evaluate_design,
    load_spec,
    run_sensitivity,
)

ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("julia") is None, reason="ไม่มี julia ใน PATH"),
]

SMALL = {
    "simulation": {"periods": 40, "burn_in": 10},
    "population": {"n_households": 300, "n_cfirms": 15, "n_kfirms": 3, "n_banks": 3},
}


def small_config(**sections: dict[str, object]) -> ModelConfig:
    """baseline.toml ที่ย่อขนาดและสั้น (รันเร็ว)"""
    values = load_config(ROOT / "configs" / "baseline.toml").model_dump()
    for name, update in {**SMALL, **sections}.items():
        values[name] = {**values[name], **update}
    return ModelConfig.model_validate(values)


def test_each_seed_gives_the_same_result_whatever_the_number_of_workers() -> None:
    config, seeds = small_config(), [5, 6, 7]
    one = run_ensemble(config, seeds, n_jobs=1)
    many = run_ensemble(config, seeds, n_jobs=3)
    np.testing.assert_array_equal(one.values, many.values)


def test_progress_counts_finished_runs() -> None:
    seen: list[int] = []
    run_ensemble(small_config(), [1, 2, 3], n_jobs=2, progress=seen.append)
    assert seen == [1, 2, 3]


def test_a_failed_run_does_not_stop_the_others_and_reports_its_kind() -> None:
    good = small_config()
    infeasible = small_config(government={"income_tax_rate": 0.9})
    pool = JuliaPool(2)
    try:
        outcomes = pool.run([(good, 1), (infeasible, 1), (good, 2)])
    finally:
        pool.close()
    assert outcomes[0].run is not None and outcomes[2].run is not None
    assert outcomes[1].error is not None and outcomes[1].error.kind == "init"
    with pytest.raises(ValueError, match="."):
        outcomes[1].unwrap()


def test_a_killed_worker_is_replaced_on_the_next_call() -> None:
    pool = JuliaPool(1)
    try:
        assert pool.run([(small_config(), 1)])[0].run is not None
        pool._workers[0].process.kill()  # noqa: SLF001
        pool._workers[0].process.wait()  # noqa: SLF001
        assert pool.run([(small_config(), 2)])[0].run is not None
    finally:
        pool.close()


def test_the_shared_pool_is_reused_between_calls() -> None:
    assert get_pool(2) is get_pool(2)
    assert get_pool(2) is not get_pool(3)


# ---------------------------------------------------------------------------
# sensitivity / calibration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_spec(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("sens")
    (directory / "base.toml").write_text(
        "[simulation]\nperiods = 24\nburn_in = 8\n"
        "[population]\nn_households = 200\nn_cfirms = 10\nn_kfirms = 2\nn_banks = 3\n"
    )
    (directory / "spec.toml").write_text(
        'name = "tiny"\nbase = "base.toml"\nseeds = [1, 2]\ntrajectories = 2\n'
        'outputs = ["mean:unemployment_rate", "mean:cpi", "moment:sigma_y"]\n'
        '[[parameters]]\nname = "government.income_tax_rate"\nlow = 0.15\nhigh = 0.25\n'
        'reason = "r"\n'
        '[[parameters]]\nname = "households.propensity_to_consume_income"\n'
        'low = 0.8\nhigh = 1.0\nreason = "r"\n'
        '[[parameters]]\nname = "banks.loan_term"\nlow = 4\nhigh = 12\nreason = "r"\n'
    )
    return directory / "spec.toml"


def test_morris_gives_the_same_design_outputs_whatever_the_number_of_workers(
    tiny_spec: Path,
) -> None:
    spec = load_spec(tiny_spec)
    one = run_sensitivity(spec, n_jobs=1)
    many = run_sensitivity(spec, n_jobs=3)
    np.testing.assert_array_equal(one.design, many.design)
    np.testing.assert_array_equal(one.outputs, many.outputs)
    assert one.n_imputed == many.n_imputed


def test_a_design_point_whose_economy_cannot_start_is_nan(tiny_spec: Path) -> None:
    spec = load_spec(tiny_spec)
    names = [p.name for p in spec.parameters]
    # จุดที่สองมี income_tax_rate 0.5 + public share ที่ทำให้ init ไม่ได้
    design = np.array([[0.2, 0.9, 7.0], [0.5, 0.9, 7.0]])
    spec = spec.model_copy(update={"overrides": {"government": {"public_employment_share": 0.12}}})
    evaluator = ModelEvaluator(spec, load_config(spec.base))
    got = evaluate_design(evaluator, names, design, [1], n_jobs=2)
    assert np.all(np.isnan(got[1])) and np.isfinite(got[0]).all()


def calibration_spec() -> CalibrationSpec:
    return CalibrationSpec(
        name="t",
        base=ROOT / "configs" / "baseline.toml",
        parameters=[
            ParameterRange(name="government.income_tax_rate", low=0.1, high=0.3, reason="r")
        ],
        seeds=[1, 2],
        overrides=SMALL,
    )


def test_calibration_statistics_are_finite_for_a_viable_point_and_nan_for_an_infeasible_one() -> (
    None
):
    spec = calibration_spec()
    evaluator = CalibrationEvaluator(spec, load_config(spec.base))
    design = np.array([[0.15], [0.2], [0.9]])  # จุดสุดท้ายเริ่มต้นไม่ได้
    got = evaluate_design(evaluator, ["government.income_tax_rate"], design, [1, 2], 2)
    assert got.shape == (3, len(STATISTICS))
    assert np.all(np.isnan(got[2])) and np.isfinite(got[0]).sum() >= len(STATISTICS) - 2


def test_cli_robustness_writes_the_variant_table(tmp_path: Path) -> None:
    (tmp_path / "tax.toml").write_text(
        "[simulation]\nperiods = 16\nburn_in = 4\n"
        "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
        '[[interventions]]\nparameter = "government.income_tax_rate"\nstart = 8\nvalue = 0.12\n'
    )
    (tmp_path / "p.toml").write_text(
        "[[parameters]]\nname = 'households.propensity_to_consume_income'\n"
        "low = 0.7\nhigh = 1.0\nreason = 'r'\n"
        "[[parameters]]\nname = 'government.income_tax_rate'\n"
        "low = 0.1\nhigh = 0.3\nreason = 'r'\n"
    )
    (tmp_path / "spec.toml").write_text(
        "name = 'tiny'\nscenarios = ['tax.toml']\nparameters_from = 'p.toml'\n"
        "n_seeds = 3\nhorizon = 7\nwindows = [[0, 3], [3, 7]]\nn_joint = 1\n"
        "metrics = ['gdp_real', 'unemployment_rate']\n"
        "[[variants]]\nname = 'threshold'\ndescription = 'd'\n"
        "[variants.overrides]\n'firms.wage_rule' = 'threshold'\n"
    )
    result = CliRunner().invoke(
        app,
        ["robustness", str(tmp_path / "spec.toml"), "--jobs", "3", "-o", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "variants.csv").read_text().strip()
