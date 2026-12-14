"""experiments/sensitivity.py: spec, Morris, Sobol และ `abm sensitivity` (Plan.md §7.3, §7.5)"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from abm.cli import app
from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia
from abm.experiments.sensitivity import (
    ModelEvaluator,
    ParameterRange,
    SensitivityRunError,
    SensitivitySpec,
    build_config,
    check_spec_ranges,
    evaluate_design,
    impute_missing,
    load_spec,
    output_values,
    render_report,
    run_sensitivity,
    save_result,
    scale_ranges,
    select_parameters,
)
from abm.observers.moments import cyclical_moments

ROOT = Path(__file__).resolve().parents[2]
MORRIS_SPEC = ROOT / "configs" / "sensitivity" / "morris.toml"
runner = CliRunner()


def param(name: str, low: float = 0.0, high: float = 1.0) -> dict:
    return {"name": name, "low": low, "high": high, "reason": "test"}


def spec_dict(**extra: object) -> dict:
    return {
        "name": "toy",
        "base": "base.toml",
        "parameters": [param("firms.expectation_speed", 0.1, 0.5)],
        "outputs": ["mean:unemployment_rate"],
        "seeds": [1],
        **extra,
    }


def toy_spec(n: int = 3, **extra: object) -> SensitivitySpec:
    names = [f"firms.p{i}" for i in range(n)]
    extra.setdefault("seeds", [1, 2])
    data = spec_dict(
        parameters=[param(name) for name in names], outputs=["mean:a", "mean:b"], **extra
    )
    # ชื่อ section ถูกต้องเพราะผ่าน validator แต่ field ไม่มีจริง: ใช้กับ evaluator ปลอมเท่านั้น
    return SensitivitySpec.model_validate(data)


class Additive:
    """f_a = 10 x0 + 1 x1 (x2 ไม่มีผล), f_b = x1² + seed·0.001 (ใช้ตรวจ seed และการเฉลี่ย)"""

    def __init__(self) -> None:
        self.seeds_seen: list[int] = []

    def __call__(self, values: Mapping[str, float], seed: int) -> np.ndarray:
        x = [values[f"firms.p{i}"] for i in range(3)]
        return np.array([10 * x[0] + x[1], x[1] ** 2 + 0.001 * seed])


@pytest.fixture(scope="module")
def macro() -> tuple[pd.DataFrame, int]:
    config = ModelConfig.model_validate(
        {
            "simulation": {"periods": 40, "burn_in": 10},
            "population": {"n_households": 200, "n_cfirms": 10, "n_kfirms": 2, "n_banks": 3},
        }
    )
    return run_julia(config, 1).macro, 10


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("sens")
    (directory / "base.toml").write_text(
        "[simulation]\nperiods = 24\nburn_in = 8\n"
        "[population]\nn_households = 200\nn_cfirms = 10\nn_kfirms = 2\nn_banks = 3\n"
    )
    (directory / "spec.toml").write_text(
        'name = "tiny"\nbase = "base.toml"\nseeds = [1]\ntrajectories = 2\n'
        'outputs = ["mean:unemployment_rate", "mean:cpi", "moment:sigma_y"]\n'
        '[[parameters]]\nname = "government.income_tax_rate"\nlow = 0.15\nhigh = 0.25\n'
        'reason = "r"\n'
        '[[parameters]]\nname = "households.propensity_to_consume_income"\n'
        'low = 0.8\nhigh = 1.0\nreason = "r"\n'
        '[[parameters]]\nname = "banks.loan_term"\nlow = 4\nhigh = 12\nreason = "r"\n'
    )
    return directory / "spec.toml"


class TestSpec:
    def test_valid_spec_loads_and_resolves_the_base_path_next_to_the_file(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "s.toml").write_text(
            'name = "t"\nbase = "../baseline.toml"\nseeds = [1]\noutputs = ["mean:cpi"]\n'
            '[[parameters]]\nname = "firms.expectation_speed"\nlow = 0.1\nhigh = 0.5\n'
            'reason = "r"\n'
        )
        spec = load_spec(tmp_path / "s.toml")
        assert spec.base == (tmp_path.parent / "baseline.toml").resolve()

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"parameters": [param("firms.expectation_speed", 0.5, 0.1)]}, "low"),
            ({"parameters": [param("population.n_households", 1, 2)]}, "section"),
            ({"parameters": [param("simulation.periods", 1, 2)]}, "section"),
            ({"parameters": [param("firms")]}, "section.field"),
            (
                {
                    "parameters": [
                        param("firms.expectation_speed"),
                        param("firms.expectation_speed"),
                    ]
                },
                "ซ้ำ",
            ),
            ({"outputs": ["unemployment_rate"]}, "output"),
            ({"outputs": ["max:cpi"]}, "output"),
            ({"outputs": []}, "at least 1"),
            ({"seeds": []}, "at least 1"),
            ({"parameters": []}, "at least 1"),
            ({"method": "sobol", "n_samples": 100}, "กำลังของ 2"),
            ({"unknown_key": 1}, "unknown_key"),
        ],
    )
    def test_invalid_specs_are_rejected_with_a_reason(self, change: dict, message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            SensitivitySpec.model_validate(spec_dict(**change))

    def test_a_parameter_range_must_explain_itself(self) -> None:
        with pytest.raises(ValidationError):
            ParameterRange.model_validate({"name": "firms.x", "low": 0, "high": 1, "reason": ""})

    def test_shipped_morris_spec_covers_the_parameters_and_all_ranges_are_valid(self) -> None:
        spec = load_spec(MORRIS_SPEC)
        base = load_config(spec.base)
        check_spec_ranges(spec, base)
        assert len(spec.parameters) >= 50
        for p in spec.parameters:
            section, name = p.name.split(".")
            value = getattr(getattr(base, section), name)
            assert p.low <= value <= p.high, f"{p.name}: ค่าฐาน {value} อยู่นอก [{p.low}, {p.high}]"
            if isinstance(value, int):
                assert p.low == int(p.low) and p.high == int(p.high), p.name
            assert len(p.reason) > 5

    def test_shipped_spec_leaves_out_structural_and_inactive_parameters(self) -> None:
        names = {p.name for p in load_spec(MORRIS_SPEC).parameters}
        base = load_config(load_spec(MORRIS_SPEC).base)
        assert base.government.fiscal_rule == "none" and base.central_bank.rule == "fixed"
        for inactive in ("government.debt_target_ratio", "central_bank.taylor_inflation_weight",
                         "firms.wage_unemployment_threshold", "initial.wage"):  # fmt: skip
            assert inactive not in names

    def test_range_check_rejects_values_the_config_would_not_accept(self) -> None:
        base = ModelConfig()
        bad = SensitivitySpec.model_validate(
            spec_dict(parameters=[param("government.income_tax_rate", 0.1, 1.5)])
        )
        with pytest.raises(ValueError, match="ไม่ผ่าน validation"):
            check_spec_ranges(bad, base)

    def test_range_check_rejects_non_numeric_parameters(self) -> None:
        spec = SensitivitySpec.model_validate(spec_dict(parameters=[param("firms.wage_rule")]))
        with pytest.raises(ValueError, match="ไม่ใช่ parameter ตัวเลข"):
            check_spec_ranges(spec, ModelConfig())


class TestRangeScale:
    def spec_ranges(self) -> list[ParameterRange]:
        return [
            ParameterRange(name="government.income_tax_rate", low=0.1, high=0.4, reason="r"),
            ParameterRange(name="firms.capital_duration", low=10, high=40, reason="r"),
        ]

    def test_ranges_shrink_toward_the_base_value_on_each_side(self) -> None:
        scaled = scale_ranges(self.spec_ranges(), ModelConfig(), 0.5)
        tax, life = scaled
        assert (tax.low, tax.high) == pytest.approx((0.15, 0.30))  # ฐาน 0.20: −0.05 / +0.10
        assert (life.low, life.high) == pytest.approx((15.0, 30.0))  # ฐาน 20: −5 / +10

    def test_scale_one_keeps_the_ranges_and_the_base_value_stays_inside(self) -> None:
        ranges = self.spec_ranges()
        assert scale_ranges(ranges, ModelConfig(), 1.0) == ranges
        for p in scale_ranges(ranges, ModelConfig(), 0.3):
            assert p.low < p.high

    def test_a_base_value_outside_the_range_cannot_be_shrunk(self) -> None:
        bad = [ParameterRange(name="government.income_tax_rate", low=0.3, high=0.4, reason="r")]
        with pytest.raises(ValueError, match="อยู่นอกช่อง"):
            scale_ranges(bad, ModelConfig(), 0.5)

    def test_the_shipped_local_spec_is_the_wide_spec_at_half_range(self) -> None:
        wide = load_spec(MORRIS_SPEC)
        local = load_spec(ROOT / "configs" / "sensitivity" / "morris_local.toml")
        assert local.range_scale == 0.5 and wide.range_scale == 1.0
        assert [p.model_dump() for p in local.parameters] == [
            p.model_dump() for p in wide.parameters
        ]
        base = load_config(local.base)
        check_spec_ranges(
            local.model_copy(update={"parameters": scale_ranges(local.parameters, base, 0.5)}), base
        )


class TestBuildConfig:
    def test_values_overrides_and_integer_rounding_are_applied(self) -> None:
        base = ModelConfig()
        config = build_config(
            base,
            {"population": {"n_households": 300}, "simulation": {"periods": 20, "burn_in": 5}},
            {"government.income_tax_rate": 0.17, "firms.capital_search_partners": 3.6},
        )
        assert config.government.income_tax_rate == 0.17
        assert config.firms.capital_search_partners == 4
        assert isinstance(config.firms.capital_search_partners, int)
        assert config.population.n_households == 300 and config.simulation.periods == 20

    def test_aggregate_shock_sizes_can_be_searched(self) -> None:
        ParameterRange(name="aggregate_shock.investment_sigma", low=0.03, high=0.08, reason="r")
        config = build_config(ModelConfig(), {}, {"aggregate_shock.investment_sigma": 0.05})
        assert config.aggregate_shock.investment_sigma == 0.05

    def test_interventions_of_the_base_config_are_dropped(self) -> None:
        base = ModelConfig.model_validate(
            {
                "interventions": [
                    {"parameter": "government.income_tax_rate", "start": 5, "value": 0.1}
                ]
            }
        )
        assert build_config(base, {}, {}).interventions == []

    def test_invalid_combinations_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="income_tax_rate"):
            build_config(ModelConfig(), {}, {"government.income_tax_rate": 2.0})


class TestOutputs:
    def test_mean_and_std_are_taken_after_the_burn_in(
        self, macro: tuple[pd.DataFrame, int]
    ) -> None:
        frame, burn = macro
        got = output_values(frame, ["mean:cpi", "std:cpi"], burn)
        assert got[0] == pytest.approx(frame["cpi"].iloc[burn:].mean())
        assert got[1] == pytest.approx(frame["cpi"].iloc[burn:].std(ddof=1))

    def test_moment_outputs_equal_the_docking_moments(
        self, macro: tuple[pd.DataFrame, int]
    ) -> None:
        frame, burn = macro
        expected = cyclical_moments(frame, burn)
        got = output_values(frame, ["moment:sigma_y", "moment:corr_c_y"], burn)
        assert got[0] == pytest.approx(expected["sigma_y"])
        assert got[1] == pytest.approx(expected["corr_c_y"])

    def test_median_ignores_the_outliers_that_break_the_mean(
        self, macro: tuple[pd.DataFrame, int]
    ) -> None:
        frame, burn = macro
        spiky = frame.assign(cpi=np.where(np.arange(len(frame)) == len(frame) - 1, 1e12, 1.0))
        got = output_values(spiky, ["median:cpi", "mean:cpi"], burn)
        assert got[0] == 1.0 and got[1] > 1e9

    def test_undefined_moments_become_nan_instead_of_failing(
        self, macro: tuple[pd.DataFrame, int]
    ) -> None:
        frame, burn = macro
        broken = frame.assign(gdp_real=0.0)
        got = output_values(broken, ["moment:sigma_y", "mean:cpi"], burn)
        assert np.isnan(got[0]) and np.isfinite(got[1])


class TestDesignEvaluation:
    def test_average_over_seeds_with_the_same_seeds_at_every_point(self) -> None:
        seen: list[tuple[float, int]] = []

        def evaluator(values: Mapping[str, float], seed: int) -> np.ndarray:
            seen.append((values["firms.p0"], seed))
            return np.array([values["firms.p0"] + seed])

        design = np.array([[0.0], [1.0], [2.0]])
        y = evaluate_design(evaluator, ["firms.p0"], design, [10, 20], n_jobs=1)
        assert y[:, 0].tolist() == [15.0, 16.0, 17.0]
        assert sorted(seen) == [(p, s) for p in (0.0, 1.0, 2.0) for s in (10, 20)]

    def test_seeds_that_give_nan_are_ignored_unless_all_are_nan(self) -> None:
        def evaluator(values: Mapping[str, float], seed: int) -> np.ndarray:
            if values["firms.p0"] == 1.0:
                return np.full(1, np.nan)
            return np.array([np.nan if seed == 1 else 5.0])

        y = evaluate_design(evaluator, ["firms.p0"], np.array([[0.0], [1.0]]), [1, 2], n_jobs=1)
        assert y[0, 0] == 5.0 and np.isnan(y[1, 0])

    def test_a_failing_run_stops_the_analysis_and_names_the_point(self) -> None:
        def evaluator(values: Mapping[str, float], seed: int) -> np.ndarray:
            if values["firms.p0"] > 0.5:
                msg = "boom"
                raise ZeroDivisionError(msg)
            return np.zeros(1)

        with pytest.raises(SensitivityRunError, match=r"(?s)จุดออกแบบ 1 seed 7.*boom.*firms.p0"):
            evaluate_design(evaluator, ["firms.p0"], np.array([[0.0], [1.0]]), [7], n_jobs=1)

    def test_parallel_evaluation_gives_the_same_numbers_as_serial(self) -> None:
        design = np.random.default_rng(0).random((12, 3))
        names = [f"firms.p{i}" for i in range(3)]
        serial = evaluate_design(Additive(), names, design, [1, 2], n_jobs=1)
        parallel = evaluate_design(Additive(), names, design, [1, 2], n_jobs=2)
        assert np.array_equal(serial, parallel)

    def test_missing_values_are_replaced_by_the_mean_of_the_defined_ones_and_counted(self) -> None:
        y = np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, np.nan]])
        filled, n = impute_missing(y)
        assert n == 2 and filled[1, 0] == 2.0 and filled[2, 1] == 15.0
        assert np.array_equal(filled[~np.isnan(y)], y[~np.isnan(y)])

    def test_no_missing_values_is_a_no_op_and_an_all_nan_output_is_an_error(self) -> None:
        y = np.ones((3, 2))
        assert impute_missing(y)[1] == 0
        with pytest.raises(ValueError, match="ทุกจุด"):
            impute_missing(np.array([[1.0, np.nan], [2.0, np.nan]]))


class TestMorris:
    def test_linear_effects_are_recovered_exactly_and_ranked(self) -> None:
        result = run_sensitivity(toy_spec(trajectories=8), n_jobs=1, evaluator=Additive())
        a = result.indices[result.indices["output"] == "mean:a"].set_index("parameter")
        assert a.loc["firms.p0", "mu_star"] == pytest.approx(10.0)
        assert a.loc["firms.p1", "mu_star"] == pytest.approx(1.0)
        assert a.loc["firms.p2", "mu_star"] == pytest.approx(0.0, abs=1e-12)
        assert a.loc["firms.p0", "sigma"] == pytest.approx(0.0, abs=1e-9)  # เส้นตรง: ไม่มี interaction
        assert result.ranking is not None
        assert result.ranking["parameter"].tolist()[0] == "firms.p0"
        assert result.ranking.set_index("parameter").loc["firms.p2", "score"] == 0.0

    def test_influence_score_is_normalised_per_output_and_thresholded(self) -> None:
        result = run_sensitivity(
            toy_spec(trajectories=8, influence_threshold=0.5), n_jobs=1, evaluator=Additive()
        )
        ranking = result.ranking.set_index("parameter")
        # p0 ขับ output a ทั้งหมด (คะแนน 1); p1 ขับ b (x1²) จึงได้คะแนนสูงแม้ผลต่อ a จะเล็ก
        assert ranking.loc["firms.p0", "score"] == pytest.approx(1.0)
        assert ranking.loc["firms.p1", "score"] == pytest.approx(1.0)
        assert ranking.loc["firms.p1", "driving_output"] == "mean:b"
        assert set(result.influential()) == {"firms.p0", "firms.p1"}
        assert not ranking.loc["firms.p2", "influential"]

    def test_design_has_k_plus_1_points_per_trajectory_inside_the_ranges(self) -> None:
        spec = toy_spec(trajectories=5)
        result = run_sensitivity(spec, n_jobs=1, evaluator=Additive())
        assert result.design.shape == (5 * 4, 3)
        assert result.design.min() >= 0.0 and result.design.max() <= 1.0

    def test_same_sample_seed_gives_the_same_design_and_a_different_one_changes_it(self) -> None:
        a = run_sensitivity(toy_spec(), n_jobs=1, evaluator=Additive())
        b = run_sensitivity(toy_spec(), n_jobs=1, evaluator=Additive())
        c = run_sensitivity(toy_spec(sample_seed=5), n_jobs=1, evaluator=Additive())
        assert np.array_equal(a.design, b.design) and not np.array_equal(a.design, c.design)

    def test_effect_is_the_output_change_over_the_whole_parameter_range(self) -> None:
        spec = SensitivitySpec.model_validate(
            spec_dict(
                parameters=[param("firms.p0", 0.0, 3.0), param("firms.p1", 0.0, 1.0)],
                outputs=["mean:a"],
                trajectories=6,
            )
        )

        def evaluator(values: Mapping[str, float], seed: int) -> np.ndarray:
            return np.array([values["firms.p0"] + values["firms.p1"]])

        result = run_sensitivity(spec, n_jobs=1, evaluator=evaluator)
        mu = result.indices.set_index("parameter")["mu_star"]
        # μ* วัดการเปลี่ยนของ output เมื่อ parameter วิ่งทั้งช่วง: p0 กว้าง 3 เท่าจึงได้ 3 เท่า
        assert mu["firms.p0"] == pytest.approx(3.0) and mu["firms.p1"] == pytest.approx(1.0)


class TestSobol:
    def test_first_and_total_order_indices_of_an_additive_function(self) -> None:
        spec = toy_spec(method="sobol", n_samples=1024, seeds=[1])

        def evaluator(values: Mapping[str, float], seed: int) -> np.ndarray:
            x0, x1 = values["firms.p0"], values["firms.p1"]
            return np.array([x0 + 2.0 * x1, x0])

        result = run_sensitivity(spec, n_jobs=1, evaluator=evaluator)
        a = result.indices[result.indices["output"] == "mean:a"].set_index("parameter")
        # Var = 1/12 + 4/12 → S₁ = (0.2, 0.8, 0) และเป็นฟังก์ชันบวกกัน จึง S_T = S₁
        assert a["S1"].tolist() == pytest.approx([0.2, 0.8, 0.0], abs=0.04)
        assert a["ST"].tolist() == pytest.approx([0.2, 0.8, 0.0], abs=0.04)
        assert result.ranking is None and result.design.shape[0] == 1024 * 5

    def test_interaction_shows_up_as_total_order_above_first_order(self) -> None:
        spec = toy_spec(method="sobol", n_samples=1024, seeds=[1])

        def evaluator(values: Mapping[str, float], seed: int) -> np.ndarray:
            x0, x1 = values["firms.p0"] - 0.5, values["firms.p1"] - 0.5
            return np.array([x0 * x1, 0.0])

        a = run_sensitivity(spec, n_jobs=1, evaluator=evaluator).indices
        a = a[a["output"] == "mean:a"].set_index("parameter")
        assert a.loc["firms.p0", "S1"] < 0.1 and a.loc["firms.p0", "ST"] > 0.8

    def test_sobol_uses_only_the_parameters_morris_found_influential(self, tmp_path: Path) -> None:
        pd.DataFrame(
            {"parameter": ["firms.p0", "firms.p1", "firms.p2"], "influential": [True, False, True]}
        ).to_csv(tmp_path / "ranking.csv", index=False)
        spec = toy_spec(method="sobol", n_samples=4, select_from=tmp_path / "ranking.csv")
        assert [p.name for p in select_parameters(spec)] == ["firms.p0", "firms.p2"]

    def test_selection_fails_when_nothing_is_influential(self, tmp_path: Path) -> None:
        pd.DataFrame({"parameter": ["firms.p0"], "influential": [False]}).to_csv(
            tmp_path / "r.csv", index=False
        )
        with pytest.raises(ValueError, match="ไม่มี parameter"):
            select_parameters(toy_spec(select_from=tmp_path / "r.csv"))


class TestReportAndFiles:
    def test_result_is_saved_with_design_outputs_indices_ranking_and_report(
        self, tmp_path: Path
    ) -> None:
        result = run_sensitivity(toy_spec(trajectories=4), n_jobs=1, evaluator=Additive())
        save_result(result, tmp_path / "r")
        for name in ("design.csv", "outputs.csv", "indices.csv", "ranking.csv", "report.md",
                     "spec.json"):  # fmt: skip
            assert (tmp_path / "r" / name).exists(), name
        report = (tmp_path / "r" / "report.md").read_text()
        assert "firms.p0" in report and "✅" in report
        assert render_report(result) == report
        ranking = pd.read_csv(tmp_path / "r" / "ranking.csv")
        assert ranking["score"].is_monotonic_decreasing

    def test_saved_ranking_can_drive_a_following_sobol_run(self, tmp_path: Path) -> None:
        morris = run_sensitivity(toy_spec(trajectories=6), n_jobs=1, evaluator=Additive())
        save_result(morris, tmp_path)
        spec = toy_spec(method="sobol", n_samples=8, select_from=tmp_path / "ranking.csv")
        chosen = {p.name for p in select_parameters(spec)}
        assert chosen == set(morris.influential()) and chosen == {"firms.p0", "firms.p1"}


class TestWithTheRealModel:
    def test_morris_runs_the_model_at_every_design_point(self, tiny: Path) -> None:
        spec = load_spec(tiny)
        result = run_sensitivity(spec, n_jobs=1)
        assert result.design.shape == (2 * 4, 3) and result.outputs.shape == (8, 3)
        assert np.all(np.isfinite(result.outputs)) and result.n_imputed == 0
        assert result.ranking is not None and len(result.ranking) == 3

    def test_evaluator_output_equals_a_direct_model_run_at_that_point(self, tiny: Path) -> None:
        spec = load_spec(tiny)
        values = {
            "government.income_tax_rate": 0.22,
            "households.propensity_to_consume_income": 0.85,
            "banks.loan_term": 7.4,
        }
        evaluator = ModelEvaluator(spec, load_config(spec.base))
        got = evaluate_design(evaluator, list(values), np.array([list(values.values())]), [3], 1)[0]
        config = build_config(load_config(spec.base), spec.overrides, values)
        macro = run_julia(config, 3).macro
        assert config.banks.loan_term == 7
        assert np.allclose(got, output_values(macro, spec.outputs, config.simulation.burn_in),
                           equal_nan=True)  # fmt: skip

    def test_initial_state_that_cannot_exist_gives_nan_not_a_crash(self, tiny: Path) -> None:
        spec = load_spec(tiny)
        impossible = {"government.public_employment_share": 0.12, "government.income_tax_rate": 0.5}
        evaluator = ModelEvaluator(spec, load_config(spec.base))
        design = np.array([list(impossible.values())])
        got = evaluate_design(evaluator, list(impossible), design, [1], 1)[0]
        assert got.shape == (3,) and np.all(np.isnan(got))

    def test_an_exception_during_the_run_is_not_swallowed(self, tiny: Path, monkeypatch) -> None:
        spec = load_spec(tiny)

        def boom(self: ModelEvaluator, *args: object, **kwargs: object) -> None:
            msg = "ระเบิด"
            raise RuntimeError(msg)

        monkeypatch.setattr(ModelEvaluator, "summarize", boom)
        with pytest.raises(SensitivityRunError, match="ระเบิด"):
            run_sensitivity(spec, n_jobs=1)

    def test_cli_runs_morris_and_writes_the_report(self, tiny: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app, ["sensitivity", str(tiny), "--jobs", "1", "-o", str(tmp_path / "out")]
        )
        assert result.exit_code == 0, result.output
        assert "government.income_tax_rate" in result.output
        assert (tmp_path / "out" / "ranking.csv").exists()

    def test_cli_rejects_an_invalid_spec(self, tiny: Path, tmp_path: Path) -> None:
        bad = tmp_path / "bad.toml"
        bad.write_text(tiny.read_text().replace("low = 0.15\nhigh = 0.25", "low = 0.3\nhigh = 0.1"))
        bad.with_name("base.toml").write_text(tiny.with_name("base.toml").read_text())
        result = runner.invoke(app, ["sensitivity", str(bad), "-o", str(tmp_path / "bad-out")])
        assert result.exit_code == 2 and "low" in result.output
        assert not (tmp_path / "bad-out").exists()

    def test_cli_reports_a_failed_run_with_exit_code_1_and_writes_nothing(
        self, tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(self: ModelEvaluator, *args: object, **kwargs: object) -> None:
            msg = "ระเบิด"
            raise RuntimeError(msg)

        monkeypatch.setattr(ModelEvaluator, "summarize", boom)
        out = tmp_path / "failed"
        result = runner.invoke(app, ["sensitivity", str(tiny), "--jobs", "1", "-o", str(out)])
        assert result.exit_code == 1 and "ระเบิด" in result.output
        assert not out.exists()


class TestCalibrationEvaluatorRejectsCollapsedEconomies:
    """เศรษฐกิจที่ล่มระหว่าง calibrate เป็นจุดใช้ไม่ได้ (NaN + เตือน) ไม่ทำให้การค้นหาทั้งหมดล้ม"""

    def test_a_series_that_cannot_be_logged_gives_nan_statistics_and_a_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from abm.experiments import calibration

        spec = calibration.CalibrationSpec.model_validate(
            {
                "name": "t",
                "base": "x.toml",
                "seeds": [1],
                "parameters": [param("firms.markup_shock_max", 0.01, 0.02)],
                "overrides": {
                    "simulation": {"periods": 8, "burn_in": 4},
                    "population": {
                        "n_households": 200,
                        "n_cfirms": 12,
                        "n_kfirms": 3,
                        "n_banks": 3,
                    },
                },
            }
        )

        def collapsed(*_args: object, **_kwargs: object) -> None:
            msg = "log ของ series ที่มีค่า ≤ 0 ไม่ได้ ตั้ง log=False"
            raise ValueError(msg)

        monkeypatch.setattr(calibration, "stylized_statistics", collapsed)
        evaluator = calibration.CalibrationEvaluator(spec, ModelConfig())
        with pytest.warns(UserWarning, match="เศรษฐกิจล่ม"):
            stats = evaluate_design(
                evaluator, ["firms.markup_shock_max"], np.array([[0.015]]), [1], 1
            )[0]
        assert np.all(np.isnan(stats))
