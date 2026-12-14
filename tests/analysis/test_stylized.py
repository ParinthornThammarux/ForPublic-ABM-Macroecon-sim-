"""stylized facts, calibration และ metric ของ Phase 8 (Plan.md §7.2, §7.3.1)"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abm.config import ModelConfig, load_config
from abm.engine.run import EngineRun, run_julia_many
from abm.experiments.calibration import (
    FACT_TARGETS,
    STATISTICS,
    CalibrationEvaluator,
    CalibrationSpec,
    LevelTargets,
    Target,
    fact_margin,
    latin_hypercube,
    load_calibration_spec,
    loss,
    perturb,
    render_calibrated_config,
)
from abm.experiments.sensitivity import (
    ParameterRange,
    check_spec_ranges,
    evaluate_design,
    scale_ranges,
)
from abm.observers.stylized import FACTS, evaluate, stylized_statistics

ROOT = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(0)


def tiny_config(periods: int = 40) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "simulation": {"periods": periods, "burn_in": 10},
            "population": {"n_households": 300, "n_cfirms": 15, "n_kfirms": 3, "n_banks": 3},
        }
    )


@pytest.fixture(scope="module")
def run() -> tuple[pd.DataFrame, EngineRun]:
    engine_run = run_julia_many(tiny_config(60), [1], n_jobs=1)[0]
    return engine_run.result.macro, engine_run


class TestFirmGrowthMetric:
    def test_engine_records_the_metric_in_the_macro_series(self) -> None:
        macro = run_julia_many(tiny_config(12), [1], n_jobs=1)[0].result.macro
        assert "firm_growth_kurtosis" in macro.columns
        assert np.isfinite(macro["firm_growth_kurtosis"].iloc[3:]).any()


class TestStylizedFacts:
    def test_statistics_cover_every_key_the_facts_and_calibration_use(self, run) -> None:  # noqa: ANN001
        macro, model = run
        stats = stylized_statistics(macro, 10, model.units_sold, model.is_capital_firm)
        computed_outside = {  # คำนวณใน CalibrationEvaluator จาก macro ไม่ใช่ใน stylized_statistics
            "debt_slope",
            "unemployment_drift",
            "markup_drift",
            "bank_capital_drift",
            "failure_drift",
            "failure_rate",
            "credit_to_gdp",
            "bank_capital_ratio",
            "debt_to_gdp",
        }
        assert set(STATISTICS) - computed_outside <= set(stats)
        assert all(np.isfinite(v) or k == "corr_bankruptcy_y" for k, v in stats.items()
                   if k not in {"kurtosis_firm_growth"}), stats  # fmt: skip

    def test_okun_is_the_correlation_of_first_differences(self, run) -> None:  # noqa: ANN001
        macro, model = run
        stats = stylized_statistics(macro, 10, model.units_sold, model.is_capital_firm)
        late = macro.iloc[10:]
        expected = np.corrcoef(
            late["unemployment_rate"].diff().dropna(), np.log(late["gdp_real"]).diff().dropna()
        )[0, 1]
        assert stats["corr_okun"] == pytest.approx(expected)

    def test_there_are_ten_facts_numbered_in_order(self) -> None:
        assert [f.number for f in FACTS] == list(range(1, 11))

    def passing(self) -> dict[str, float]:
        return {
            "autocorr_gdp": 0.8, "sigma_c_rel": 0.5, "sigma_i_rel": 3.0, "corr_pi_u": -0.3,
            "corr_okun": -0.9, "corr_beveridge": -0.4, "corr_credit_y": 0.5,
            "corr_bankruptcy_y": -0.2, "skew_firm_size": 1.0, "kurtosis_firm_growth": 4.0,
            "unemployment_mean": 0.08, "inflation_mean": 0.02,
        }  # fmt: skip

    def test_each_fact_flips_when_its_statistic_crosses_the_threshold(self) -> None:
        flips = {
            1: {"autocorr_gdp": 0.59}, 2: {"sigma_i_rel": 0.9}, 3: {"corr_pi_u": 0.01},
            4: {"corr_okun": 0.0}, 5: {"corr_beveridge": 0.01}, 6: {"corr_credit_y": -0.01},
            7: {"corr_bankruptcy_y": 0.01}, 8: {"skew_firm_size": -0.01},
            9: {"kurtosis_firm_growth": -0.01}, 10: {"unemployment_mean": 0.16},
        }  # fmt: skip
        assert all(f.passes(self.passing()) for f in FACTS)
        for fact in FACTS:
            broken = {**self.passing(), **flips[fact.number]}
            assert not fact.passes(broken), fact.name
            assert [g.number for g in FACTS if not g.passes(broken)] == [fact.number]

    def test_fact_ten_needs_both_ranges_and_nan_never_passes(self) -> None:
        ten = FACTS[9]
        assert not ten.passes({**self.passing(), "inflation_mean": 0.11})
        assert not ten.passes({**self.passing(), "inflation_mean": -0.03})
        assert not ten.passes({**self.passing(), "unemployment_mean": 0.01})
        for fact in FACTS[:9]:
            nan = {**self.passing(), **dict.fromkeys(self.passing(), float("nan"))}
            assert not fact.passes(nan)

    def test_evaluate_reports_mean_based_pass_and_the_share_of_passing_seeds(self) -> None:
        good, bad = self.passing(), {**self.passing(), "autocorr_gdp": 0.3}
        table = evaluate(pd.DataFrame([good, good, bad]))
        first = table.set_index("#").loc[1]
        assert first["ผ่านรายseed"] == pytest.approx(2 / 3)
        assert bool(first["ผ่าน"]) is True  # ค่าเฉลี่ย 0.63 > 0.6 แม้ 1 ใน 3 seed ไม่ผ่าน
        worse = evaluate(pd.DataFrame([good, bad, bad])).set_index("#").loc[1]
        assert bool(worse["ผ่าน"]) is False


class TestCalibrationLoss:
    levels = LevelTargets()
    theta = np.array([1.0, 2.0])
    widths = np.array([0.5, 1.0])

    def perfect(self) -> dict[str, float]:
        stats = dict.fromkeys(STATISTICS, 0.0)
        for target in FACT_TARGETS.values():
            stats[target.statistic] = target.threshold + target.sign * (target.margin + 0.1)
        stats |= {"unemployment_mean": 0.08, "inflation_mean": 0.025, "debt_slope": 0.0}
        stats |= {"unemployment_drift": 0.0, "markup_drift": 0.0}
        return stats

    def test_a_point_meeting_every_margin_and_target_has_zero_loss(self) -> None:
        result = loss(self.perfect(), self.levels, self.theta, self.theta, self.widths, 0.05)
        assert result.total == 0.0 and result.failing == ()

    def test_hinge_is_quadratic_in_the_missing_margin_and_only_counts_shortfalls(self) -> None:
        stats = self.perfect()
        target = FACT_TARGETS["f3_phillips"]  # margin 0.1 ทิศลบ
        stats[target.statistic] = -0.04  # margin จริง 0.04 ขาด 0.06
        result = loss(stats, self.levels, self.theta, self.theta, self.widths, 0.05)
        assert result.facts == pytest.approx(0.06**2)
        assert result.failing == ("f3_phillips",)

    def test_passing_the_threshold_but_not_the_margin_is_still_penalised(self) -> None:
        stats = self.perfect()
        stats["autocorr_gdp"] = 0.65  # ผ่านเกณฑ์ 0.6 แต่ margin ต้องการ 0.7
        result = loss(stats, self.levels, self.theta, self.theta, self.widths, 0.05)
        assert result.facts == pytest.approx(0.05**2) and result.failing == ("f1_autocorrelation",)

    def test_an_excluded_fact_is_neither_penalised_nor_reported_as_failing(self) -> None:
        stats = self.perfect() | {"autocorr_gdp": 0.4, "corr_pi_u": 0.05}  # ข้อ 1 และ 3 ตก
        full = loss(stats, self.levels, self.theta, self.theta, self.widths, 0)
        assert set(full.failing) == {"f1_autocorrelation", "f3_phillips"}
        only_phillips = loss(
            stats, self.levels, self.theta, self.theta, self.widths, 0, ("f1_autocorrelation",)
        )
        assert only_phillips.failing == ("f3_phillips",)
        assert only_phillips.facts == pytest.approx(0.15**2)
        both = ("f1_autocorrelation", "f3_phillips")
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0, both).total == 0.0

    def test_a_spec_cannot_exclude_a_fact_the_loss_does_not_know(self) -> None:
        spec = {"name": "x", "base": "b.toml", "seeds": [1]}
        spec["parameters"] = [
            {"name": "firms.dividend_payout", "low": 0.5, "high": 1.0, "reason": "test"}
        ]
        assert CalibrationSpec.model_validate(spec).excluded_facts == []
        with pytest.raises(ValueError, match="excluded_facts"):
            CalibrationSpec.model_validate(spec | {"excluded_facts": ["f7_bankruptcy"]})

    def test_levels_are_penalised_only_outside_the_band(self) -> None:
        stats = self.perfect()
        stats["unemployment_mean"] = 0.12  # ขอบของ 0.08 ± 0.04 → ไม่โทษ
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        stats["unemployment_mean"] = 0.15
        got = loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(0.03**2)
        stats["debt_slope"] = -0.15  # |slope| เกิน 0.05 อยู่ 0.10
        got = loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(0.03**2 + 0.10**2)

    def test_drift_of_unemployment_and_markup_is_penalised_beyond_five_percent(self) -> None:
        stats = self.perfect()
        stats["unemployment_drift"] = 0.04  # ในเกณฑ์
        stats["markup_drift"] = -0.15  # ลดลงเร็ว (เครื่องหมายไม่สำคัญ) เกินอยู่ 0.10
        got = loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(0.10**2)

    def test_financial_targets_are_off_unless_a_center_is_given(self) -> None:
        stats = self.perfect() | {
            "credit_to_gdp": 0.0,
            "bank_capital_ratio": 9.0,
            "debt_to_gdp": 5.0,
        }
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0

    def test_financial_targets_are_penalised_only_outside_their_band_and_scale_with_the_weight(
        self,
    ) -> None:
        levels = LevelTargets(
            credit_to_gdp_center=0.3,
            credit_to_gdp_half_width=0.05,
            bank_capital_ratio_center=0.18,
            bank_capital_ratio_half_width=0.03,
            debt_to_gdp_center=0.37,
            debt_to_gdp_half_width=0.1,
            financial_weight=10.0,
        )
        stats = self.perfect() | {
            "credit_to_gdp": 0.35,
            "bank_capital_ratio": 0.15,
            "debt_to_gdp": 0.47,
        }
        assert loss(stats, levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        stats |= {"credit_to_gdp": 0.15, "bank_capital_ratio": 0.30}  # เกินช่อง 0.10 และ 0.09
        got = loss(stats, levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * (0.10**2 + 0.09**2))

    def test_an_undefined_financial_statistic_is_penalised_only_when_it_is_targeted(self) -> None:
        stats = self.perfect() | {"credit_to_gdp": float("nan")}
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        levels = LevelTargets(credit_to_gdp_center=0.3, financial_weight=2.0)
        assert loss(stats, levels, self.theta, self.theta, self.widths, 0).levels == 2.0

    def test_bank_capital_drift_is_ignored_unless_a_limit_is_given_and_penalised_beyond_it(
        self,
    ) -> None:
        stats = self.perfect() | {"bank_capital_drift": 0.5}
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        levels = LevelTargets(bank_capital_drift_max=0.05, financial_weight=10.0)
        got = loss(stats, levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * (0.5 - 0.05) ** 2)
        within = stats | {"bank_capital_drift": -0.04}  # ไหลลงน้อยกว่าเพดานไม่ถูกลงโทษ
        assert loss(within, levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        undefined = stats | {"bank_capital_drift": float("nan")}
        assert loss(undefined, levels, self.theta, self.theta, self.widths, 0).levels == 10.0

    def test_a_falling_failure_rate_is_penalised_only_when_a_limit_is_given(self) -> None:
        stats = self.perfect() | {"failure_drift": -0.3}
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        levels = LevelTargets(failure_drift_max=0.1, financial_weight=10.0)
        got = loss(stats, levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * (0.3 - 0.1) ** 2)
        within = stats | {"failure_drift": 0.08}
        assert loss(within, levels, self.theta, self.theta, self.widths, 0).levels == 0.0

    def test_failure_rate_and_investment_volatility_caps_penalise_only_the_relative_excess(
        self,
    ) -> None:
        stats = self.perfect() | {"failure_rate": 0.0135, "sigma_i_rel": 7.7}
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        levels = LevelTargets(failure_rate_max=0.009, sigma_i_rel_max=6.5, cap_weight=10.0)
        got = loss(stats, levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * ((0.0135 / 0.009 - 1) ** 2 + (7.7 / 6.5 - 1) ** 2))
        below = stats | {"failure_rate": 0.008, "sigma_i_rel": 6.1}  # ต่ำกว่าเพดานไม่ถูกลงโทษ
        assert loss(below, levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        undefined = stats | {"failure_rate": float("nan"), "sigma_i_rel": 6.1}
        assert loss(undefined, levels, self.theta, self.theta, self.widths, 0).levels == 10.0

    def test_a_failure_rate_floor_penalises_only_the_relative_shortfall(self) -> None:
        stats = self.perfect() | {"failure_rate": 0.0009}
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        levels = LevelTargets(failure_rate_min=0.00175, cap_weight=10.0)
        got = loss(stats, levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * (1 - 0.0009 / 0.00175) ** 2)
        above = stats | {"failure_rate": 0.004}  # เหนือพื้นไม่ถูกลงโทษ
        assert loss(above, levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        undefined = stats | {"failure_rate": float("nan")}
        assert loss(undefined, levels, self.theta, self.theta, self.widths, 0).levels == 10.0

    def test_a_bank_capital_ceiling_penalises_only_the_relative_excess(self) -> None:
        stats = self.perfect() | {"bank_capital_ratio": 0.36}
        assert loss(stats, self.levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        levels = LevelTargets(bank_capital_ratio_max=0.24, cap_weight=10.0)
        got = loss(stats, levels, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * (0.36 / 0.24 - 1) ** 2)
        below = stats | {"bank_capital_ratio": 0.20}  # ใต้เพดานไม่ถูกลงโทษ
        assert loss(below, levels, self.theta, self.theta, self.widths, 0).levels == 0.0
        undefined = stats | {"bank_capital_ratio": float("nan")}
        assert loss(undefined, levels, self.theta, self.theta, self.widths, 0).levels == 10.0

    def test_unemployment_weight_scales_only_the_unemployment_penalty(self) -> None:
        stats = self.perfect() | {"unemployment_mean": 0.0995, "inflation_mean": 0.07}
        base = LevelTargets(unemployment_center=0.0675, unemployment_half_width=0.0125)
        heavy = base.model_copy(update={"unemployment_weight": 10.0})
        unemployment = (0.0995 - 0.0675 - 0.0125) ** 2
        inflation = (0.07 - 0.025 - 0.025) ** 2
        got = loss(stats, base, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(unemployment + inflation)
        got = loss(stats, heavy, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(10.0 * unemployment + inflation)
        inside = stats | {"unemployment_mean": 0.075}  # ในช่อง 5.5–8% ไม่ถูกลงโทษแม้น้ำหนักสูง
        got = loss(inside, heavy, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(inflation)

    def test_stationarity_weight_scales_only_the_drift_penalties(self) -> None:
        stats = self.perfect() | {"bank_capital_drift": 0.5, "failure_drift": -0.3}
        stats |= {"credit_to_gdp": 0.5}
        base = LevelTargets(
            bank_capital_drift_max=0.05, failure_drift_max=0.1, credit_to_gdp_center=0.3,
            financial_weight=2.0,
        )  # fmt: skip
        heavy = base.model_copy(update={"stationarity_weight": 5.0})
        drift = 2.0 * ((0.5 - 0.05) ** 2 + (0.3 - 0.1) ** 2)
        level = 2.0 * (0.5 - 0.3 - 0.05) ** 2
        got = loss(stats, base, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(drift + level)
        got = loss(stats, heavy, self.theta, self.theta, self.widths, 0).levels
        assert got == pytest.approx(5.0 * drift + level)

    def test_regularisation_pulls_theta_toward_the_start_in_units_of_half_widths(self) -> None:
        theta = self.theta + np.array([0.5, 1.0])  # ห่างหนึ่งครึ่งช่องทั้งสองตัว
        result = loss(self.perfect(), self.levels, theta, self.theta, self.widths, 0.05)
        assert result.prior == pytest.approx(0.05 * 2.0)

    def test_undefined_statistics_are_penalised_not_ignored(self) -> None:
        stats = self.perfect()
        stats["corr_okun"] = float("nan")
        stats["unemployment_mean"] = float("nan")
        result = loss(stats, self.levels, self.theta, self.theta, self.widths, 0)
        assert result.facts == 1.0 and result.levels == 1.0
        assert "f4_okun" in result.failing

    def test_fact_margin_is_signed_by_the_direction_of_the_criterion(self) -> None:
        assert fact_margin(Target("x", +1, 0.6, 0.1), 0.8) == pytest.approx(0.2)
        assert fact_margin(Target("x", -1, 0.0, 0.1), -0.3) == pytest.approx(0.3)
        assert fact_margin(Target("x", -1, 0.0, 0.1), 0.2) == pytest.approx(-0.2)

    def test_fact_seven_is_not_a_calibration_target(self) -> None:
        assert all(t.statistic != "corr_bankruptcy_y" for t in FACT_TARGETS.values())


class TestSearchHelpers:
    params = [
        ParameterRange(name="firms.expectation_speed", low=0.1, high=0.5, reason="r"),
        ParameterRange(
            name="households.propensity_to_consume_income", low=0.8, high=1.0, reason="r"
        ),
    ]

    def test_latin_hypercube_stays_in_the_box_covers_every_stratum_and_is_reproducible(
        self,
    ) -> None:
        points = latin_hypercube(self.params, 50, seed=3)
        assert points.shape == (50, 2)
        assert np.all(points[:, 0] >= 0.1) and np.all(points[:, 0] <= 0.5)
        strata = np.floor((points[:, 1] - 0.8) / 0.2 * 50).astype(int)
        assert sorted(strata.tolist()) == list(range(50))
        assert np.array_equal(points, latin_hypercube(self.params, 50, seed=3))
        assert not np.array_equal(points, latin_hypercube(self.params, 50, seed=4))

    def test_perturbation_cycles_through_the_centres_and_respects_the_box(self) -> None:
        centres = np.array([[0.2, 0.85], [0.4, 0.95]])
        points = perturb(centres, self.params, 400, sd=0.15, seed=1)
        assert np.all(points[:, 0] >= 0.1) and np.all(points[:, 0] <= 0.5)
        near_first = points[0::2, 0]
        near_second = points[1::2, 0]
        assert abs(near_first.mean() - 0.2) < 0.03 and abs(near_second.mean() - 0.4) < 0.03
        assert near_first.std() == pytest.approx(0.15 * 0.2, rel=0.2)  # sd × ครึ่งช่อง

    def test_calibrated_config_text_extends_baseline_and_rounds_integers(self) -> None:
        text = render_calibrated_config(
            {"firms.capital_duration": 22.7, "government.income_tax_rate": 0.1834567},
            ModelConfig(),
            "../baseline.toml",
            "# header",
        )
        assert 'extends = "../baseline.toml"' in text
        assert "capital_duration = 23" in text and "income_tax_rate = 0.183457" in text
        assert text.startswith("# header")

    def test_shipped_calibration_spec_is_valid_and_leaves_out_initial_conditions(self) -> None:
        spec = load_calibration_spec(ROOT / "configs" / "calibration" / "phase8.toml")
        base = load_config(spec.base)
        scaled = scale_ranges(spec.parameters, base, spec.range_scale)
        check_spec_ranges(spec.model_copy(update={"parameters": scaled}), base)
        assert len(spec.parameters) == 16
        assert not any(p.name.startswith("initial.") for p in spec.parameters)

    def test_duplicate_parameters_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="ซ้ำ"):
            CalibrationSpec(
                name="x",
                base=Path("b.toml"),
                parameters=[self.params[0], self.params[0]],
                seeds=[1],
            )


class TestCalibrationEvaluator:
    def test_evaluator_returns_one_value_per_statistic_and_nan_when_the_economy_cannot_start(
        self,
    ) -> None:
        spec = CalibrationSpec(
            name="t",
            base=ROOT / "configs" / "baseline.toml",
            parameters=[
                ParameterRange(name="government.income_tax_rate", low=0.1, high=0.3, reason="r")
            ],
            seeds=[1],
            overrides={
                "simulation": {"periods": 40, "burn_in": 10},
                "population": {"n_households": 300, "n_cfirms": 15, "n_kfirms": 3, "n_banks": 3},
            },
        )
        evaluator = CalibrationEvaluator(spec, load_config(spec.base))
        got = evaluate_design(
            evaluator, ["government.income_tax_rate"], np.array([[0.2], [0.9]]), [1], 1
        )
        impossible, got = got[1], got[0]
        assert got.shape == (len(STATISTICS),)
        stats = dict(zip(STATISTICS, got.tolist(), strict=True))
        assert 0.0 < stats["unemployment_mean"] < 1.0 and np.isfinite(stats["debt_slope"])
        assert np.isfinite(stats["unemployment_drift"]) and np.isfinite(stats["markup_drift"])
        assert np.isfinite(stats["failure_drift"])
        assert np.all(np.isnan(impossible))

    @pytest.mark.filterwarnings("ignore:จุดนี้ถูกปฏิเสธ")
    def test_a_point_whose_run_breaks_an_sfc_invariant_is_rejected_not_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from abm.engine.pool import JobError, JobOutcome

        def broken(self, *args: object, **kwargs: object) -> JobOutcome:  # noqa: ANN001
            message = "SFC พัง\ninstrument_balance:deposits bank 1 2e-9"
            return JobOutcome(error=JobError("sfc", message))

        monkeypatch.setattr("abm.engine.pool.JuliaPool._run_one", broken)
        spec = CalibrationSpec(
            name="t",
            base=ROOT / "configs" / "baseline.toml",
            parameters=[
                ParameterRange(name="government.income_tax_rate", low=0.1, high=0.3, reason="r")
            ],
            seeds=[1],
            overrides={
                "simulation": {"periods": 20, "burn_in": 5},
                "population": {"n_households": 300, "n_cfirms": 15, "n_kfirms": 3, "n_banks": 3},
            },
        )
        evaluator = CalibrationEvaluator(spec, load_config(spec.base))
        got = evaluate_design(evaluator, ["government.income_tax_rate"], np.array([[0.2]]), [1], 1)[
            0
        ]
        assert np.all(np.isnan(got))  # จุดที่ SFC พังถูกคัดทิ้ง ไม่ทำให้การค้นหาล้ม
        with pytest.warns(UserWarning, match="SFC พัง"):  # และเตือน (เตือนใน thread ของ worker จับไม่ได้)
            assert np.all(np.isnan(evaluator.failed("sfc", "SFC พัง\ninvariant พัง", 1)))
