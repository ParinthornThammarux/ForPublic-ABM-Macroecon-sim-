"""docking กับ Caiani et al. (2016): config, ตรรกะเกณฑ์ผ่าน และสคริปต์ (Plan.md §7.4)"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abm.config import ModelConfig, load_config

ROOT = Path(__file__).resolve().parents[2]
DOCKING = ROOT / "configs" / "docking"


@pytest.fixture(scope="module")
def script():  # noqa: ANN201
    spec = importlib.util.spec_from_file_location(
        "docking_caiani2016", ROOT / "analysis" / "calibration" / "docking_caiani2016.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestConfig:
    def test_population_and_structure_follow_table_3(self) -> None:
        config = load_config(DOCKING / "caiani2016.toml")
        population = config.population
        assert (population.n_households, population.n_cfirms, population.n_kfirms) == (
            8000,
            100,
            20,
        )
        assert population.n_banks == 10
        assert round(config.government.public_employment_share * 8000) == 1360
        assert (config.banks.loan_term, config.banks.investment_loan_term) == (20, 20)
        assert config.firms.capital_duration == 20
        assert (
            config.firms.capital_labor_ratio == 6.4 and config.firms.capital_good_productivity == 2
        )

    def test_interest_rates_are_caianis_fixed_quarterly_rates(self) -> None:
        config = load_config(DOCKING / "caiani2016.toml")
        policy = config.central_bank.policy_rate
        assert policy == pytest.approx(0.0025)  # i_b
        assert policy + config.banks.loan_spread == pytest.approx(0.0075)  # i_l
        assert policy - config.banks.deposit_spread == pytest.approx(0.0025)  # i_d
        assert policy + config.central_bank.advance_spread == pytest.approx(0.005)  # i_cb
        assert max(0.0, policy - config.central_bank.reserve_spread) == 0.0  # reserves ไม่มีดอกเบี้ย

    def test_channels_that_caiani_lacks_are_off_and_resolution_is_bail_in_without_insurance(
        self,
    ) -> None:
        config = load_config(DOCKING / "caiani2016.toml")
        assert config.firms.cost_channel_share == 0.0
        assert config.households.saving_interest_sensitivity == 0.0
        assert config.banks.resolution == "bail_in" and config.banks.insured_deposit_limit == 0.0
        assert config.banks.capital_ratio_min == 0.06

    def test_the_payouts_are_caianis_and_nominal_growth_is_his_steady_state_inflation(self) -> None:
        config = load_config(DOCKING / "caiani2016.toml")
        assert (config.firms.dividend_payout, config.banks.dividend_payout) == (0.9, 0.6)
        assert config.firms.wage_indexation == pytest.approx(0.0075)  # g_SS (Appendix A.4)

    def test_the_threshold_variant_differs_only_in_the_wage_rule(self) -> None:
        main = load_config(DOCKING / "caiani2016.toml")
        variant = load_config(DOCKING / "caiani2016_threshold.toml")
        assert (main.firms.wage_rule, variant.firms.wage_rule) == ("vacancy", "threshold")
        assert main.model_dump(exclude={"firms"}) == variant.model_dump(exclude={"firms"})
        assert main.firms.model_dump(exclude={"wage_rule"}) == variant.firms.model_dump(
            exclude={"wage_rule"}
        )


class TestEvaluation:
    @staticmethod
    def per_seed(**overrides: float) -> pd.DataFrame:
        values = {row.key: 0.0 for row in ()}
        base = {
            "sigma_c_rel": 0.5,
            "sigma_i_rel": 4.0,
            "sigma_u_rel": 10.0,
            "corr_i_y": 0.5,
            "peak_lag_i_y": 0.0,
            "corr_u_y": -0.9,
            "corr_c_y": 0.3,
            "corr_inflation_y": 0.1,
            "corr_markup_y": -0.2,
            "corr_inventory_change_y": 0.3,
            "corr_inventory_to_sales_y": -0.2,
            "corr_bank_leverage_y": 0.3,
            "corr_firm_debt_y": 0.3,
            "kurtosis_output_growth": 0.5,
            "skew_consumption": 1.0,
            "skew_capital": 1.0,
            "credit_to_gdp_mean": 0.05,
        }
        base.update(values)
        base.update(overrides)
        return pd.DataFrame([base, base], index=[1, 2])

    def test_a_table_that_matches_every_relational_criterion_passes_every_row(self, script) -> None:  # noqa: ANN001
        table = script.evaluate(self.per_seed())
        assert table["ผ่าน"].all() and len(table) == len(script.ROWS)

    def test_investment_that_is_less_volatile_than_output_fails_its_row(self, script) -> None:  # noqa: ANN001
        table = script.evaluate(self.per_seed(sigma_i_rel=0.8))
        failed = table.loc[~table["ผ่าน"], "moment"].tolist()
        assert failed == ["σ(I)/σ(Y)"]

    def test_investment_peaking_two_quarters_away_is_not_coincident(self, script) -> None:  # noqa: ANN001
        table = script.evaluate(self.per_seed(peak_lag_i_y=2.0))
        assert not table.set_index("moment").loc["corr(I, Y)", "ผ่าน"]

    def test_credit_rows_do_not_pass_when_there_is_no_credit_to_measure(self, script) -> None:  # noqa: ANN001
        table = script.evaluate(self.per_seed(credit_to_gdp_mean=0.0))
        failed = set(table.loc[~table["ผ่าน"], "moment"])
        assert failed == {"corr(bank leverage, Y)", "corr(firm debt, Y)"}


def test_one_seed_of_a_tiny_economy_reports_every_moment_the_table_needs(script) -> None:  # noqa: ANN001
    config = ModelConfig.model_validate(
        {
            "population": {"n_households": 500, "n_cfirms": 25, "n_kfirms": 5, "n_banks": 4},
            "simulation": {"periods": 110, "burn_in": 30},
            "firms": {"markup_shock_max": 0.015},
        }
    )
    result = script.dock(config, [1], 1).loc[1].to_dict()
    assert {row.key for row in script.ROWS} <= set(result)
    assert np.isfinite([result[row.key] for row in script.ROWS]).all()


@pytest.mark.slow
def test_the_docking_economy_reproduces_caianis_relational_moments_with_four_seeds(script) -> None:  # noqa: ANN001
    """ขนาดของ Caiani (8,000 HH, 100 C-firm, 20 K-firm) 600 ไตรมาส 4 seed: ทุกแถวของ §7.4 ผ่าน
    ด้วย payout ของ Caiani (0.9 / 0.6) และ nominal growth 3% ต่อปี
    (25 seed ที่ใช้เขียนรายงานรันด้วย `analysis/calibration/docking_caiani2016.py`)"""
    config = load_config(DOCKING / "caiani2016.toml")
    table = script.evaluate(script.dock(config, [1, 2, 3, 4]))
    assert table["ผ่าน"].all(), table.loc[~table["ผ่าน"], "moment"].tolist()
