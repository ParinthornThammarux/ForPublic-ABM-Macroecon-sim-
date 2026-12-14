"""observers/moments.py: HP filter และ moment ของวัฏจักรที่ใช้ docking กับ Caiani (Plan.md §7.2, §7.4)"""

import numpy as np
import pandas as pd
import pytest

from abm.observers import moments


def cycle(n: int = 240, period: float = 20.0, phase: float = 0.0) -> np.ndarray:
    return np.sin(2 * np.pi * np.arange(n) / period + phase)


class TestHpFilter:
    def test_trend_plus_cycle_reproduces_the_series(self) -> None:
        y = np.cumsum(np.random.default_rng(0).normal(size=200))
        trend, cyc = moments.hp_filter(y)
        np.testing.assert_allclose(trend + cyc, y)

    def test_a_straight_line_has_no_cycle(self) -> None:
        y = 3.0 + 0.5 * np.arange(100)
        _, cyc = moments.hp_filter(y)
        np.testing.assert_allclose(cyc, 0.0, atol=1e-8)

    def test_business_cycle_frequencies_stay_in_the_cycle_and_slow_trends_in_the_trend(
        self,
    ) -> None:
        t = np.arange(400)
        y = 0.01 * t + np.sin(2 * np.pi * t / 20)
        trend, cyc = moments.hp_filter(y)
        assert np.corrcoef(cyc[40:-40], np.sin(2 * np.pi * t / 20)[40:-40])[0, 1] > 0.95
        assert np.corrcoef(trend[40:-40], 0.01 * t[40:-40])[0, 1] > 0.99

    def test_a_very_small_smoothing_parameter_leaves_everything_in_the_trend(self) -> None:
        y = np.random.default_rng(1).normal(size=50)
        trend, _ = moments.hp_filter(y, lamb=1e-8)
        np.testing.assert_allclose(trend, y, atol=1e-5)

    def test_a_series_too_short_to_filter_has_no_cycle(self) -> None:
        trend, cyc = moments.hp_filter([1.0, 2.0])
        assert trend.tolist() == [1.0, 2.0] and cyc.tolist() == [0.0, 0.0]

    def test_the_log_cycle_needs_a_positive_series(self) -> None:
        with pytest.raises(ValueError, match="log"):
            moments.cyclical_component([1.0, -1.0, 2.0, 3.0])


class TestCrossMoments:
    def test_relative_std_is_the_ratio_of_standard_deviations(self) -> None:
        y = cycle()
        assert moments.relative_std(4.0 * y, y) == pytest.approx(4.0)

    def test_a_variable_lagging_output_peaks_at_a_positive_lag(self) -> None:
        y = cycle()
        x = np.roll(y, 2)  # x_t = y_{t−2}
        profile = moments.correlation_profile(x, y)
        assert moments.peak_lag(profile) == 2
        assert profile[2] == pytest.approx(1.0, abs=0.02)

    def test_a_variable_leading_output_peaks_at_a_negative_lag(self) -> None:
        y = cycle()
        assert moments.peak_lag(moments.correlation_profile(np.roll(y, -3), y)) == -3

    def test_a_countercyclical_variable_has_a_negative_correlation(self) -> None:
        y = cycle()
        assert moments.correlation(-y, y) == pytest.approx(-1.0)

    def test_a_constant_series_has_no_defined_correlation(self) -> None:
        assert np.isnan(moments.correlation(np.ones(10), np.arange(10.0)))

    def test_autocorrelation_of_a_persistent_series_is_high_and_of_noise_is_near_zero(self) -> None:
        assert moments.autocorrelation(cycle(), 1) > 0.9
        noise = np.random.default_rng(2).normal(size=2000)
        assert abs(moments.autocorrelation(noise, 1)) < 0.1

    def test_skewness_and_kurtosis_have_the_expected_signs(self) -> None:
        rng = np.random.default_rng(3)
        assert moments.skewness(rng.lognormal(size=2000)) > 1.0
        assert abs(moments.skewness(rng.normal(size=5000))) < 0.15
        assert moments.excess_kurtosis(rng.standard_t(df=4, size=5000)) > 1.0
        assert abs(moments.excess_kurtosis(rng.normal(size=5000))) < 0.3

    def test_firm_size_skewness_is_reported_separately_for_each_sector(self) -> None:
        sales = np.array([1.0, 1.0, 1.0, 1.0, 20.0, 5.0, 5.0, 5.0, 6.0, 40.0])
        is_capital = np.array([False] * 5 + [True] * 5)
        result = moments.firm_size_skewness(sales, is_capital)
        assert result["consumption"] > 0 and result["capital"] > 0
        tiny = moments.firm_size_skewness(np.ones(4), np.array([False, False, True, True]))
        assert np.isnan(tiny["consumption"])


def synthetic_macro(n: int = 260) -> pd.DataFrame:
    t = np.arange(n)
    y = 0.02 * np.sin(2 * np.pi * t / 24)
    return pd.DataFrame(
        {
            "gdp_real": 1000 * np.exp(y),
            "consumption_real": 700 * np.exp(0.8 * y),
            "investment_real": 250 * np.exp(4.0 * y + 0.0 * t),
            "unemployment_rate": 0.08 * np.exp(-8.0 * y),
            "inflation_yoy": 0.01 + 0.3 * y,
            "markup_mean": 0.4 - 0.1 * y,
            "markup_realized": 0.4 - 0.1 * y,
            "loans_to_gdp": 0.1 + 0.0 * y,
            "firm_failures": 5.0 - 200.0 * y,
            "inventory_to_sales": 0.1 - 0.2 * y,
            "inventory_units": 100 + 500 * np.cumsum(y - y.mean()) * 0.1,
            "loans": 300 * np.exp(1.5 * y),
            "bank_leverage": 8 + 40 * y,
        }
    )


class TestCyclicalMoments:
    def test_relative_volatilities_recover_the_amplitudes_that_built_the_series(self) -> None:
        result = moments.cyclical_moments(synthetic_macro(), burn_in=20)
        assert result["sigma_c_rel"] == pytest.approx(0.8, rel=0.05)
        assert result["sigma_i_rel"] == pytest.approx(4.0, rel=0.05)
        assert result["sigma_u_rel"] == pytest.approx(8.0, rel=0.05)

    def test_signs_and_peak_lags_follow_the_construction(self) -> None:
        result = moments.cyclical_moments(synthetic_macro(), burn_in=20)
        assert result["corr_i_y"] > 0.99 and result["peak_lag_i_y"] == 0
        assert result["corr_u_y"] < -0.99
        assert result["corr_c_y"] > 0.99
        assert result["corr_inflation_y"] > 0.99
        assert result["corr_markup_y"] < -0.99
        assert result["corr_inventory_to_sales_y"] < -0.99
        assert result["corr_firm_debt_y"] > 0.99
        assert result["corr_bank_leverage_y"] > 0.99
        assert result["corr_bankruptcy_y"] < -0.99

    def test_the_burn_in_is_dropped_before_filtering(self) -> None:
        macro = synthetic_macro()
        macro.loc[:19, "gdp_real"] = 1.0  # transient ที่ผิดปกติ
        clean = moments.cyclical_moments(macro, burn_in=20)
        assert clean["sigma_i_rel"] == pytest.approx(4.0, rel=0.05)

    def test_every_row_the_docking_table_needs_is_reported(self) -> None:
        result = moments.cyclical_moments(synthetic_macro(), burn_in=20)
        expected = {
            "sigma_c_rel",
            "sigma_i_rel",
            "sigma_u_rel",
            "corr_i_y",
            "peak_lag_i_y",
            "corr_u_y",
            "peak_lag_u_y",
            "corr_c_y",
            "corr_inflation_y",
            "corr_markup_y",
            "corr_inventory_change_y",
            "corr_inventory_to_sales_y",
            "corr_bank_leverage_y",
            "rel_std_bank_leverage",
            "corr_firm_debt_y",
            "kurtosis_output_growth",
            "autocorrelation_y",
        }
        assert expected <= set(result)
