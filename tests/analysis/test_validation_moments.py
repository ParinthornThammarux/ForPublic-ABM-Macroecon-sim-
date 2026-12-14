"""moment ของ validation นอกตัวอย่าง: นิยามต้องตรงกันระหว่างข้อมูลจริงกับโมเดล"""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from abm.observers.moments import autocorrelation, hp_filter
from abm.observers.validation_moments import (
    MOMENT_NAMES,
    chargeoff_rate,
    chargeoff_rate_kernel,
    credit_loss_moments,
    cycles,
    kernel_from_bins,
    moments_from_cycles,
    uniform_kernel,
)

N = 140
T = np.arange(N)


def _series() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wave = 0.02 * np.sin(2 * np.pi * T / 24)
    y_log = 0.005 * T + wave
    loans_log = 0.006 * T + 3.0 * np.roll(wave, 4)  # สินเชื่อตามหลัง GDP 4 ไตรมาส ผันผวนกว่า 3 เท่า
    loss = 0.01 - 0.2 * wave  # ความสูญเสียสูงเมื่อ GDP ต่ำ (countercyclical)
    return y_log, loans_log, loss


def test_losses_that_rise_when_gdp_falls_are_negatively_correlated_with_the_cycle() -> None:
    y_log, loans_log, loss = _series()
    moments = credit_loss_moments(y_log, loans_log, loss)
    assert moments["corr_loss_y_lag0"] < -0.9
    assert moments["autocorr_loss_cycle"] > 0.8


def test_credit_that_lags_gdp_has_its_peak_correlation_at_the_lag_not_the_lead() -> None:
    y_log, loans_log, loss = _series()
    moments = credit_loss_moments(y_log, loans_log, loss)
    assert moments["corr_loans_y_lag4"] > 0.8
    assert moments["rel_sigma_loans"] > 2.0


def test_a_loss_series_that_is_always_zero_has_undefined_moments_not_zero() -> None:
    y_log, loans_log, _ = _series()
    moments = credit_loss_moments(y_log, loans_log, np.zeros(N))
    assert np.isnan(moments["cv_loss_rate"])
    assert np.isnan(moments["autocorr_loss_cycle"])


def test_the_moments_from_cycles_equal_the_moments_from_levels() -> None:
    y_log, loans_log, loss = _series()
    direct = credit_loss_moments(y_log, loans_log, loss)
    via_cycles = moments_from_cycles(*cycles(y_log, loans_log, loss), loss)
    assert direct == via_cycles
    assert tuple(direct) == MOMENT_NAMES


def test_the_real_data_file_has_exactly_the_moments_the_model_computes() -> None:
    path = Path("configs/validation/united_states.toml")
    real = tomllib.loads(path.read_text())
    assert tuple(m["name"] for m in real["moment"]) == MOMENT_NAMES
    for moment in real["moment"]:
        assert moment["ci_lo"] <= moment["ci_hi"]


def test_one_quarter_chargeoff_equals_the_immediate_loss_rate() -> None:
    loss = np.array([0.0, 4.0, 0.0, 0.0, 2.0])
    loans = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    exposure = np.array([0.0, 5.0, 0.0, 0.0, 3.0])
    rate = chargeoff_rate(loss, loans, exposure, 1)
    assert np.allclose(rate, [0.0, 4.0 / 105.0, 0.0, 0.0, 2.0 / 103.0])


def test_chargeoff_spreads_a_default_into_equal_installments_over_the_workout_quarters() -> None:
    loss = np.array([0.0, 8.0, 0.0, 0.0, 0.0, 0.0])
    loans = np.full(6, 100.0)
    rate = chargeoff_rate(loss, loans, np.zeros(6), 4)
    assert np.allclose(rate, [0.0, 0.02, 0.02, 0.02, 0.02, 0.0])
    assert np.isclose(rate.sum() * 100.0, loss.sum())  # ไม่สร้างหรือทำให้ loss หาย


def test_chargeoff_is_zero_where_there_are_no_loans_and_no_exposure() -> None:
    rate = chargeoff_rate(np.array([1.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]), 2)
    assert np.all(rate == 0.0)


def test_spreading_the_losses_makes_the_series_persistent_like_a_real_chargeoff_series() -> None:
    rng = np.random.default_rng(0)
    loss = (rng.random(600) < 0.05) * rng.uniform(1.0, 3.0, 600)
    loans = np.full(600, 100.0)
    immediate = autocorrelation(hp_filter(chargeoff_rate(loss, loans, np.zeros(600), 1))[1], 1)
    spread = autocorrelation(hp_filter(chargeoff_rate(loss, loans, np.zeros(600), 8))[1], 1)
    assert immediate < 0.2 < 0.6 < spread


def test_a_workout_period_below_one_quarter_is_rejected() -> None:
    with pytest.raises(ValueError, match="quarters"):
        chargeoff_rate(np.zeros(3), np.ones(3), np.zeros(3), 0)


def test_a_kernel_places_each_share_of_the_loss_at_its_delay() -> None:
    kernel = kernel_from_bins([1.0, 3.0], [0, 2])
    assert np.allclose(kernel, [0.25, 0.0, 0.75])
    rate = chargeoff_rate_kernel(np.array([4.0, 0, 0, 0]), np.full(4, 100.0), np.zeros(4), kernel)
    assert np.allclose(rate, [0.01, 0.0, 0.03, 0.0])


def test_the_uniform_kernel_gives_the_same_series_as_the_quarters_form() -> None:
    loss = np.array([0.0, 6.0, 0.0, 3.0, 0.0, 0.0])
    loans = np.full(6, 50.0)
    by_kernel = chargeoff_rate_kernel(loss, loans, np.zeros(6), uniform_kernel(3))
    assert np.allclose(by_kernel, chargeoff_rate(loss, loans, np.zeros(6), 3))


def test_a_kernel_that_does_not_sum_to_one_is_rejected_because_it_would_create_or_lose_loss() -> (
    None
):
    with pytest.raises(ValueError, match="kernel"):
        chargeoff_rate_kernel(np.zeros(3), np.ones(3), np.zeros(3), np.array([0.5, 0.2]))


def test_the_fdic_kernels_are_ordered_low_before_high_and_sum_to_one() -> None:
    spec = tomllib.loads(Path("configs/validation/chargeoff_timing.toml").read_text())
    bins = spec["bin"]
    weights = [b["n"] * b["avg_size"] * b["weighted_lgd"] for b in bins]
    low = kernel_from_bins(weights, [b["delay_low"] for b in bins])
    high = kernel_from_bins(weights, [b["delay_high"] for b in bins])
    assert np.isclose(low.sum(), 1.0) and np.isclose(high.sum(), 1.0)
    assert np.dot(np.arange(len(low)), low) < np.dot(np.arange(len(high)), high)
    assert all(b["delay_low"] < b["delay_high"] for b in bins)
