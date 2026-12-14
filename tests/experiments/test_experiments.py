"""experiments/runner.py, compare.py, report.py และ `abm experiment` (Plan.md §7.1, §7.5)"""

from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from typer.testing import CliRunner

from abm.cli import app
from abm.config import ModelConfig
from abm.engine.run import run_julia
from abm.experiments import (
    Ensemble,
    baseline_of,
    compare,
    comparison_frame,
    cumulative_multiplier,
    plot_impulse_response,
    run_ensemble,
)
from abm.experiments.compare import CommonRandomNumbersError
from abm.experiments.report import render_comparison_report

T0 = 9
PERIODS = 16
runner = CliRunner()


def tiny_config(*, tax_cut: bool = True) -> ModelConfig:
    data: dict = {
        "simulation": {"periods": PERIODS, "burn_in": 4},
        "population": {"n_households": 200, "n_cfirms": 10, "n_banks": 3},
    }
    if tax_cut:
        data["interventions"] = [
            {"parameter": "government.income_tax_rate", "start": T0, "value": 0.12}
        ]
    return ModelConfig.model_validate(data)


def synthetic(values: np.ndarray, seeds: tuple[int, ...] | None = None) -> Ensemble:
    """ensemble ที่มี metric เดียวชื่อ y (values = seed × t)"""
    seeds = seeds or tuple(range(1, values.shape[0] + 1))
    return Ensemble(seeds, ("y",), values[:, :, None].astype(float), "h", ())


@pytest.fixture(scope="module")
def pair() -> tuple[Ensemble, Ensemble]:
    """baseline และ tax-cut scenario ขนาดเล็กด้วย seed ชุดเดียวกัน (3 seed)"""
    config = tiny_config()
    seeds = [1, 2, 3]
    return (
        run_ensemble(baseline_of(config), seeds, n_jobs=1),
        run_ensemble(config, seeds, n_jobs=1),
    )


class TestEnsemble:
    def test_ensemble_rows_equal_the_single_runs_of_the_engine(self) -> None:
        config = tiny_config(tax_cut=False)
        ensemble = run_ensemble(config, [3, 5], n_jobs=1)
        for row, seed in enumerate((3, 5)):
            macro = run_julia(config, seed).macro
            assert np.array_equal(ensemble.values[row], macro.to_numpy(), equal_nan=True)
        assert ensemble.columns == tuple(macro.columns)

    def test_results_do_not_depend_on_the_number_of_processes_or_seed_order(self) -> None:
        config = tiny_config(tax_cut=False)
        serial = run_ensemble(config, [1, 2, 3], n_jobs=1)
        parallel = run_ensemble(config, [3, 1, 2], n_jobs=2)
        assert np.array_equal(parallel.values[[1, 2, 0]], serial.values, equal_nan=True)

    def test_baseline_of_removes_interventions_and_keeps_everything_else(self) -> None:
        scenario = tiny_config()
        baseline = baseline_of(scenario)
        assert baseline.interventions == []
        assert baseline.model_dump() == {**scenario.model_dump(), "interventions": []}

    def test_ensemble_rejects_empty_duplicate_and_misshapen_inputs(self) -> None:
        config = tiny_config(tax_cut=False)
        with pytest.raises(ValueError, match="seed อย่างน้อย 1"):
            run_ensemble(config, [])
        with pytest.raises(ValueError, match="seed ซ้ำ"):
            Ensemble((1, 1), ("y",), np.zeros((2, 3, 1)), "h", ())
        with pytest.raises(ValueError, match="shape"):
            Ensemble((1, 2), ("y",), np.zeros((3, 3, 1)), "h", ())

    def test_unknown_metric_is_reported_with_the_available_ones(self) -> None:
        with pytest.raises(KeyError, match="gdp"):
            synthetic(np.zeros((2, 3))).metric("gdp")

    def test_ensemble_survives_a_round_trip_through_parquet(self, tmp_path: Path) -> None:
        ensemble = run_ensemble(tiny_config(tax_cut=False), [4, 2], n_jobs=1)
        ensemble.save(tmp_path)
        loaded = Ensemble.load(tmp_path)
        assert loaded.seeds == (4, 2) and loaded.columns == ensemble.columns
        assert np.array_equal(loaded.values, ensemble.values, equal_nan=True)


class TestCompare:
    def test_scenario_is_identical_to_baseline_before_t0_with_common_random_numbers(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        base, scen = pair
        comparisons = compare(base, scen, ["gdp_real", "consumption_real"], T0)
        assert all(c.pre_t0_max_abs == 0.0 for c in comparisons.values())
        assert np.array_equal(base.values[:, :T0], scen.values[:, :T0], equal_nan=True)

    def test_tax_cut_raises_consumption_after_t0_and_nothing_before(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        c = compare(*pair, ["consumption_real"], T0, "percent")["consumption_real"]
        assert np.all(c.mean[:T0] == 0.0)
        assert c.window_mean(1, PERIODS - T0) > 0.0

    def test_mean_and_interval_follow_the_paired_t_formula(self) -> None:
        rng = np.random.default_rng(0)
        base = rng.normal(100, 5, size=(6, 12))
        effect = rng.normal(2.0, 1.5, size=(6, 12))
        effect[:, :5] = 0.0
        c = compare(synthetic(base), synthetic(base + effect), ["y"], 5)["y"]
        diff = effect
        half = stats.t.ppf(0.975, 5) * diff.std(axis=0, ddof=1) / np.sqrt(6)
        assert np.allclose(c.mean, diff.mean(axis=0))
        assert np.allclose(c.sd, diff.std(axis=0, ddof=1))
        assert np.allclose(c.upper - c.mean, half) and np.allclose(c.mean - c.lower, half)

    def test_a_wider_confidence_level_gives_a_wider_interval(self) -> None:
        rng = np.random.default_rng(1)
        base = rng.normal(100, 5, size=(8, 10))
        effect = rng.normal(1.0, 1.0, size=(8, 10))
        effect[:, :4] = 0.0
        narrow = compare(synthetic(base), synthetic(base + effect), ["y"], 4, level=0.8)["y"]
        wide = compare(synthetic(base), synthetic(base + effect), ["y"], 4, level=0.99)["y"]
        assert np.all((wide.upper - wide.lower)[4:] > (narrow.upper - narrow.lower)[4:])

    def test_percent_mode_measures_the_relative_deviation_in_percent(self) -> None:
        base = np.full((3, 8), 50.0)
        scenario = base.copy()
        scenario[:, 4:] *= 1.1
        c = compare(synthetic(base), synthetic(scenario), ["y"], 4, "percent")["y"]
        assert np.allclose(c.mean[4:], 10.0) and np.allclose(c.mean[:4], 0.0)

    def test_modes_can_be_chosen_per_metric(self) -> None:
        values = np.stack([np.full((2, 6), 20.0)] * 2, axis=2)
        scen = values.copy()
        scen[:, 3:, :] += 2.0
        columns = ("a", "b")
        base_e = Ensemble((1, 2), columns, values, "h", ())
        scen_e = Ensemble((1, 2), columns, scen, "h", ())
        out = compare(base_e, scen_e, ["a", "b"], 3, {"a": "percent", "b": "diff"})
        assert np.allclose(out["a"].mean[3:], 10.0) and np.allclose(out["b"].mean[3:], 2.0)

    def test_percent_mode_refuses_non_positive_baselines(self) -> None:
        base = np.zeros((3, 6))
        scenario = base.copy()
        scenario[:, 3:] = 1.0
        with pytest.raises(ValueError, match="percent"):
            compare(synthetic(base), synthetic(scenario), ["y"], 3, "percent")

    def test_difference_before_t0_means_common_random_numbers_are_broken(self) -> None:
        base = np.ones((3, 8))
        scenario = base.copy()
        scenario[1, 2] += 1e-12
        with pytest.raises(CommonRandomNumbersError, match="ก่อน t₀"):
            compare(synthetic(base), synthetic(scenario), ["y"], 5)

    def test_nan_in_both_runs_before_t0_is_not_a_difference(self) -> None:
        base = np.ones((3, 8))
        base[:, :2] = np.nan
        scenario = base.copy()
        scenario[:, 5:] += 1.0
        c = compare(synthetic(base), synthetic(scenario), ["y"], 5)["y"]
        assert c.pre_t0_max_abs == 0.0 and np.allclose(c.mean[5:], 1.0)

    def test_nan_in_only_one_run_before_t0_is_a_difference(self) -> None:
        base = np.ones((3, 8))
        scenario = base.copy()
        scenario[0, 1] = np.nan
        with pytest.raises(CommonRandomNumbersError):
            compare(synthetic(base), synthetic(scenario), ["y"], 5)

    def test_runs_are_paired_by_seed_not_by_position(self) -> None:
        rng = np.random.default_rng(2)
        base = rng.normal(size=(4, 9))
        effect = np.zeros((4, 9))
        effect[:, 5:] = np.arange(1, 5)[:, None]
        straight = compare(synthetic(base), synthetic(base + effect), ["y"], 5)["y"]
        order = [3, 1, 0, 2]
        shuffled = synthetic((base + effect)[order], tuple(np.array([1, 2, 3, 4])[order]))
        again = compare(synthetic(base), shuffled, ["y"], 5)["y"]
        assert np.allclose(straight.mean, again.mean) and np.allclose(straight.sd, again.sd)

    def test_different_seed_sets_cannot_be_paired(self) -> None:
        a = synthetic(np.ones((2, 6)), (1, 2))
        b = synthetic(np.ones((2, 6)), (1, 3))
        with pytest.raises(ValueError, match="seed"):
            compare(a, b, ["y"], 3)

    def test_t0_must_lie_inside_the_run(self) -> None:
        e = synthetic(np.ones((2, 6)))
        for t0 in (0, 6):
            with pytest.raises(ValueError, match="t0"):
                compare(e, e, ["y"], t0)

    def test_single_seed_gives_no_interval(self) -> None:
        base = np.ones((1, 6))
        c = compare(synthetic(base), synthetic(base + np.r_[np.zeros(3), np.ones(3)]), ["y"], 3)[
            "y"
        ]
        assert np.all(np.isnan(c.lower)) and np.allclose(c.mean[3:], 1.0)

    def test_comparison_frame_is_long_with_periods_relative_to_t0(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        comparisons = compare(*pair, ["gdp_real", "unemployment_rate"], T0)
        frame = comparison_frame(comparisons)
        assert set(frame["metric"]) == {"gdp_real", "unemployment_rate"}
        one = frame[frame["metric"] == "gdp_real"]
        assert one["period"].min() == -T0 and one["period"].max() == PERIODS - T0 - 1
        assert (one["lower"] <= one["upper"]).all()


class TestMultiplier:
    def test_cumulative_multiplier_is_the_ratio_of_cumulative_differences(self) -> None:
        rng = np.random.default_rng(3)
        base = rng.normal(100, 3, size=(5, 14, 2))
        scen = base.copy()
        scen[:, 6:, 0] += 2.0  # y
        scen[:, 6:, 1] += 1.0  # x
        b = Ensemble(tuple(range(5)), ("y", "x"), base, "h", ())
        s = Ensemble(tuple(range(5)), ("y", "x"), scen, "h", ())
        m = cumulative_multiplier(b, s, "y", "x", 6, 8, n_bootstrap=200)
        assert np.allclose(m.value, 2.0) and np.allclose(m.lower, 2.0) and np.allclose(m.upper, 2.0)
        assert list(m.horizons) == list(range(1, 9))

    def test_multiplier_accumulates_over_the_horizon(self) -> None:
        base = np.zeros((3, 10, 2))
        scen = base.copy()
        scen[:, 4:, 1] = 1.0  # x ต่อไตรมาส
        scen[:, 4:, 0] = np.arange(1, 7)  # y โตขึ้นทีละไตรมาส: 1, 2, 3, ...
        b = Ensemble((1, 2, 3), ("y", "x"), base, "h", ())
        s = Ensemble((1, 2, 3), ("y", "x"), scen, "h", ())
        m = cumulative_multiplier(b, s, "y", "x", 4, 6, n_bootstrap=50)
        assert np.allclose(m.value, np.cumsum(np.arange(1, 7)) / np.arange(1, 7))

    def test_zero_denominator_gives_nan_not_infinity(self) -> None:
        base = np.zeros((3, 8, 2))
        scen = base.copy()
        scen[:, 4:, 0] = 1.0
        b = Ensemble((1, 2, 3), ("y", "x"), base, "h", ())
        s = Ensemble((1, 2, 3), ("y", "x"), scen, "h", ())
        assert np.all(np.isnan(cumulative_multiplier(b, s, "y", "x", 4, 3, n_bootstrap=20).value))

    def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate(self) -> None:
        rng = np.random.default_rng(4)
        base = rng.normal(size=(12, 12, 2))
        scen = base.copy()
        scen[:, 5:, 0] += rng.normal(2.0, 1.0, size=(12, 7))
        scen[:, 5:, 1] += 1.0
        b = Ensemble(tuple(range(12)), ("y", "x"), base, "h", ())
        s = Ensemble(tuple(range(12)), ("y", "x"), scen, "h", ())
        first = cumulative_multiplier(b, s, "y", "x", 5, 7, seed=7)
        second = cumulative_multiplier(b, s, "y", "x", 5, 7, seed=7)
        assert np.array_equal(first.lower, second.lower)
        assert np.all(first.lower <= first.value + 1e-9) and np.all(
            first.value <= first.upper + 1e-9
        )
        assert np.all(first.upper - first.lower > 0)

    def test_horizon_beyond_the_run_is_rejected(self) -> None:
        e = Ensemble((1, 2), ("y", "x"), np.zeros((2, 8, 2)), "h", ())
        with pytest.raises(ValueError, match="horizon"):
            cumulative_multiplier(e, e, "y", "x", 4, 5)


class TestPlotAndReport:
    def test_impulse_response_plot_is_written_as_a_png(
        self, pair: tuple[Ensemble, Ensemble], tmp_path: Path
    ) -> None:
        comparisons = compare(*pair, ["gdp_real", "unemployment_rate", "cpi"], T0)
        path = plot_impulse_response(comparisons, tmp_path / "sub" / "ir.png")
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_report_marks_only_the_clear_effects_and_truncates_long_windows(self) -> None:
        rng = np.random.default_rng(5)
        base = rng.normal(100, 1, size=(10, 14))
        scen = base.copy()
        scen[:, 6:] += 10.0 + rng.normal(0, 0.1, size=(10, 8))
        b, s = synthetic(base), synthetic(scen)
        comparisons = compare(b, s, ["y"], 6)
        report = render_comparison_report("demo", b, s, comparisons)
        row = next(line for line in report.splitlines() if line.startswith("| y "))
        assert row.count("✱") >= 1
        assert "Q12–39" not in report and "Q0–3" in report
        noise = compare(b, synthetic(base), ["y"], 6)
        assert "✱" not in next(
            line
            for line in render_comparison_report("demo", b, b, noise).splitlines()
            if line.startswith("| y ")
        )


class TestExperimentCommand:
    def write_config(self, tmp_path: Path, intervention: bool = True) -> Path:
        path = tmp_path / "tax.toml"
        text = (
            f"[simulation]\nperiods = {PERIODS}\nburn_in = 4\n"
            "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
        )
        if intervention:
            text += (
                f'[[interventions]]\nparameter = "government.income_tax_rate"\nstart = {T0}\n'
                "value = 0.12\n"
            )
        path.write_text(text)
        return path

    def test_experiment_runs_both_arms_and_writes_the_artifacts(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        result = runner.invoke(
            app,
            [
                "experiment", str(self.write_config(tmp_path)), "--runs", "3", "--jobs", "1",
                "--multiplier-y", "gdp_nominal", "--multiplier-x", "government_deficit",
                "-o", str(out),
            ],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        for name in ("baseline/ensemble.parquet", "scenario/ensemble.parquet", "comparison.csv",
                     "impulse_response.png", "report.md"):  # fmt: skip
            assert (out / name).exists(), name
        report = (out / "report.md").read_text()
        assert "t₀ = 9" in report and "ตัวคูณสะสม" in report
        assert Ensemble.load(out / "baseline").n_seeds == 3

    def test_experiment_without_interventions_points_to_run(self, tmp_path: Path) -> None:
        config = self.write_config(tmp_path, intervention=False)
        result = runner.invoke(
            app, ["experiment", str(config), "--runs", "2", "-o", str(tmp_path / "o")]
        )
        assert result.exit_code == 2 and "abm run" in result.output
        assert not (tmp_path / "o").exists()

    def test_experiment_rejects_an_invalid_config(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.toml"
        path.write_text("[firms]\nnot_a_parameter = 1\n")
        result = runner.invoke(app, ["experiment", str(path)])
        assert result.exit_code == 2 and "not_a_parameter" in result.output

    def test_experiment_seed_start_shifts_the_seed_range(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        runner.invoke(
            app,
            ["experiment", str(self.write_config(tmp_path)), "--runs", "2", "--jobs", "1",
             "--seed-start", "10", "-o", str(out)],
        )  # fmt: skip
        assert Ensemble.load(out / "scenario").seeds == (10, 11)
