"""experiments/robustness.py และ `abm robustness` (Plan.md §7.1, §7.7)"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from typer.testing import CliRunner

from abm.cli import app
from abm.config import ModelConfig
from abm.experiments import Ensemble, compare
from abm.experiments import robustness as rb
from abm.experiments.compare import CommonRandomNumbersError
from abm.experiments.sensitivity import ParameterRange

runner = CliRunner()
T0 = 9


def tiny_scenario(tax: float = 0.12) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "simulation": {"periods": 16, "burn_in": 4},
            "population": {"n_households": 200, "n_cfirms": 10, "n_banks": 3},
            "interventions": [
                {"parameter": "government.income_tax_rate", "start": T0, "value": tax},
                {"parameter": "central_bank.policy_rate_annual", "start": T0, "value": 0.05},
            ],
        }
    )


def spec(**update: object) -> rb.RobustnessSpec:
    data: dict = {
        "name": "t",
        "scenarios": [Path("tax.toml")],
        "parameters_from": Path("p.toml"),
        "n_seeds": 3,
        "horizon": 7,
        "windows": [(0, 3), (3, 7)],
        "variants": [],
    }
    return rb.RobustnessSpec.model_validate({**data, **update})


def synthetic(delta: np.ndarray, noise: float = 0.0) -> tuple[Ensemble, Ensemble]:
    """baseline และ scenario ที่ต่างกันหลัง t₀ ด้วย `delta` (seed × t): u (diff), gdp_real (%)"""
    rng = np.random.default_rng(0)
    n, t = delta.shape
    base = np.stack(
        [rng.normal(0.08, noise, (n, t)), 100.0 + rng.normal(0, noise * 100, (n, t))], axis=2
    )
    scen = base.copy()
    scen[:, T0:, 0] += delta[:, T0:]
    scen[:, T0:, 1] *= 1.0 + delta[:, T0:]
    seeds = tuple(range(1, n + 1))
    columns = ("unemployment_rate", "gdp_real")
    return Ensemble(seeds, columns, base, "h", ()), Ensemble(seeds, columns, scen, "h", ())


class TestClassify:
    reference = {"mean": 1.0, "lower": 0.5, "upper": 1.5}

    @pytest.mark.parametrize(
        ("row", "expected"),
        [
            ({"mean": 2.0, "lower": 1.0, "upper": 3.0}, "confirmed"),
            ({"mean": 0.3, "lower": -0.2, "upper": 0.8}, "weak"),
            ({"mean": -0.3, "lower": -0.9, "upper": 0.2}, "unclear"),
            ({"mean": -1.0, "lower": -1.5, "upper": -0.5}, "reversed"),
        ],
    )
    def test_variant_is_judged_by_sign_against_base_and_by_whether_its_ci_excludes_zero(
        self, row: dict, expected: str
    ) -> None:
        assert rb.classify(self.reference, row) == expected

    def test_negative_base_effect_is_confirmed_by_a_significant_negative_variant(self) -> None:
        ref = {"mean": -1.0, "lower": -1.5, "upper": -0.5}
        assert rb.classify(ref, {"mean": -0.4, "lower": -0.7, "upper": -0.1}) == "confirmed"
        assert rb.classify(ref, {"mean": 0.4, "lower": 0.1, "upper": 0.7}) == "reversed"


class TestWindowEffects:
    def test_window_mean_equals_the_paired_comparison_mean_in_both_modes(self) -> None:
        delta = np.random.default_rng(1).normal(0.01, 0.003, (8, 16))
        base, scen = synthetic(delta, noise=0.01)
        rows = rb.window_effects(
            base, scen, ["unemployment_rate", "gdp_real"], T0, [(0, 4), (4, 7)]
        )
        modes = {"unemployment_rate": "diff", "gdp_real": "percent"}
        c = compare(base, scen, list(modes), T0, modes)
        for row in rows:
            lo, hi = (0, 4) if row["window"] == "Q0–3" else (4, 7)
            assert row["mean"] == pytest.approx(c[row["metric"]].window_mean(lo, hi))
            assert row["mode"] == modes[row["metric"]]

    def test_confidence_interval_is_a_paired_t_interval_over_seed_window_means(self) -> None:
        delta = np.zeros((6, 16))
        delta[:, T0:] = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])[:, None]
        base, scen = synthetic(delta)
        (row,) = rb.window_effects(base, scen, ["unemployment_rate"], T0, [(0, 7)])
        per_seed = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        half = stats.t.ppf(0.975, 5) * per_seed.std(ddof=1) / np.sqrt(6)
        assert (row["mean"], row["lower"], row["upper"]) == pytest.approx(
            (per_seed.mean(), per_seed.mean() - half, per_seed.mean() + half)
        )

    def test_a_difference_before_t0_is_rejected_because_common_random_numbers_failed(self) -> None:
        delta = np.zeros((4, 16))
        base, scen = synthetic(delta, noise=0.01)
        broken = scen.values.copy()
        broken[0, T0 - 2, 0] += 0.5
        bad = Ensemble(scen.seeds, scen.columns, broken, "h", ())
        with pytest.raises(CommonRandomNumbersError):
            rb.window_effects(base, bad, ["unemployment_rate"], T0, [(0, 4)])

    def test_level_metric_that_reaches_zero_in_baseline_falls_back_to_difference(self) -> None:
        delta = np.zeros((4, 16))
        base, scen = synthetic(delta, noise=0.01)
        values = base.values.copy()
        values[0, 3, 1] = 0.0
        zero = Ensemble(base.seeds, base.columns, values, "h", ())
        (row,) = rb.window_effects(zero, zero, ["gdp_real"], T0, [(0, 4)])
        assert row["mode"] == "diff"


class TestApplyVariant:
    def test_intervention_on_a_varied_parameter_keeps_the_size_of_the_policy_change(self) -> None:
        scenario = tiny_scenario(tax=0.12)
        before = scenario.government.income_tax_rate
        variant = rb.Variant("v", "parameter", {"government.income_tax_rate": before + 0.05})
        varied, baseline = rb.apply_variant(scenario, variant, periods=14)
        item = next(i for i in varied.interventions if "income_tax" in i.parameter)
        assert item.value == pytest.approx(0.12 + 0.05)  # ลด 8pp เท่าเดิม
        assert varied.government.income_tax_rate == pytest.approx(before + 0.05)
        assert baseline.interventions == []
        assert baseline.government.income_tax_rate == varied.government.income_tax_rate

    def test_other_interventions_and_untouched_parameters_stay_the_same(self) -> None:
        scenario = tiny_scenario()
        variant = rb.Variant("v", "parameter", {"households.propensity_to_consume_income": 0.8})
        varied, _ = rb.apply_variant(scenario, variant, periods=14)
        assert [i.value for i in varied.interventions] == [i.value for i in scenario.interventions]
        assert varied.households.propensity_to_consume_income == 0.8

    def test_run_length_is_set_and_the_original_config_is_not_mutated(self) -> None:
        scenario = tiny_scenario()
        varied, baseline = rb.apply_variant(scenario, rb.Variant("b", "base", {}), periods=14)
        assert varied.simulation.periods == baseline.simulation.periods == 14
        assert scenario.simulation.periods == 16

    def test_integer_parameters_are_rounded_and_strings_pass_through(self) -> None:
        variant = rb.Variant(
            "v",
            "behavior",
            {"households.goods_search_partners": 3.6, "firms.wage_rule": "threshold"},
        )
        varied, _ = rb.apply_variant(tiny_scenario(), variant, periods=14)
        assert varied.households.goods_search_partners == 4
        assert varied.firms.wage_rule == "threshold"

    def test_invalid_variant_raises_value_error(self) -> None:
        variant = rb.Variant("v", "parameter", {"government.income_tax_rate": 1.5})
        with pytest.raises(ValueError, match="income_tax_rate"):
            rb.apply_variant(tiny_scenario(), variant, periods=14)


class TestMakeVariants:
    parameters = (
        ParameterRange(
            name="households.propensity_to_consume_income", low=0.7, high=1.0, reason="r"
        ),
        ParameterRange(name="firms.capital_duration", low=19.6, high=20.4, reason="r"),
    )

    def test_base_then_low_high_per_parameter_then_joint_then_behavior(self) -> None:
        behaviour = {"name": "b", "description": "d", "overrides": {"firms.wage_rule": "threshold"}}
        variants = rb.make_variants(
            spec(n_joint=3, variants=[behaviour], range_scale=1.0), self.parameters, tiny_scenario()
        )
        names = [v.name for v in variants]
        assert names[0] == "base"
        assert "households.propensity_to_consume_income=low" in names
        assert "households.propensity_to_consume_income=high" in names
        assert [v.kind for v in variants].count("joint") == 3
        assert variants[-1].kind == "behavior" and variants[-1].values == {
            "firms.wage_rule": "threshold"
        }

    def test_scaling_pulls_the_ends_toward_the_base_value(self) -> None:
        base = tiny_scenario().households.propensity_to_consume_income  # 0.9
        variants = rb.make_variants(
            spec(n_joint=0, range_scale=0.5), self.parameters, tiny_scenario()
        )
        low = next(v for v in variants if v.name.endswith("propensity_to_consume_income=low"))
        assert low.values["households.propensity_to_consume_income"] == pytest.approx(
            base - 0.5 * (base - 0.7)
        )

    def test_a_bound_that_rounds_to_the_base_value_is_dropped_as_a_duplicate_of_base(self) -> None:
        variants = rb.make_variants(
            spec(n_joint=0, range_scale=1.0), self.parameters, tiny_scenario()
        )
        assert not any(v.name.startswith("firms.capital_duration") for v in variants)

    def test_joint_draws_are_reproducible_and_differ_by_seed(self) -> None:
        a = rb.make_variants(spec(n_joint=2, joint_seed=1), self.parameters, tiny_scenario())
        b = rb.make_variants(spec(n_joint=2, joint_seed=1), self.parameters, tiny_scenario())
        c = rb.make_variants(spec(n_joint=2, joint_seed=2), self.parameters, tiny_scenario())
        joint = lambda vs: [v.values for v in vs if v.kind == "joint"]  # noqa: E731
        assert joint(a) == joint(b) and joint(a) != joint(c)

    def test_variant_can_be_restricted_to_some_scenarios(self) -> None:
        v = rb.Variant("x", "behavior", {}, only=("tax",))
        assert v.applies_to("tax") and not v.applies_to("rate")
        assert rb.Variant("y", "behavior", {}).applies_to("anything")

    def test_spec_rejects_duplicate_names_the_reserved_base_name_and_bad_windows(self) -> None:
        one = {"name": "a", "description": "d", "overrides": {"firms.wage_rule": "threshold"}}
        with pytest.raises(ValueError, match="variant"):
            spec(variants=[one, one])
        with pytest.raises(ValueError, match="variant"):
            spec(variants=[{**one, "name": "base"}])
        with pytest.raises(ValueError, match="windows"):
            spec(windows=[(4, 4)])


def rows(variant: str, mean: float, lo: float, hi: float, **extra: object) -> list[dict]:
    head = {"scenario": "s", "variant": variant, "kind": "parameter", "status": "ok",
            "collapsed": False, "baseline_unemployment": 0.06, "message": ""}  # fmt: skip
    return [{**head, "metric": "gdp_real", "window": "Q0–3", "mean": mean, "lower": lo, "upper": hi,
             "mode": "percent", **extra}]  # fmt: skip


class TestSummarize:
    def table(self, *parts: list[dict]) -> pd.DataFrame:
        return pd.DataFrame([r for part in parts for r in part])

    def test_all_variants_confirming_the_base_direction_is_robust(self) -> None:
        t = self.table(
            rows("base", 1.0, 0.5, 1.5),
            *[rows(f"v{i}", 1.0 + i / 10, 0.4, 2.0) for i in range(4)],
        )
        (row,) = rb.summarize(t, 0.75).to_dict("records")
        assert row["verdict"] == "robust" and row["confirmed"] == 4 and row["n_tested"] == 4

    def test_one_significant_reversal_makes_the_conclusion_fragile_and_names_the_variant(
        self,
    ) -> None:
        t = self.table(
            rows("base", 1.0, 0.5, 1.5),
            rows("a", 1.0, 0.4, 1.6),
            rows("b", 1.0, 0.4, 1.6),
            rows("flip", -1.0, -1.5, -0.5),
        )
        (row,) = rb.summarize(t, 0.5).to_dict("records")
        assert row["verdict"] == "fragile" and row["reversed_by"] == "flip"

    def test_too_many_weak_variants_is_fragile_even_without_a_reversal(self) -> None:
        t = self.table(
            rows("base", 1.0, 0.5, 1.5),
            rows("a", 1.0, 0.4, 1.6),
            rows("b", 0.2, -0.3, 0.7),
            rows("c", 0.1, -0.4, 0.6),
            rows("d", 0.3, -0.2, 0.8),
        )
        (row,) = rb.summarize(t, 0.75).to_dict("records")
        assert row["verdict"] == "fragile" and row["reversed"] == 0 and row["weak"] == 3

    def test_base_effect_that_is_not_significant_has_no_direction_to_test(self) -> None:
        t = self.table(rows("base", 0.2, -0.5, 0.9), rows("a", -2.0, -3.0, -1.0))
        (row,) = rb.summarize(t, 0.75).to_dict("records")
        assert row["verdict"] == "not_tested" and row["n_tested"] == 0

    def test_collapsed_and_infeasible_variants_are_reported_but_not_judged(self) -> None:
        t = self.table(
            rows("base", 1.0, 0.5, 1.5),
            rows("ok", 1.0, 0.4, 1.6),
            rows("collapsed", -5.0, -6.0, -4.0, collapsed=True),
            [{"scenario": "s", "variant": "bad", "kind": "joint", "status": "infeasible",
              "collapsed": False, "baseline_unemployment": np.nan, "message": "markup"}],
        )  # fmt: skip
        (row,) = rb.summarize(t, 0.75).to_dict("records")
        assert row["verdict"] == "robust" and row["n_tested"] == 1
        assert (row["n_collapsed"], row["n_infeasible"]) == (1, 1)

    def test_each_scenario_and_window_is_judged_separately(self) -> None:
        a = rows("base", 1.0, 0.5, 1.5) + rows("v", 1.0, 0.5, 1.5)
        b = [{**r, "scenario": "other", "window": "Q4–11"} for r in a]
        s = rb.summarize(self.table(a, b), 0.75)
        assert sorted(zip(s["scenario"], s["window"], strict=True)) == [
            ("other", "Q4–11"), ("s", "Q0–3"),
        ]  # fmt: skip


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("rb")
    (base / "tax.toml").write_text(
        "[simulation]\nperiods = 16\nburn_in = 4\n"
        "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
        f'[[interventions]]\nparameter = "government.income_tax_rate"\nstart = {T0}\n'
        "value = 0.12\n"
    )
    (base / "p.toml").write_text(
        "[[parameters]]\nname = 'households.propensity_to_consume_income'\n"
        "low = 0.7\nhigh = 1.0\nreason = 'r'\n"
        "[[parameters]]\nname = 'government.income_tax_rate'\n"
        "low = 0.1\nhigh = 0.3\nreason = 'r'\n"
    )
    (base / "spec.toml").write_text(
        "name = 'tiny'\nscenarios = ['tax.toml']\nparameters_from = 'p.toml'\n"
        "n_seeds = 3\nhorizon = 7\nwindows = [[0, 3], [3, 7]]\nn_joint = 1\n"
        "metrics = ['gdp_real', 'unemployment_rate']\n"
        "[[variants]]\nname = 'threshold'\ndescription = 'd'\n"
        "[variants.overrides]\n'firms.wage_rule' = 'threshold'\n"
    )
    return base


@pytest.fixture(scope="module")
def out(files: Path) -> Path:
    out = files / "out"
    result = runner.invoke(
        app, ["robustness", str(files / "spec.toml"), "--jobs", "1", "-o", str(out)]
    )
    assert result.exit_code == 0, result.output
    return out


class TestEndToEnd:
    """รันจริงด้วยเศรษฐกิจเล็ก: 3 seed, 4 variant"""

    def test_outputs_cover_every_variant_scenario_metric_and_window(self, out: Path) -> None:
        table = pd.read_csv(out / "variants.csv")
        variants = set(table["variant"])
        assert {"base", "threshold", "joint_1"} <= variants
        assert any(v.endswith("=low") for v in variants) and any(
            v.endswith("=high") for v in variants
        )
        ok = table[table["status"] == "ok"]
        per_variant = ok.groupby("variant").size()
        assert (per_variant == 2 * 2).all()  # 2 metric × 2 window
        assert (out / "summary.csv").exists() and (out / "report.md").exists()
        assert "Robustness: tiny" in (out / "report.md").read_text()

    def test_base_row_equals_a_direct_paired_experiment(self, files: Path, out: Path) -> None:
        from abm.config import load_config
        from abm.experiments import baseline_of, run_ensemble

        config = load_config(files / "tax.toml")
        seeds = [1, 2, 3]
        base, scen = run_ensemble(baseline_of(config), seeds, 1), run_ensemble(config, seeds, 1)
        c = compare(base, scen, ["unemployment_rate"], T0, "diff")["unemployment_rate"]
        table = pd.read_csv(out / "variants.csv")
        row = table[(table["variant"] == "base") & (table["metric"] == "unemployment_rate")
                    & (table["window"] == "Q0–2")].iloc[0]  # fmt: skip
        assert row["mean"] == pytest.approx(c.window_mean(0, 3), rel=1e-9, abs=1e-12)

    def test_rerun_reuses_finished_variants_and_does_not_run_the_model_again(
        self, files: Path, out: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise AssertionError("ไม่ควรรัน variant ที่เสร็จแล้วซ้ำ")

        monkeypatch.setattr(rb, "run_variant", boom)
        again = runner.invoke(
            app, ["robustness", str(files / "spec.toml"), "--jobs", "1", "-o", str(out)]
        )
        assert again.exit_code == 0, again.output

    def test_invalid_spec_exits_with_code_two(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.toml"
        bad.write_text("name = 'x'\n")
        assert runner.invoke(app, ["robustness", str(bad)]).exit_code == 2


class TestSelectAndConfirm:
    def test_select_restricts_variants_per_scenario_but_always_keeps_the_base_case(self) -> None:
        s = spec(select={"tax": ["a"]})
        assert rb.is_selected(s, "tax", "a") and not rb.is_selected(s, "tax", "b")
        assert rb.is_selected(s, "tax", "base")
        assert rb.is_selected(s, "other", "b")  # scenario ที่ไม่อยู่ใน select รันทุก variant
        assert rb.is_selected(spec(), "tax", "anything")

    def test_confirmation_is_judged_against_the_new_base_not_the_old_one(self) -> None:
        old = pd.DataFrame(
            rows("base", 1.0, 0.5, 1.5)
            + rows("flip", -1.0, -1.5, -0.5)  # กลับทิศในรันเดิม
            + rows("fine", 1.0, 0.5, 1.5)
            + rows("noise", -0.8, -1.4, -0.2)
        )
        new = pd.DataFrame(
            rows("base", 2.0, 1.5, 2.5)
            + rows("flip", -1.0, -1.4, -0.6)  # ยังกลับทิศ
            + rows("noise", 0.5, 0.1, 0.9)  # เป็น noise: ผลกลับมาเป็นบวก
        )
        result = rb.confirm_reversals(old, new).set_index("variant")
        assert set(result.index) == {"flip", "noise"}  # "fine" ไม่เคยกลับทิศ
        assert result.loc["flip", "new_status"] == "reversed"
        assert bool(result.loc["flip", "confirmed_reversal"])
        assert result.loc["noise", "new_status"] == "confirmed"
        assert not bool(result.loc["noise", "confirmed_reversal"])

    def test_unreliable_metrics_are_skipped_and_a_variant_not_rerun_is_reported_as_such(
        self,
    ) -> None:
        old = pd.DataFrame(
            rows("base", 1.0, 0.5, 1.5)
            + rows("flip", -1.0, -1.5, -0.5)
            + [{**r, "metric": "loans_to_gdp"} for r in rows("base", 1.0, 0.5, 1.5)]
            + [{**r, "metric": "loans_to_gdp"} for r in rows("flip", -1.0, -1.5, -0.5)]
        )
        new = pd.DataFrame(rows("base", 1.0, 0.5, 1.5))
        result = rb.confirm_reversals(old, new)
        assert list(result["metric"]) == ["gdp_real"]
        assert result.iloc[0]["new_status"] == "not_rerun"
        assert len(rb.confirm_reversals(old, new, reliable_only=False)) == 2

    def test_new_base_without_a_significant_effect_cannot_confirm_or_refute(self) -> None:
        old = pd.DataFrame(rows("base", 1.0, 0.5, 1.5) + rows("flip", -1.0, -1.5, -0.5))
        new = pd.DataFrame(rows("base", 0.1, -0.4, 0.6) + rows("flip", -1.0, -1.4, -0.6))
        (row,) = rb.confirm_reversals(old, new).to_dict("records")
        assert row["new_status"] == "base_not_significant" and not row["confirmed_reversal"]

    def test_run_robustness_runs_only_the_selected_variants(
        self, files: Path, tmp_path: Path
    ) -> None:
        text = (
            (files / "spec.toml")
            .read_text()
            .replace("[[variants]]", "[select]\ntax = ['threshold']\n\n[[variants]]")
        )
        (files / "select.toml").write_text(text)
        out = tmp_path / "sel"
        result = runner.invoke(
            app, ["robustness", str(files / "select.toml"), "--jobs", "1", "-o", str(out)]
        )
        assert result.exit_code == 0, result.output
        table = pd.read_csv(out / "variants.csv")
        assert set(table["variant"]) == {"base", "threshold"}
