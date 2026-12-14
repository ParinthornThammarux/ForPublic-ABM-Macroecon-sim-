"""experiments/{results,reliability,html_report}.py, `abm report` และ dashboard (Plan.md §7.6)"""

import dataclasses
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from abm.cli import app
from abm.config import ModelConfig
from abm.experiments import Ensemble, compare
from abm.experiments.report import STANDARD_METRICS, WINDOWS, clip_windows, window_table
from abm.experiments.results import (
    ExperimentMeta,
    ExperimentResult,
    discover,
    load_experiment,
    pre_t0_difference,
)
from abm.reporting.html_report import render_html_report
from abm.reporting.reliability import Level, intervention_warnings, metric_reliability

DASHBOARD = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
T0 = 9
runner = CliRunner()


@pytest.fixture(scope="module")
def experiment_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """ผลของ `abm experiment` ขนาดเล็ก (3 seed, tax cut) ที่ใช้ร่วมกันทั้งไฟล์"""
    base = tmp_path_factory.mktemp("reporting")
    config = base / "tax.toml"
    config.write_text(
        "[simulation]\nperiods = 16\nburn_in = 4\n"
        "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
        f'[[interventions]]\nparameter = "government.income_tax_rate"\nstart = {T0}\nvalue = 0.12\n'
    )
    out = base / "outputs" / "tax_small"
    result = runner.invoke(
        app,
        [
            "experiment", str(config), "--runs", "3", "--jobs", "1",
            "--multiplier-y", "gdp_nominal", "--multiplier-x", "government_deficit",
            "-o", str(out),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    return out


@pytest.fixture(scope="module")
def result(experiment_dir: Path) -> ExperimentResult:
    return load_experiment(experiment_dir)


class TestReliability:
    def test_financial_metrics_are_flagged_unreliable_and_real_side_metrics_are_ok(self) -> None:
        for metric in ("loans_to_gdp", "bank_capital_ratio_min", "firm_failure_rate", "credit_gap"):
            assert metric_reliability(metric).level is Level.UNRELIABLE, metric
        for metric in ("gdp_real", "unemployment_rate", "inflation_yoy", "real_wage"):
            assert metric_reliability(metric).level is Level.OK, metric

    def test_levels_of_debt_and_inequality_are_cautionary_because_only_differences_are_valid(
        self,
    ) -> None:
        for metric in ("government_debt_to_gdp", "income_gini"):
            assert metric_reliability(metric).level is Level.CAUTION

    def test_unknown_metric_is_never_silently_ok(self) -> None:
        assert metric_reliability("some_new_metric").level is Level.CAUTION

    def test_every_standard_report_metric_has_an_explicit_reliability_entry(self) -> None:
        default = metric_reliability("some_new_metric")
        assert all(metric_reliability(m).reason != default.reason for m in STANDARD_METRICS)

    def test_capital_requirement_intervention_warns_that_the_size_is_not_a_policy_number(
        self,
    ) -> None:
        (warning,) = intervention_warnings(["banks.capital_ratio_min"])
        assert "not the size" in warning
        assert "does not bind" not in warning  # เกณฑ์จับจริงบนฐานปัจจุบัน (CR ≈ 0.22: Plan.md §5.13)
        (hh_warning,) = intervention_warnings(["household_credit.max_service_to_income"])
        assert "calibrated to data" in hh_warning
        assert intervention_warnings(["government.income_tax_rate"]) == []
        assert intervention_warnings(["central_bank.policy_rate_annual"])  # ช่องทางสินเชื่อเล็ก


class TestResults:
    def test_experiment_json_records_the_intervention_with_the_value_before_it(
        self, result: ExperimentResult
    ) -> None:
        meta = result.meta
        (item,) = meta.interventions
        default = ModelConfig().government.income_tax_rate
        assert (item.parameter, item.start, item.end, item.value) == (
            "government.income_tax_rate", T0, None, 0.12,
        )  # fmt: skip
        assert item.before == default
        assert meta.t0 == T0 and meta.seeds == (1, 2, 3) and meta.n_periods == 16
        assert meta.pre_t0_max_abs == 0.0
        assert meta.multiplier == ("gdp_nominal", "government_deficit")

    def test_loaded_comparisons_equal_the_ones_computed_from_the_ensembles(
        self, result: ExperimentResult
    ) -> None:
        base, scen = result.load_ensembles()
        modes = {m: c.mode for m, c in result.comparisons.items()}
        fresh = compare(base, scen, list(result.comparisons), T0, modes)
        for metric, loaded in result.comparisons.items():
            for attr in ("mean", "sd", "lower", "upper"):
                assert np.allclose(
                    getattr(loaded, attr), getattr(fresh[metric], attr), equal_nan=True, rtol=1e-12
                ), (metric, attr)
            assert loaded.mode == fresh[metric].mode and loaded.t0 == T0

    def test_multiplier_round_trips_through_csv(self, result: ExperimentResult) -> None:
        base, scen = result.load_ensembles()
        from abm.experiments import cumulative_multiplier

        m = result.multiplier
        assert m is not None
        fresh = cumulative_multiplier(base, scen, m.y, m.x, T0, m.value.size)
        assert np.allclose(m.value, fresh.value, equal_nan=True)
        assert np.allclose(m.lower, fresh.lower, equal_nan=True)

    def test_loading_a_folder_without_experiment_json_explains_how_to_create_it(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="abm report"):
            load_experiment(tmp_path)

    def test_loading_rejects_comparison_with_a_different_t0_than_the_meta(
        self, experiment_dir: Path, tmp_path: Path
    ) -> None:
        copy = tmp_path / "copy"
        shutil.copytree(experiment_dir, copy)
        data = json.loads((copy / "experiment.json").read_text())
        data["t0"] = T0 + 1
        (copy / "experiment.json").write_text(json.dumps(data))
        with pytest.raises(ValueError, match="t₀"):
            load_experiment(copy)

    def test_discover_lists_only_complete_result_folders_sorted(
        self, experiment_dir: Path, tmp_path: Path
    ) -> None:
        shutil.copytree(experiment_dir, tmp_path / "b")
        shutil.copytree(experiment_dir, tmp_path / "a")
        (tmp_path / "empty").mkdir()
        half = tmp_path / "half"
        shutil.copytree(experiment_dir, half)
        (half / "comparison.csv").unlink()
        assert [p.name for p in discover(tmp_path)] == ["a", "b"]
        assert discover(tmp_path / "missing") == []

    def test_pre_t0_difference_is_zero_for_the_pair_and_detects_a_change_before_t0(
        self, result: ExperimentResult
    ) -> None:
        base, scen = result.load_ensembles()
        assert pre_t0_difference(base, scen, T0) == 0.0
        broken = scen.values.copy()
        broken[0, T0 - 1, 0] += 1.0
        changed = Ensemble(scen.seeds, scen.columns, broken, "", ())
        assert pre_t0_difference(base, changed, T0) == pytest.approx(1.0)

    def test_window_table_reports_the_same_means_as_the_comparison(
        self, result: ExperimentResult
    ) -> None:
        table = window_table(result.comparisons)
        horizon = 16 - T0
        for _, row in table.iterrows():
            c = result.comparisons[row["metric"]]
            for lo, hi in clip_windows(WINDOWS, horizon):
                assert row[f"Q{lo}–{hi - 1}"] == pytest.approx(c.window_mean(lo, hi), nan_ok=True)


class TestReportCommand:
    def test_report_command_writes_a_standalone_html_next_to_the_results(
        self, experiment_dir: Path, tmp_path: Path
    ) -> None:
        copy = tmp_path / "r"
        shutil.copytree(experiment_dir, copy)
        out = runner.invoke(app, ["report", str(copy)])
        assert out.exit_code == 0, out.output
        assert (copy / "report.html").read_text(encoding="utf-8").startswith("<!doctype html>")

    def test_results_from_before_phase_9_need_the_scenario_config_and_can_be_rebuilt(
        self, experiment_dir: Path, tmp_path: Path
    ) -> None:
        copy = tmp_path / "legacy"
        shutil.copytree(experiment_dir, copy)
        original = ExperimentMeta.from_json((copy / "experiment.json").read_text())
        (copy / "experiment.json").unlink()
        (copy / "multiplier.csv").unlink()
        config = tmp_path / "tax.toml"
        config.write_text(
            "[simulation]\nperiods = 16\nburn_in = 4\n"
            "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
            f'[[interventions]]\nparameter = "government.income_tax_rate"\n'
            f"start = {T0}\nvalue = 0.12\n"
        )
        missing = runner.invoke(app, ["report", str(copy)])
        assert missing.exit_code == 2 and "--config" in missing.output
        rebuilt = runner.invoke(
            app,
            ["report", str(copy), "--config", str(config), "--multiplier-x", "government_deficit",
             "--multiplier-y", "gdp_nominal"],
        )  # fmt: skip
        assert rebuilt.exit_code == 0, rebuilt.output
        meta = load_experiment(copy).meta
        assert (meta.t0, meta.seeds, meta.pre_t0_max_abs) == (T0, original.seeds, 0.0)
        assert meta.interventions == original.interventions
        assert meta.config_hash == original.config_hash
        assert load_experiment(copy).multiplier is not None

    def test_report_rejects_a_config_without_interventions(
        self, experiment_dir: Path, tmp_path: Path
    ) -> None:
        copy = tmp_path / "x"
        shutil.copytree(experiment_dir, copy)
        (copy / "experiment.json").unlink()
        config = tmp_path / "plain.toml"
        config.write_text("[simulation]\nperiods = 16\nburn_in = 4\n")
        out = runner.invoke(app, ["report", str(copy), "--config", str(config)])
        assert out.exit_code == 2


class TestHtmlReport:
    def test_report_is_self_contained_and_shows_design_and_every_metric_with_a_badge(
        self, result: ExperimentResult
    ) -> None:
        html = render_html_report(result)
        assert "<script" not in html
        assert 'src="http' not in html and 'href="http' not in html  # ไม่โหลดอะไรจากภายนอก
        assert html.count("<svg") == len(result.comparisons)
        assert "government.income_tax_rate" in html and "0.12" in html
        assert "common random numbers passed" in html
        assert html.count("Unreliable") >= 3  # banner + ป้ายของ metric การเงิน
        assert "@media print" in html

    def test_the_same_result_renders_to_the_same_file(self, result: ExperimentResult) -> None:
        assert render_html_report(result) == render_html_report(result)

    def test_report_numbers_equal_the_window_means_of_the_comparison(
        self, result: ExperimentResult
    ) -> None:
        html = render_html_report(result)
        c = result.comparisons["unemployment_rate"]
        assert f"{c.window_mean(0, 4):+.4f}" in html

    def test_report_marks_broken_common_random_numbers(self, result: ExperimentResult) -> None:
        broken = dataclasses.replace(
            result, meta=dataclasses.replace(result.meta, pre_t0_max_abs=0.5)
        )
        assert "CRN broken" in render_html_report(broken)

    def test_report_for_a_capital_requirement_scenario_warns_the_size_is_not_a_policy_number(
        self, result: ExperimentResult
    ) -> None:
        item = dataclasses.replace(
            result.meta.interventions[0], parameter="banks.capital_ratio_min", value=0.2
        )
        meta = dataclasses.replace(result.meta, interventions=(item,))
        html = render_html_report(dataclasses.replace(result, meta=meta))
        assert "not the size of a real macroprudential policy" in html
        assert "does not bind" not in html

    def test_report_escapes_markup_in_names(self, result: ExperimentResult) -> None:
        meta = dataclasses.replace(result.meta, name="<b>x</b>")
        html = render_html_report(dataclasses.replace(result, meta=meta))
        assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html


def plot(at: AppTest, key: str) -> dict:
    """figure (dict ของ plotly) ของกราฟที่มี key นั้นในหน้า"""
    import json

    (chart,) = [c for c in at.get("plotly_chart") if c.key == key]
    return json.loads(chart.proto.spec)


class TestDashboard:
    def open(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
        monkeypatch.setenv("ABM_OUTPUTS", str(root))
        return AppTest.from_file(str(DASHBOARD), default_timeout=60).run()

    def test_dashboard_without_results_shows_an_empty_state_beside_the_setup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(tmp_path, monkeypatch)
        assert not at.exception
        assert any("No experiment results yet" in m.value for m in at.markdown)
        assert at.text_input(key="b-name").value == ""  # ฝั่งตั้งค่ายังอยู่

    def test_dashboard_opens_and_draws_the_summary_and_the_default_charts(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        assert not at.exception
        assert at.selectbox(key="experiment").options == ["tax_small"]
        assert any("<h1>tax</h1>" in m.value for m in at.markdown)
        assert any("CRN passed" in m.value for m in at.markdown)
        keys = {chart.key for chart in at.get("plotly_chart")}
        assert {"heatmap", "ir-gdp_real", "ir-unemployment_rate", "ir-inflation_yoy"} <= keys
        assert {"paths", "multiplier"} <= keys

    def test_heatmap_cells_show_the_window_means_of_the_comparison_with_reliability_icons(
        self, experiment_dir: Path, result: ExperimentResult, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from abm.reporting import viz

        at = self.open(experiment_dir.parent, monkeypatch)
        heat = plot(at, "heatmap")["data"][0]
        rows = {y: i for i, y in enumerate(heat["y"])}
        u = result.comparisons["unemployment_rate"]
        cell = heat["text"][rows["🟢 Unemployment rate"]][0]
        assert cell.startswith(viz.format_effect(u.window_mean(0, 4), "unemployment_rate", "diff"))
        assert "🔴 Credit/GDP" in rows  # ฝั่งการเงินติดป้ายเชื่อถือไม่ได้ในกราฟด้วย
        assert heat["x"] == ["Q0–3", "Q4–6"]  # ช่วงถูกตัดให้ไม่เกินความยาวหลัง t₀

    def test_headline_cards_show_the_mean_effect_of_the_selected_window(
        self, experiment_dir: Path, result: ExperimentResult, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        gdp = result.comparisons["gdp_real"]
        # ช่วงสุดท้ายเป็นค่าเริ่มต้น ตัวเลขตามด้วยหน่วยตัวเล็ก
        expected = f'{gdp.window_mean(4, 7):+.2f}<span class="unit">%</span>'
        assert any(expected in m.value and "Real GDP" in m.value for m in at.markdown)
        at.radio(key="kpi-window").set_value("Q0–3").run()
        assert any(
            f'{gdp.window_mean(0, 4):+.2f}<span class="unit">%</span>' in m.value
            for m in at.markdown
        )

    def test_results_are_split_into_tabs_and_the_overview_opens_with_a_plain_summary(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        tabs = {t.label: t for t in at.tabs}  # ฝั่งซ้ายมีแท็บของแกลเลอรีตัวอย่างด้วย: เลือกตามชื่อ
        assert {"Overview", "Over time", "Animations", "Robustness", "Documents"} <= set(tabs)
        callouts = [m.value for m in at.markdown if 'class="callout"' in m.value]
        assert (
            len(callouts) == 1
            and "Summary, Year 2</b>, compared with the no-policy case" in callouts[0]
        )
        overview, over_time = tabs["Overview"], tabs["Over time"]
        assert any(c.key == "heatmap" for c in overview.get("plotly_chart"))
        assert any(c.key == "paths" for c in over_time.get("plotly_chart"))  # กราฟตามเวลาอยู่อีกแท็บ

    def test_motion_tab_plays_the_money_flows_between_sectors_and_the_phase_path(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        assert not at.exception
        motion = next(t for t in at.tabs if t.label == "Animations")
        assert {c.key for c in motion.get("plotly_chart")} == {"flow-difference", "phase"}
        flow = plot(at, "flow-difference")
        assert len(flow["frames"]) > 1 and flow["layout"]["sliders"][0]["steps"]
        names = flow["frames"][0]["name"], flow["frames"][-1]["name"]
        assert int(names[0]) < 0 < int(names[1])  # ครอบคลุมก่อนและหลังเริ่มนโยบาย
        at.radio(key="flow-view").set_value("scenario").run()
        assert not at.exception and "flow-scenario" in {c.key for c in at.get("plotly_chart")}

    def test_results_from_before_flows_were_recorded_explain_how_to_get_the_animation(
        self, experiment_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old = tmp_path / "outputs" / "tax_old"
        shutil.copytree(experiment_dir, old)
        for name in ("baseline", "scenario"):
            path = old / name / "ensemble.parquet"
            frame = pd.read_parquet(path)
            frame.drop(
                columns=[c for c in frame.columns if c.startswith(("flow_", "net_lending_"))]
            ).to_parquet(path)
        at = self.open(old.parent, monkeypatch)
        assert not at.exception
        assert any("Re-run this scenario" in i.value for i in at.info)
        keys = {c.key for c in at.get("plotly_chart")}
        assert "phase" in keys and not any(k.startswith("flow-") for k in keys)

    def test_flow_columns_do_not_clutter_the_metric_pickers(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        options = at.selectbox(key="paths-metric").options
        assert any("Real GDP" in o for o in options)
        assert not any(o.startswith(("flow_", "net_lending_")) for o in options)

    def test_sensitivity_results_in_the_outputs_folder_become_a_tornado_chart(
        self, experiment_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "outputs"
        shutil.copytree(experiment_dir, root / "tax_small")
        (root / "morris_x").mkdir()
        pd.DataFrame(
            {
                "parameter": ["firms.dividend_payout", "banks.loan_term"],
                "output": ["mean:unemployment_rate"] * 2,
                "mu": [0.3, -0.5],
                "mu_star": [0.3, 0.5],
                "mu_star_conf": [0.1, 0.1],
            }
        ).to_csv(root / "morris_x" / "indices.csv", index=False)
        at = self.open(root, monkeypatch)
        assert not at.exception
        figure = plot(at, "tornado")
        from abm.reporting.glossary import parameter_label

        expected = [
            parameter_label(p).split(" (")[0] for p in ("banks.loan_term", "firms.dividend_payout")
        ]
        labels = figure["data"][0]["y"]
        assert all(label.startswith(name) for label, name in zip(labels, expected, strict=True))

    def test_each_headline_card_carries_a_sparkline_of_the_effect(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        cards = [m.value for m in at.markdown if 'class="card ' in m.value]
        assert len(cards) == 4
        assert all('class="spark"><svg' in card and "<polyline" in card for card in cards)

    def test_the_sector_map_highlights_only_the_sector_the_intervention_touches(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        overview = next(t for t in at.tabs if t.label == "Overview")  # ฟอร์มซ้ายมีแผนภาพของตัวเองด้วย
        (svg,) = [m.value for m in overview.markdown if m.value.startswith("<svg")]
        assert svg.count("1 parameter changed") == 1  # income_tax_rate: ภาครัฐบาลภาคเดียว

    def test_selecting_a_financial_metric_adds_its_chart_without_a_reliability_tag(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # dashboard ไม่ติดป้ายความน่าเชื่อถือบนกราฟ impulse (CLAUDE.md Workflow ข้อ 7: ผลที่เชื่อถือไม่ได้
        # ต้องแก้ที่โมเดล ไม่ใช่ติดป้าย) ชื่อกราฟจึงเป็นชื่อ metric เฉยๆ
        at = self.open(experiment_dir.parent, monkeypatch)
        assert "ir-loans_to_gdp" not in {c.key for c in at.get("plotly_chart")}
        at.multiselect(key="metrics").select("loans_to_gdp").run()
        assert not at.exception
        assert "ir-loans_to_gdp" in {c.key for c in at.get("plotly_chart")}
        title = plot(at, "ir-loans_to_gdp")["layout"]["title"]["text"]
        assert title.startswith("Credit/GDP")
        assert not any(icon in title for icon in ("🟢", "🟡", "🔴"))

    def test_any_ensemble_metric_can_be_plotted_against_baseline(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        at = self.open(experiment_dir.parent, monkeypatch)
        at.selectbox(key="paths-metric").select("wage_mean").run()
        assert not at.exception
        figure = plot(at, "paths")
        assert {t.get("name") for t in figure["data"] if t.get("name")} == {"baseline", "scenario"}

    def test_robustness_matrix_appears_only_when_a_robustness_run_exists(
        self, experiment_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "root"
        shutil.copytree(experiment_dir, root / "tax_small")
        assert "robustness" not in {c.key for c in self.open(root, monkeypatch).get("plotly_chart")}
        head = {"scenario": "tax", "kind": "parameter", "status": "ok", "collapsed": False,
                "baseline_unemployment": 0.06, "message": "", "mode": "diff",
                "metric": "unemployment_rate", "window": "Q0–3"}  # fmt: skip
        table = pd.DataFrame(
            [
                {**head, "variant": "base", "mean": -0.01, "lower": -0.02, "upper": -0.005},
                {**head, "variant": "v1", "mean": -0.02, "lower": -0.03, "upper": -0.01},
                {**head, "variant": "v2", "mean": 0.01, "lower": 0.005, "upper": 0.02},
            ]
        )
        folder = root / "tax-robustness"
        folder.mkdir()
        table.to_csv(folder / "variants.csv", index=False)
        at = self.open(root, monkeypatch)
        assert not at.exception
        matrix = plot(at, "robustness")["data"][0]
        assert matrix["y"] == ["v1", "v2"] and matrix["z"] == [[1.0], [-1.0]]


class TestOddDocument:
    """docs/model/ODD.md ครบ 7 องค์ประกอบของ ODD (Grimm et al. 2020) และไม่มีลิงก์เสีย (Plan.md §7.6)"""

    ROOT = Path(__file__).resolve().parents[2]
    ODD = ROOT / "docs" / "model" / "ODD.md"
    ELEMENTS = (
        "Purpose and patterns",
        "Entities, state variables, and scales",
        "Process overview and scheduling",
        "Design concepts",
        "Initialization",
        "Input data",
        "Submodels",
    )
    CONCEPTS = (
        "Basic principles", "Emergence", "Adaptation", "Objectives", "Learning", "Prediction",
        "Sensing", "Interaction", "Stochasticity", "Collectives", "Observation",
    )  # fmt: skip

    def test_the_seven_odd_elements_appear_in_order_and_numbered(self) -> None:

        headings = re.findall(r"^## (\d)\. (.+)$", self.ODD.read_text(encoding="utf-8"), re.M)
        assert [(int(n), t) for n, t in headings] == list(enumerate(self.ELEMENTS, start=1))

    def test_all_eleven_design_concepts_are_described(self) -> None:
        text = self.ODD.read_text(encoding="utf-8")
        for concept in self.CONCEPTS:
            assert f"**{concept}.**" in text, concept

    def test_relative_links_and_cited_source_files_exist(self) -> None:

        text = self.ODD.read_text(encoding="utf-8")
        root = self.ROOT
        for target in re.findall(r"\]\((?!http)([^)#]+)(?:#[^)]*)?\)", text):
            assert (self.ODD.parent / target).resolve().exists(), target
        for code in re.findall(
            r"`((?:src/abm/|julia/|dashboard/|analysis/|configs/)[\w/.\-]+)`", text
        ):
            assert (root / code).exists(), code

    def test_the_process_list_matches_the_schedule(self) -> None:
        types = (Path(__file__).parents[2] / "src/julia/ABMEngine/src/state/types.jl").read_text()
        n_steps = int(re.search(r"const STEP_ORDER = Tuple\(1:(\d+)\)", types).group(1))

        text = self.ODD.read_text(encoding="utf-8")
        section = text.split("## 3.")[1].split("## 4.")[0]
        listed = re.findall(r"^(\d+)\. ", section, re.M)
        assert len(listed) == n_steps + 1  # + ขั้น 0 (เริ่ม period: engine ทำเอง ไม่อยู่ในตาราง step)
