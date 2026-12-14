"""experiments/scenarios.py, jobs.py และหน้าสร้าง scenario/งานที่รันของ dashboard (Plan.md §7.8)"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from abm.builder import jobs as jb
from abm.builder import scenarios as sc
from abm.cli import app
from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia
from abm.experiments import baseline_of, run_ensemble
from abm.experiments.results import discover

DASHBOARD = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
TINY = (
    "[simulation]\nperiods = 16\nburn_in = 4\n"
    "[population]\nn_households = 200\nn_cfirms = 10\nn_banks = 3\n"
)
runner = CliRunner()


@pytest.fixture
def configs(tmp_path: Path) -> Path:
    """โฟลเดอร์ config ขนาดเล็ก: calibrated.toml และ baseline.toml ที่ตั้ง burn-in = 4"""
    directory = tmp_path / "configs"
    (directory / "scenarios").mkdir(parents=True)
    (directory / "calibrated.toml").write_text(TINY)
    (directory / "baseline.toml").write_text(TINY)
    return directory


def draft(name: str = "mine", **update: object) -> sc.ScenarioDraft:
    data: dict = {
        "name": name,
        "horizon": 20,
        "interventions": [{"parameter": "government.income_tax_rate", "value": 0.12, "start": 6}],
    }
    return sc.ScenarioDraft.model_validate({**data, **update})


@pytest.fixture(scope="module")
def catalog() -> list[sc.ParameterInfo]:
    return sc.parameter_catalog(ModelConfig())


class TestCatalog:
    def test_only_sections_that_an_intervention_can_change_are_listed(
        self, catalog: list[sc.ParameterInfo]
    ) -> None:
        # open_economy / household_credit มีเฉพาะเมื่อ config เปิด (config ว่างนี้เป็นเศรษฐกิจปิด)
        optional = {"open_economy", "household_credit"}
        assert {p.path.split(".")[0] for p in catalog} == set(sc.SECTION_ORDER) - optional
        assert not any(p.path.startswith(("simulation.", "population.")) for p in catalog)

    def test_household_credit_levers_are_offered_only_when_it_is_enabled(self) -> None:
        enabled = ModelConfig.model_validate({"household_credit": {"enabled": True}})
        paths = {p.path for p in sc.parameter_catalog(enabled)}
        assert (
            "household_credit.max_service_to_income" in paths
        )  # เพดาน DSTI = macroprudential lever
        assert "household_credit.enabled" not in paths  # เปลี่ยนกลาง run ไม่ได้
        assert not any(
            p.path.startswith("household_credit.") for p in sc.parameter_catalog(ModelConfig())
        )

    def test_every_parameter_carries_unit_source_and_the_current_value_of_the_config(
        self, catalog: list[sc.ParameterInfo]
    ) -> None:
        config = ModelConfig()
        assert all(p.unit and p.source for p in catalog)
        for p in catalog:
            section, name = p.path.split(".")
            assert getattr(getattr(config, section), name) == p.current

    def test_bounds_come_from_the_schema_and_rules_offer_the_registered_choices(
        self, catalog: list[sc.ParameterInfo]
    ) -> None:
        by = {p.path: p for p in catalog}
        tax = by["government.income_tax_rate"]
        assert (tax.lower, tax.upper, tax.upper_strict) == (0.0, 1.0, True)
        assert tax.bounds_text == "[0, 1)"
        assert by["central_bank.rule"].choices == ("fixed", "taylor")
        assert by["government.fiscal_rule"].choices == ("none", "debt_target", "deficit_cap")
        assert by["firms.wage_rule"].kind == "choice"
        assert by["households.goods_search_partners"].kind == "int"

    def test_a_parameter_the_catalog_lists_is_accepted_by_the_config_as_an_intervention(
        self, catalog: list[sc.ParameterInfo]
    ) -> None:
        from abm.policy.interventions import set_parameter

        config = ModelConfig()
        for p in catalog:
            set_parameter(config, p.path, p.current)  # ไม่ raise


class TestValidation:
    def test_valid_draft_has_no_errors(self, configs: Path) -> None:
        assert sc.validate_draft(draft(), configs) == []

    @pytest.mark.parametrize("name", ["", "Has Space", "UPPER", "-lead", "a/b", "x" * 80])
    def test_unsafe_scenario_names_are_rejected(self, configs: Path, name: str) -> None:
        (error,) = sc.validate_draft(draft(name), configs)
        assert "The name" in error

    def test_existing_scenario_is_never_overwritten(self, configs: Path) -> None:
        (configs / "scenarios" / "mine.toml").write_text("x")
        (error,) = sc.validate_draft(draft(), configs)
        assert "already exists" in error

    def test_unknown_parameter_value_out_of_bounds_and_wrong_type_are_explained(
        self, configs: Path
    ) -> None:
        def errors(**iv: object) -> list[str]:
            item = {"parameter": "government.income_tax_rate", "value": 0.12, "start": 6, **iv}
            return sc.validate_draft(draft(interventions=[item]), configs)

        assert errors(parameter="firms.not_a_param")
        assert "less than 1" in " ".join(errors(value=1.7))
        assert errors(value="a lot")
        assert errors(parameter="central_bank.rule", value="nonsense")
        assert errors(parameter="population.n_households", value=10)  # แก้กลาง run ไม่ได้
        assert "For further information" not in " ".join(errors(value=1.7))

    def test_end_must_follow_start_and_start_must_be_after_burn_in(self, configs: Path) -> None:
        iv = {"parameter": "government.income_tax_rate", "value": 0.12}
        (err,) = sc.validate_draft(draft(interventions=[{**iv, "start": 8, "end": 8}]), configs)
        assert "must be after" in err
        (err,) = sc.validate_draft(draft(interventions=[{**iv, "start": 2}]), configs)
        assert "burn-in" in err

    def test_noop_and_unsourced_channel_parameters_get_warnings(self, configs: Path) -> None:
        base = load_config(configs / "calibrated.toml")
        same = draft(
            interventions=[
                {
                    "parameter": "government.income_tax_rate",
                    "start": 6,
                    "value": base.government.income_tax_rate,
                }  # fmt: skip
            ]
        )
        assert any(
            "will not differ from the no-policy case" in w
            for w in sc.scenario_warnings(same, configs)
        )
        iota = draft(
            interventions=[
                {"parameter": "households.saving_interest_sensitivity", "value": 0.0, "start": 6}
            ]
        )
        assert any("no reference source" in w for w in sc.scenario_warnings(iota, configs))
        debt = draft(
            interventions=[
                {"parameter": "government.fiscal_rule", "value": "debt_target", "start": 6}
            ]
        )
        assert any("austerity" in w for w in sc.scenario_warnings(debt, configs))
        assert sc.scenario_warnings(draft(), configs) == []


class TestSave:
    def test_saved_file_loads_into_exactly_the_validated_config(self, configs: Path) -> None:
        d = draft(
            description="ลดภาษี\n[[interventions]] injected?",
            interventions=[
                {"parameter": "government.income_tax_rate", "value": 0.12, "start": 6, "end": 14},
                {"parameter": "firms.wage_rule", "value": "threshold", "start": 6},
                {"parameter": "firms.minimum_wage", "value": 0.5, "start": 8},
            ],
        )
        path = sc.save_scenario(d, configs)
        loaded = load_config(path)
        assert loaded == sc.build_config(d, configs)
        assert loaded.simulation.periods == 6 + 20  # t₀ + horizon
        assert [(i.parameter, i.start, i.end, i.value) for i in loaded.interventions] == [
            ("government.income_tax_rate", 6, 14, 0.12),
            ("firms.wage_rule", 6, None, "threshold"),
            ("firms.minimum_wage", 8, None, 0.5),
        ]  # คำอธิบายที่ดูเหมือน TOML ถูกเก็บเป็นคอมเมนต์ ไม่ใช่โครงสร้าง

    def test_rendered_toml_keeps_the_types_of_values(self) -> None:
        import tomllib

        d = draft(
            interventions=[
                {"parameter": "firms.x", "value": True, "start": 6},
                {"parameter": "firms.y", "value": 3, "start": 6},
                {"parameter": "firms.z", "value": 0.5, "start": 6, "end": 9},
                {"parameter": "firms.w", "value": 'a "quoted" rule', "start": 6},
            ]
        )
        parsed = tomllib.loads(sc.render_toml(d))["interventions"]
        assert [(i["value"], type(i["value"])) for i in parsed] == [
            (True, bool), (3, int), (0.5, float), ('a "quoted" rule', str),
        ]  # fmt: skip
        assert parsed[2]["end"] == 9 and "end" not in parsed[0]

    def test_saving_twice_or_an_invalid_draft_fails_without_touching_files(
        self, configs: Path
    ) -> None:
        sc.save_scenario(draft(), configs)
        before = (configs / "scenarios" / "mine.toml").read_text()
        with pytest.raises(ValueError, match="already exists"):
            sc.save_scenario(draft(), configs)
        assert (configs / "scenarios" / "mine.toml").read_text() == before
        bad = draft("bad", interventions=[{"parameter": "firms.nope", "value": 1, "start": 6}])
        with pytest.raises(ValueError, match="nope"):
            sc.save_scenario(bad, configs)
        assert not (configs / "scenarios" / "bad.toml").exists()

    def test_a_file_that_appears_after_validation_is_still_not_overwritten(
        self, configs: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = configs / "scenarios" / "mine.toml"
        target.write_text("precious")
        monkeypatch.setattr(sc, "validate_draft", lambda *_: [])  # สถานการณ์แข่งกัน
        with pytest.raises(FileExistsError):
            sc.save_scenario(draft(), configs)
        assert target.read_text() == "precious"

    def test_list_scenarios_keeps_only_loadable_files_that_have_interventions(
        self, configs: Path
    ) -> None:
        sc.save_scenario(draft("good"), configs)
        (configs / "scenarios" / "no_iv.toml").write_text('extends = "../calibrated.toml"\n')
        (configs / "scenarios" / "broken.toml").write_text("[firms]\nnot_a_param = 1\n")
        assert [p.stem for p in sc.list_scenarios(configs)] == ["good"]

    def test_a_shorter_run_equals_the_prefix_of_a_longer_run_bit_for_bit(self) -> None:
        # เหตุผลที่ horizon สั้นลงได้โดยผลไม่เปลี่ยน (Plan.md §7.8)
        base = ModelConfig.model_validate(
            {
                "simulation": {"periods": 20, "burn_in": 4},
                "population": {"n_households": 200, "n_cfirms": 10, "n_banks": 3},
                "interventions": [
                    {"parameter": "government.income_tax_rate", "start": 6, "value": 0.12}
                ],
            }
        )
        longer = ModelConfig.model_validate(
            {**base.model_dump(), "simulation": {"periods": 26, "burn_in": 4}}
        )
        short = run_julia(base, 3).macro.to_numpy()
        long = run_julia(longer, 3).macro.to_numpy()
        assert np.array_equal(short, long[:20], equal_nan=True)


class TestProgress:
    def test_progress_counts_runs_in_order_and_does_not_change_the_result(self) -> None:
        config = ModelConfig.model_validate(
            {
                "simulation": {"periods": 10, "burn_in": 2},
                "population": {"n_households": 150, "n_cfirms": 8, "n_banks": 2},
            }
        )
        for n_jobs in (1, 2):
            seen: list[int] = []
            with_cb = run_ensemble(config, [1, 2, 3], n_jobs, progress=seen.append)
            plain = run_ensemble(config, [1, 2, 3], n_jobs)
            assert seen == [1, 2, 3]
            assert np.array_equal(with_cb.values, plain.values, equal_nan=True)


class TestJobs:
    def test_status_roundtrip_eta_and_atomic_write(self, tmp_path: Path) -> None:
        writer = jb.JobWriter(tmp_path / "job.json", "x", "x.toml", runs=5)
        writer.progress("baseline", 0, 2)
        status = jb.JobStatus.from_json((tmp_path / "job.json").read_text())
        assert (status.state, status.phase, status.done, status.total) == (
            "running",
            "baseline",
            2,
            10,
        )
        assert status.eta_seconds(now=status.started + 10) == pytest.approx(40.0)
        assert not list(tmp_path.glob("*.tmp"))
        writer.finish()
        done = jb.JobStatus.from_json((tmp_path / "job.json").read_text())
        assert (done.state, done.done, done.eta_seconds()) == ("done", 10, None)

    def test_job_whose_process_died_without_reporting_is_marked_failed(
        self, tmp_path: Path
    ) -> None:
        jb.JobWriter(tmp_path / "job.json", "x", "x.toml", runs=2)
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (tmp_path / jb.PID_FILE).write_text(str(dead.pid))
        status = jb.read_status(tmp_path)
        assert status is not None and status.state == "failed"
        assert "log" in status.message
        assert jb.read_status(tmp_path).state == "failed"  # บันทึกถาวรแล้ว

    def test_zombie_process_does_not_count_as_alive(self) -> None:
        zombie = subprocess.Popen([sys.executable, "-c", "pass"])
        deadline = time.time() + 10
        while (
            time.time() < deadline
            and Path(f"/proc/{zombie.pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
        ):
            time.sleep(0.05)
        assert not jb.pid_alive(zombie.pid)
        zombie.wait()
        assert jb.pid_alive(os.getpid())

    def test_directories_are_never_reused(self, tmp_path: Path) -> None:
        assert jb.unique_directory(tmp_path, "a") == tmp_path / "a"
        (tmp_path / "a").mkdir()
        (tmp_path / "a-2").mkdir()
        assert jb.unique_directory(tmp_path, "a") == tmp_path / "a-3"

    def test_only_one_job_runs_at_a_time(self, tmp_path: Path, configs: Path) -> None:
        sc.save_scenario(draft(), configs)
        busy = tmp_path / "out" / "busy"
        jb.JobWriter(busy / "job.json", "busy", "x", runs=2)
        (busy / jb.PID_FILE).write_text(str(os.getpid()))  # process ที่ยังมีชีวิต
        with pytest.raises(jb.JobBusyError):
            jb.start_job(configs / "scenarios" / "mine.toml", tmp_path / "out", runs=2)
        assert [p.name for p in (tmp_path / "out").iterdir()] == ["busy"]

    def test_cancel_stops_the_whole_process_group_and_records_it(self, tmp_path: Path) -> None:
        directory = tmp_path / "j"
        jb.JobWriter(directory / "job.json", "j", "x", runs=2)
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
        )
        (directory / jb.PID_FILE).write_text(str(child.pid))
        try:
            started = time.time()
            assert jb.cancel_job(directory)
            assert time.time() - started < 4  # SIGTERM ก่อน: ไม่รอถึง SIGKILL (5 วินาที)
            child.wait(timeout=10)
            assert jb.read_status(directory).state == "cancelled"
            assert not jb.cancel_job(directory)  # ยกเลิกซ้ำไม่ได้
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)

    def test_real_job_runs_to_completion_and_leaves_a_loadable_result(
        self, tmp_path: Path, configs: Path
    ) -> None:
        path = sc.save_scenario(draft(), configs)
        out = tmp_path / "out"
        directory = jb.start_job(
            path, out, runs=2, jobs=1, multiplier=("gdp_nominal", "government_deficit")
        )
        status = wait_for(directory, {"done", "failed"})
        assert status.state == "done", jb.log_tail(directory)
        assert (status.done, status.total, status.phase) == (4, 4, "scenario")
        assert [p.name for p in discover(out)] == ["mine"]
        assert (directory / "multiplier.csv").exists()
        assert jb.estimate_seconds(out, runs=10, periods=26) is not None

    def test_failing_job_reports_the_reason_instead_of_hanging(
        self, tmp_path: Path, configs: Path
    ) -> None:
        plain = configs / "scenarios" / "plain.toml"
        plain.write_text('extends = "../calibrated.toml"\n')  # ไม่มี intervention
        directory = jb.start_job(plain, tmp_path / "out", runs=2, jobs=1)
        status = wait_for(directory, {"done", "failed"})
        assert status.state == "failed" and "interventions" in status.message


def wait_for(directory: Path, states: set[str], timeout: float = 120.0) -> jb.JobStatus:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = jb.read_status(directory)
        if status is not None and status.state in states:
            return status
        time.sleep(0.3)
    raise AssertionError(f"งานไม่จบใน {timeout}s: {jb.log_tail(directory)}")


class TestStatusFileOption:
    def test_cli_writes_progress_and_the_final_state(self, tmp_path: Path, configs: Path) -> None:
        path = sc.save_scenario(draft(), configs)
        status = tmp_path / "out" / "job.json"
        result = runner.invoke(
            app,
            ["experiment", str(path), "--runs", "2", "--jobs", "1", "-o", str(tmp_path / "out"),
             "--status-file", str(status)],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        final = jb.JobStatus.from_json(status.read_text())
        assert (final.state, final.done, final.total) == ("done", 4, 4)
        assert final.finished is not None

    def test_unknown_multiplier_metric_marks_the_job_failed(
        self, tmp_path: Path, configs: Path
    ) -> None:
        path = sc.save_scenario(draft(), configs)
        status = tmp_path / "o" / "job.json"
        result = runner.invoke(
            app,
            ["experiment", str(path), "--runs", "2", "--jobs", "1", "-o", str(tmp_path / "o"),
             "--status-file", str(status), "--multiplier-x", "no_such_metric"],
        )  # fmt: skip
        assert result.exit_code == 1
        failed = jb.JobStatus.from_json(status.read_text())
        assert failed.state == "failed" and "no_such_metric" in failed.message


@pytest.fixture
def open_app(configs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """เปิด dashboard (หน้าเดียว) ด้วย config ขนาดเล็กและโฟลเดอร์ผลชั่วคราว"""
    monkeypatch.setenv("ABM_CONFIGS", str(configs))
    monkeypatch.setenv("ABM_OUTPUTS", str(tmp_path / "out"))

    def open_page() -> AppTest:
        return AppTest.from_file(str(DASHBOARD), default_timeout=60).run()

    return open_page


def pick(at: AppTest, index: int, parameter: str) -> AppTest:
    """เลือกค่าที่จะแก้: ต้องเลือกหมวดก่อน (ตัวเลือกของค่ามีเฉพาะหมวดนั้น) แล้วค่อยเลือกค่า"""
    at.selectbox(key=f"b-{index}-sec").select(parameter.split(".")[0]).run()
    return at.selectbox(key=f"b-{index}-param").select(parameter).run()


def fill_tax_scenario(at: AppTest, name: str, value: float = 0.12) -> AppTest:
    pick(at, 0, "government.income_tax_rate")
    at.number_input(key="b-0-value-government.income_tax_rate").set_value(value).run()
    return at.text_input(key="b-name").set_value(name).run()


class TestDashboardPages:
    def test_one_page_shows_setup_on_the_left_and_an_empty_state_on_the_right(
        self,
        open_app,  # noqa: ANN001
    ) -> None:
        at = open_app()
        assert not at.exception
        assert at.radio(key="mode").value == "Create new"
        assert any("No experiment results yet" in m.value for m in at.markdown)
        assert at.button(key="run").disabled  # ยังไม่ได้กรอกชื่อ

    def test_run_saves_the_new_scenario_then_starts_the_job_and_remembers_it(
        self,
        open_app,
        configs: Path,
        monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
    ) -> None:
        calls: list[tuple] = []

        def fake(scenario, root, runs, jobs, seed_start, multiplier, extra_metrics):  # noqa: ANN001, ANN202
            calls.append((scenario.stem, runs, jobs, seed_start, multiplier, extra_metrics))
            return root / "fake"

        monkeypatch.setattr(jb, "start_job", fake)
        at = fill_tax_scenario(open_app(), "dash_tax")
        assert not at.error and not at.button(key="run").disabled
        at.number_input(key="r-runs").set_value(7).run()
        at.number_input(key="r-seed").set_value(11).run()
        at.checkbox(key="r-mult").check().run()
        at.multiselect(key="r-extra").select("vacancy_rate").run()
        at.button(key="run").click().run()
        assert not at.exception
        saved = configs / "scenarios" / "dash_tax.toml"
        assert load_config(saved).interventions[0].value == 0.12
        assert calls == [
            ("dash_tax", 7, -1, 11, ("gdp_real", "government_deficit"), ("vacancy_rate",))
        ]
        assert any("Saved" in s.value for s in at.success)  # ชื่อที่เพิ่งบันทึกไม่ใช่ข้อผิดพลาด

    def test_a_name_that_already_exists_is_refused_and_run_is_disabled(
        self,
        open_app,
        configs: Path,  # noqa: ANN001
    ) -> None:
        (configs / "scenarios" / "taken.toml").write_text('extends = "../calibrated.toml"\n')
        at = fill_tax_scenario(open_app(), "taken")
        assert any("already exists" in e.value for e in at.error)
        assert at.button(key="run").disabled
        at = at.text_input(key="b-name").set_value("bad_name!").run()
        assert any("name" in e.value for e in at.error) and at.button(key="run").disabled

    def test_unsourced_channel_parameter_shows_a_warning(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        at.text_input(key="b-name").set_value("ok_name").run()
        pick(at, 0, "households.saving_interest_sensitivity")
        assert any("no reference source" in w.value for w in at.warning)

    def test_compact_form_supports_temporary_and_multiple_interventions(
        self,
        open_app,
        configs: Path,
        monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
    ) -> None:
        monkeypatch.setattr(jb, "start_job", lambda *a, **k: configs / "fake")
        at = open_app()
        assert [
            w.key for w in at.selectbox if str(w.key).startswith("b-") and "param" in w.key
        ] == ["b-0-param"]  # intervention เดียวเป็นค่าเริ่มต้น
        at.number_input(key="b-n").set_value(2).run()
        assert {"b-0-param", "b-1-param"} <= {w.key for w in at.selectbox}
        pick(at, 0, "government.income_tax_rate")
        at.number_input(key="b-0-value-government.income_tax_rate").set_value(0.12).run()
        at.number_input(key="b-0-end").set_value(20).run()  # ชั่วคราว: คืนค่าเดิมที่ไตรมาส 20
        pick(at, 1, "government.benefit_replacement_rate")
        at.number_input(key="b-1-value-government.benefit_replacement_rate").set_value(0.3).run()
        at.text_input(key="b-desc").set_value("ทดสอบ").run()
        at.text_input(key="b-name").set_value("compact").run()
        at.button(key="run").click().run()
        loaded = load_config(configs / "scenarios" / "compact.toml")
        assert [(i.parameter, i.end) for i in loaded.interventions] == [
            ("government.income_tax_rate", 20),
            ("government.benefit_replacement_rate", None),
        ]
        assert "# ทดสอบ" in (configs / "scenarios" / "compact.toml").read_text()

    def test_existing_scenario_runs_with_the_chosen_settings(
        self,
        open_app,
        configs: Path,
        monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
    ) -> None:
        sc.save_scenario(draft("pick_me"), configs)
        calls: list[tuple] = []

        def fake(scenario, root, runs, jobs, seed_start, multiplier, extra_metrics):  # noqa: ANN001, ANN202
            calls.append((scenario.stem, runs))
            return root / "fake"

        monkeypatch.setattr(jb, "start_job", fake)
        at = open_app()
        at.radio(key="mode").set_value("Use an existing scenario").run()
        at.number_input(key="r-runs").set_value(5).run()
        at.button(key="run").click().run()
        assert not at.exception and calls == [("pick_me", 5)]

    def test_busy_machine_shows_an_error_instead_of_a_second_job(
        self,
        open_app,
        configs: Path,
        tmp_path: Path,  # noqa: ANN001
    ) -> None:
        busy = tmp_path / "out" / "other"
        jb.JobWriter(busy / "job.json", "other", "x", runs=2)
        (busy / jb.PID_FILE).write_text(str(os.getpid()))
        at = fill_tax_scenario(open_app(), "busy_one")
        at.button(key="run").click().run()
        assert any("Another job" in e.value for e in at.error)
        assert (configs / "scenarios" / "busy_one.toml").exists()  # บันทึกแล้ว รันทีหลังได้

    def test_active_job_shows_its_progress_and_can_be_cancelled(
        self,
        open_app,
        tmp_path: Path,  # noqa: ANN001
    ) -> None:
        directory = tmp_path / "out" / "slow"
        writer = jb.JobWriter(directory / "job.json", "slow", "x", runs=5)
        writer.progress("baseline", 0, 3)
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
        )
        (directory / jb.PID_FILE).write_text(str(child.pid))
        try:
            at = open_app()
            assert not at.exception
            (bar,) = at.get("progress")
            assert bar.proto.text == "baseline: 3/10 run" and bar.proto.value == 30
            assert any("slow" in m.value and "running" in m.value for m in at.markdown)
            at.button(key="cancel-slow").click().run()
            child.wait(timeout=10)
            assert jb.read_status(directory).state == "cancelled"
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)

    def test_whole_flow_build_run_and_the_finished_result_is_selected_automatically(
        self,
        open_app,
        configs: Path,
        tmp_path: Path,  # noqa: ANN001
    ) -> None:
        at = fill_tax_scenario(open_app(), "flow")
        at.number_input(key="r-runs").set_value(2).run()
        at.selectbox(key="r-jobs").select(1).run()
        at.button(key="run").click().run()
        assert not at.exception and not at.error
        directory = tmp_path / "out" / "flow"
        assert wait_for(directory, {"done", "failed"}).state == "done"
        at.run()  # fragment ของงานเห็นว่าเสร็จแล้วและเลือกผลให้
        assert not at.exception
        assert at.selectbox(key="experiment").value == directory
        keys = {c.key for c in at.get("plotly_chart")}
        assert {"heatmap", "ir-gdp_real", "paths"} <= keys


def test_baseline_of_keeps_the_shortened_run_length(configs: Path) -> None:
    path = sc.save_scenario(draft(), configs)
    assert baseline_of(load_config(path)).simulation.periods == 26


class TestPopulationAndMetrics:
    def test_population_override_is_written_applied_and_only_for_the_fields_given(
        self, configs: Path
    ) -> None:
        d = draft(population={"n_households": 300, "n_banks": 2})
        text = sc.render_toml(d)
        assert "[population]" in text and "n_households = 300" in text and "n_cfirms" not in text
        config = load_config(sc.save_scenario(d, configs))
        assert (config.population.n_households, config.population.n_banks) == (300, 2)
        assert config.population.n_cfirms == 10  # ค่าของฐาน (tiny)
        assert "[population]" not in sc.render_toml(draft())
        assert "[population]" not in sc.render_toml(draft(population={}))

    def test_nonpositive_sizes_are_rejected_and_a_change_from_the_base_is_warned(
        self, configs: Path
    ) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            draft(population={"n_cfirms": 0})
        warned = sc.scenario_warnings(draft(population={"n_households": 300}), configs)
        assert any(
            "Agent counts differ from the base" in w and "n_households = 300" in w for w in warned
        )
        same = sc.scenario_warnings(draft(population={"n_households": 200}), configs)
        assert not any("Agent counts" in w for w in same)

    def test_a_scenario_whose_economy_cannot_start_is_refused_with_the_reason(
        self, configs: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: object, **kwargs: object) -> None:
            raise ValueError("steady state ไม่มี markup เป็นบวก\nรายละเอียด")

        monkeypatch.setattr("abm.engine.pool.JuliaPool.check_initial", broken)
        assert "markup" in str(sc.check_feasible(draft(), configs))
        with pytest.raises(ValueError, match="cannot be initialized.*markup"):
            sc.save_scenario(draft(), configs)
        assert not (configs / "scenarios" / "mine.toml").exists()

    def test_metric_names_match_the_columns_of_a_real_ensemble(self, configs: Path) -> None:
        ensemble = run_ensemble(load_config(configs / "calibrated.toml"), [1], n_jobs=1)
        assert set(sc.metric_names()) == set(ensemble.columns)
        assert "vacancy_rate" in sc.metric_names()

    def test_extra_metrics_are_compared_as_differences_and_unknown_ones_fail_the_job(
        self, tmp_path: Path, configs: Path
    ) -> None:
        path = sc.save_scenario(draft(), configs)
        out = tmp_path / "out"
        ok = runner.invoke(
            app,
            ["experiment", str(path), "--runs", "2", "--jobs", "1", "-o", str(out),
             "--metric", "vacancy_rate", "--metric", "gdp_real", "--metric", "vacancy_rate"],
        )  # fmt: skip
        assert ok.exit_code == 0, ok.output
        table = pd.read_csv(out / "comparison.csv")
        extra = table[table["metric"] == "vacancy_rate"]
        assert (extra["mode"] == "diff").all() and len(extra) == 26
        assert table["metric"].tolist().count("gdp_real") == 26  # ไม่ซ้ำกับชุดมาตรฐาน
        assert "vacancy_rate" in (out / "report.md").read_text()
        bad = runner.invoke(
            app,
            ["experiment", str(path), "--runs", "2", "--jobs", "1", "-o", str(tmp_path / "b"),
             "--metric", "nope", "--status-file", str(tmp_path / "b" / "job.json")],
        )  # fmt: skip
        assert bad.exit_code == 2
        failed = jb.JobStatus.from_json((tmp_path / "b" / "job.json").read_text())
        assert failed.state == "failed" and "nope" in failed.message

    def test_job_passes_extra_metrics_to_the_cli(self, tmp_path: Path, configs: Path) -> None:
        path = sc.save_scenario(draft(), configs)
        directory = jb.start_job(
            path, tmp_path / "out", runs=2, jobs=1, extra_metrics=["vacancy_rate"]
        )
        assert wait_for(directory, {"done", "failed"}).state == "done", jb.log_tail(directory)
        assert "vacancy_rate" in set(pd.read_csv(directory / "comparison.csv")["metric"])


@pytest.fixture
def robust_configs(configs: Path) -> Path:
    """config เล็กที่มีแม่แบบ robustness และช่อง parameter (2 ตัว) ครบ"""
    (configs / "robustness").mkdir()
    (configs / "calibration").mkdir()
    (configs / "calibration" / "phase8.toml").write_text(
        "[[parameters]]\nname = 'households.propensity_to_consume_income'\n"
        "low = 0.7\nhigh = 1.0\nreason = 'r'\n"
        "[[parameters]]\nname = 'government.income_tax_rate'\nlow = 0.1\nhigh = 0.3\nreason = 'r'\n"
    )
    (configs / "robustness" / "policy.toml").write_text(
        'name = "policy"\n'
        'scenarios = ["../scenarios/tax_cut.toml", "../scenarios/rate_hike.toml"]\n'
        'parameters_from = "../calibration/phase8.toml"\nn_seeds = 20\nhorizon = 7\n'
        "windows = [[0, 3], [3, 7]]\nn_joint = 1\nmetrics = ['gdp_real', 'unemployment_rate']\n\n"
        "[[variants]]\nname = 'taylor_rule'\ndescription = 'd'\nonly = ['tax_cut']\n"
        "[variants.overrides]\n'central_bank.rule' = 'taylor'\n\n"
        "[[variants]]\nname = 'threshold'\ndescription = 'd'\n"
        "[variants.overrides]\n'firms.wage_rule' = 'threshold'\n"
    )
    return configs


class TestRobustnessJob:
    def spec_for(self, configs: Path, scenario: Path, name: str = "x-robustness") -> str:
        from abm.experiments.robustness import scenario_spec_text

        return scenario_spec_text(
            configs / "robustness" / "policy.toml",
            scenario,
            configs / "calibration" / "phase8.toml",
            name,
        )

    def test_spec_uses_absolute_paths_and_keeps_taylor_only_when_the_central_bank_is_untouched(
        self, robust_configs: Path
    ) -> None:
        import tomllib

        tax = sc.save_scenario(draft("tax_one"), robust_configs)
        rate = sc.save_scenario(
            draft(
                "rate_one",
                interventions=[
                    {"parameter": "central_bank.policy_rate_annual", "value": 0.05, "start": 6}
                ],
            ),
            robust_configs,
        )
        spec = tomllib.loads(self.spec_for(robust_configs, tax, "tax_one-robustness"))
        assert spec["name"] == "tax_one-robustness" and spec["scenarios"] == [str(tax)]
        assert Path(spec["parameters_from"]).is_absolute()
        assert spec["variants"][0]["only"] == ["tax_one"]
        assert tomllib.loads(self.spec_for(robust_configs, rate))["variants"][0]["only"] == []

    def test_variant_count_matches_the_applicable_variants(self, robust_configs: Path) -> None:
        import tomllib

        from abm.experiments.robustness import RobustnessSpec, count_variants

        tax = sc.save_scenario(draft("tax_one"), robust_configs)
        spec = RobustnessSpec.model_validate(tomllib.loads(self.spec_for(robust_configs, tax)))
        with_taylor = count_variants(spec, load_config(tax), "tax_one")
        rate = sc.save_scenario(
            draft("rate_one", interventions=[
                {"parameter": "central_bank.policy_rate_annual", "value": 0.05, "start": 6}
            ]),
            robust_configs,
        )  # fmt: skip
        rate_spec = RobustnessSpec.model_validate(
            tomllib.loads(self.spec_for(robust_configs, rate))
        )
        assert count_variants(rate_spec, load_config(rate), "rate_one") == with_taylor - 1

    def test_progress_callback_reports_every_variant_then_completion(
        self, robust_configs: Path, tmp_path: Path
    ) -> None:
        import tomllib

        from abm.experiments.robustness import RobustnessSpec, count_variants, run_robustness

        tax = sc.save_scenario(draft("tax_one"), robust_configs)
        spec = RobustnessSpec.model_validate(
            {**tomllib.loads(self.spec_for(robust_configs, tax)), "n_seeds": 2}
        )
        calls: list[tuple[int, int, str]] = []
        run_robustness(spec, tmp_path / "r", 1, progress=lambda *a: calls.append(a))
        total = count_variants(spec, load_config(tax), "tax_one")
        assert [c[0] for c in calls] == list(range(total + 1))
        assert all(c[1] == total for c in calls) and calls[0][2] == "base" and calls[-1][2] == ""

    def test_real_robustness_job_reports_variant_progress_and_writes_the_report(
        self, robust_configs: Path, tmp_path: Path
    ) -> None:
        tax = sc.save_scenario(draft("tax_one"), robust_configs)
        text = self.spec_for(robust_configs, tax).replace("n_seeds = 20", "n_seeds = 2")
        directory = jb.start_robustness(tax, tmp_path / "out", text, n_variants=8, jobs=1)
        status = wait_for(directory, {"done", "failed"}, timeout=180)
        assert status.state == "done", jb.log_tail(directory)
        assert status.kind == "robustness" and status.done == status.total
        assert (directory / "report.md").exists() and (directory / "summary.csv").exists()
        assert jb.active_job(tmp_path / "out") is None  # ไม่ค้างสถานะ: เริ่มงานอื่นได้


class TestDashboardNewControls:
    def test_custom_population_is_saved_into_the_scenario_and_warned_about(
        self,
        open_app,
        robust_configs: Path,
        monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
    ) -> None:
        monkeypatch.setattr(jb, "start_job", lambda *a, **k: robust_configs / "fake")
        at = open_app()
        at.selectbox(key="b-pop").select("Custom").run()
        at.number_input(key="b-pop-n_households").set_value(250).run()
        at = fill_tax_scenario(at, "pop_case")
        assert not at.error and any(
            "Agent counts differ from the base" in w.value for w in at.warning
        )
        at.button(key="run").click().run()
        population = load_config(robust_configs / "scenarios" / "pop_case.toml").population
        assert population.n_households == 250

    def test_preset_population_is_applied(
        self,
        open_app,
        robust_configs: Path,
        monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
    ) -> None:
        monkeypatch.setattr(jb, "start_job", lambda *a, **k: robust_configs / "fake")
        at = open_app()
        preset = next(o for o in at.selectbox(key="b-pop").options if o.startswith("Half"))
        at.selectbox(key="b-pop").select(preset).run()
        at = fill_tax_scenario(at, "half_case")
        at.button(key="run").click().run()
        population = load_config(robust_configs / "scenarios" / "half_case.toml").population
        assert (population.n_households, population.n_cfirms, population.n_kfirms) == (1500, 50, 10)

    def test_robustness_panel_starts_a_robustness_job_for_the_chosen_scenario(
        self,
        open_app,
        robust_configs: Path,
        monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
    ) -> None:
        sc.save_scenario(draft("rb_case"), robust_configs)
        calls: list[tuple] = []

        def fake(scenario, root, spec_text, n_variants, jobs=-1):  # noqa: ANN001, ANN202
            calls.append((scenario.stem, n_variants, "n_seeds = 30" in spec_text))
            return root / "fake"

        monkeypatch.setattr(jb, "start_robustness", fake)
        at = open_app()
        at.radio(key="mode").set_value("Use an existing scenario").run()
        at.number_input(key="rb-seeds").set_value(30).run()
        at.button(key="rb-start").click().run()
        assert not at.exception
        (call,) = calls
        assert call[0] == "rb_case" and call[1] >= 6 and call[2]

    def test_robustness_job_progress_is_shown_in_variants(self, open_app, tmp_path: Path) -> None:  # noqa: ANN001
        directory = tmp_path / "out" / "x-robustness"
        writer = jb.JobWriter(
            directory / "job.json", "x-robustness", "x", 0, total=10, kind="robustness"
        )
        writer.progress("joint_3", 0, 4)
        (directory / jb.PID_FILE).write_text(str(os.getpid()))
        at = open_app()
        assert not at.exception
        (bar,) = at.get("progress")
        assert bar.proto.text == "variant 4/10: joint_3" and bar.proto.value == 40


class TestDashboardCommand:
    def test_command_line_points_streamlit_at_the_app_with_the_given_folders(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict = {}

        def fake_call(command: list[str], env: dict[str, str]) -> int:
            seen.update(command=command, env=env)
            return 0

        monkeypatch.setattr(subprocess, "call", fake_call)
        result = runner.invoke(
            app, ["dashboard", "--port", "8123", "--outputs", str(tmp_path), "--headless"]
        )
        assert result.exit_code == 0, result.output
        command = seen["command"]
        assert command[1:4] == ["-m", "streamlit", "run"] and command[4].endswith(
            "dashboard/app.py"
        )
        assert command[command.index("--server.port") + 1] == "8123"
        assert command[command.index("--server.headless") + 1] == "true"
        assert seen["env"]["ABM_OUTPUTS"] == str(tmp_path.resolve())
        # สีหลักของ widget ใช้ฟ้าเดียวกับกราฟทั้งสองธีม (แดงในกราฟ = ลดลง)
        from abm.reporting.viz import DARK, LIGHT

        assert command[command.index("--theme.light.primaryColor") + 1] == LIGHT.blue
        assert command[command.index("--theme.dark.primaryColor") + 1] == DARK.blue

    def test_real_server_starts_answers_health_and_stops(self, tmp_path: Path) -> None:
        import socket
        import urllib.request

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        process = subprocess.Popen(
            [sys.executable, "-c", "from abm.cli import app; app()", "dashboard",
             "--port", str(port), "--headless", "--outputs", str(tmp_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip
        try:
            body = ""
            deadline = time.time() + 60
            while time.time() < deadline and process.poll() is None:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/_stcore/health", timeout=2
                    ) as r:
                        body = r.read().decode()
                        break
                except OSError:
                    time.sleep(0.5)
            assert body == "ok"
        finally:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=20)


class TestReadme:
    README = Path(__file__).resolve().parents[2] / "README.md"

    def test_every_abm_command_in_the_readme_exists(self) -> None:
        import re

        import typer.main

        commands = set(typer.main.get_command(app).commands)  # type: ignore[attr-defined]
        used = set(re.findall(r"uv run abm ([a-z]+)", self.README.read_text(encoding="utf-8")))
        assert used and used <= commands, used - commands

    def test_relative_links_and_referenced_config_files_exist(self) -> None:
        import re

        text = self.README.read_text(encoding="utf-8")
        root = self.README.parent
        for target in re.findall(r"\]\((?!http)([^)#]+)(?:#[^)]*)?\)", text):
            assert (root / target).exists(), target
        for config in re.findall(
            r"`?((?:configs|docs|src/abm|dashboard)/[\w/.\-]+\.(?:toml|md|py))`?", text
        ):
            if "<" not in config:
                assert (root / config).exists(), config


class TestScenarioPreview:
    def test_timeline_and_sector_map_follow_the_interventions_being_built(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        at.number_input(key="b-n").set_value(2).run()
        pick(at, 0, "government.income_tax_rate")
        at.number_input(key="b-0-value-government.income_tax_rate").set_value(0.12).run()
        pick(at, 1, "central_bank.policy_rate_annual")
        at.number_input(key="b-1-end").set_value(320).run()
        assert not at.exception
        (chart,) = [c for c in at.get("plotly_chart") if c.key == "b-timeline"]
        bars = json.loads(chart.proto.spec)["data"]
        assert len(bars) == 2
        assert [b["base"][0] for b in bars] == [4, 4]  # config ทดสอบ burn_in = 4
        assert bars[0]["text"][0].endswith("→ 0.12") and "temporary" in bars[1]["hovertemplate"]
        (svg,) = [m.value for m in at.markdown if m.value.startswith("<svg")]
        assert svg.count("1 parameter changed") == 2  # รัฐบาลและธนาคารกลาง


class TestPresetGallery:
    """ตัวอย่างสำเร็จรูป: กด "ใช้" เติมฟอร์ม (ไม่รันเอง) แล้วผู้ใช้แก้ค่าได้ก่อนกดรัน"""

    def test_gallery_lists_every_preset_in_its_group_tab_only_when_building_a_new_scenario(
        self, open_app
    ) -> None:  # noqa: ANN001
        from abm.builder.presets import GROUP_TITLES, PRESETS

        at = open_app()
        assert not at.exception
        assert {b.key for b in at.button if str(b.key).startswith("preset-")} == {
            f"preset-{p.slug}" for p in PRESETS
        }
        assert set(GROUP_TITLES.values()) <= {t.label for t in at.tabs}
        at.radio(key="mode").set_value("Use an existing scenario").run()
        assert not [b for b in at.button if str(b.key).startswith("preset-")]

    def test_clicking_a_preset_fills_the_form_without_starting_a_job(
        self, open_app, configs: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: ANN001
        started: list = []
        monkeypatch.setattr(jb, "start_job", lambda *a, **k: started.append(a) or configs / "x")
        at = open_app()
        at.button(key="preset-tax_cut_benefit_up").click().run()
        assert not at.exception and not at.error
        assert at.text_input(key="b-name").value == "tax_cut_benefit_up"
        assert at.number_input(key="b-n").value == 2
        assert [at.selectbox(key=f"b-{i}-param").value for i in range(2)] == [
            "government.income_tax_rate",
            "government.benefit_replacement_rate",
        ]
        assert at.number_input(key="b-0-value-government.income_tax_rate").value == 0.15
        assert at.number_input(key="b-1-value-government.benefit_replacement_rate").value == 0.5
        assert at.number_input(key="b-0-start").value == 4  # config ทดสอบ burn_in = 4
        assert at.number_input(key="b-horizon").value == 100
        assert at.text_input(key="b-desc").value  # คำถามนโยบายเป็นคำอธิบาย
        assert started == [] and not list((configs / "scenarios").glob("*.toml"))

    def test_the_filled_form_runs_and_saves_exactly_the_preset(
        self, open_app, configs: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: ANN001
        from abm.builder.presets import preset_by_slug

        monkeypatch.setattr(jb, "start_job", lambda *a, **k: configs / "fake")
        at = open_app()
        at.button(key="preset-tax_cut_deficit_cap").click().run()
        at.button(key="run").click().run()
        assert not at.exception
        saved = load_config(configs / "scenarios" / "tax_cut_deficit_cap.toml")
        expected = preset_by_slug("tax_cut_deficit_cap").changes
        assert [(i.parameter, i.value, i.end) for i in saved.interventions] == [
            (c.parameter, c.value, None) for c in expected
        ]

    def test_a_temporary_preset_fills_the_end_quarter(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        at.button(key="preset-tax_cut_temporary").click().run()
        assert at.number_input(key="b-0-start").value == 4
        assert at.number_input(key="b-0-end").value == 8
        assert not at.exception and not at.error

    def test_a_preset_replaces_what_was_typed_before(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        at.number_input(key="b-n").set_value(3).run()
        at.button(key="preset-tax_cut_15").click().run()
        assert at.number_input(key="b-n").value == 1
        assert at.selectbox(key="b-0-param").value == "government.income_tax_rate"
        assert not [b for b in at.selectbox if b.key == "b-1-param"]

    def test_the_values_can_still_be_edited_after_loading_a_preset(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        at.button(key="preset-tax_cut_15").click().run()
        at.number_input(key="b-0-value-government.income_tax_rate").set_value(0.1).run()
        assert at.number_input(key="b-0-value-government.income_tax_rate").value == 0.1
        assert not at.exception and not at.error

    def test_loading_the_same_preset_again_after_saving_does_not_overwrite_the_file(
        self, open_app, configs: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: ANN001
        monkeypatch.setattr(jb, "start_job", lambda *a, **k: configs / "fake")
        at = open_app()
        at.button(key="preset-tax_cut_15").click().run()
        at.button(key="run").click().run()
        first = (configs / "scenarios" / "tax_cut_15.toml").read_text()
        at.button(key="preset-tax_cut_15").click().run()
        assert at.text_input(key="b-name").value == "tax_cut_15-2"
        assert (configs / "scenarios" / "tax_cut_15.toml").read_text() == first

    def test_a_monetary_preset_shows_the_credit_channel_warning_and_a_fiscal_one_does_not(
        self, open_app
    ) -> None:  # noqa: ANN001
        at = open_app()
        at.button(key="preset-tax_cut_15").click().run()
        assert not [w for w in at.warning if "central_bank" in w.value]
        at.button(key="preset-rate_hike_5").click().run()
        assert [w for w in at.warning if "central_bank.policy_rate_annual" in w.value]


class TestReadableForm:
    """ฟอร์มที่อ่านเข้าใจ: ขั้นตอน ①②③, เลือกหมวดก่อนแล้วค่อยเลือกค่า, ชื่อและคำอธิบายภาษาคน"""

    def test_the_page_walks_through_three_numbered_steps(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        steps = [m.value for m in at.markdown if 'class="step"' in m.value]
        assert len(steps) == 3
        for title in ("Choose a starting policy", "Adjust the policy", "Run the simulation"):
            assert any(title in s for s in steps)
        assert at.button(key="run").label == "▶ Run the simulation"

    def test_the_form_starts_on_a_policy_lever_not_on_an_obscure_model_detail(
        self, open_app
    ) -> None:  # noqa: ANN001
        at = open_app()
        assert at.selectbox(key="b-0-sec").value == "government"
        assert at.selectbox(key="b-0-param").value == "government.income_tax_rate"
        assert at.selectbox(key="b-0-param").options[0] == "Income tax rate"

    def test_the_options_are_thai_names_of_only_the_chosen_category(self, open_app) -> None:  # noqa: ANN001
        from abm.reporting.glossary import parameter_label

        at = open_app()
        options = at.selectbox(key="b-0-param").options
        assert all("." not in o for o in options)  # ไม่มีชื่อดิบ section.field
        assert parameter_label("government.benefit_replacement_rate") in options
        assert parameter_label("firms.dividend_payout") not in options

    def test_changing_the_category_shows_that_categorys_parameters_from_the_first_one(
        self, open_app
    ) -> None:  # noqa: ANN001
        at = open_app()
        at.selectbox(key="b-0-sec").select("central_bank").run()
        assert not at.exception
        assert at.selectbox(key="b-0-param").value == "central_bank.policy_rate_annual"
        at.selectbox(key="b-0-sec").select("firms").run()
        assert at.selectbox(key="b-0-param").value == "firms.dividend_payout"

    def test_the_explanation_and_the_current_value_as_a_percentage_are_shown(
        self, open_app
    ) -> None:  # noqa: ANN001
        from abm.reporting.glossary import parameter_help

        at = open_app()
        text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        assert parameter_help("government.income_tax_rate") in text
        assert any("Current value" in c.value and "20%" in c.value for c in at.caption)

    def test_the_new_value_is_compared_with_the_old_in_words(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        at.number_input(key="b-0-value-government.income_tax_rate").set_value(0.15).run()
        assert any(
            "= 15%" in c.value and "lower than before by 25.0%" in c.value for c in at.caption
        )
        at.number_input(key="b-0-value-government.income_tax_rate").set_value(0.25).run()
        assert any("higher than before by 25.0%" in c.value for c in at.caption)

    def test_the_number_of_changes_is_visible_without_opening_the_advanced_box(
        self, open_app
    ) -> None:  # noqa: ANN001
        at = open_app()
        assert at.number_input(key="b-n").label == "How many parameters to change at once"
        at.number_input(key="b-n").set_value(2).run()
        blocks = [m.value for m in at.markdown if m.value.startswith("**Parameter ")]
        assert blocks == ["**Parameter 1**", "**Parameter 2**"]

    def test_a_preset_selects_the_matching_category_so_the_form_stays_consistent(
        self, open_app
    ) -> None:  # noqa: ANN001
        at = open_app()
        at.button(key="preset-rate_hike_5").click().run()
        assert not at.exception
        assert at.selectbox(key="b-0-sec").value == "central_bank"
        assert at.selectbox(key="b-0-param").value == "central_bank.policy_rate_annual"
        assert at.selectbox(key="b-0-param").options[0] == "Policy interest rate (per year)"

    def test_the_field_labels_are_words_not_symbols(self, open_app) -> None:  # noqa: ANN001
        at = open_app()
        labels = {w.key: w.label for w in at.number_input}
        assert labels["b-0-start"] == "Start at quarter"
        assert labels["b-0-end"] == "Until quarter"
        assert labels["r-runs"] == "Number of simulation runs"
