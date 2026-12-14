"""experiments/viz_motion.py: เครือข่ายกระแสเงิน, phase portrait และ tornado (Plan.md §7.9)"""

import numpy as np
import pandas as pd
import pytest

from abm.accounting.flows import FlowType, Sector
from abm.experiments.runner import Ensemble
from abm.observers.flow_matrix import PAIRS, flow_column, net_lending_column
from abm.reporting import viz
from abm.reporting import viz_motion as vm

T0, N, SEEDS = 20, 50, 4
PAL = viz.LIGHT


def make_ensemble(effect: float = 0.0, row: bool = False, seed: int = 0) -> Ensemble:
    """ensemble สังเคราะห์: GDP โต 1%/ไตรมาส ค่าจ้าง = 50% และบริโภค = 60% ของ GDP
    `effect` เพิ่มบริโภคเป็นสัดส่วนของ GDP หลัง t₀ (บริโภคมากขึ้น = ทุก seed เหมือนกัน)"""
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    gdp = 100.0 * 1.01**t * (1 + 0.01 * rng.standard_normal((SEEDS, N)))
    after = (t >= T0).astype(float)
    columns = {"gdp_nominal": gdp, "gdp_real": gdp, "unemployment_rate": 0.06 + 0 * gdp}
    columns["inflation_yoy"] = 0.02 + 0.001 * np.cumsum(after) + 0 * gdp
    columns["vacancy_rate"] = 0.03 + 0 * gdp
    for flow, payer, receiver in PAIRS:
        share = 0.0
        if (payer, receiver) == (Sector.FIRM, Sector.HOUSEHOLD) and flow is FlowType.WAGES:
            share = 0.5
        if flow is FlowType.CONSUMPTION:
            share = 0.6 + effect * after
        if Sector.REST_OF_WORLD in (payer, receiver):
            share = 0.05 if row else 0.0
        columns[flow_column(flow, payer, receiver)] = share * gdp
    for sector in Sector:
        columns[net_lending_column(sector)] = 0.0 * gdp
    names = tuple(columns)
    values = np.stack([columns[n] for n in names], axis=2)
    return Ensemble(tuple(range(SEEDS)), names, values, "", ())


@pytest.fixture(scope="module")
def pair() -> tuple[Ensemble, Ensemble]:
    return make_ensemble(), make_ensemble(effect=0.1)


class TestFlowNetwork:
    def test_old_results_without_flow_columns_are_detected(self) -> None:
        full = make_ensemble()
        keep = [i for i, c in enumerate(full.columns) if not c.startswith("flow_")]
        old = Ensemble(
            full.seeds, tuple(full.columns[i] for i in keep), full.values[:, :, keep], "", ()
        )
        assert vm.has_flow_data(full) and not vm.has_flow_data(old)

    def test_flows_are_scaled_by_gdp_so_nominal_growth_does_not_inflate_later_quarters(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        data = vm.flow_data(*pair, t0=T0, smoothing=1)
        e = data.edges.index((Sector.HOUSEHOLD, Sector.FIRM))
        np.testing.assert_allclose(data.base[:T0, e], 0.6)
        np.testing.assert_allclose(data.scen[T0:, e], 0.7)

    def test_edges_with_no_money_are_dropped_and_the_firm_to_firm_investment_has_no_edge(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        data = vm.flow_data(*pair, t0=T0)
        assert (Sector.FIRM, Sector.FIRM) not in data.edges
        assert all(Sector.REST_OF_WORLD not in edge for edge in data.edges)
        opened = vm.flow_data(make_ensemble(row=True), make_ensemble(row=True), t0=T0)
        assert any(Sector.REST_OF_WORLD in edge for edge in opened.edges)

    def test_difference_view_is_zero_before_the_policy_and_blue_when_a_flow_grows(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        fig = vm.flow_network_figure(vm.flow_data(*pair, t0=T0), "difference", PAL, start=-4)
        first = fig.data[0]
        assert first.line.width == 0.0  # ก่อน t₀ ไม่มีผลต่าง
        late = [f for f in fig.frames if f.name == "10"][0]
        widths = {i: d.line.width for i, d in zip(late.traces, late.data, strict=False)}
        grown = [i for i, w in widths.items() if w and w > 0]
        assert len(grown) == 1  # มีแต่บริโภค (ครัวเรือน → บริษัท) ที่เปลี่ยน
        assert late.data[grown[0]].line.color == PAL.blue

    def test_line_width_uses_one_scale_for_every_frame_of_a_level_view(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        data = vm.flow_data(*pair, t0=T0, smoothing=1)
        fig = vm.flow_network_figure(data, "scenario", PAL, first=-8, last=20)
        widths = [d.line.width for f in fig.frames for d in f.data[:-1] if d.line.width is not None]
        assert max(widths) == pytest.approx(vm._MAX_WIDTH)  # flow ใหญ่สุดของช่วงที่แสดง
        assert all(w == 0 or w >= 1.4 for w in widths)

    def test_financial_edges_are_dashed_and_hover_warns_that_they_are_unreliable(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        data = vm.flow_data(*pair, t0=T0)
        fig = vm.flow_network_figure(data, "scenario", PAL)
        for edge, trace in zip(data.edges, fig.data[:-1], strict=True):
            financial = bool({Sector.BANK, Sector.CENTRAL_BANK} & set(edge))
            assert (trace.line.dash == "dot") is financial
            assert ("unreliable" in trace.hovertext[0]) is financial

    def test_every_frame_updates_all_traces_and_the_slider_points_at_each_frame(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        data = vm.flow_data(*pair, t0=T0)
        fig = vm.flow_network_figure(data, "baseline", PAL, first=-8, last=24, step=4)
        assert [f.name for f in fig.frames] == [str(q) for q in range(-8, 25, 4)]
        assert all(len(f.traces) == len(fig.data) for f in fig.frames)
        steps = fig.layout.sliders[0].steps
        assert [s.args[0][0] for s in steps] == [f.name for f in fig.frames]

    def test_unknown_view_is_rejected(self, pair: tuple[Ensemble, Ensemble]) -> None:
        with pytest.raises(ValueError, match="view"):
            vm.flow_network_figure(vm.flow_data(*pair, t0=T0), "levels", PAL)


class TestPhasePortrait:
    def test_path_is_cumulative_and_the_axes_cover_the_whole_path(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        fig = vm.phase_figure(*pair, T0, "unemployment_rate", "inflation_yoy", PAL, last=24)
        lengths = [len(f.data[0].x) for f in fig.frames]
        assert lengths == sorted(lengths) and lengths[0] < lengths[-1]
        scenario = fig.frames[-1].data[1]
        lo, hi = fig.layout.yaxis.range
        assert lo < min(scenario.y) and hi > max(scenario.y)

    def test_scenario_trail_starts_at_the_policy_quarter_and_matches_baseline_there(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        fig = vm.phase_figure(
            *pair, T0, "unemployment_rate", "inflation_yoy", PAL, animate=False, last=24
        )
        baseline, scenario = fig.data[0], fig.data[1]
        assert scenario.customdata[0] == 0 and baseline.customdata[0] == -16
        base_at_t0 = baseline.y[list(baseline.customdata).index(0)]
        assert scenario.y[0] == pytest.approx(base_at_t0)  # CRN: ก่อน t₀ เหมือนกัน

    def test_growth_is_derived_from_real_gdp_and_empty_for_the_first_year(self) -> None:
        series = vm.phase_series(make_ensemble(), "gdp_real_growth_yoy")
        assert np.isnan(series[:, :4]).all()
        assert np.nanmean(series[:, 4:]) == pytest.approx(1.01**4 - 1, rel=0.05)

    def test_missing_first_year_of_a_yoy_metric_does_not_blank_the_rest_of_the_path(
        self, pair: tuple[Ensemble, Ensemble]
    ) -> None:
        """run สั้นที่หน้าต่างเริ่มที่ไตรมาส 0: NaN ของ y/y ปีแรกต้องไม่ลามไปทั้งเส้น"""
        smoothed = vm._trailing_mean(np.array([np.nan, np.nan, 1.0, 3.0, 5.0]), 2)
        np.testing.assert_allclose(smoothed, [np.nan, np.nan, 1.0, 2.0, 4.0])
        ensemble = make_ensemble()
        values = vm.phase_series(ensemble, "gdp_real_growth_yoy")
        path = vm._phase_path(values, 0, N - 1, 4, 100.0)
        assert np.isnan(path[:4]).all() and np.isfinite(path[4:]).all()
        fig = vm.phase_figure(*pair, 6, "unemployment_rate", "gdp_real_growth_yoy", PAL)
        assert len(fig.frames) > 0

    def test_window_with_no_data_is_rejected(self, pair: tuple[Ensemble, Ensemble]) -> None:
        with pytest.raises(ValueError, match="ช่วงที่ขอไม่มีข้อมูล"):
            vm.phase_figure(*pair, N + 10, "unemployment_rate", "inflation_yoy", PAL, first=0)

    def test_every_catalogued_plane_uses_columns_the_model_records(self) -> None:
        ensemble = make_ensemble()
        for x, y in vm.PHASE_PLANES.values():
            assert vm.phase_series(ensemble, x).shape == vm.phase_series(ensemble, y).shape


class TestTornado:
    MORRIS = pd.DataFrame(
        {
            "parameter": ["firms.dividend_payout", "banks.loan_term", "firms.inventory_target"],
            "output": ["mean:unemployment_rate"] * 3,
            "mu": [0.4, -0.9, 0.0],
            "mu_star": [0.5, 0.9, 0.1],
            "mu_star_conf": [0.1, 0.2, 0.05],
        }
    )

    def test_parameters_are_sorted_by_influence_and_direction_is_marked_without_color(self) -> None:
        fig = vm.tornado_figure(self.MORRIS, "mean:unemployment_rate", PAL)
        assert fig is not None
        bar = fig.data[0]
        assert list(bar.x) == [0.9, 0.5, 0.1]
        assert "↓ 0.9" in bar.y[0] and "↑ 0.5" in bar.y[1]  # ทิศอ่านได้จากป้าย ไม่ใช้สีอย่างเดียว
        assert bar.marker.color[0] == PAL.red and bar.marker.color[1] == PAL.blue

    def test_unknown_output_or_table_gives_no_figure(self) -> None:
        assert vm.tornado_figure(self.MORRIS, "mean:gdp_real", PAL) is None
        assert vm.tornado_figure(pd.DataFrame({"a": [1]}), "x", PAL) is None
        assert vm.sensitivity_kind(self.MORRIS) == "morris"

    def test_sobol_shows_total_effect_with_first_order_markers(self) -> None:
        sobol = pd.DataFrame(
            {
                "parameter": ["a", "b"],
                "output": ["mean:gdp_real"] * 2,
                "S1": [0.2, 0.1],
                "S1_conf": [0.0, 0.0],
                "ST": [0.3, 0.6],
                "ST_conf": [0.05, 0.05],
            }
        )
        fig = vm.tornado_figure(sobol, "mean:gdp_real", PAL)
        assert fig is not None and list(fig.data[0].x) == [0.6, 0.3]
        assert list(fig.data[1].x) == [0.1, 0.2]

    def test_output_labels_are_readable(self) -> None:
        assert vm.output_label("mean:unemployment_rate").startswith("Mean of")
        assert vm.output_label("moment:sigma_y") == "moment sigma_y"
        assert vm.output_label("something_else") == "something_else"
