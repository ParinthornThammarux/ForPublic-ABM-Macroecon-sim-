"""experiments/viz.py: กราฟของ dashboard (Plan.md §7.9)"""

import numpy as np
import pandas as pd
import pytest

from abm.experiments.compare import Comparison, Multiplier
from abm.experiments.report import window_table
from abm.reporting import viz

T0 = 10


def comparison(metric: str = "gdp_real", mode: str = "percent", n: int = 30) -> Comparison:
    t = np.arange(n)
    mean = np.where(t < T0, 0.0, 0.5 * (t - T0))  # เส้นขึ้นตรงหลัง t₀
    return Comparison(metric, mode, T0, 20, mean, np.ones(n), mean - 0.4, mean + 0.4, 0.0)  # type: ignore[arg-type]


def luminance(hex_color: str) -> float:
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class TestPalette:
    @pytest.mark.parametrize(("theme", "surface"), [("light", "#ffffff"), ("dark", "#0e1117")])
    def test_series_and_text_colors_are_legible_on_the_surface_of_each_theme(
        self, theme: str, surface: str
    ) -> None:
        pal = viz.palette(theme)
        for color in (pal.blue, pal.red, pal.gray):
            assert contrast(color, surface) >= 3.0, (theme, color)
        assert contrast(pal.text, surface) >= 7.0 and contrast(pal.muted, surface) >= 4.5

    def test_direction_is_never_carried_by_color_alone(self) -> None:
        # blue/red ผ่าน validate_palette.js (CVD ΔE ≥ 20) แต่ทิศทางต้องอ่านได้โดยไม่ใช้สี: ข้อความมีเครื่องหมาย
        table = window_table({"gdp_real": comparison()}, [(0, 4), (4, 20)])
        heat = viz.effect_heatmap(table, {"gdp_real": comparison()}, viz.LIGHT).data[0]
        assert all(cell.lstrip()[0] in "+-−" for row in heat.text for cell in row)

    def test_gini_rows_show_the_level_of_the_scenario_not_the_difference(self) -> None:
        gini = comparison("income_gini", "diff")  # Δ = 0.5 (t − t₀) ต่อไตรมาส: ค่าดิบ ไม่ใช่ระดับ
        table = window_table({"income_gini": gini}, [(0, 4)])
        baseline = np.full(30, 0.3051)
        scenario = baseline - 0.004  # ระดับ Gini ของ scenario ต่ำกว่าฐาน 0.004
        heat = viz.effect_heatmap(
            table, {"income_gini": gini}, viz.LIGHT, levels={"income_gini": (baseline, scenario)}
        ).data[0]
        assert heat.text[0][0].strip() == "0.3011"  # ระดับของ scenario 4 ทศนิยม ไม่ใช่ผลต่าง
        assert "baseline 0.3051" in heat.customdata[0][0] and "difference" in heat.customdata[0][0]
        without = viz.effect_heatmap(table, {"income_gini": gini}, viz.LIGHT).data[0]
        assert without.text[0][0].lstrip()[0] in "+-−"  # ไม่ส่งระดับมา = ผลต่างเหมือนเดิม

    def test_unknown_theme_falls_back_to_light(self) -> None:
        assert viz.palette(None) is viz.LIGHT and viz.palette("dark") is viz.DARK


class TestScaling:
    def test_rates_are_shown_in_percentage_points_and_levels_in_percent(self) -> None:
        assert viz.display_scale("gdp_real", "percent") == (1.0, "%")
        assert viz.display_scale("unemployment_rate", "diff") == (100.0, " pp")
        assert viz.display_scale("income_gini", "diff") == (1.0, "")
        assert viz.format_effect(-0.0041, "income_gini", "diff") == "-0.0041"
        assert viz.display_scale("bank_capital_ratio_min", "diff") == (100.0, " pp")
        assert viz.format_effect(-0.0306, "unemployment_rate", "diff") == "-3.06 pp"
        assert viz.format_effect(3.38, "gdp_real", "percent") == "+3.38%"

    def test_label_has_the_reliability_icon_and_unknown_metrics_keep_their_name(self) -> None:
        assert viz.tagged_label("gdp_real") == "🟢 Real GDP"
        assert viz.tagged_label("loans_to_gdp").startswith("🔴")
        assert viz.tagged_label("income_gini").startswith("🟡")
        assert viz.metric_label("wage_mean") == "wage_mean"


class TestImpulse:
    def test_mean_line_is_the_comparison_scaled_and_starts_a_few_quarters_before_t0(self) -> None:
        c = comparison("unemployment_rate", "diff")
        fig = viz.impulse_figure(c, "u", viz.LIGHT, pre=4)
        line = fig.data[2]
        assert list(line.x)[0] == -4 and list(line.x)[-1] == 19
        assert np.allclose(line.y, c.mean[T0 - 4 :] * 100)
        lower, upper = fig.data[1].y, fig.data[0].y
        assert np.all(np.asarray(upper) > np.asarray(lower))
        assert fig.data[2].line.color == viz.LIGHT.blue and fig.data[2].line.width == 2

    def test_t0_marker_and_zero_line_are_drawn_and_the_title_carries_the_unit(self) -> None:
        fig = viz.impulse_figure(comparison(), "GDP", viz.DARK)
        assert any(s.x0 == 0 for s in fig.layout.shapes) and any(
            s.y0 == 0 for s in fig.layout.shapes
        )
        assert fig.layout.title.text == "GDP  (%)"
        assert fig.data[2].line.color == viz.DARK.blue
        assert fig.layout.showlegend is False and fig.layout.paper_bgcolor == "rgba(0,0,0,0)"


class TestPaths:
    def test_baseline_is_gray_and_scenario_blue_with_their_cross_seed_means(self) -> None:
        rng = np.random.default_rng(0)
        base = rng.normal(100, 1, (12, 30))
        scen = base + np.where(np.arange(30) >= T0, 5.0, 0.0)
        fig = viz.paths_figure(base, scen, T0, "GDP", viz.LIGHT)
        named = {t.name: t for t in fig.data if t.name}
        assert set(named) == {"baseline", "scenario"}
        assert np.allclose(named["baseline"].y, base.mean(axis=0))
        assert named["baseline"].line.color == viz.LIGHT.gray
        assert named["scenario"].line.color == viz.LIGHT.blue
        assert np.allclose(
            named["scenario"].y - named["baseline"].y, np.where(np.arange(30) >= T0, 5.0, 0.0)
        )
        assert list(named["scenario"].x)[0] == -T0
        assert fig.layout.showlegend is True  # สองเส้น: มี legend


class TestMultiplier:
    def test_curve_and_band_follow_the_multiplier(self) -> None:
        h = np.arange(1, 6, dtype=float)
        m = Multiplier("gdp_real", "government_deficit", h, h / 2, h / 2 - 0.1, h / 2 + 0.1)
        fig = viz.multiplier_figure(m, viz.LIGHT)
        assert np.allclose(fig.data[2].y, h / 2) and "gdp_real" in fig.layout.title.text


class TestEffectHeatmap:
    def table_and_comparisons(self) -> tuple[pd.DataFrame, dict[str, Comparison]]:
        up, down = comparison("gdp_real"), comparison("real_wage")
        down = Comparison(
            "real_wage", "percent", T0, 20, -down.mean, down.sd, -down.upper, -down.lower, 0.0
        )
        flat = Comparison(
            "income_gini",
            "diff",
            T0,
            20,
            np.zeros(30),
            np.ones(30),
            np.full(30, -1.0),
            np.full(30, 1.0),
            0.0,
        )
        comparisons = {"gdp_real": up, "real_wage": down, "income_gini": flat}
        return window_table(comparisons, [(0, 4), (4, 20)]), comparisons

    def test_color_encodes_sign_and_significance_and_text_shows_the_value(self) -> None:
        table, comparisons = self.table_and_comparisons()
        fig = viz.effect_heatmap(table, comparisons, viz.LIGHT)
        heat = fig.data[0]
        rows = {y: i for i, y in enumerate(heat.y)}
        z = np.asarray(heat.z)
        assert z[rows["🟢 Real GDP"], 1] == 1.0  # เพิ่มและมีนัยสำคัญ
        assert z[rows["🟢 Real wage"], 1] == -1.0  # ลดและมีนัยสำคัญ
        assert z[rows["🟡 Income inequality (Gini)"]].tolist() == [0.0, 0.0]  # ไม่มีผล
        assert heat.text[rows["🟢 Real GDP"]][1].endswith("✱")
        assert not heat.text[rows["🟡 Income inequality (Gini)"]][1].endswith("✱")
        assert list(heat.x) == ["Q0–3", "Q4–19"]

    def test_a_nonsignificant_effect_is_pale_not_absent(self) -> None:
        table, comparisons = self.table_and_comparisons()
        weak = comparison("gdp_real")
        wide = Comparison(
            "gdp_real", "percent", T0, 20, weak.mean, weak.sd, weak.mean - 99, weak.mean + 99, 0.0
        )
        comparisons["gdp_real"] = wide
        table = window_table(comparisons, [(0, 4), (4, 20)])
        z = np.asarray(viz.effect_heatmap(table, comparisons, viz.LIGHT).data[0].z)
        assert z[0, 1] == pytest.approx(0.35)


class TestRobustnessMatrix:
    HEAD = {"scenario": "s", "kind": "parameter", "status": "ok", "collapsed": False,
            "baseline_unemployment": 0.06, "message": "", "mode": "percent"}  # fmt: skip

    def row(self, variant: str, mean: float, lo: float, hi: float, **extra: object) -> dict:
        return {**self.HEAD, "variant": variant, "metric": "gdp_real", "window": "Q0–3",
                "mean": mean, "lower": lo, "upper": hi, **extra}  # fmt: skip

    def test_cells_are_colored_by_status_against_the_base_case(self) -> None:
        table = pd.DataFrame(
            [
                self.row("base", 1.0, 0.5, 1.5),
                self.row("confirmed", 2.0, 1.0, 3.0),
                self.row("weak", 0.3, -0.2, 0.8),
                self.row("unclear", -0.3, -0.9, 0.2),
                self.row("reversed", -1.0, -1.5, -0.5),
            ]
        )
        fig = viz.robustness_matrix(table, "s", viz.LIGHT)
        assert fig is not None
        heat = fig.data[0]
        assert list(heat.y) == ["confirmed", "weak", "unclear", "reversed"]
        assert np.asarray(heat.z).ravel().tolist() == [1.0, 0.4, -0.4, -1.0]
        assert "reversed" in heat.customdata[3][0]

    def test_collapsed_unreliable_and_not_significant_columns_are_left_out(self) -> None:
        table = pd.DataFrame(
            [
                self.row("base", 1.0, 0.5, 1.5),
                self.row("ok", 2.0, 1.0, 3.0),
                self.row("collapsed", -2.0, -3.0, -1.0, collapsed=True),
                self.row("base", 1.0, 0.5, 1.5, metric="loans_to_gdp"),
                self.row("ok", 2.0, 1.0, 3.0, metric="loans_to_gdp"),
                self.row("base", 0.1, -0.5, 0.7, metric="real_wage"),
                self.row("ok", 0.1, -0.5, 0.7, metric="real_wage"),
            ]
        )
        heat = viz.robustness_matrix(table, "s", viz.LIGHT).data[0]  # type: ignore[union-attr]
        assert list(heat.y) == ["ok"] and list(heat.x) == ["Real GDP · Q0–3"]
        with_unreliable = viz.robustness_matrix(table, "s", viz.LIGHT, reliable_only=False)
        assert len(with_unreliable.data[0].x) == 2  # type: ignore[union-attr]

    def test_nothing_to_show_returns_none(self) -> None:
        only_base = pd.DataFrame([self.row("base", 1.0, 0.5, 1.5)])
        assert viz.robustness_matrix(only_base, "s", viz.LIGHT) is None
        assert viz.robustness_matrix(only_base, "other", viz.LIGHT) is None


class TestWindowEffect:
    def test_effect_is_significant_only_when_the_band_excludes_zero_throughout_the_window(
        self,
    ) -> None:
        c = comparison()  # หลัง t₀ เส้น 0.5·k ± 0.4 : ไตรมาสที่ 0 คร่อม 0 ไตรมาสถัด ๆ ไปไม่คร่อม
        assert not viz.window_effect(c, (0, 4)).significant
        late = viz.window_effect(c, (2, 10))
        assert late.significant and late.direction == "up"
        assert late.mean == pytest.approx(c.mean[T0 + 2 : T0 + 10].mean())
        assert late.half_width == pytest.approx(0.4)

    def test_negative_significant_effect_points_down_and_flat_otherwise(self) -> None:
        c = comparison()
        down = Comparison(
            c.metric,
            c.mode,
            T0,
            20,
            -c.mean,
            c.sd,
            -c.upper,
            -c.lower,
            0.0,  # type: ignore[arg-type]
        )
        assert viz.window_effect(down, (2, 10)).direction == "down"
        assert viz.window_effect(c, (0, 4)).direction == "flat"


class TestSparkline:
    def test_line_stops_after_the_summary_horizon_and_uses_theme_colors(self) -> None:
        svg = viz.sparkline_svg(comparison(n=200), (0, 8), viz.LIGHT, pre=4, post=20)
        points = svg.split('<polyline points="')[1].split('"')[0].split()
        assert len(points) == 4 + 20  # pre + post ไตรมาส ไม่ใช่ทั้ง run
        assert viz.LIGHT.blue in svg and viz.LIGHT.blue_wash in svg and "<svg" in svg

    def test_window_wider_than_post_is_still_covered(self) -> None:
        svg = viz.sparkline_svg(comparison(n=200), (12, 40), viz.LIGHT, pre=0, post=5)
        assert len(svg.split('<polyline points="')[1].split('"')[0].split()) == 40

    def test_all_zero_effect_draws_a_flat_line_without_dividing_by_zero(self) -> None:
        n = 30
        zero = np.zeros(n)
        c = Comparison("gdp_real", "percent", T0, 20, zero, zero, zero, zero, 0.0)  # type: ignore[arg-type]
        svg = viz.sparkline_svg(c, (0, 8), viz.DARK)
        assert "nan" not in svg and "inf" not in svg


class TestPlainSummary:
    def test_significant_effects_are_listed_strongest_first_and_the_rest_are_quiet(self) -> None:
        strong = comparison("gdp_real")  # ผลชัดมาก (ค่า/ครึ่ง CI สูง)
        flat = np.zeros(30)
        weak = Comparison(  # แถบ CI คร่อม 0 ทุกไตรมาส: ไม่มีนัยสำคัญ
            "consumption_real",
            "percent",
            T0,
            20,
            flat,
            np.ones(30),
            flat - 0.4,
            flat + 0.4,
            0.0,  # type: ignore[arg-type]
        )
        found, quiet = viz.plain_summary(
            {"gdp_real": strong, "consumption_real": weak},
            (2, 10),
            ("gdp_real", "consumption_real", "not_in_result"),
        )
        assert len(found) == 1 and found[0].endswith(
            viz.describe_effect(viz.window_effect(strong, (2, 10)).mean, "gdp_real", "percent")
        )
        assert "up" in found[0]  # เป็นคำ ไม่ใช่เครื่องหมาย +/−
        assert viz.tagged_label("gdp_real") in found[0]
        assert quiet == [viz.tagged_label("consumption_real")]  # metric ที่ไม่มีในผลถูกข้าม


class TestInterventionTimeline:
    def rows(self) -> list[viz.TimelineRow]:
        return [
            viz.TimelineRow("government.income_tax_rate", 0.2, 0.15, 300),
            viz.TimelineRow("central_bank.policy_rate_annual", 0.03, 0.05, 308, 320),
            viz.TimelineRow("government.fiscal_rule", "none", "deficit_cap", 300),
        ]

    def test_each_intervention_is_a_bar_from_start_to_end_or_to_the_end_of_the_run(self) -> None:
        fig = viz.intervention_timeline(self.rows(), 400, viz.LIGHT)
        bars = list(fig.data)
        assert [b.base[0] for b in bars] == [300, 308, 300]
        assert [b.x[0] for b in bars] == [100, 12, 100]  # ถาวร = ถึง t_end, ชั่วคราว = end − start
        assert [b.text[0] for b in bars] == ["0.2 → 0.15", "0.03 → 0.05", "none → deficit_cap"]

    def test_same_parameter_twice_is_two_rows_and_hover_says_whether_it_is_temporary(self) -> None:
        rows = [*self.rows(), viz.TimelineRow("government.income_tax_rate", 0.15, 0.1, 340)]
        fig = viz.intervention_timeline(rows, 400, viz.DARK)
        assert len(fig.data) == 4 and list(fig.layout.yaxis.tickvals) == [0, 1, 2, 3]
        assert "temporary, until quarter 320" in fig.data[1].hovertemplate
        assert "permanent" in fig.data[0].hovertemplate

    def test_white_text_on_the_bar_is_legible_in_both_themes(self) -> None:
        for pal in (viz.LIGHT, viz.DARK):
            assert contrast("#ffffff", pal.blue) >= 3.0


class TestSectorMap:
    def test_touched_sectors_are_highlighted_with_their_parameter_count(self) -> None:
        svg = viz.sector_map_svg({"government": 2, "central_bank": 1}, viz.LIGHT)
        assert "2 parameters changed" in svg and "1 parameter changed" in svg
        assert svg.count(viz.LIGHT.blue_wash) == 2  # เฉพาะ 2 ภาคที่ถูกแตะ
        assert svg.count(viz.LIGHT.gray_wash) == 3

    def test_nothing_touched_has_no_highlight_and_every_sector_is_named(self) -> None:
        svg = viz.sector_map_svg({}, viz.DARK)
        assert viz.DARK.blue_wash not in svg and "changed" not in svg
        for name in ("Households", "Firms", "Banks", "Government", "Central bank"):
            assert name in svg

    def test_markup_has_no_blank_lines_that_would_break_markdown_embedding(self) -> None:
        svg = viz.sector_map_svg({"firms": 1}, viz.LIGHT)
        assert "\n" not in svg and svg.startswith("<svg") and svg.endswith("</svg>")


class TestDescribeEffect:
    def test_percent_and_rate_effects_are_worded_with_direction_and_unit(self) -> None:
        assert viz.describe_effect(4.52, "gdp_real", "percent") == "up 4.52%"
        assert viz.describe_effect(-0.0455, "unemployment_rate", "diff") == (
            "down 4.55 percentage points"
        )

    def test_an_effect_that_rounds_to_zero_is_described_as_unchanged(self) -> None:
        assert viz.describe_effect(0.0, "gdp_real", "percent") == "no change"
        assert viz.describe_effect(0.00001, "unemployment_rate", "diff") == "no change"
