"""experiments/glossary.py: ข้อความภาษาคนของ dashboard (Plan.md §7.8)"""

from pathlib import Path

import pytest

from abm.builder.presets import PRESETS
from abm.builder.scenarios import SECTION_ORDER, parameter_catalog
from abm.config import load_config
from abm.experiments.report import OPEN_ECONOMY_METRICS, STANDARD_METRICS
from abm.reporting import glossary as g

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CLOSED_CATALOG = parameter_catalog(load_config(CONFIGS / "calibrated.toml"))
# เศรษฐกิจเปิดมี parameter เพิ่มของ open_economy (เศรษฐกิจปิดไม่เสนอให้แก้: scenarios.parameter_catalog)
_OPEN = load_config(CONFIGS / "variants" / "calibrated_open.toml")
_WITH_HOUSEHOLD_CREDIT = _OPEN.model_copy(
    update={"household_credit": _OPEN.household_credit.model_copy(update={"enabled": True})}
)
# เปิด RoW และสินเชื่อครัวเรือนพร้อมกันจึงเห็น parameter ครบทุก section ที่แก้กลาง run ได้
CATALOG = parameter_catalog(_WITH_HOUSEHOLD_CREDIT)


class TestEveryParameterIsExplained:
    def test_every_parameter_the_form_offers_has_a_label_and_an_explanation(self) -> None:
        missing = [p.path for p in CATALOG if p.path not in g.PARAMETER_TEXT]
        assert not missing, f"เพิ่มข้อความภาษาคนใน glossary.PARAMETER_TEXT: {missing}"

    def test_no_text_is_for_a_parameter_that_no_longer_exists(self) -> None:
        stale = set(g.PARAMETER_TEXT) - {p.path for p in CATALOG}
        assert not stale, f"ลบข้อความของ parameter ที่ไม่มีแล้ว: {sorted(stale)}"

    def test_labels_are_unique_non_empty_and_readable_not_the_raw_name(self) -> None:
        labels = [label for label, _ in g.PARAMETER_TEXT.values()]
        assert len(set(labels)) == len(labels)
        for path, (label, explanation) in g.PARAMETER_TEXT.items():
            assert label.strip() and explanation.strip(), path
            assert label != path.split(".")[-1], path  # ไม่ใช่ชื่อดิบ
            assert any(ch.isalpha() and ch.isascii() for ch in label), (
                f"{path}: label must be English words"
            )

    def test_every_section_has_a_title_and_a_group_in_the_form_order(self) -> None:
        assert set(g.SECTION_TEXT) == set(SECTION_ORDER)
        assert all(g.section_title(s) != s for s in SECTION_ORDER)

    def test_policy_levers_come_first_within_government_and_central_bank(self) -> None:
        order = list(g.PARAMETER_TEXT)
        assert order.index("government.income_tax_rate") < order.index(
            "government.procurement_units"
        )
        assert order.index("central_bank.policy_rate_annual") < order.index(
            "central_bank.bond_spread_annual"
        )

    @pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.slug)
    def test_the_parameters_of_every_preset_are_explained(self, preset) -> None:  # noqa: ANN001
        assert all(c.parameter in g.PARAMETER_TEXT for c in preset.changes)

    def test_a_closed_economy_does_not_offer_the_rest_of_world_parameters(self) -> None:
        assert not [p.path for p in CLOSED_CATALOG if p.path.startswith("open_economy.")]
        offered = {p.path for p in CATALOG if p.path.startswith("open_economy.")}
        assert "open_economy.exchange_rate_index" in offered
        assert "open_economy.enabled" not in offered  # เปิด/ปิดกลาง run ไม่ได้
        assert "open_economy.exchange_rate_initial" not in offered

    def test_unknown_parameter_falls_back_to_its_raw_name_without_failing(self) -> None:
        assert g.parameter_label("x.y") == "x.y" and g.parameter_help("x.y") == ""


class TestUnitsAndPercent:
    def test_known_units_are_translated_and_unknown_ones_kept(self) -> None:
        assert g.unit_text("fraction") == "fraction (0–1)"
        assert g.unit_text("weird unit") == "weird unit"

    def test_a_fractional_value_is_also_shown_as_a_percentage(self) -> None:
        assert g.percent_text(0.2049, "fraction") == "= 20.49%"
        assert g.percent_text(0.03, "per year") == "= 3%"

    def test_values_that_are_not_shares_have_no_percentage(self) -> None:
        assert g.percent_text(20, "quarters") == ""
        assert g.percent_text("deficit_cap", "rule name") == ""
        assert g.percent_text(True, "fraction") == ""

    def test_every_percent_unit_occurs_in_the_catalog_so_none_is_a_typo(self) -> None:
        assert {p.unit for p in CATALOG} >= g.PERCENT_UNITS


class TestMetricsAndWindows:
    def test_every_standard_metric_has_a_thai_name(self) -> None:
        assert set(STANDARD_METRICS) <= set(g.METRIC_TEXT)

    def test_every_open_economy_metric_has_a_thai_name(self) -> None:
        assert set(OPEN_ECONOMY_METRICS) <= set(g.METRIC_TEXT)

    def test_metric_text_falls_back_to_the_given_name(self) -> None:
        assert g.metric_text("loans", "Credit") == "Credit"
        assert g.metric_text("loans") == "loans"

    @pytest.mark.parametrize(
        ("lo", "hi", "years"),
        [(0, 4, "Year 1"), (4, 12, "Years 2–3"), (12, 40, "Years 4–10"), (4, 7, "Year 2")],
    )
    def test_quarters_after_the_start_are_shown_as_years(
        self, lo: int, hi: int, years: str
    ) -> None:
        assert g.years_text(lo, hi) == years
        assert g.window_text(lo, hi) == f"{years} (quarters {lo}–{hi - 1})"

    def test_the_reading_guide_explains_the_terms_the_results_page_uses(self) -> None:
        text = " ".join(term for term, _ in g.READING_GUIDE)
        for word in ("baseline", "Quarter", "pp", "confidence interval", "🟢"):
            assert word in text
