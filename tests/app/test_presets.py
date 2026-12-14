"""experiments/presets.py: scenario สำเร็จรูปของหน้าสร้าง scenario (Plan.md §7.8)"""

import shutil
from pathlib import Path

import pytest

from abm.builder.presets import (
    GROUP_TITLES,
    PRESETS,
    current_values,
    free_name,
    has_warnings,
    preset_by_slug,
    resolve,
)
from abm.builder.scenarios import (
    SLUG,
    ScenarioDraft,
    check_feasible,
    parameter_catalog,
    scenario_warnings,
    validate_draft,
)
from abm.config import load_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
BASE = load_config(CONFIGS / "calibrated.toml")
SLUGS = [p.slug for p in PRESETS]
GENERATED_MARK = "สร้างจาก dashboard"  # หัวไฟล์ที่ save_scenario เขียน (scenarios.py)


def shipped_scenarios() -> set[str]:
    """ชื่อ scenario ที่มากับ repo: ไม่นับไฟล์ที่ผู้ใช้สร้างจาก dashboard (ไม่ใช่ส่วนของโค้ด)"""
    return {
        p.stem
        for p in (CONFIGS / "scenarios").glob("*.toml")
        if GENERATED_MARK not in p.read_text(encoding="utf-8").splitlines()[0]
    }


@pytest.fixture(scope="module")
def clean_configs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """สำเนา config ฐานกับโฟลเดอร์ scenarios ว่าง: ผลไม่ขึ้นกับไฟล์ที่ dashboard สร้างไว้ใน configs/"""
    directory = tmp_path_factory.mktemp("configs")
    (directory / "scenarios").mkdir()
    (directory / "variants").mkdir()
    for name in (
        "baseline.toml",
        "calibrated.toml",
        "variants/calibrated_no_subagents.toml",
        "variants/calibrated_caiani_init.toml",
        "variants/calibrated_legacy.toml",
    ):
        shutil.copy(CONFIGS / name, directory / name)
    return directory


def draft_of(slug: str) -> ScenarioDraft:
    preset = preset_by_slug(slug)
    return ScenarioDraft(name=slug, horizon=preset.horizon, interventions=resolve(preset, BASE))


class TestCatalogOfPresets:
    def test_slugs_are_unique_valid_scenario_names_and_do_not_clash_with_shipped_files(
        self,
    ) -> None:
        assert len(set(SLUGS)) == len(SLUGS)
        assert all(SLUG.fullmatch(s) for s in SLUGS)
        assert not set(SLUGS) & shipped_scenarios()

    def test_every_group_is_known_and_both_policy_areas_are_covered(self) -> None:
        assert {p.group for p in PRESETS} == set(GROUP_TITLES)

    def test_every_preset_changes_at_least_one_parameter_and_has_a_title_and_question(self) -> None:
        for preset in PRESETS:
            assert preset.changes and preset.title and preset.question


class TestEveryPresetIsRunnable:
    @pytest.mark.parametrize("slug", SLUGS)
    def test_the_draft_passes_validation_and_the_economy_can_start(
        self, slug: str, clean_configs: Path
    ) -> None:
        draft = draft_of(slug)
        assert validate_draft(draft, clean_configs) == []
        assert check_feasible(draft, clean_configs) is None

    @pytest.mark.parametrize("slug", SLUGS)
    def test_every_parameter_is_in_the_catalog_the_form_offers(self, slug: str) -> None:
        catalog = {p.path for p in parameter_catalog(BASE)}
        assert {c.parameter for c in preset_by_slug(slug).changes} <= catalog

    @pytest.mark.parametrize("slug", SLUGS)
    def test_no_value_equals_the_base_so_the_scenario_differs_from_the_baseline(
        self, slug: str
    ) -> None:
        notes = scenario_warnings(draft_of(slug), CONFIGS)
        assert not [n for n in notes if "equals the current value in the simulation base" in n]


class TestResolution:
    def test_start_is_the_end_of_burn_in_and_permanent_changes_have_no_end(self) -> None:
        items = resolve(preset_by_slug("tax_cut_15"), BASE)
        assert [(i.start, i.end) for i in items] == [(BASE.simulation.burn_in, None)]

    def test_a_temporary_change_returns_to_the_old_value_after_its_duration(self) -> None:
        (item,) = resolve(preset_by_slug("tax_cut_temporary"), BASE)
        assert item.end == item.start + 4

    def test_a_multi_parameter_preset_keeps_every_change_in_order(self) -> None:
        items = resolve(preset_by_slug("tax_cut_deficit_cap"), BASE)
        assert [i.parameter for i in items] == [
            "government.income_tax_rate",
            "government.fiscal_rule",
            "government.deficit_cap_ratio",
        ]
        assert items[1].value == "deficit_cap"

    def test_current_values_come_from_the_base_config(self) -> None:
        values = current_values(preset_by_slug("tax_cut_15"), BASE)
        assert values == {"government.income_tax_rate": BASE.government.income_tax_rate}

    def test_unknown_slug_is_rejected(self) -> None:
        with pytest.raises(KeyError):
            preset_by_slug("nope")


class TestConsistencyWithTheDocumentedScenarios:
    """ตัวอย่างที่อ้างว่าตรวจ robustness แล้ว ต้องใช้ค่าเดียวกับ scenario ที่ทดสอบใน
    docs/robustness/robustness_caiani.md"""

    def test_a_preset_claiming_robustness_matches_a_shipped_scenario_file_exactly(self) -> None:
        shipped = [
            [(i.parameter, i.value, i.start) for i in load_config(path).interventions]
            for path in (CONFIGS / "scenarios").glob("*.toml")
        ]
        for preset in PRESETS:
            if preset.robustness_checked:
                mine = [(i.parameter, i.value, i.start) for i in resolve(preset, BASE)]
                assert mine in shipped, preset.slug

    def test_no_preset_claims_robustness_until_its_exact_value_was_run_on_the_current_base(
        self,
    ) -> None:
        """ฐานเปลี่ยนเป็น calibrated.toml แบบ Caiani (2026-12-02): ผลเดิมของภาษี 15% และ policy rate 5%
        เป็นของฐานเดิม ผลใหม่ใช้ภาษี 13.74% และ policy rate 3.67% (tax_cut.toml / rate_hike.toml)"""
        assert {p.slug for p in PRESETS if p.robustness_checked} == set()


class TestWarnings:
    def test_monetary_presets_carry_the_credit_channel_warning_and_fiscal_ones_do_not(self) -> None:
        for preset in PRESETS:
            assert has_warnings(preset) == (preset.group == "monetary"), preset.slug


class TestFreeName:
    def test_unused_slug_is_returned_unchanged(self, tmp_path: Path) -> None:
        (tmp_path / "scenarios").mkdir()
        assert free_name("tax_cut_15", tmp_path) == "tax_cut_15"

    def test_existing_files_get_a_numeric_suffix_instead_of_being_overwritten(
        self, tmp_path: Path
    ) -> None:
        directory = tmp_path / "scenarios"
        directory.mkdir()
        (directory / "tax_cut_15.toml").write_text("")
        (directory / "tax_cut_15-2.toml").write_text("")
        assert free_name("tax_cut_15", tmp_path) == "tax_cut_15-3"

    def test_missing_scenarios_folder_is_fine(self, tmp_path: Path) -> None:
        assert free_name("x", tmp_path) == "x"
