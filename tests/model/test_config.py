"""config.py: schema, การตรวจค่า และกฎ "ห้าม hard-code parameter" (golden rule ข้อ 6)"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo

from abm.config import ModelConfig, PopulationConfig, SimulationConfig, load_config

BASELINE = Path(__file__).resolve().parents[2] / "configs" / "baseline.toml"


def _leaf_fields(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, FieldInfo]]:
    for name, field in model.model_fields.items():
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield from _leaf_fields(annotation, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", field


def test_every_parameter_declares_unit_and_source() -> None:
    fields = list(_leaf_fields(ModelConfig))
    assert fields, "schema ต้องมี parameter อย่างน้อย 1 ตัว"
    for path, field in fields:
        extra = field.json_schema_extra
        assert isinstance(extra, dict), f"{path}: ต้องสร้างด้วย param() เพื่อระบุหน่วยและแหล่งที่มา"
        assert extra.get("unit"), f"{path}: ไม่มีหน่วย"
        assert extra.get("source"), f"{path}: ไม่มีแหล่งอ้างอิง/เหตุผล"


def test_baseline_toml_loads_and_validates() -> None:
    config = load_config(BASELINE)
    assert config.simulation.burn_in < config.simulation.periods
    assert config.population.n_households > 0


def test_defaults_match_provisional_values_in_plan_section_5_6() -> None:
    config = ModelConfig()
    assert (config.simulation.periods, config.simulation.burn_in) == (600, 200)
    assert config.population == PopulationConfig(n_households=3000, n_cfirms=100, n_banks=10)


def test_sfc_invariant_checks_are_on_by_default() -> None:
    assert SimulationConfig().check_sfc_invariants is True


def test_burn_in_must_leave_periods_to_analyse() -> None:
    with pytest.raises(ValidationError, match="burn_in"):
        SimulationConfig(periods=100, burn_in=100)


@pytest.mark.parametrize("field", ["n_households", "n_cfirms", "n_banks"])
def test_population_sizes_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError):
        PopulationConfig(**{field: 0})


def test_unknown_key_in_toml_is_rejected_to_catch_typos(tmp_path: Path) -> None:
    path = tmp_path / "typo.toml"
    path.write_text("[simulation]\nperiod = 600\n")  # ควรเป็น periods
    with pytest.raises(ValidationError, match="period"):
        load_config(path)


def test_config_is_immutable_after_loading() -> None:
    config = ModelConfig()
    with pytest.raises(ValidationError):
        config.simulation.periods = 1  # type: ignore[misc]


def test_overriding_a_value_creates_a_new_config_without_touching_the_original() -> None:
    base = ModelConfig()
    changed = base.model_copy(
        update={"simulation": base.simulation.model_copy(update={"periods": 400})}
    )
    assert changed.simulation.periods == 400
    assert base.simulation.periods == 600


def test_calibrated_config_is_the_caiani_style_base_with_the_financial_options_on() -> None:
    """calibrated.toml (ฐานของ scenario ตั้งแต่ 2026-12-02) = ผล calibrate บนค่าเริ่มต้นแบบ Caiani"""
    config = load_config(BASELINE.parent / "calibrated.toml")
    assert config.initial.loan_to_wage_bill_capital_firms == 0.26
    assert config.initial.consumption_loan_term == 20
    assert config.banks.leverage_includes_capital is True
    assert config.firms.markup_rule == "gap"
    assert config.firms.liquidity_payout > 0


def test_calibrated_config_enables_the_financial_structure_and_the_gap_markup_rule() -> None:
    """calibrated_legacy.toml (ฐานเดิมก่อน 2026-12-02) รวมโครงสร้างการเงิน (§5.13) และสืบทอดกฎ markup
    แบบ gap จาก baseline (§5.14) calibrated.toml ปัจจุบันสืบทอดทั้งสองและ calibrate ค่าซ้ำ"""
    config = load_config(BASELINE.parent / "variants" / "calibrated_legacy.toml")
    assert config.firms.liquidity_payout == 0.05
    assert config.firms.liquidity_target == 1.5
    assert config.banks.dscr_min == 0.0
    assert config.banks.dividend_payout == 0.96
    assert config.firms.markup_rule == "gap"
    assert config.firms.markup_gap_floor == -3.0
    assert config.firms.markup_shock_max == 0.01


def test_baseline_keeps_the_original_financial_structure() -> None:
    """baseline.toml ไม่มีปันผลส่วนเกินสภาพคล่อง (ใช้เทียบกับ calibrated.toml)"""
    config = load_config(BASELINE)
    assert config.firms.liquidity_payout == 0.0
    assert config.banks.dscr_min == 1.2
