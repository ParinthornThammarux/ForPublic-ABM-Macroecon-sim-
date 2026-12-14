"""shock ร่วมของการบริโภค (Plan.md §5.22: ตัวเลือกที่ปิดไว้ `aggregate_shock.consumption_sigma = 0`)

ตรวจ: (1) เปิดแล้วรันครบโดยบัญชีสมดุลทุกไตรมาส (Julia ตรวจ SFC ในตัว: พัง = `EngineError`) ร่วมกับตัวเลือกอื่น
(2) ปิด = ไม่มี state/คอลัมน์เพิ่มและ ρ_z ไม่มีผล (3) เส้นทาง z_t ผูกกับ (seed, ไตรมาส) เท่านั้น:
baseline กับ scenario ได้ z_t เดียวกันก่อนและหลัง t₀ (CRN) (4) shock เปลี่ยนเศรษฐกิจจริง
และการบริโภคขยับตามเครื่องหมายของ z_t
ส่วน "ปิด = เหมือนเดิมทุกบิต" ตรวจด้วย golden regression 23 run (`run_parity.jl`: golden job ไม่มี section นี้)
สมการและสถิติของ z_t/κ_t (ความแปรปรวน, E[κ] = 1) ตรวจที่ฝั่ง Julia (`rules_tests.jl`)
"""

import numpy as np
import pytest

from abm.config import ModelConfig
from abm.engine.run import run_julia, run_julia_state
from abm.policy.interventions import set_parameter

BASE = {
    "population": {"n_households": 600, "n_cfirms": 40, "n_kfirms": 4, "n_banks": 5},
    "simulation": {"periods": 40, "burn_in": 5},
}
ON = {"consumption_sigma": 0.02, "consumption_persistence": 0.9}


def config_of(shock: dict[str, float] | None = None, **sections: dict[str, object]) -> ModelConfig:
    values: dict[str, dict[str, object]] = {k: dict(v) for k, v in BASE.items()}
    for name, update in sections.items():
        values[name] = {**values.get(name, {}), **update}
    if shock is not None:
        values["aggregate_shock"] = dict(shock)
    return ModelConfig.model_validate(values)


def shock_path(config: ModelConfig, seed: int) -> np.ndarray:
    return run_julia(config, seed).macro["aggregate_shock"].to_numpy()


# ---------------------------------------------------------------------------
# เปิดแล้วบัญชีสมดุล
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"household_credit": {"enabled": True}},
        {"equity_market": {"enabled": True}},
        {"banks": {"credit_rationing": "pd"}},
        {"households": {"owner_fraction": 0.1, "skill_dispersion": 0.4}},
        {
            "household_credit": {"enabled": True},
            "equity_market": {"enabled": True},
            "banks": {"credit_rationing": "pd"},
            "households": {"owner_fraction": 0.1, "skill_dispersion": 0.4},
            "firms": {"price_adjust_probability": 0.3, "productivity_dispersion": 0.3},
        },
    ],
    ids=["alone", "household_credit", "equity", "pd", "owners_skill", "everything"],
)
def test_the_aggregate_shock_runs_with_balanced_books_alone_and_with_the_other_options(
    extra: dict[str, dict[str, object]],
) -> None:
    # σ_z = 0.05 (แรงกว่าที่คาดว่าจะ calibrate ได้ราว 2 เท่า) เพื่อกดให้บัญชีถูกทดสอบหนัก
    macro = run_julia(config_of({"consumption_sigma": 0.05}, **extra), 2).macro
    assert len(macro) == 40
    assert np.isfinite(macro["gdp_real"].to_numpy()).all()
    assert (macro["gdp_real"] > 0).all()


# ---------------------------------------------------------------------------
# ปิดอยู่
# ---------------------------------------------------------------------------


def test_a_zero_sigma_adds_no_state_and_no_column_and_the_persistence_does_not_matter() -> None:
    off = run_julia(config_of(), 3).macro
    assert "aggregate_shock" not in off.columns
    assert "model.aggregate_shock" not in run_julia_state(config_of(), 3).state
    # ρ_z ใช้เมื่อ σ_z > 0 เท่านั้น: ปิดแล้วเปลี่ยน ρ_z ต้องได้ผลตรงกันทุกบิต
    other = run_julia(
        config_of({"consumption_sigma": 0.0, "consumption_persistence": 0.5}), 3
    ).macro
    assert off.equals(other)


def test_an_active_shock_adds_its_column_and_the_state_scalar() -> None:
    config = config_of(ON)
    macro = run_julia(config, 3).macro
    assert "aggregate_shock" in macro.columns
    state = run_julia_state(config, 3).state
    assert np.isclose(float(state["model.aggregate_shock"]), macro["aggregate_shock"].iloc[-1])


# ---------------------------------------------------------------------------
# เส้นทาง z_t: เริ่มที่ 0, ผูกกับ seed, ไม่ขึ้นกับ state (CRN)
# ---------------------------------------------------------------------------


def test_the_shock_starts_at_zero_follows_the_seed_and_is_not_the_same_across_seeds() -> None:
    config = config_of(ON)
    first = shock_path(config, 7)
    assert first[0] == 0.0 and np.abs(first[1:]).max() > 0.0
    assert np.array_equal(first, shock_path(config, 7))
    assert not np.array_equal(first[1:], shock_path(config, 8)[1:])


def test_the_shock_path_does_not_depend_on_the_state_of_the_economy() -> None:
    # เลขสุ่มผูกกับ (seed, stream, period) เท่านั้น: เศรษฐกิจคนละขนาดและคนละตัวเลือกต้องได้ z_t เดียวกัน
    plain = shock_path(config_of(ON), 5)
    changed = config_of(
        ON,
        household_credit={"enabled": True},
        households={"owner_fraction": 0.1},
        government={"income_tax_rate": 0.3},
    )
    assert np.array_equal(plain, shock_path(changed, 5))


def test_the_scenario_has_the_same_shock_path_and_the_same_economy_as_the_baseline_until_t0() -> (
    None
):
    config = config_of(ON, simulation={"periods": 40, "burn_in": 5})
    base = run_julia(config, 4).macro
    data = config.model_dump()
    data["interventions"] = [
        {"parameter": "government.income_tax_rate", "start": 20, "value": 0.30}
    ]
    scenario = run_julia(ModelConfig.model_validate(data), 4).macro
    assert np.array_equal(
        base["aggregate_shock"].to_numpy(), scenario["aggregate_shock"].to_numpy()
    )
    assert np.array_equal(
        base["gdp_real"].iloc[:20].to_numpy(), scenario["gdp_real"].iloc[:20].to_numpy()
    )
    assert not np.array_equal(
        base["gdp_real"].iloc[20:].to_numpy(), scenario["gdp_real"].iloc[20:].to_numpy()
    )


# ---------------------------------------------------------------------------
# ผลต่อเศรษฐกิจจริง
# ---------------------------------------------------------------------------


def test_the_shock_moves_real_activity_with_the_sign_of_the_sentiment() -> None:
    config = config_of({"consumption_sigma": 0.05}, simulation={"periods": 80, "burn_in": 5})
    off = run_julia(config_of(simulation={"periods": 80, "burn_in": 5}), 6).macro
    on = run_julia(config, 6).macro
    z = on["aggregate_shock"].to_numpy()
    gap = np.log(on["consumption_real"].to_numpy()) - np.log(off["consumption_real"].to_numpy())
    # การบริโภคจริงเทียบเศรษฐกิจเดียวกันที่ไม่มี shock ขยับตามเครื่องหมายของ z_t (ไม่ใช่ noise ล้วน)
    assert np.corrcoef(z[1:], gap[1:])[0, 1] > 0.5


def test_the_aggregate_shock_cannot_be_changed_mid_run_because_it_is_environment_not_policy() -> (
    None
):
    config = config_of(ON)
    with pytest.raises(ValueError, match="แก้กลาง run ได้เฉพาะ section"):
        set_parameter(config, "aggregate_shock.consumption_sigma", 0.1)


def test_the_persistence_must_stay_below_one_so_the_variance_exists() -> None:
    with pytest.raises(ValueError, match="consumption_persistence"):
        config_of({"consumption_sigma": 0.01, "consumption_persistence": 1.0})


# ===========================================================================
# shock ของแผนลงทุน (Plan.md §5.22.1: `aggregate_shock.investment_sigma`)
# ===========================================================================

INV = {"investment_sigma": 0.04, "investment_persistence": 0.9}
BOTH = {**ON, **INV}


def investment_path(config: ModelConfig, seed: int) -> np.ndarray:
    return run_julia(config, seed).macro["investment_shock"].to_numpy()


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"household_credit": {"enabled": True}},
        {"equity_market": {"enabled": True}},
        {"banks": {"credit_rationing": "pd"}},
        {
            "household_credit": {"enabled": True},
            "equity_market": {"enabled": True},
            "banks": {"credit_rationing": "pd"},
            "households": {"owner_fraction": 0.1, "skill_dispersion": 0.4},
            "firms": {"price_adjust_probability": 0.3, "productivity_dispersion": 0.3},
        },
    ],
    ids=["alone", "household_credit", "equity", "pd", "everything"],
)
def test_the_investment_shock_runs_with_balanced_books_with_and_without_the_consumption_shock(
    extra: dict[str, dict[str, object]],
) -> None:
    # σ_I = 0.15 (แรงกว่าที่คาดว่าจะ calibrate ได้หลายเท่า) กดให้บัญชีถูกทดสอบหนัก: shock การลงทุนเปลี่ยน
    # ยอดซื้อสินค้าทุนและเงินกู้ของ firm โดยตรง แต่ทุกการจ่ายยังผ่าน transfer!/l.loans
    heavy = {"investment_sigma": 0.15, "investment_persistence": 0.9}
    for shock in (heavy, {"consumption_sigma": 0.05, **heavy}):
        macro = run_julia(config_of(shock, **extra), 2).macro
        assert len(macro) == 40
        assert np.isfinite(macro["gdp_real"].to_numpy()).all()
        assert (macro["gdp_real"] > 0).all()


def test_a_zero_investment_sigma_adds_no_column_and_its_persistence_does_not_matter() -> None:
    off = run_julia(config_of(ON), 3).macro
    assert "investment_shock" not in off.columns
    assert "model.investment_shock" not in run_julia_state(config_of(ON), 3).state
    other = run_julia(config_of({**ON, "investment_persistence": 0.5}), 3).macro
    assert off.equals(other)


def test_an_active_investment_shock_adds_its_column_and_state_beside_the_consumption_one() -> None:
    config = config_of(BOTH)
    macro = run_julia(config, 3).macro
    assert "investment_shock" in macro.columns and "aggregate_shock" in macro.columns
    state = run_julia_state(config, 3).state
    assert np.isclose(float(state["model.investment_shock"]), macro["investment_shock"].iloc[-1])
    # เปิดแค่ S-I: มีคอลัมน์ ζ แต่ไม่มี z
    only = run_julia(config_of(INV), 3).macro
    assert "investment_shock" in only.columns and "aggregate_shock" not in only.columns


def test_a_zero_investment_sigma_is_identical_to_the_consumption_only_economy() -> None:
    # σ_I = 0 ต้องได้เศรษฐกิจเดียวกับเวอร์ชันที่ไม่มีฟิลด์ S-I ทุกบิต (ไม่ดึงเลขสุ่ม ไม่เปลี่ยนสมการ)
    a = run_julia(config_of(ON), 4).macro
    b = run_julia(config_of({**ON, "investment_sigma": 0.0}), 4).macro
    assert a.equals(b)


def test_the_investment_shock_starts_at_zero_follows_the_seed_and_ignores_the_economys_state() -> (
    None
):
    first = investment_path(config_of(INV), 7)
    assert first[0] == 0.0 and np.abs(first[1:]).max() > 0.0
    assert np.array_equal(first, investment_path(config_of(INV), 7))
    assert not np.array_equal(first[1:], investment_path(config_of(INV), 8)[1:])
    changed = config_of(
        INV, household_credit={"enabled": True}, government={"income_tax_rate": 0.3}
    )
    assert np.array_equal(first, investment_path(changed, 7))
    # เปิดหรือปิด shock การบริโภคไม่ทำให้ ζ_t เปลี่ยน (stream แยก) และกลับกัน
    assert np.array_equal(first, investment_path(config_of(BOTH), 7))
    assert np.array_equal(shock_path(config_of(ON), 7), shock_path(config_of(BOTH), 7))


def test_the_scenario_has_the_same_investment_shock_path_as_the_baseline() -> None:
    config = config_of(BOTH)
    base = run_julia(config, 4).macro
    data = config.model_dump()
    data["interventions"] = [
        {"parameter": "government.income_tax_rate", "start": 20, "value": 0.30}
    ]
    scenario = run_julia(ModelConfig.model_validate(data), 4).macro
    assert np.array_equal(
        base["investment_shock"].to_numpy(), scenario["investment_shock"].to_numpy()
    )
    assert np.array_equal(
        base["gdp_real"].iloc[:20].to_numpy(), scenario["gdp_real"].iloc[:20].to_numpy()
    )


def test_the_investment_shock_moves_capital_goods_purchases_with_the_sign_of_the_sentiment() -> (
    None
):
    periods = {"simulation": {"periods": 80, "burn_in": 5}}
    off = run_julia(config_of(**periods), 6).macro
    on = run_julia(
        config_of({"investment_sigma": 0.1, "investment_persistence": 0.9}, **periods), 6
    )
    macro = on.macro
    zeta = macro["investment_shock"].to_numpy()
    gap = np.log(macro["investment_real"].to_numpy()) - np.log(off["investment_real"].to_numpy())
    # ยอดลงทุนจริงเทียบเศรษฐกิจเดียวกันที่ไม่มี shock ขยับตามเครื่องหมายของ ζ_t (ไม่ใช่ noise ล้วน)
    assert np.corrcoef(zeta[1:], gap[1:])[0, 1] > 0.5


def test_the_investment_shock_cannot_be_changed_mid_run_and_its_persistence_stays_below_one() -> (
    None
):
    with pytest.raises(ValueError, match="แก้กลาง run ได้เฉพาะ section"):
        set_parameter(config_of(BOTH), "aggregate_shock.investment_sigma", 0.1)
    with pytest.raises(ValueError, match="investment_persistence"):
        config_of({"investment_sigma": 0.01, "investment_persistence": 1.0})
