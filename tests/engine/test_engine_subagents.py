"""sub-agent ของ household, firm และ bank (Plan.md §5.18: ตัวเลือกที่ปิดไว้ทั้งหมด)

ตรวจสามอย่าง: (1) ทุกตัวเลือกรันครบโดยบัญชีสมดุลทุกไตรมาส (Julia ตรวจ SFC ในตัว: พัง = `EngineError`)
(2) ตัวเลือกทำสิ่งที่สมการบอก (ความถี่ของการไม่ปรับราคา, การกระจายของ productivity ฯลฯ)
(3) ปิดอยู่ = ไม่มี state เพิ่ม
ส่วน "ปิด = เหมือนเดิมทุกบิต" ตรวจด้วย golden regression 23 run (`run_parity.jl`: field ที่เพิ่มหลัง freeze เป็น
`nothing` และไม่ถูกนับใน digest)
"""

import numpy as np
import pytest

from abm.config import ModelConfig
from abm.engine.run import run_julia, run_julia_state
from abm.policy.interventions import set_parameter

BASE = {
    "population": {"n_households": 600, "n_cfirms": 40, "n_kfirms": 4, "n_banks": 5},
    "simulation": {"periods": 20, "burn_in": 5},
}


def config_of(**sections: dict[str, object]) -> ModelConfig:
    values: dict[str, dict[str, object]] = {k: dict(v) for k, v in BASE.items()}
    for name, update in sections.items():
        values[name] = {**values.get(name, {}), **update}
    return ModelConfig.model_validate(values)


OPTIONS = {
    "calvo_price": {"firms": {"price_adjust_probability": 0.3}},
    "calvo_wage": {"firms": {"wage_adjust_probability": 0.15}},
    "productivity": {"firms": {"productivity_dispersion": 0.3}},
    "saving": {"households": {"saving_dispersion": 0.5}},
    "skill": {"households": {"skill_dispersion": 0.62}},
    "skill_with_credit": {
        "households": {"skill_dispersion": 0.4},
        "household_credit": {"enabled": True},
    },
    "skill_and_owners": {"households": {"skill_dispersion": 0.4, "owner_fraction": 0.1}},
    "progressive_tax": {
        "government": {"income_tax_top_surcharge": 0.3, "income_tax_threshold": 1.2}
    },
    "capital_tax": {"government": {"capital_income_tax_premium": 0.15}},
    "skill_decay": {"households": {"skill_dispersion": 0.4, "skill_decay_rate": 0.05}},
    "skill_decay_without_dispersion": {"households": {"skill_decay_rate": 0.05}},
    "all_inequality_options": {
        "government": {"income_tax_top_surcharge": 0.2, "capital_income_tax_premium": 0.1},
        "households": {"skill_dispersion": 0.62, "skill_decay_rate": 0.03},
        "equity_market": {"enabled": True},
    },
    "equity": {"equity_market": {"enabled": True}},
    "equity_strong_wealth_effect": {"equity_market": {"enabled": True, "wealth_effect": 1.0}},
    "equity_with_owners_and_skill": {
        "equity_market": {"enabled": True},
        "households": {"owner_fraction": 0.1, "skill_dispersion": 0.4},
    },
    "equity_with_credit_and_pd": {
        "equity_market": {"enabled": True},
        "household_credit": {"enabled": True},
        "banks": {"credit_rationing": "pd"},
    },
    "bank_size": {"banks": {"size_dispersion": 0.8}},
    "bank_spread": {"banks": {"loan_spread_dispersion_annual": 0.01}},
    "firm_loans": {"firms": {"loan_dispersion": 0.3}},
    "firm_deposits": {"firms": {"deposit_dispersion": 0.3}},
    "firm_finance_and_pd": {
        "banks": {"credit_rationing": "pd"},
        "firms": {"loan_dispersion": 0.2, "deposit_dispersion": 0.2},
    },
    "owners_and_saving": {"households": {"owner_fraction": 0.1, "saving_dispersion": 0.3}},
    "pd_and_productivity": {
        "banks": {"credit_rationing": "pd"},
        "firms": {"productivity_dispersion": 0.3},
    },
    "everything": {
        "firms": {
            "price_adjust_probability": 0.3,
            "wage_adjust_probability": 0.3,
            "productivity_dispersion": 0.2,
        },
        "households": {"saving_dispersion": 0.3},
        "banks": {"size_dispersion": 0.5, "loan_spread_dispersion_annual": 0.005},
    },
}


@pytest.mark.parametrize("option", OPTIONS)
def test_every_sub_agent_option_runs_to_the_end_with_the_accounts_balanced_each_quarter(
    option: str,
) -> None:
    config = config_of(**OPTIONS[option])
    macro = run_julia(config, 3).macro
    assert len(macro) == config.simulation.periods
    assert np.isfinite(macro["gdp_nominal"]).all() and (macro["gdp_nominal"] > 0).all()


def state_after(periods: int, seed: int = 5, **sections: dict[str, object]) -> dict:
    config = config_of(**sections)
    config = config.model_copy(
        update={"simulation": config.simulation.model_copy(update={"periods": periods})}
    )
    return run_julia_state(config, seed).state


def test_the_extra_state_field_exists_only_when_the_option_is_on() -> None:
    assert "banks.loan_spread_offset" not in state_after(2)
    on = state_after(2, banks={"loan_spread_dispersion_annual": 0.01})
    offset = on["banks.loan_spread_offset"]
    assert abs(float(np.mean(offset))) < 1e-15 and float(np.std(offset)) > 0.0


def test_a_firm_keeps_its_price_with_probability_one_minus_theta_each_quarter() -> None:
    def kept(theta: float) -> float:
        before = state_after(10, firms={"price_adjust_probability": theta})["firms.price"]
        after = state_after(11, firms={"price_adjust_probability": theta})["firms.price"]
        return float(np.mean(before == after))

    assert kept(1.0) == 0.0  # กฎเดิม: ทุก firm เปลี่ยนราคาทุกไตรมาส
    assert 0.55 < kept(0.3) < 0.85  # คาด 1 − θ = 0.7 (44 firm: ช่วงกว้างพอรับความสุ่ม)


def test_a_firm_keeps_its_wage_offer_with_probability_one_minus_theta_each_quarter() -> None:
    def kept(theta: float) -> float:
        before = state_after(10, firms={"wage_adjust_probability": theta})["firms.wage_offer"]
        after = state_after(11, firms={"wage_adjust_probability": theta})["firms.wage_offer"]
        return float(np.mean(before == after))

    assert 0.7 < kept(0.15) < 1.0  # คาด 0.85 (ค่าจ้างเสนอเดิมอาจคงเองเมื่อไม่มีสัญญาณ จึงไม่ใช่ 0 ที่ θ = 1)


def test_trend_indexation_lets_non_adjusting_firms_follow_the_nominal_wage_target() -> None:
    """Calvo เดิม: ค่าจ้างโตเฉลี่ยแค่ θ_w · g_SS ต่อไตรมาส; เปิด trend indexation แล้วโตตาม g_SS เต็ม"""
    base = {"wage_adjust_probability": 0.15, "wage_indexation_annual": 0.03}

    def mean_growth(trend: bool) -> float:
        kwargs = {**base, "calvo_wage_trend_indexation": trend}
        before = state_after(10, firms=kwargs)["firms.wage_offer"]
        after = state_after(11, firms=kwargs)["firms.wage_offer"]
        return float(np.mean(after / before - 1.0))

    target = (1.03) ** 0.25 - 1.0
    assert mean_growth(True) > 0.7 * target  # ทุก firm ขยับอย่างน้อยตามเป้า (บางส่วนปรับเพิ่มตามตลาด)
    assert mean_growth(False) < 0.5 * mean_growth(True)  # ปิด: ส่วนใหญ่คงค่าเดิม


def test_c_firm_productivity_has_the_requested_dispersion_and_the_same_mean() -> None:
    config = config_of(firms={"productivity_dispersion": 0.3})
    n_c = config.population.n_cfirms
    productivity = state_after(1, firms={"productivity_dispersion": 0.3})["firms.productivity"]
    c_firms = productivity[:n_c]
    assert np.isclose(np.mean(c_firms), config.firms.labor_productivity, rtol=1e-12)
    assert 0.2 < np.std(np.log(c_firms)) < 0.4  # N = 40: σ = 0.3 ± ความสุ่มของตัวอย่าง
    capital = productivity[n_c:]
    assert np.all(capital == config.firms.capital_good_productivity)  # K-firm ไม่เปลี่ยน


def test_the_saving_rate_differs_by_household_and_the_income_weighted_mean_is_unchanged() -> None:
    state = state_after(1, households={"saving_dispersion": 0.5})
    scale = state["households.mpc_scale"]
    assert np.std(scale) > 0.0 and np.all(scale >= 0.0)
    config = config_of()
    alpha1 = config.households.propensity_to_consume_income
    # ตอนเริ่ม: อัตราออมเฉลี่ยถ่วงรายได้ = 1 − α₁ เดิม (ใช้ yd_last ของไตรมาสแรกถ่วง ใกล้พอที่ 2%)
    weight = state["households.yd_last"] / np.sum(state["households.yd_last"])
    saving = 1.0 - np.clip(alpha1 * scale, 0.0, 1.0)
    assert np.isclose(np.sum(weight * saving), 1.0 - alpha1, rtol=0.05)


def test_a_saving_dispersion_that_pushes_a_household_above_full_saving_is_refused() -> None:
    with pytest.raises(Exception, match="saving_dispersion"):
        run_julia(config_of(households={"saving_dispersion": 5.0}), 1)


def test_banks_start_with_unequal_numbers_of_depositors() -> None:
    config = config_of(banks={"size_dispersion": 1.0})
    equal = state_after(1)["ledger.hh_bank"]
    unequal = state_after(1, banks={"size_dispersion": 1.0})["ledger.hh_bank"]
    n_banks = config.population.n_banks
    count_equal = np.bincount(equal, minlength=n_banks)
    count_unequal = np.bincount(unequal, minlength=n_banks)
    assert count_unequal.max() / count_unequal.min() > 2 * count_equal.max() / count_equal.min()


def test_the_dispersion_parameters_are_fixed_at_the_start_of_a_run() -> None:
    config = config_of()
    for name in (
        "firms.productivity_dispersion",
        "firms.loan_dispersion",
        "firms.deposit_dispersion",
        "households.saving_dispersion",
        "households.skill_dispersion",
        "banks.size_dispersion",
        "banks.loan_spread_dispersion_annual",
    ):
        with pytest.raises(ValueError, match="เปลี่ยนกลาง run ไม่ได้"):
            set_parameter(config, name, 0.1)


def test_firms_start_with_different_debts_and_deposits_and_totals_stay_near_the_base() -> None:
    config = config_of()
    n_c = config.population.n_cfirms
    base = state_after(1)
    spread = state_after(1, firms={"loan_dispersion": 0.3, "deposit_dispersion": 0.3})
    for name in ("ledger.stocks.firm_loans", "ledger.stocks.firm_deposit"):
        assert np.std(spread[name][:n_c]) > 1.2 * np.std(base[name][:n_c])
        # ผลรวมตอนเริ่มเท่าเดิม (Plan.md §5.18.5) แต่หลังหนึ่งไตรมาสหนี้ใหม่ขึ้นกับเงินฝากที่ขาด
        # max(0, ·) จึงนูน: firm เงินฝากต่ำกู้เพิ่มมากกว่าที่ firm เงินฝากสูงกู้น้อยลง ผลรวมจึงไม่เท่าเดิมเป๊ะ
        assert np.isclose(np.sum(spread[name]), np.sum(base[name]), rtol=0.3)


def test_a_financial_dispersion_that_leaves_a_firm_insolvent_at_the_start_is_refused() -> None:
    with pytest.raises(Exception, match="dispersion"):
        run_julia(config_of(firms={"loan_dispersion": 3.0}), 1)


def test_skill_is_a_fixed_trait_with_mean_one_among_private_employees_at_the_start() -> None:
    first = state_after(1, households={"skill_dispersion": 0.62})
    later = state_after(15, households={"skill_dispersion": 0.62})
    skill = first["households.skill"]
    assert np.array_equal(skill, later["households.skill"])  # ติดตัวถาวร ไม่เปลี่ยนตามเวลา
    assert 0.5 < np.std(np.log(skill)) < 0.75  # N = 600: σ = 0.62 ± ความสุ่มของตัวอย่าง
    employer = state_after(0, households={"skill_dispersion": 0.62})["households.employer"]
    assert np.isclose(np.mean(skill[employer >= 0]), 1.0, rtol=1e-12)
    assert "households.skill" not in state_after(2)  # ปิด = ไม่มี field


def test_wages_and_incomes_are_proportional_to_skill_and_inequality_appears() -> None:
    state = state_after(12, households={"skill_dispersion": 0.62})
    employer, skill = state["households.employer"], state["households.skill"]
    wage = state["households.wage"]
    offer = state["firms.wage_offer"]
    private = employer >= 0
    assert np.allclose(wage[private], offer[employer[private]] * skill[private], rtol=1e-12)
    skilled = config_of(
        households={"skill_dispersion": 0.62}, simulation={"periods": 30, "burn_in": 5}
    )
    macro = run_julia(skilled, 5).macro
    base = run_julia(config_of(simulation={"periods": 30, "burn_in": 5}), 5).macro
    assert macro["income_gini"].iloc[-10:].mean() > 5 * base["income_gini"].iloc[-10:].mean()
    assert macro["income_share_top10"].iloc[-1] > 0.15
    assert "income_share_top10" not in base.columns  # ปิด = ไม่มีคอลัมน์เพิ่ม


def test_a_skill_dispersion_of_zero_changes_nothing() -> None:
    zero = run_julia(config_of(households={"skill_dispersion": 0.0}), 4).macro
    default = run_julia(config_of(), 4).macro
    assert zero.equals(default)


# ---------------------------------------------------------------------------
# ภาษีอัตราก้าวหน้า/ภาษีรายได้จากทุน (Plan.md §5.20) และทักษะเสื่อมเมื่อว่างงาน (§5.21)
# ---------------------------------------------------------------------------

LONG = {"simulation": {"periods": 40, "burn_in": 5}}
SKILLED = {"households": {"skill_dispersion": 0.62}}


def tail_mean(macro, column: str) -> float:
    return float(macro[column].iloc[-15:].mean())


def test_the_new_tax_options_at_zero_change_nothing() -> None:
    zero = run_julia(
        config_of(
            government={"income_tax_top_surcharge": 0.0, "capital_income_tax_premium": 0.0},
            **SKILLED,
        ),
        4,
    ).macro
    assert zero.equals(run_julia(config_of(**SKILLED), 4).macro)


def test_a_top_surcharge_taxes_high_wages_more_and_lowers_income_inequality() -> None:
    flat = run_julia(config_of(**SKILLED, **LONG), 6).macro
    progressive = run_julia(
        config_of(
            government={"income_tax_top_surcharge": 0.3, "income_tax_threshold": 1.2},
            households=SKILLED["households"],
            **LONG,
        ),
        6,
    ).macro
    assert tail_mean(progressive, "income_gini") < tail_mean(flat, "income_gini") - 0.01
    flow = "flow_income_tax_household_to_government"
    assert tail_mean(progressive, flow) > tail_mean(flat, flow)


def test_a_capital_income_premium_raises_tax_revenue_and_shifts_nothing_else_at_the_start() -> None:
    base = run_julia(config_of(**LONG), 6).macro
    taxed = run_julia(config_of(government={"capital_income_tax_premium": 0.2}, **LONG), 6).macro
    flow = "flow_income_tax_household_to_government"
    assert taxed[flow].iloc[0] > base[flow].iloc[0]  # ไตรมาสแรกต่างเฉพาะภาษีของปันผล/ดอกเบี้ย
    assert tail_mean(taxed, flow) > tail_mean(base, flow)


def test_unemployment_erodes_skill_and_employment_restores_it() -> None:
    config = config_of(households={"skill_dispersion": 0.4, "skill_decay_rate": 0.1}, **LONG)
    state = run_julia_state(config, 5).state
    skill, base = state["households.skill"], state["households.skill_base"]
    employer = state["households.employer"]
    assert np.all(skill <= base * (1 + 1e-12))
    assert np.all(skill >= 0.5 * base * (1 - 1e-12))  # พื้น φ = 0.5 ของทักษะตั้งต้น
    assert np.any(skill < base)  # มีคนที่ทักษะเสื่อมแล้ว
    assert np.mean(skill[employer == -1] / base[employer == -1]) < np.mean(
        skill[employer >= 0] / base[employer >= 0]
    )  # คนว่างงานมีทักษะเหลือสัดส่วนต่ำกว่าคนมีงาน
    assert float(run_julia(config, 5).macro["skill_loss"].iloc[-1]) > 0.0


def test_the_skill_state_exists_only_when_decay_is_on() -> None:
    assert "households.skill_base" not in state_after(2, **SKILLED)
    on = state_after(2, households={"skill_decay_rate": 0.05})
    assert "households.skill_base" in on and "households.skill" in on
    assert "skill_loss" not in run_julia(config_of(**SKILLED), 3).macro.columns


def test_a_skill_decay_of_zero_changes_nothing() -> None:
    zero = run_julia(config_of(households={"skill_dispersion": 0.4, "skill_decay_rate": 0.0}), 4)
    default = run_julia(config_of(households={"skill_dispersion": 0.4}), 4)
    assert zero.macro.equals(default.macro)


def test_the_tax_and_skill_decay_parameters_are_fixed_where_the_mechanism_needs_it() -> None:
    config = config_of()
    with pytest.raises(ValueError, match="เปลี่ยนกลาง run ไม่ได้"):
        set_parameter(config, "households.skill_decay_rate", 0.1)
    with pytest.raises(ValueError, match="< 1"):
        config_of(government={"income_tax_rate": 0.8, "income_tax_top_surcharge": 0.3})


# ---------------------------------------------------------------------------
# ตลาดหุ้นของ firm (Plan.md §5.19)
# ---------------------------------------------------------------------------

EQUITY = {"equity_market": {"enabled": True}}


def test_the_equity_market_runs_balanced_and_the_share_stock_matches_across_sectors() -> None:
    state = state_after(25, **EQUITY)
    assert np.isclose(
        np.sum(state["ledger.stocks.hh_equity"]),
        np.sum(state["ledger.stocks.firm_equity_liab"]),
        rtol=1e-12,
    )
    assert np.all(state["ledger.stocks.firm_equity_liab"] >= 0.0)
    assert 0.0 < float(state["firms.equity_q"]) < 5.0


def test_the_equity_stocks_exist_only_when_the_market_is_on() -> None:
    assert "ledger.stocks.hh_equity" not in state_after(2)
    assert "firms.equity_q" not in state_after(2)
    on = state_after(2, **EQUITY)
    assert "ledger.stocks.hh_equity" in on and "households.equity_weight" in on


def test_shares_are_held_in_fixed_proportions_and_start_at_book_value() -> None:
    first = state_after(1, **EQUITY)
    later = state_after(12, **EQUITY)
    assert np.array_equal(first["households.equity_weight"], later["households.equity_weight"])
    assert np.isclose(np.sum(first["households.equity_weight"]), 1.0, rtol=1e-12)
    # ตอนเริ่ม q = q₀ = 1: ราคาตลาด = มูลค่าตามบัญชี ส่วนต่างที่ wealth effect ใช้จึงเป็น 0
    macro = run_julia(config_of(**EQUITY), 3).macro
    assert np.isclose(macro["equity_q"].iloc[0], 1.0, atol=1e-12)
    assert "equity_q" not in run_julia(config_of(), 3).macro.columns


def test_a_higher_interest_rate_lowers_the_share_price_and_the_calibrated_premium_is_positive() -> (
    None
):
    config = config_of(**EQUITY, simulation={"periods": 40, "burn_in": 5})
    base = run_julia(config, 5).macro
    data = config.model_dump()
    data["interventions"] = [
        {
            "parameter": "central_bank.policy_rate_annual",
            "start": 20,
            "value": config.central_bank.policy_rate_annual + 0.05,
        }
    ]
    hiked = run_julia(ModelConfig.model_validate(data), 5).macro
    assert np.allclose(base["equity_q"].iloc[:20], hiked["equity_q"].iloc[:20], rtol=0, atol=1e-12)
    assert hiked["equity_q"].iloc[30] < base["equity_q"].iloc[30]
    assert base["equity_premium_annual"].iloc[-1] > 0.0


def test_the_equity_options_that_set_the_start_are_fixed_but_the_wealth_effect_can_change() -> None:
    config = config_of()
    for name in ("equity_market.enabled", "equity_market.tobin_q0"):
        with pytest.raises(ValueError, match="เปลี่ยนกลาง run ไม่ได้"):
            set_parameter(config, name, 1.0 if name.endswith("q0") else True)
    set_parameter(config, "equity_market.wealth_effect", 0.3)
