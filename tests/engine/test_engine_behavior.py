"""พฤติกรรมระดับโมเดลของ Julia engine ที่เรียกจาก Python (Plan.md §1.5 M7)

แทน test ระดับ `Model` ของ Python core ที่เลิกใช้ (ดูตารางใน Plan.md §1.5 M7: test ที่ย้ายและที่ปลด) Julia ตรวจ
SFC invariants ทุกไตรมาสในตัว (run พังด้วย `EngineError(kind="sfc")`) ดังนั้น run ที่จบแปลว่าบัญชีสมดุลทุก period
สมการของแต่ละกฎและบัญชีทดสอบฝั่ง Julia (`src/julia/ABMEngine/test/`) ส่วนความตรงกับ Python core เดิมทุกบิต
ตรวจด้วย
golden fixture (`test_engine_golden.py` และ `run_parity.jl`)
"""

import numpy as np
import pytest

from abm.config import ModelConfig
from abm.engine.run import EngineError, run_julia, run_julia_many, run_julia_state

SMALL = {
    "population": {"n_households": 300, "n_cfirms": 15, "n_kfirms": 3, "n_banks": 3},
    "simulation": {"periods": 30, "burn_in": 5},
}

# ตัวเลือกแต่ละอย่างของโมเดล: ต้องรันครบโดยบัญชีสมดุลทุกไตรมาส
OPTIONS = {
    "closed": {},
    "no_capital": {"population": {"n_households": 300, "n_cfirms": 15, "n_kfirms": 0}},
    "stress": {
        "initial": {"loan_to_wage_bill": 1.5},
        "banks": {"dscr_min": 0.0, "max_firm_leverage": 0.99},
        "central_bank": {"policy_rate_annual": 0.12},
    },
    "bail_in": {
        "initial": {"loan_to_wage_bill": 1.5},
        "banks": {"dscr_min": 0.0, "max_firm_leverage": 0.99, "resolution": "bail_in"},
        "central_bank": {"policy_rate_annual": 0.12},
    },
    "taylor_and_fiscal_rule": {
        "government": {"purchases_share": 0.02, "fiscal_rule": "debt_target"},
        "central_bank": {"rule": "taylor"},
    },
    "open_economy": {"open_economy": {"enabled": True}},
    "household_credit": {"household_credit": {"enabled": True}},
    "pd_rationing": {"banks": {"credit_rationing": "pd"}},
    "pd_leverage": {"banks": {"credit_rationing": "pd", "pd_leverage_weight": 4.0}},
    "voluntary_exit": {"firms": {"exit_loss_quarters": 2, "fire_sale": True}},
    "voluntary_exit_without_fire_sale": {"firms": {"exit_loss_quarters": 2}},
    "fire_sale": {"firms": {"fire_sale": True}},
    "fire_sale_depth": {
        "firms": {"fire_sale": True, "fire_sale_depth_impact": 50.0, "fire_sale_depth_normal": 0.0}
    },
    "investment_debt_share": {"firms": {"investment_debt_share": 0.5}},
    "investment_debt_share_pd": {
        "firms": {"investment_debt_share": 1.0},
        "banks": {"credit_rationing": "pd"},
    },
    "investment_cash_flow": {
        "firms": {
            "investment_excludes_deposit_interest": True,
            "investment_leverage_interest_weight": 7.0,
            "investment_interest_multiplier": 1.0,
        }
    },
}


def config_of(**sections: dict[str, object]) -> ModelConfig:
    values: dict[str, dict[str, object]] = {k: dict(v) for k, v in SMALL.items()}
    for name, update in sections.items():
        values[name] = {**values.get(name, {}), **update}
    return ModelConfig.model_validate(values)


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_runs_to_the_end_with_the_accounts_balanced_each_quarter(option: str) -> None:
    config = config_of(**OPTIONS[option])
    macro = run_julia(config, 1).macro  # SFC ไม่ผ่านที่ไตรมาสใด → EngineError(kind="sfc")
    assert len(macro) == config.simulation.periods
    assert np.isfinite(macro["gdp_nominal"]).all() and (macro["gdp_nominal"] > 0).all()


def test_the_same_seed_gives_the_same_economy_and_another_seed_a_different_one() -> None:
    config = config_of()
    first, again, other = (run_julia_many(config, [seed])[0] for seed in (1, 1, 2))
    assert first.final_digest == again.final_digest
    assert np.array_equal(
        first.result.macro.to_numpy(), again.result.macro.to_numpy(), equal_nan=True
    )
    assert first.final_digest != other.final_digest


def test_results_do_not_depend_on_how_many_workers_run_them() -> None:
    config = config_of()
    serial = run_julia_many(config, [1, 2, 3], n_jobs=1)
    parallel = run_julia_many(config, [3, 1, 2], n_jobs=2)
    assert [r.final_digest for r in serial] == [
        parallel[1].final_digest,
        parallel[2].final_digest,
        parallel[0].final_digest,
    ]


def test_a_stressed_economy_has_firm_and_bank_failures_that_a_healthy_one_does_not() -> None:
    healthy = run_julia(config_of(), 1).macro
    stress = {
        **OPTIONS["stress"],
        "population": {"n_households": 400, "n_cfirms": 20, "n_kfirms": 0, "n_banks": 5},
    }
    stressed = run_julia(config_of(**stress), 1).macro
    assert healthy["firm_failures"].sum() == 0
    assert stressed["firm_failures"].sum() > 0 and stressed["bank_failures"].sum() > 0
    assert stressed["bank_loan_losses"].sum() > 0


def test_a_closed_economy_has_no_flows_with_the_rest_of_the_world() -> None:
    closed = run_julia(config_of(), 1).macro
    for column in ("exports_nominal", "imports_nominal", "trade_balance", "row_account"):
        assert (closed[column] == 0).all()
    opened = run_julia(config_of(**OPTIONS["open_economy"]), 1).macro
    assert (opened["exports_nominal"] > 0).all() and (opened["imports_nominal"] > 0).all()


def test_a_policy_rate_intervention_takes_effect_in_its_quarter_and_not_before() -> None:
    hike = [{"parameter": "central_bank.policy_rate_annual", "start": 15, "value": 0.08}]
    base = run_julia(config_of(), 1).macro
    config = ModelConfig.model_validate({**config_of().model_dump(), "interventions": hike})
    scenario = run_julia(config, 1).macro
    assert np.array_equal(
        base["policy_rate"][:15], scenario["policy_rate"][:15]
    )  # CRN: เหมือนกันก่อน t₀
    assert (scenario["policy_rate"][15:] > base["policy_rate"][15:]).all()


def test_the_final_state_is_exposed_by_name_for_analysis() -> None:
    run = run_julia_state(config_of(), 1)
    assert run.state is not None
    stocks = {k: v for k, v in run.state.items() if k.startswith("ledger.stocks.")}
    assert {"ledger.stocks.hh_deposit", "ledger.stocks.bank_loans"} <= set(stocks)
    loans = run.state["ledger.stocks.firm_loans"].sum() + run.state["ledger.stocks.hh_loans"].sum()
    assert run.state["ledger.stocks.bank_loans"].sum() == pytest.approx(loans, rel=1e-12)


def test_an_economy_that_cannot_start_is_reported_as_a_value_error_not_a_crash() -> None:
    impossible = config_of(
        government={"public_employment_share": 0.12, "income_tax_rate": 0.5},
    )
    with pytest.raises(ValueError, match="markup"):
        run_julia(impossible, 1)


def test_an_unknown_rule_name_is_refused_when_the_config_is_built() -> None:
    with pytest.raises(ValueError, match="future_rate"):
        config_of(central_bank={"rule": "future_rate"})


def test_engine_errors_carry_their_kind() -> None:
    error = EngineError("x", "sfc")
    assert error.kind == "sfc" and EngineError("x").kind == "error"


def test_indebted_firms_cut_investment_more_once_the_leverage_interest_weight_is_on() -> None:
    """Plan.md §5.12.1: β (L/V)(r^L − r^L₀) กัดการลงทุนของ firm ที่เป็นหนี้ และเป็นศูนย์ก่อนขึ้นดอกเบี้ย"""
    hike = [{"parameter": "central_bank.policy_rate_annual", "start": 15, "value": 0.08}]

    def investment(weight: float) -> np.ndarray:
        firms = {"investment_leverage_interest_weight": weight}
        config = config_of(firms=firms)
        config = ModelConfig.model_validate({**config.model_dump(), "interventions": hike})
        return run_julia(config, 1).macro["investment_real"].to_numpy()

    off, on = investment(0.0), investment(20.0)
    assert np.array_equal(off[:15], on[:15])  # r^L = r^L₀ ก่อน t₀: ไม่กระทบอะไร (CRN)
    assert on[15:25].sum() < off[15:25].sum()  # หลังขึ้นดอกเบี้ย firm ที่เป็นหนี้ลงทุนน้อยลง


def test_the_leverage_weight_of_pd_lowers_risk_aversion_by_the_initial_leverage_only() -> None:
    """Plan.md §5.17.1: ς ที่หาจาก steady state หัก γ·lev₀ ให้ firm ตัวแทนเริ่มที่ pr⁰ เท่าเดิม

    lev₀ ไม่ขึ้นกับ γ: ς ลดลงเป็นเส้นตรงตาม γ และความชัน lev₀ อยู่ใน (0, 1)"""

    def aversion(weight: float) -> np.ndarray:
        banks = {"credit_rationing": "pd", "pd_leverage_weight": weight}
        config = config_of(banks=banks, simulation={"periods": 2, "burn_in": 1})
        state = run_julia_state(config, 1).state
        return np.array(
            [state["firms.pd_risk_aversion_consumption"], state["firms.pd_risk_aversion_capital"]]
        )

    base, two, eight = aversion(0.0), aversion(2.0), aversion(8.0)
    slope = (base - two) / 2.0
    assert np.allclose((base - eight) / 8.0, slope, rtol=1e-12)
    assert np.all((slope > 0.0) & (slope < 1.0))
