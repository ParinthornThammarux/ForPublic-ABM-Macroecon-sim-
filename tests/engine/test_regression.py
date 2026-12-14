"""Golden regression: seed คงที่ต้องได้ผลตรงกับ snapshot (CLAUDE.md: Testing tiers)

รันบน Julia engine (snapshot สร้างจาก Python core ก่อน M7 และ Julia ให้ผลตรงทุกบิต จึงยังใช้เทียบได้ที่ rtol
1e-9)

pin 6 สถานการณ์: `baseline` (เศรษฐกิจไม่มีทุน ไม่มีการล้มละลาย), `stress` (firm ล้มพร้อมกัน bank ล้ม
และถูก bail-out), `policy` (Taylor rule, fiscal rule, gov purchases และ intervention หลายแบบ),
`capital` (K-firm, ทุนแบบ batch, investment และ K-goods market) และ `open` (RoW เปิดและค่าเงินอ่อนถาวร:
Phase 6) เพราะ baseline อย่างเดียวไม่คุ้มครองกลไกล้มละลาย การแก้ไข bank, policy layer, capital sector
และภาคต่างประเทศเลย

สถานการณ์ที่ 6 `shock` (shock ร่วมของการบริโภค: Plan.md §5.22) และ 7 `shock_investment`
(เปิด shock ของแผนลงทุน §5.22.1 เพิ่มด้วย) **สร้างจาก Julia engine** ไม่ใช่ของ Python core เดิม
(เพิ่ม 2026-12-09 และ 2026-12-10 เป็น case ใหม่ตามกฎข้อ 9 ของ CLAUDE.md)
ส่วนอีก 5 สถานการณ์ข้างบนยังเป็นผลที่ตรงกับ Python core

พังเมื่อ (ก) เปลี่ยนโมเดลหรือค่า default โดยตั้งใจ → รัน `tests/engine/regenerate_snapshots.py` แล้วบอกใน
commit (ข) อัปเกรด numpy ทำให้ stream ของ Generator เปลี่ยน (NEP 19) → ตรวจ uv.lock ก่อน
(ค) เปลี่ยนโมเดลโดยไม่ตั้งใจ → นั่นคือ bug ที่ test นี้มีไว้จับ
"""

import json
from pathlib import Path

import numpy as np
import pytest

from abm.config import ModelConfig
from abm.engine.run import run_julia

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
SERIES = (
    "unemployment_rate",
    "vacancy_rate",
    "gdp_real",
    "gdp_nominal",
    "cpi",
    "inflation_qoq",
    "markup_mean",
    "inventory_units",
    "profit_total",
    "government_debt",
    "wealth_gini",
    "loans",
    "money",
    "credit_demand",
    "credit_granted",
    "loan_rate",
    "bank_capital_ratio_min",
    "bank_profit",
    "bank_loan_losses",
    "advances",
    "firm_failures",
    "bank_failures",
    "policy_rate",
    "bills_outstanding",
    "government_purchases_real",
    "public_employment_target",
    "investment_real",
    "capital_value",
    "depreciation_total",
    "utilization_mean",
    "price_domestic",
    "exports_nominal",
    "imports_nominal",
    "trade_balance",
    "row_account",
)
SCENARIOS = {
    "baseline": {"population": {"n_households": 400, "n_cfirms": 20}},
    "stress": {
        "population": {"n_households": 400, "n_cfirms": 20},
        "initial": {"loan_to_wage_bill": 1.5},
        "banks": {"dscr_min": 0.0, "max_firm_leverage": 0.99},
        "central_bank": {"policy_rate_annual": 0.12},
    },
    "capital": {
        "population": {"n_households": 400, "n_cfirms": 20, "n_kfirms": 4},
        "firms": {
            "markup_shock_max": 0.015,
            "wage_indexation_annual": 0.03,
            "dividend_payout": 0.9,
        },
        "banks": {"dividend_payout": 0.6},
        "interventions": [
            {"parameter": "central_bank.policy_rate_annual", "start": 30, "value": 0.05},
        ],
    },
    "open": {
        "population": {"n_households": 400, "n_cfirms": 20, "n_kfirms": 4},
        "firms": {
            "markup_shock_max": 0.015,
            "wage_indexation_annual": 0.03,
            "dividend_payout": 0.9,
        },
        "banks": {"dividend_payout": 0.6},
        "open_economy": {"enabled": True, "foreign_inflation_annual": 0.0252},
        "interventions": [
            {"parameter": "open_economy.exchange_rate_index", "start": 30, "value": 1.1},
        ],
    },
    "policy": {
        "population": {"n_households": 400, "n_cfirms": 20},
        "government": {
            "purchases_share": 0.02,
            "fiscal_rule": "deficit_cap",
            "deficit_cap_ratio": 0.0,
            "fiscal_adjustment_speed": 0.05,
        },
        "central_bank": {"rule": "taylor"},
        "interventions": [
            {"parameter": "government.income_tax_rate", "start": 20, "value": 0.15},
            {
                "parameter": "central_bank.natural_rate_annual",
                "start": 30,
                "end": 45,
                "value": 0.04,
            },
            {"parameter": "banks.loan_spread_annual", "start": 35, "value": 0.04},
        ],
    },
    # case ใหม่ของ Julia (ไม่มีใน Python core): shock ร่วมของการบริโภคเปิดพร้อม intervention ที่ t = 30
    "shock": {
        "population": {"n_households": 400, "n_cfirms": 20, "n_kfirms": 4},
        "firms": {
            "markup_shock_max": 0.015,
            "wage_indexation_annual": 0.03,
            "dividend_payout": 0.9,
        },
        "banks": {"dividend_payout": 0.6},
        "aggregate_shock": {"consumption_sigma": 0.03, "consumption_persistence": 0.9},
        "interventions": [
            {"parameter": "government.income_tax_rate", "start": 30, "value": 0.15},
        ],
    },
    # case ใหม่ของ Julia: shock ของแผนลงทุน (§5.22.1) เปิดพร้อม shock ของการบริโภค (เพิ่ม 2026-12-10)
    "shock_investment": {
        "population": {"n_households": 400, "n_cfirms": 20, "n_kfirms": 4},
        "firms": {
            "markup_shock_max": 0.015,
            "wage_indexation_annual": 0.03,
            "dividend_payout": 0.9,
        },
        "banks": {"dividend_payout": 0.6},
        "aggregate_shock": {
            "consumption_sigma": 0.03,
            "consumption_persistence": 0.9,
            "investment_sigma": 0.06,
            "investment_persistence": 0.9,
        },
        "interventions": [
            {"parameter": "government.income_tax_rate", "start": 30, "value": 0.15},
        ],
    },
}


def snapshot_path(scenario: str) -> Path:
    return SNAPSHOT_DIR / f"phase5_{scenario}_seed42.json"


def golden_config(scenario: str) -> ModelConfig:
    return ModelConfig.model_validate(
        {**SCENARIOS[scenario], "simulation": {"periods": 60, "burn_in": 10}}
    )


def golden_run(scenario: str, seed: int = 42) -> dict:
    macro = run_julia(golden_config(scenario), seed).macro
    extra = [c for c in ("aggregate_shock", "investment_shock") if c in macro.columns]
    names = (*SERIES, *extra)
    return {
        "seed": seed,
        "index": macro.index.tolist(),
        "series": {name: macro[name].tolist() for name in names},
    }


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_seed_42_reproduces_the_stored_snapshot(scenario: str) -> None:
    path = snapshot_path(scenario)
    assert path.exists(), "ไม่มี snapshot: รัน uv run python tests/engine/regenerate_snapshots.py"
    expected = json.loads(path.read_text())
    actual = golden_run(scenario)
    assert actual["index"] == expected["index"]
    assert actual["series"].keys() == expected["series"].keys()
    for name in expected["series"]:
        np.testing.assert_allclose(
            actual["series"][name],
            expected["series"][name],
            rtol=1e-9,
            atol=1e-12,
            err_msg=f"{scenario}/{name} ต่างจาก snapshot (ดูข้อความใน docstring ของไฟล์นี้)",
        )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_a_different_seed_does_not_match_the_snapshot(scenario: str) -> None:
    """กันกรณี snapshot ไม่ไวต่อ seed (เช่น series ที่ไม่ขึ้นกับเลขสุ่มเลย)"""
    expected = json.loads(snapshot_path(scenario).read_text())
    other = run_julia(golden_config(scenario), 43).macro
    assert not np.allclose(other["gdp_real"], expected["series"]["gdp_real"], rtol=1e-9)


def test_the_stress_snapshot_really_exercises_failures_and_resolution() -> None:
    """snapshot ของ stress ต้องครอบคลุมกลไกที่ baseline ไม่แตะ ไม่เช่นนั้นไม่มีประโยชน์"""
    series = json.loads(snapshot_path("stress").read_text())["series"]
    assert sum(series["firm_failures"]) > 0
    assert sum(series["bank_failures"]) > 0
    assert sum(series["bank_loan_losses"]) > 0
    baseline = json.loads(snapshot_path("baseline").read_text())["series"]
    assert sum(baseline["firm_failures"]) == 0


def test_the_policy_snapshot_really_exercises_the_policy_layer() -> None:
    """baseline ไม่แตะ Taylor rule, fiscal rule และ gov purchases: snapshot ของ policy ต้องแตะ"""
    series = json.loads(snapshot_path("policy").read_text())["series"]
    assert np.ptp(series["policy_rate"]) > 0.001
    assert min(series["public_employment_target"]) < 0.2
    assert min(series["government_purchases_real"]) > 0
    assert min(series["bills_outstanding"]) > 0
    baseline = json.loads(snapshot_path("baseline").read_text())["series"]
    assert max(baseline["government_purchases_real"]) == 0
    assert np.ptp(baseline["policy_rate"]) == 0


def test_the_capital_snapshot_really_exercises_the_capital_sector() -> None:
    series = json.loads(snapshot_path("capital").read_text())["series"]
    assert min(series["investment_real"]) > 0
    assert min(series["depreciation_total"]) > 0
    assert min(series["capital_value"]) > 0
    assert 0.5 < np.mean(series["utilization_mean"]) <= 1.0
    baseline = json.loads(snapshot_path("baseline").read_text())["series"]
    assert max(baseline["investment_real"]) == 0
    assert max(baseline["capital_value"]) == 0


def test_the_open_snapshot_really_exercises_the_rest_of_world() -> None:
    """เศรษฐกิจปิดทุกแบบต้องไม่มี flow กับ RoW ส่วน `open` ต้องค้าขายและเคลื่อนไหวหลังค่าเงินอ่อน"""
    series = json.loads(snapshot_path("open").read_text())["series"]
    assert min(series["exports_nominal"]) > 0
    assert min(series["imports_nominal"]) > 0
    assert np.ptp(series["row_account"]) > 0
    assert series["trade_balance"][30] > series["trade_balance"][29]  # ส่งออกเพิ่มทันทีหลัง e ↑
    for scenario in ("baseline", "stress", "policy", "capital"):
        closed = json.loads(snapshot_path(scenario).read_text())["series"]
        for name in ("exports_nominal", "imports_nominal", "trade_balance", "row_account"):
            assert max(np.abs(closed[name])) == 0.0
        assert closed["price_domestic"] == closed["cpi"]


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("name", SERIES)
def test_every_snapshot_series_is_finite_where_defined(scenario: str, name: str) -> None:
    values = np.array(json.loads(snapshot_path(scenario).read_text())["series"][name], dtype=float)
    assert np.isfinite(values[~np.isnan(values)]).all()


def test_the_shock_snapshot_really_exercises_the_aggregate_shock() -> None:
    """z_t ต้องเริ่มที่ 0 และเคลื่อนไหวจริง; เศรษฐกิจอื่นทุกแบบต้องไม่มีคอลัมน์นี้"""
    series = json.loads(snapshot_path("shock").read_text())["series"]
    assert series["aggregate_shock"][0] == 0.0
    assert np.ptp(series["aggregate_shock"]) > 0.02
    for other in ("baseline", "capital", "open", "policy", "stress"):
        assert "aggregate_shock" not in json.loads(snapshot_path(other).read_text())["series"]


def test_the_shock_investment_snapshot_really_exercises_both_shocks() -> None:
    """ζ_t และ z_t เริ่มที่ 0 เคลื่อนไหวจริงและเป็นคนละเส้น; เศรษฐกิจที่ไม่เปิด S-I ต้องไม่มีคอลัมน์ ζ"""
    series = json.loads(snapshot_path("shock_investment").read_text())["series"]
    assert series["investment_shock"][0] == 0.0 and series["aggregate_shock"][0] == 0.0
    assert np.ptp(series["investment_shock"]) > 0.04
    assert not np.allclose(series["investment_shock"], series["aggregate_shock"])
    for other in ("baseline", "capital", "open", "policy", "stress", "shock"):
        assert "investment_shock" not in json.loads(snapshot_path(other).read_text())["series"]
