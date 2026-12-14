"""Config ระดับ A ของโมเดล aggregate (Plan.md §10.1): ไม่มีสินเชื่อ/ทุน/ดอกเบี้ย และ SFC ผ่าน

เงื่อนไขที่โมเดล Julia (`analysis/aggregate/julia/`) พึ่งพา: ถ้าข้อใดพัง สมการข้อ 2 ใน §10.1 ใช้เทียบกับ
ABM ไม่ได้ (firm ที่กู้ได้ต้องมีตัวแปร d_f และหนี้เพิ่ม)
"""

from pathlib import Path

import numpy as np
import pytest

from abm.config import load_config
from abm.engine.run import run_julia

CONFIG = Path(__file__).parents[2] / "configs" / "test" / "aggregate_level_a.toml"


@pytest.fixture(scope="module")
def macro():
    config = load_config(CONFIG)
    small = config.population.model_copy(
        update={"n_households": 1000, "n_cfirms": 50, "n_kfirms": 0, "n_banks": 5}
    )
    sim = config.simulation.model_copy(update={"periods": 120, "burn_in": 20})
    # check_sfc_invariants = true (baseline): ถ้าบัญชีรั่ว run นี้ raise EngineError(kind="sfc")
    assert config.simulation.check_sfc_invariants
    return run_julia(config.model_copy(update={"population": small, "simulation": sim}), 42).macro


def test_no_credit_is_ever_demanded_or_granted(macro):
    assert macro["credit_demand"].abs().max() == 0.0
    assert macro["loans"].abs().max() == 0.0


def test_no_interest_flows_so_bank_profit_is_zero(macro):
    interest = [c for c in macro.columns if "interest" in c and c.startswith("flow_")]
    assert interest
    assert np.allclose(macro[interest].to_numpy(), 0.0, atol=1e-12)
    assert macro["bank_profit"].abs().max() == 0.0


def test_no_capital_sector(macro):
    assert macro["investment_nominal"].abs().max() == 0.0
    assert macro["capital_units"].abs().max() == 0.0
