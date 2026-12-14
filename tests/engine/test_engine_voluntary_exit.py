"""การเลิกกิจการโดยสมัครใจ (Plan.md §5.23: `firms.exit_loss_quarters`) บน Julia engine

run ที่จบแปลว่า SFC ผ่านทุกไตรมาส (Julia ตรวจในตัว) ปิด (k = 0) ต้องเหมือนเดิมทุกบิต ซึ่ง golden regression และ
snapshot ตรวจอยู่แล้ว ที่นี่ตรวจพฤติกรรมเมื่อเปิด
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia
from abm.policy.interventions import set_parameter

ROOT = Path(__file__).resolve().parents[2]


def calibrated(periods: int, **firms: object) -> ModelConfig:
    """ฐานจริง (มี firm ขาดทุนต่อเนื่องและล้มจริง) ที่ run สั้น"""
    data = load_config(ROOT / "configs" / "calibrated.toml").model_dump()
    data["simulation"] = {**data["simulation"], "periods": periods, "burn_in": 20}
    data["firms"] = {**data["firms"], **firms}
    return ModelConfig.model_validate(data)


@pytest.fixture(scope="module")
def runs() -> dict[int, pd.DataFrame]:
    return {k: run_julia(calibrated(160, exit_loss_quarters=k), 101).macro for k in (0, 4)}


def test_owners_close_losing_firms_that_can_still_repay_and_the_bank_is_repaid_in_full(
    runs: dict[int, pd.DataFrame],
) -> None:
    macro = runs[4]
    assert macro["firm_exits"].sum() > 0
    # V^liq ≥ L: bank ได้คืนครบ (ส่วนที่ขาดได้เฉพาะเมื่อเพดาน wealth ของผู้ซื้อทุนจับ: ไม่ใช่ที่ฐานนี้)
    assert macro["firm_exit_loss"].sum() <= 1e-9 * macro["loans"].mean()


def test_closed_firms_are_not_counted_as_bankruptcies_or_bank_defaults(
    runs: dict[int, pd.DataFrame],
) -> None:
    off, on = runs[0], runs[4]
    assert "firm_exits" not in off.columns  # ปิด = ไม่มีคอลัมน์ใหม่ (macro เดิม)
    assert not np.array_equal(off["firm_failures"], on["firm_failures"])
    # ความสูญเสียต่อหนี้ที่ผิดนัด (λ) นับเฉพาะ firm ที่ล้มละลาย: firm ที่เลิกเองไม่เพิ่ม exposure ที่ไม่มี loss
    exposure = on["firm_default_exposure"].to_numpy()
    no_failure = on["firm_failures"].to_numpy() == 0
    assert np.all(exposure[no_failure] == 0.0)


def test_the_exit_rule_is_fixed_at_the_start_of_a_run() -> None:
    with pytest.raises(ValueError, match="เปลี่ยนกลาง run ไม่ได้"):
        set_parameter(calibrated(30), "firms.exit_loss_quarters", 4)
