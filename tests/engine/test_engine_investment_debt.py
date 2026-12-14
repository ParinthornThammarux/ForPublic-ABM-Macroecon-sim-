"""สินเชื่อลงทุนตามสัดส่วนเป้า (Plan.md §5.24: `firms.investment_debt_share` θ_I) บน Julia engine

run ที่จบแปลว่า SFC ผ่านทุกไตรมาส (Julia ตรวจในตัว) ปิด (θ_I = 0) ต้องเหมือนเดิมทุกบิต ซึ่ง golden regression และ
snapshot ตรวจอยู่แล้ว ที่นี่ตรวจพฤติกรรมเมื่อเปิด
"""

from pathlib import Path

import pandas as pd
import pytest

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia

ROOT = Path(__file__).resolve().parents[2]


def calibrated(periods: int, **firms: object) -> ModelConfig:
    """ฐานจริง (firm มีเงินฝากเกินค่าลงทุน: กฎเดิมไม่กู้เพื่อลงทุน) ที่ run สั้น"""
    data = load_config(ROOT / "configs" / "calibrated.toml").model_dump()
    data["simulation"] = {**data["simulation"], "periods": periods, "burn_in": 20}
    data["firms"] = {**data["firms"], **firms}
    return ModelConfig.model_validate(data)


@pytest.fixture(scope="module")
def runs() -> dict[float, pd.DataFrame]:
    return {
        theta: run_julia(calibrated(80, investment_debt_share=theta), 101).macro
        for theta in (0.0, 0.5)
    }


def test_firms_borrow_part_of_their_investment_even_when_they_hold_enough_deposits(
    runs: dict[float, pd.DataFrame],
) -> None:
    off, on = runs[0.0], runs[0.5]
    late = slice(40, None)
    assert on["loans"].iloc[late].mean() > 1.05 * off["loans"].iloc[late].mean()


def test_the_share_must_be_a_fraction() -> None:
    with pytest.raises(ValueError):
        calibrated(30, investment_debt_share=1.5)
