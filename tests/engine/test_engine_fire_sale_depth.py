"""ความลึกของตลาดทุนมือสอง: ราคา fire sale ขึ้นกับปริมาณที่ขายพร้อมกัน (Plan.md §5.15.1)

ตรวจกับ engine จริงบนฐาน r6 จุด 0 (`variants/calibrated_r6_point0.toml`, 120 ไตรมาส:
มีไตรมาสที่ C-firm ล้มและขายทุน ~100 ไตรมาสต่อ run) ตรึงไว้ตั้งแต่รับจุด 119 ของ hhcredit_r10
เป็นฐาน (2026-12-12): ฐานใหม่ firm ล้มน้อยลง (0.48% เทียบ 0.80% ต่อ firm-ไตรมาส) ทุนที่ขาย
พร้อมกันจึงน้อยจนส่วนลดที่ κ = 10 เพิ่มเพียง ≈ 0.03 และที่ κ = 1000 บางไตรมาสไม่ชนเพดาน
test ของกลไกไม่ควรพังตามระดับอัตราล้มของฐาน (ตัวเลือกนี้ปิดใน calibrated.toml):
(1) κ = `fire_sale_depth_impact` = 0 → ส่วนลดที่ใช้จริง = ι คงที่ทุกไตรมาส และผลทั้งโมเดลตรงกับ config ที่ไม่ตั้งค่า
    เลยทุกบิต (ส่วน "ปิด = เหมือนเดิมทุกบิต" ของ golden ตรวจที่ `run_parity.jl`: job เดิมไม่มี field นี้)
(2) κ > 0 → ส่วนลดอยู่ใน [ι, ι̅] เสมอ ลึกขึ้นเมื่อขายมาก และ run จบโดยบัญชีสมดุลทุกไตรมาส
    (Julia ตรวจ SFC ในตัว: พัง = `EngineError`)
(3) ปริมาณไม่เกินระดับปกติ s₀ → ส่วนลดปกติ ι (สมการเอง: `rules_tests.jl`)
ส่วนลดที่ใช้จริงอ่านจากเมตริกเดิม: 1 − fire_sale_proceeds ÷ fire_sale_book_value (เพดานเงินของ HH ไม่จับที่ขนาดนี้)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia

ROOT = Path(__file__).resolve().parents[2]
SEED = 7
PERIODS = 120


def config_with(**firms: float) -> ModelConfig:
    data = load_config(ROOT / "configs" / "variants" / "calibrated_r6_point0.toml").model_dump()
    data["interventions"] = []
    data["simulation"] = {**data["simulation"], "periods": PERIODS, "burn_in": 5}
    data["firms"] = {**data["firms"], "fire_sale": True, **firms}
    return ModelConfig.model_validate(data)


# ι ของฐานที่ตรึง (r6 จุด 0: 0.512896)
HAIRCUT = config_with().firms.fire_sale_haircut


def macro_of(**firms: float) -> pd.DataFrame:
    return run_julia(config_with(**firms), SEED).macro


def effective_discount(macro: pd.DataFrame) -> np.ndarray:
    """ส่วนลดที่ใช้จริงของไตรมาสที่มีการขายทุน"""
    book = macro["fire_sale_book_value"].to_numpy()
    proceeds = macro["fire_sale_proceeds"].to_numpy()
    sold = book > 0
    return 1.0 - proceeds[sold] / book[sold]


@pytest.fixture(scope="module")
def fixed() -> pd.DataFrame:
    return macro_of(fire_sale_depth_impact=0.0)


@pytest.fixture(scope="module")
def deep() -> pd.DataFrame:
    # κ = 10 (เดิม 50): บนฐานที่ calibrate ใหม่ 2026-12-11 firm ล้มมากขึ้น ที่ κ = 50 ส่วนลดชนเพดาน ι̅ ใน
    # 85/106 ไตรมาสที่ขาย อันดับจึงเสมอกันเกือบหมด κ = 10 ชนเพดาน 17/103 ไตรมาส
    return macro_of(fire_sale_depth_impact=10.0, fire_sale_depth_normal=0.0)


def test_a_zero_depth_impact_sells_at_the_fixed_haircut_every_quarter(fixed: pd.DataFrame) -> None:
    discount = effective_discount(fixed)
    assert discount.size >= 10, "run นี้ต้องมีการขายทุนพอให้ตรวจ"
    assert np.allclose(discount, HAIRCUT, atol=1e-12)


def test_a_zero_depth_impact_is_identical_to_not_setting_it_at_all(fixed: pd.DataFrame) -> None:
    unset = run_julia(config_with(), SEED).macro  # ใช้ค่าเริ่มต้นของ schema (κ = 0)
    # s₀ ไม่มีผลเมื่อ κ = 0
    other_normal = macro_of(fire_sale_depth_impact=0.0, fire_sale_depth_normal=0.01)
    pd.testing.assert_frame_equal(fixed, unset, check_exact=True)
    pd.testing.assert_frame_equal(fixed, other_normal, check_exact=True)


def test_a_depth_impact_deepens_the_discount_but_never_beyond_the_cap(deep: pd.DataFrame) -> None:
    discount = effective_discount(deep)
    assert discount.size >= 10
    assert discount.min() >= HAIRCUT - 1e-12  # ไม่ต่ำกว่าส่วนลดปกติ ι
    assert discount.max() <= 0.95 + 1e-12  # ไม่เกินขอบบน ι̅ (ราคาไม่เป็นศูนย์)
    assert discount.mean() > HAIRCUT + 0.1  # κ = 10, s₀ = 0 ลึกกว่าส่วนลดคงที่ชัดเจน
    assert discount.std() > 0.01  # ขยับตามปริมาณที่ขาย ไม่ใช่ค่าคงที่


def test_the_discount_is_deeper_in_quarters_when_more_capital_is_sold(deep: pd.DataFrame) -> None:
    book = deep["fire_sale_book_value"].to_numpy()
    sold = book > 0
    discount = effective_discount(deep)
    # อันดับของปริมาณที่ขาย (มูลค่าตามบัญชี) กับอันดับของส่วนลด: สัมพันธ์เชิงบวกชัด
    # (ปริมาณเทียบเงินฝากรวมของ HH ที่เปลี่ยนช้า จึงเกือบเป็นฟังก์ชันของปริมาณที่ขาย)
    rank = lambda v: pd.Series(v).rank().to_numpy()  # noqa: E731
    assert np.corrcoef(rank(book[sold]), rank(discount))[0, 1] > 0.8


def test_sales_within_the_normal_depth_keep_the_normal_discount() -> None:
    # s₀ สูงกว่าปริมาณที่เป็นไปได้
    macro = macro_of(fire_sale_depth_impact=50.0, fire_sale_depth_normal=0.5)
    discount = effective_discount(macro)
    assert discount.size >= 10
    assert np.allclose(discount, HAIRCUT, atol=1e-12)


def test_the_maximum_discount_cannot_be_below_the_base_haircut() -> None:
    with pytest.raises(ValidationError, match="fire_sale_haircut_max"):
        config_with(fire_sale_haircut=0.6, fire_sale_haircut_max=0.5)


def test_a_very_deep_market_impact_still_runs_with_balanced_books() -> None:
    """κ สูงมากจน ι_t ติดขอบบนเกือบทุกไตรมาส: บัญชียังสมดุล (run จบ) และราคาไม่เป็นศูนย์"""
    macro = macro_of(fire_sale_depth_impact=1000.0, fire_sale_depth_normal=0.0)
    discount = effective_discount(macro)
    assert discount.size >= 10
    assert np.allclose(discount, 0.95, atol=1e-9)
    assert (macro["fire_sale_proceeds"] > 0).any()
