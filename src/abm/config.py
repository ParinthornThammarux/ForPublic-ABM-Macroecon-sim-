"""Schema ของ parameter ทั้งหมด (pydantic) โหลดจาก TOML

Golden rule ข้อ 6 (CLAUDE.md): ห้าม hard-code parameter ทุกค่าต้องอยู่ที่นี่ พร้อม
หน่วย ค่า default และแหล่งอ้างอิง/เหตุผล `param()` บังคับให้ระบุหน่วยกับแหล่งที่มา
และ `tests/model/test_config.py` ตรวจว่าไม่มี field ไหนตกหล่น

Golden rule ข้อ 8: rate ในโค้ดเป็น **รายไตรมาส** ถ้าจะให้ config รับเป็นรายปี ต้องแปลงที่
ไฟล์นี้จุดเดียว (ยังไม่มี parameter ประเภท rate ใน Phase 0)

Phase 0 มีแค่โครง: เพิ่ม parameter ของกฎพฤติกรรมพร้อมสมการใน Plan.md §5 ในแต่ละ phase
"""

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QUARTERS_PER_YEAR = 4


def annual_to_quarterly(rate: float) -> float:
    """แปลงอัตราดอกเบี้ย/spread รายปีเป็นรายไตรมาส (หารด้วย 4 ตาม Plan.md §5.6: r̄ = 0.03/4)

    CLAUDE.md golden rule ข้อ 8: rate ในโค้ดเป็นรายไตรมาส config รับรายปีและแปลงที่นี่จุดเดียว
    """
    return rate / QUARTERS_PER_YEAR


def quarterly_to_annual(rate: float) -> float:
    """ผกผันของ `annual_to_quarterly` (ใช้กับกฎนโยบายที่คำนวณเป็นรายปี: Plan.md §5.5)"""
    return rate * QUARTERS_PER_YEAR


def param[T](
    default: T,
    *,
    unit: str,
    source: str,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
) -> T:
    """สร้าง field ที่ต้องระบุหน่วยและแหล่งอ้างอิง/เหตุผล

    Args:
        default: ค่าเริ่มต้น
        unit: หน่วย เช่น "quarters", "agents" (ใช้ "flag" สำหรับ boolean)
        source: ที่มาของค่า เช่น "Plan.md §5.6" หรือ citation ของงานอ้างอิง
        gt, ge, lt, le: ขอบเขตที่ยอมรับ (ไม่ระบุ = ไม่จำกัด)
    """
    bounds = {"gt": gt, "ge": ge, "lt": lt, "le": le}
    constraints = {name: value for name, value in bounds.items() if value is not None}
    return Field(default, json_schema_extra={"unit": unit, "source": source}, **constraints)


class _Section(BaseModel):
    """ฐานของทุก section: ห้ามมี key แปลกปลอม (กัน typo) และแก้ค่าหลังโหลดไม่ได้

    config เป็น immutable เพื่อไม่ให้เกิดการเปลี่ยน state แบบซ่อน (golden rule ข้อ 10)
    ส่วน intervention ที่เปลี่ยนค่าตามเวลา (Phase 4) สร้าง config ใหม่ด้วย `model_copy`
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class SimulationConfig(_Section):
    """ความยาวของ simulation และการตรวจบัญชี"""

    periods: int = param(
        600, unit="quarters", source="Plan.md §5.6 (T): ค่าชั่วคราว ปรับใน Phase 8", gt=0
    )
    burn_in: int = param(
        200,
        unit="quarters",
        source="Plan.md §5.6 (burn-in): ช่วงที่ตัดทิ้งก่อนวิเคราะห์ ตรวจจริงใน Phase 8",
        ge=0,
    )
    check_sfc_invariants: bool = param(
        True,
        unit="flag",
        source="Plan.md §6.1 ข้อ 8: เปิดเป็นค่าเริ่มต้น และบังคับเปิดใน test",
    )

    @model_validator(mode="after")
    def _burn_in_must_leave_data_to_analyse(self) -> SimulationConfig:
        if self.burn_in >= self.periods:
            msg = f"burn_in ({self.burn_in}) ต้องน้อยกว่า periods ({self.periods})"
            raise ValueError(msg)
        return self


class PopulationConfig(_Section):
    """จำนวน agent ของแต่ละ sector (Plan.md §2.1)"""

    n_households: int = param(
        3000, unit="agents", source="Plan.md §5.6 (N_h): ค่าชั่วคราว ขนาดสุดท้ายตัดสินใน Phase 7", gt=0
    )
    n_cfirms: int = param(100, unit="agents", source="Plan.md §5.6 (N_f): ค่าชั่วคราว", gt=0)
    n_banks: int = param(
        10, unit="agents", source="Plan.md §5.6 (N_b); Caiani et al. (2016) Table 3", gt=0
    )
    n_kfirms: int = param(
        0,
        unit="agents",
        source=(
            "Plan.md §2.1, §5.12 (K-firm: 20–50; Caiani et al. 2016 Table 3 ใช้ 20) 0 = ไม่มี capital "
            "sector (เศรษฐกิจของ Phase 2–4: y = aN ไม่มี investment) baseline.toml ตั้งเป็น 20"
        ),
        ge=0,
    )


class FirmsConfig(_Section):
    """พฤติกรรมของ C-firm (Plan.md §5.1)"""

    expectation_speed: float = param(
        0.25,
        unit="fraction/quarter",
        source="Plan.md §5.6 (λ); Caiani et al. (2016) Table 3",
        gt=0,
        le=1,
    )
    inventory_target: float = param(
        0.10,
        unit="share of expected sales",
        source="Plan.md §5.6 (ν); Caiani et al. (2016) Table 3",
        ge=0,
    )
    markup_shock_max: float = param(
        0.05,
        unit="fraction",
        source="Plan.md §5.6 (δ_μ): FN_μ ~ U(0, δ_μ) ปรับ markup ต่อ period",
        gt=0,
        lt=1,
    )
    wage_shock_max: float = param(
        0.01,
        unit="fraction",
        source=(
            "Plan.md §5.6 (δ_w): FN_w ~ U(0, δ_w) ใช้ 0.01 แทน 0.02 ใน Phase 2 เพราะที่ 0.02 "
            "markup ไหลขึ้น (0.15 → 0.34) และ unemployment ขึ้นจาก 8% เป็น 15% ใน 400 period "
            "ที่ 0.01 นิ่ง (Plan.md §5.9 ตาราง sensitivity) ทบทวนใน Phase 8"
        ),
        gt=0,
        lt=1,
    )
    labor_productivity: float = param(
        1.0, unit="goods/worker/quarter", source="Plan.md §5.6 (a)", gt=0
    )
    liquidity_buffer: float = param(
        0.0,
        unit="share of wage bill",
        source=(
            "Plan.md §5.1 (σ): Phase 2 ใช้ 0 คือจ้างได้ไม่เกินเงินฝาก "
            "(Caiani ใช้ 1 เพราะมีสินเชื่อ) ทบทวนใน Phase 3"
        ),
        ge=0,
    )
    dividend_payout: float = param(
        1.0,
        unit="share of after-tax profit",
        source=(
            "Plan.md §5.6 (ρ_f = 0.9; Caiani et al. 2016) ใช้ 1.0 ใน Phase 2–4 เพราะยังไม่มี "
            "investment: กำไรสะสมไม่มีที่ใช้จึงกลายเป็นเงินฝากที่แทนที่หนี้ สินเชื่อหายหมดใน ~50 ไตรมาส "
            "(และ Phase 2 เกิดหนี้รัฐโตเป็นเส้นตรง) ที่ 1.0 สินเชื่อคงอยู่นานกว่ามาก (Plan.md §5.9) "
            "ที่ไม่มี nominal growth ต้องใช้ 1.0 (Plan.md §5.12) baseline.toml ใช้ 0.9 คู่กับ "
            "wage_indexation_annual = 3%"
        ),
        ge=0,
        le=1,
    )
    liquidity_payout: float = param(
        0.0,
        unit="fraction/quarter",
        source=(
            "Plan.md §5.13 (φ): สัดส่วนของเงินฝากส่วนเกิน (เกิน κ เท่าของ wage bill) ที่ firm จ่ายเป็นปันผล "
            "ทุกไตรมาส ดึงเงินฝากของ firm กลับสู่ระดับเป้าให้ระดับสินเชื่อไม่ขึ้นกับค่าเริ่มต้น "
            "(Plan.md §10 ช่องว่างฝั่งการเงิน) 0 = ไม่มี (กฎเดิมทุกบิต)"
        ),
        ge=0,
        le=1,
    )
    liquidity_target: float = param(
        1.0,
        unit="quarters of wage bill",
        source="Plan.md §5.13 (κ): เงินฝากของ firm ที่ถือว่าพอ (เกินจากนี้จึงจ่ายเป็นปันผลตาม φ)",
        ge=0,
    )
    markup_rule: str = param(
        "shortage",
        unit="rule name",
        source=(
            "Plan.md §5.1, §5.14: shortage = ขึ้น/ลดเต็ม shock ตามเครื่องหมายของช่องว่างสต็อก "
            "(Caiani et al. 2016) | gap = ปรับตามสัดส่วนของช่องว่าง (ν s − inv)/(ν s) "
            "กัน drift ของ markup ที่เกิดเมื่อความถี่ "
            '"ของขาด" ไม่ใช่ 50% (markup เป็น random walk ที่ไม่มีแรงดึงกลับ)'
        ),
    )
    markup_gap_floor: float = param(
        -1.0,
        unit="dimensionless",
        source=(
            "Plan.md §5.14: ขอบล่างของช่องว่างสต็อก g = (ν s − inv)/(ν s) ในกฎ markup_rule = gap "
            "(ฝั่งสต็อกเกินไม่มีขอบบนตามธรรมชาติ) −1 = ตัดสมมาตรกับฝั่งของหมด (ยังมี drift ขึ้น) "
            "ค่าที่ใหญ่ขึ้นคืนหางของ "
            "การกระจายสต็อก ใช้เมื่อ markup_rule = gap เท่านั้น"
        ),
        lt=0,
    )
    markup_reversion: float = param(
        0.0,
        unit="1/quarter",
        source=(
            "Plan.md §5.14: แรงดึง markup กลับหา markup เริ่มต้นของ firm ชนิดเดียวกัน "
            "μ ← μ − κ (μ − μ⁰) หลังปรับตามช่องว่างสต็อก 0 = ปิด (กฎเดิม: random walk ที่ไม่มีแรงดึงกลับ) "
            "ไม่ใช่ค่าจาก Caiani ใช้กัน markup ไต่เมื่อของขาดทั้งระบบ (ต้นเหตุของ drift ใน seed บางตัว)"
        ),
        ge=0,
        lt=1,
    )
    wage_rule: str = param(
        "vacancy",
        unit="rule name",
        source=(
            "Plan.md §5.1, §5.12: vacancy = ขึ้นเมื่อหาคนไม่ครบ ลดเมื่อปลดคน (Phase 2–4) | threshold = ขึ้น "
            "เมื่อ unemployment ของ period ก่อน ≤ υ (Caiani et al. 2016 eq. 3.15) ลดเมื่อปลดคนและ "
            "unemployment > υ"
        ),
    )
    idle_wage_cut: bool = param(
        False,
        unit="flag",
        source=(
            "Plan.md §5.1, §5.12: firm ที่ไม่มีพนักงานและไม่มีตำแหน่งว่างลดค่าจ้างเสนอ (1 − FN_w) "
            "เพื่อแก้ absorbing state ของ K-firm ที่ค้างว่าง (กฎเดิมลดได้เฉพาะเมื่อมีคนให้ปลด) "
            "False = กฎเดิมทุกบิต"
        ),
    )
    wage_indexation_annual: float = param(
        0.0,
        unit="per year",
        source=(
            "Plan.md §5.12 (g_SS): ค่าจ้างเสนอถูกคูณ (1 + g) ทุกไตรมาสนอกเหนือจากกฎ vacancy/threshold "
            "ให้เกิด nominal growth ใน steady state ที่ real stationary (Caiani et al. 2016 "
            "Appendix A.4: g_SS = 0.0075 ต่อไตรมาส = 3% ต่อปี) 0 = ไม่มี (Phase 2–5 เดิม)"
        ),
        ge=0,
    )
    wage_unemployment_threshold: float = param(
        0.08,
        unit="share of labor force",
        source="Plan.md §5.12 (υ); Caiani et al. (2016) Table 3 (υ = 0.08)",
        ge=0,
        lt=1,
    )
    minimum_wage: float = param(
        0.0,
        unit="nominal per worker-quarter",
        source="Plan.md §5.1: floor ของค่าจ้างเสนอ 0 = ไม่มี floor",
        ge=0,
    )
    cost_channel_share: float = param(
        1.0,
        unit="share of wage bill",
        source=(
            "Plan.md §5.1, §5.7 (χ): สัดส่วน wage bill ที่ต้องจัดหาเงินล่วงหน้า ทำให้ต้นทุนดอกเบี้ย "
            "ส่งผ่านไปที่ราคา 0 = ปิด cost channel (Barth & Ramey 2001)"
        ),
        ge=0,
        le=1,
    )
    capital_labor_ratio: float = param(
        6.4,
        unit="capital units per worker",
        source=(
            "Plan.md §5.12 (l_K): Caiani et al. (2016) Table 3 {μ_K, l_K} = {1, 6.4} ผลผลิตต่อหน่วยทุน "
            "μ_K = a / l_K เมื่อใช้เต็มกำลัง ใช้เมื่อ n_kfirms > 0"
        ),
        gt=0,
    )
    capital_duration: int = param(
        20,
        unit="quarters",
        source="Plan.md §5.12 (κ); Caiani et al. (2016) Table 3: ใช้ผลิตได้ κ ไตรมาสแล้วทิ้งทั้ง batch",
        ge=1,
    )
    target_utilization: float = param(
        0.8,
        unit="share of capacity",
        source="Plan.md §5.12 (ū); Caiani et al. (2016) Table 3 และ Eichner (1976)",
        gt=0,
        le=1,
    )
    target_profit_rate: float | None = param(
        None,
        unit="per quarter",
        source=(
            "Plan.md §5.12 (r̄): None = profit rate ของ steady state ตอนเริ่ม (Caiani: SS-given "
            "0.04345)"
        ),
        gt=0,
    )
    investment_profit_weight: float = param(
        0.01, unit="dimensionless", source="Plan.md §5.12 (γ₁); Caiani et al. (2016) Table 3", ge=0
    )
    investment_utilization_weight: float = param(
        0.02, unit="dimensionless", source="Plan.md §5.12 (γ₂); Caiani et al. (2016) Table 3", ge=0
    )
    investment_interest_multiplier: float = param(
        1.0,
        unit="dimensionless",
        source=(
            "Plan.md §5.12 (m): คูณเทอมดอกเบี้ย (r^L − r^L₀) ในฟังก์ชันลงทุน "
            "g = γ₁ (r − r̄ − m (r^L − r^L₀)) / r̄ + γ₂ (u − ū) / ū 1 = สูตรของ Caiani et al. (2016) "
            "เดิมทุกบิต ที่ γ₁ ≈ 0.015 และ r̄ ≈ 0.043 ขึ้นดอกเบี้ย +2 จุดต่อปี ลดอัตราโตของทุนที่ต้องการ "
            "แค่ ~0.017% ต่อไตรมาส จึงเป็นค่าทดสอบความไวของการลงทุนต่อดอกเบี้ย ไม่ได้ calibrate"
        ),
        ge=0,
    )
    investment_excludes_deposit_interest: bool = param(
        False,
        unit="flag",
        source=(
            "Plan.md §5.12.1: ตัดรายได้ดอกเบี้ยเงินฝากของ firm ออกจาก OCF ที่ใช้คำนวณ r ในกฎลงทุน "
            "(เงินสดจากการดำเนินงานไม่ควรรวมรายได้การเงิน) ขึ้นดอกเบี้ยแล้ว firm ที่ถือเงินฝากเกินหนี้ "
            "จึงไม่ลงทุนมากขึ้นเพราะรายได้ดอกเบี้ย r̄ ตอนเริ่มวัดบนฐานเดียวกัน False = Caiani เดิมทุกบิต"
        ),
    )
    investment_leverage_interest_weight: float = param(
        0.0,
        unit="dimensionless",
        source=(
            "Plan.md §5.12.1 (β): ภาระดอกเบี้ยของหนี้ที่ reprice ตามอัตราปัจจุบัน ต่อทุนของ firm เอง "
            "g = γ₁ (r − r̄ − m (r^L − r^L₀) − β (L/V^cap)(r^L − r^L₀)) / r̄ + … ขึ้นดอกเบี้ยแล้ว firm "
            "ที่เป็นหนี้มากลดการลงทุนมากกว่า firm ที่ไม่มีหนี้ (internal funds ถูกกัดตามภาระผูกพัน: Minsky; "
            "Fazzari-Hubbard-Petersen 1988) เป็นศูนย์เมื่อ r^L = r^L₀ จึงไม่กระทบ steady state "
            "0 = ปิด (เดิมทุกบิต) ค่า β > 0 เป็นค่าทดสอบความไว ไม่ได้ calibrate"
        ),
        ge=0,
    )
    investment_debt_share: float = param(
        0.0,
        unit="share of planned investment",
        source=(
            "Plan.md §5.24 (θ_I): สัดส่วนของค่าลงทุนที่วางแผนที่ C-firm ขอกู้เสมอ ไม่ว่าจะมีเงินฝากเท่าไร "
            "(เงินกู้ระยะยาว ผ่อน investment_loan_term) ส่วนที่เหลือใช้กฎเดิม: เงินฝากก่อน แล้วกู้ส่วนที่ขาด "
            "หนี้ลงทุนจึงขึ้นกับแผนลงทุน ไม่ได้ขึ้นกับว่ารายรับขาดเท่าไร (Myers & Majluf 1984; "
            "Fazzari-Hubbard-Petersen 1988) 0 = ปิด (pecking order ของ §5.12 เดิมทุกบิต) "
            "ไม่มีแหล่งข้อมูล ค่าทดสอบของ Plan.md §10.6 ขั้น 2"
        ),
        ge=0,
        le=1,
    )
    capital_good_productivity: float = param(
        2.0,
        unit="capital units per worker-quarter",
        source="Plan.md §5.12 (μ_N): ผลผลิตแรงงานของ K-firm; Caiani et al. (2016) Table 3",
        gt=0,
    )
    capital_firm_markup: float = param(
        0.075,
        unit="fraction",
        source="Plan.md §5.12 (μ_k⁰): markup เริ่มต้นของ K-firm; Caiani et al. (2016) Table 3",
        gt=0,
    )
    capital_extinction_floor: float = param(
        0.01,
        unit="share of required capital",
        source=(
            "Plan.md §5.12 (ε): ทุนต่ำกว่าสัดส่วนนี้ของที่ต้องใช้ผลิตตามยอดขายที่คาด → ลงทุนให้ถึงที่ต้องใช้ "
            "(กัน firm ที่ทุนหมดลงทุนไม่ได้อีก) ไม่มีค่าอ้างอิง"
        ),
        ge=0,
        lt=1,
    )
    capital_search_partners: int = param(
        5,
        unit="firms",
        source="Plan.md §5.12; Caiani et al. (2016) Table 3 (χ_k = 5)",
        ge=1,
    )
    capital_choice_intensity: float = param(
        3.46574,
        unit="dimensionless",
        source="Plan.md §5.12; Caiani et al. (2016) Table 3 (ε_k = ln 2 / 0.2)",
        gt=0,
    )

    @model_validator(mode="after")
    def _fire_sale_haircut_max_must_not_undercut_the_base_haircut(self) -> FirmsConfig:
        if self.fire_sale_haircut_max < self.fire_sale_haircut:
            msg = (
                f"fire_sale_haircut_max ({self.fire_sale_haircut_max}) ต้องไม่ต่ำกว่า "
                f"fire_sale_haircut ({self.fire_sale_haircut}) (Plan.md §5.15.1)"
            )
            raise ValueError(msg)
        return self

    @field_validator("markup_rule")
    @classmethod
    def _markup_rule_must_be_known(cls, name: str) -> str:
        if name not in _MARKUP_RULES:
            msg = f"markup_rule = {name!r} ต้องเป็นหนึ่งใน {_MARKUP_RULES}"
            raise ValueError(msg)
        return name

    @field_validator("wage_rule")
    @classmethod
    def _wage_rule_must_be_known(cls, name: str) -> str:
        if name not in _WAGE_RULES:
            msg = f"wage_rule = {name!r} ต้องเป็นหนึ่งใน {_WAGE_RULES}"
            raise ValueError(msg)
        return name

    @property
    def wage_indexation(self) -> float:
        """g_SS รายไตรมาส (แปลงที่นี่จุดเดียว: CLAUDE.md golden rule ข้อ 8)"""
        return annual_to_quarterly(self.wage_indexation_annual)

    entry_capital_to_wage_bill: float = param(
        1.0,
        unit="mean firm wage bill",
        source="ค่าชั่วคราว: ทุนที่ HH ลงให้ firm ใหม่ เท่ากับ wage bill เฉลี่ยของ firm ที่ยังอยู่ (Plan.md §5.1)",
        gt=0,
    )
    fire_sale: bool = param(
        False,
        unit="flag",
        source=(
            "Plan.md §5.15: C-firm ที่ล้มขายทุนให้เจ้าของใหม่ (HH) ในราคา (1 − ι) ของมูลค่าตามบัญชี "
            "เงินที่ได้ชำระหนี้ bank ก่อน ที่เหลือคืน HH ส่วน ι ถูกตัดเป็นความสูญเสียจริง "
            "(Caiani et al. 2016) False = ทุนส่งต่อให้ firm ใหม่โดยไม่ตัดมูลค่า "
            "bank ได้คืนจากเงินฝากเท่านั้น (กฎเดิมทุกบิต)"
        ),
    )
    fire_sale_haircut: float = param(
        0.5,
        unit="fraction of book value",
        source="Plan.md §5.15 (ι); Caiani et al. (2016) Table 3 (ι = 0.5) ใช้เมื่อ fire_sale = true",
        ge=0,
        lt=1,
    )
    fire_sale_wealth_cap: float = param(
        0.5,
        unit="share of household deposits",
        source=(
            "Plan.md §5.15: เพดานเงินที่ HH ใช้ซื้อทุนของ firm ที่ล้มรวมกันใน 1 period (กัน overdraft) ถ้าเกิน "
            "ราคาถูกลดตามสัดส่วน (เท่ากับ haircut เพิ่ม) ค่าเดียวกับเพดานของทุน firm ใหม่ (§5.1)"
        ),
        gt=0,
        le=1,
    )
    fire_sale_depth_impact: float = param(
        0.0,
        unit="haircut per unit of (fire-sale volume ÷ household deposits)",
        source=(
            "Plan.md §5.15.1 (κ): ส่วนลดของราคา fire sale เพิ่มตามปริมาณทุนที่ขายพร้อมกันเกินระดับปกติ s₀ "
            "ι_t = min(ι̅, ι + κ·max(0, S_t/D_t − s₀)) (price impact เชิงเส้น Kyle 1985; "
            "cash-in-the-market "
            "Allen–Gale 1994) 0 = ปิด: ราคา (1 − ι)·V คงที่ตรงเดิมทุกบิต ค่าทดสอบความไว ไม่มีเป้าจากข้อมูลจริง "
            "ไม่ได้ calibrate"
        ),
        ge=0,
    )
    fire_sale_depth_normal: float = param(
        0.0,
        unit="share of household deposits",
        source=(
            "Plan.md §5.15.1 (s₀): ปริมาณทุนที่ขายพร้อมกันที่ตลาดดูดซับได้ด้วยส่วนลดปกติ ι "
            "(เป็นสัดส่วนของเงินฝาก HH รวม) "
            "ใช้เมื่อ fire_sale_depth_impact > 0 ค่าทดสอบอ่านจากโมเดลเอง ไม่ใช่จากข้อมูลจริง"
        ),
        ge=0,
    )
    fire_sale_haircut_max: float = param(
        0.95,
        unit="fraction of book value",
        source=(
            "Plan.md §5.15.1 (ι̅): ขอบบนของส่วนลด กันราคาขายเป็นศูนย์ ใช้เมื่อ fire_sale_depth_impact > 0"
        ),
        ge=0,
        lt=1,
    )
    exit_loss_quarters: int = param(
        0,
        unit="quarters",
        source=(
            "Plan.md §5.23 (k): firm ที่ขาดทุนติดกัน k ไตรมาสและขายสินทรัพย์แล้วยังคืนหนี้ได้ครบ "
            "(เงินฝาก + (1 − fire_sale_haircut) × มูลค่าทุน ≥ หนี้) เลิกกิจการเอง: ปิดด้วยขั้นตอนเดียวกับ"
            "การล้มละลายแต่ไม่นับเป็นการล้ม (Jovanovic 1982, Hopenhayn 1992: เลิกเมื่อมูลค่าของการทำต่อ "
            "ต่ำกว่ามูลค่าเมื่อเลิก) 0 = ปิด (ออกจากตลาดได้ทางล้มละลายเท่านั้น: กฎเดิมทุกบิต) "
            "ไม่มีแหล่งข้อมูล ต้อง calibrate ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )
    entry_size_ratio: float = param(
        1.0,
        unit="mean expected sales of incumbents",
        source="ค่าชั่วคราว: ยอดขายที่คาดของ firm ใหม่ เทียบกับค่าเฉลี่ยของ firm ที่ยังอยู่",
        gt=0,
    )

    price_adjust_probability: float = param(
        1.0,
        unit="probability/quarter",
        source=(
            "Plan.md §5.18.1 (θ_p, sub-agent ของ firm: ตัวเลือกที่ปิดไว้): "
            "ความน่าจะเป็นที่ firm ปรับ markup และราคา"
            "ในไตรมาสหนึ่ง (Calvo) ที่ไม่ปรับคงค่าเดิม 1 = ปรับทุกไตรมาส (กฎเดิม เหมือนเดิมทุกบิต) "
            "ค่าอ้างอิงสำหรับทดสอบ: Nakamura–Steinsson (2008, QJE) ราคาที่ไม่นับ sale เปลี่ยนเดือนละ 9–12% "
            "(ระยะ 8–11 เดือน) = ไตรมาสละ ≈ 0.25–0.32 (ผมแปลงเอง: 1 − (1 − "
            "ความถี่รายเดือน)³ อ่านจากผลค้นหา "
            "ไม่ได้เปิดตัวบทความ) ยังไม่ได้ calibrate"
        ),
        gt=0,
        le=1,
    )
    wage_adjust_probability: float = param(
        1.0,
        unit="probability/quarter",
        source=(
            "Plan.md §5.18.1 (θ_w): ความน่าจะเป็นที่ firm ปรับค่าจ้างเสนอในไตรมาสหนึ่ง 1 = ปรับทุกไตรมาส "
            "(กฎเดิม) ค่าอ้างอิงสำหรับทดสอบ: Barattieri–Basu–Gottschalk (2014, AEJ Macro) ความน่าจะเป็นที่ "
            "ค่าจ้างเล็กน้อยของบุคคลเปลี่ยนในไตรมาสหนึ่ง 5–18% ตามตัวอย่างและสมมติฐาน (อ่านจาก abstract "
            "ในผลค้นหา) ยังไม่ได้ calibrate"
        ),
        gt=0,
        le=1,
    )
    calvo_wage_trend_indexation: bool = param(
        False,
        unit="flag",
        source=(
            "Plan.md §5.18.1: firm ที่ไม่ได้ปรับค่าจ้างในไตรมาสนี้ (Calvo) ยังขยับค่าจ้างเสนอตาม g_SS "
            "(wage_indexation) ทุกไตรมาสแทนที่จะคงค่าเดิม (indexation ตามแนวโน้ม: Yun 1996, JME "
            "ในแบบจำลอง New Keynesian ที่มี trend inflation; ผมอ้างจากความจำ ไม่ได้เปิดต้นฉบับ) "
            "False = กฎเดิมทุกบิต "
            "(ค่าจ้างโตเฉลี่ยเพียง θ_w · g_SS ต่อไตรมาส: ที่ θ_w = 0.18 เงินเฟ้อเหลือ ~0.8% จาก ~3.3% และ "
            "ratio ทางการเงินที่ steady state ของ §5.12 ต้องการ nominal growth ~3% เพี้ยนไป) ไม่มีผลถ้า "
            "wage_adjust_probability = 1 หรือ wage_indexation_annual = 0"
        ),
    )
    productivity_dispersion: float = param(
        0.0,
        unit="std of log productivity",
        source=(
            "Plan.md §5.18.2 (σ_a): C-firm แต่ละรายมี productivity a_i = a exp(σ_a "
            "z_i) / ค่าเฉลี่ย (ค่าเฉลี่ย"
            "ตอนเริ่มเท่า labor_productivity) และ firm ที่เข้าแทนสุ่มใหม่ a exp(σ_a z − σ_a²/2) "
            "0 = เหมือนกันทุกราย (กฎเดิม เหมือนเดิมทุกบิต) ยังไม่มีค่า calibrate จากข้อมูล: ใช้เป็นค่าทดสอบ"
            "ความไวเท่านั้น ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )

    loan_dispersion: float = param(
        0.0,
        unit="std of log loan multiplier",
        source=(
            "Plan.md §5.18.5 (σ_L): หนี้เริ่มต้นของ firm แต่ละรายคูณ exp(σ_L z)/ค่าเฉลี่ยของชนิดเดียวกัน "
            "ผลรวมหนี้ของ C-firm และของ K-firm เท่าเดิม 0 = เท่ากันทุกราย (กฎเดิม เหมือนเดิมทุกบิต) "
            "ยังไม่มีค่า calibrate จากข้อมูล: ใช้เป็นค่าทดสอบความไวเท่านั้น ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )
    deposit_dispersion: float = param(
        0.0,
        unit="std of log deposit multiplier",
        source=(
            "Plan.md §5.18.5 (σ_D): เงินฝาก (สภาพคล่อง) เริ่มต้นของ firm แต่ละรายคูณ exp(σ_D z)/ค่าเฉลี่ย"
            "ของชนิดเดียวกัน อิสระจากหนี้ 0 = เท่ากัน (กฎเดิม เหมือนเดิมทุกบิต) "
            "ยังไม่มีค่า calibrate จากข้อมูล: ใช้เป็นค่าทดสอบความไวเท่านั้น ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )


# ชื่อกฎนโยบายที่ engine (Julia) รู้จัก: ต้องตรงกับ `SUPPORTED_*_RULES` ใน src/julia/ABMEngine/src/run.jl และ
# `src/policy/rules.jl` (test_engine_contract ตรวจ) เพิ่มกฎใหม่ = เขียนฝั่ง Julia แล้วเพิ่มชื่อที่นี่ (Plan.md
# §5.11)
MONETARY_RULES = ("fixed", "taylor")
FISCAL_RULES = ("none", "debt_target", "deficit_cap")
RESOLUTION_RULES = ("bail_out", "bail_in")
_WAGE_RULES = ("vacancy", "threshold")
_MARKUP_RULES = ("shortage", "gap")
_CREDIT_RATIONING = ("leverage", "pd", "pd_consumption")
WAGE_RULES = _WAGE_RULES  # ชื่อสาธารณะ (dashboard ใช้แสดงตัวเลือก)


class HouseholdsConfig(_Section):
    """พฤติกรรมของ household (Plan.md §5.2)"""

    income_expectation_speed: float = param(
        0.25, unit="fraction/quarter", source="Plan.md §5.6 (ξ)", gt=0, le=1
    )
    propensity_to_consume_income: float = param(
        0.9,
        unit="fraction",
        source="Plan.md §5.6 (α₁₀): MPC จากรายได้เมื่อดอกเบี้ย = 0",
        ge=0,
        le=1,
    )
    propensity_to_consume_wealth: float = param(
        0.05, unit="fraction/quarter", source="Plan.md §5.6 (α₂): MPC จาก wealth", gt=0, le=1
    )
    saving_interest_sensitivity: float = param(
        4.0,
        unit="per quarterly rate",
        source=(
            "Plan.md §5.6 (ι): α₁ = α₁₀ − ι·r^D (quarterly) ขึ้นดอกเบี้ย 1pp ต่อปี → α₁ ลด 0.01 "
            "0 = ปิด saving channel (Godley & Lavoie 2007, ch. 4)"
        ),
        ge=0,
    )
    reservation_wage_shock_max: float = param(
        0.05,
        unit="fraction",
        source="Plan.md §5.6 (δ_r): FN_r ~ U(0, δ_r) ลด reservation wage ของคนว่างงาน",
        gt=0,
        lt=1,
    )
    reservation_wage_patience: int = param(
        2,
        unit="quarters",
        source=("Plan.md §5.2 (d*): ว่างงานนานเกินนี้จึงเริ่มลด reservation wage ค่าชั่วคราว ยังไม่มีค่าอ้างอิง"),
        ge=0,
    )
    goods_search_partners: int = param(
        5,
        unit="firms",
        source="Plan.md §5.6 (Z) ช่วง 3–5; Caiani et al. (2016) Table 3 (χ_c = 5)",
        ge=1,
    )
    labor_search_partners: int = param(5, unit="firms", source="Plan.md §5.6 (Z) ช่วง 3–5", ge=1)
    goods_choice_intensity: float = param(
        3.46574,
        unit="dimensionless",
        source=(
            "Plan.md §5.2 (ε): Caiani et al. (2016) Table 3 "
            "(= ln 2 / 0.2: ราคาถูกกว่า 20% ย้าย supplier ด้วยความน่าจะเป็น 50%)"
        ),
        gt=0,
    )
    owner_fraction: float = param(
        0.0,
        unit="fraction of households",
        source=(
            "Plan.md §5.2.1 (เจ้าของหุ้น: ตัวเลือกที่ปิดไว้): สัดส่วนของ household ที่ถือหุ้นเกือบทั้งหมด "
            "0 = ปิด (ปันผลแบ่งตาม wealth และ household เหมือนกันทุกคนเดิมทุกบิต) "
            "ค่าที่ใช้เทียบข้อมูลคือ 0.10 (top 10% ของ Fed Distributional Financial Accounts) "
            "ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
        lt=1,
    )
    owner_equity_share: float = param(
        0.881,
        unit="fraction of dividends",
        source=(
            "Plan.md §5.2.1: ส่วนของปันผล firm/bank ที่กลุ่มเจ้าของได้ ใช้เมื่อ owner_fraction > 0 "
            "ที่มา: Fed DFA ไตรมาส 2/2026 ส่วนของ corporate equities และ mutual fund shares "
            "ที่ top 1% ถือ 50.9% (FRED WFRBST01122) + กลุ่ม 90–99 ถือ 37.2% (WFRBSN09149) "
            "= 88.1% (ผมบวกเองจากสองชุด) ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
        le=1,
    )
    owner_mpc_ratio: float = param(
        1.0,
        unit="ratio",
        source=(
            "Plan.md §5.2.1: α₁ ของกลุ่มเจ้าของ ÷ α₁ ของกลุ่มอื่น (ค่าเฉลี่ยถ่วงรายได้ตอนเริ่มคงเดิม "
            "ตั้ง α₁ ของกลุ่มอื่นให้เอง) 1 = เท่ากัน ยังไม่มีค่าอ้างอิงที่ยืนยันได้: Di Maggio–Kermani–"
            "Majlesi (2020, J. Finance) พบ MPC จากปันผลราว 35% ใกล้กันทุกกลุ่มความมั่งคั่ง จึงเป็นค่า "
            "ทดสอบความไวเท่านั้น ตั้งตอนเริ่มเท่านั้น"
        ),
        gt=0,
        le=1,
    )

    saving_dispersion: float = param(
        0.0,
        unit="std of log saving rate",
        source=(
            "Plan.md §5.18.3 (σ_s): อัตราออมของ household 1 − α₁,h = (1 − α₁) s_h "
            "โดย s_h = exp(σ_s z_h) / "
            "ค่าเฉลี่ยถ่วงรายได้ตอนเริ่ม จึงมีอัตราส่วนเงินฝากต่อรายได้ต่างกันถาวร (D*/YD = (1 − α₁,h)/α₂) "
            "0 = เหมือนกันทุกคน (กฎเดิม เหมือนเดิมทุกบิต) ยังไม่มีค่า calibrate จากข้อมูล: ใช้เป็นค่าทดสอบ"
            "ความไวเท่านั้น ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )
    skill_dispersion: float = param(
        0.0,
        unit="std of log skill",
        source=(
            "Plan.md §5.18.6 (σ_k): ทักษะ s_h = exp(σ_k z_h) / ค่าเฉลี่ยของลูกจ้างเอกชนตอนเริ่ม "
            "คงที่ตลอด run ค่าจ้างที่ได้ = ค่าจ้างเสนอ × s_h, benefit ∝ s_h และผลผลิตของ firm = "
            "a · Σ s_h 0 = ทุกคนเหมือนกัน (เหมือนเดิมทุกบิต) "
            "อ้างอิง: SD ของ log wage สหรัฐฯ ≈ 0.62 (BLS Monthly Labor Review 2022 จาก OEWS 2011–2014 "
            "อ่านจากผลค้นหา ยังไม่ได้เปิดต้นฉบับ) เป็นค่าทดสอบความไว ยังไม่ได้ calibrate ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )
    skill_decay_rate: float = param(
        0.0,
        unit="share of skill lost per quarter unemployed",
        source=(
            "Plan.md §5.21 (δ_k): ทักษะที่ใช้ได้ s_h ลดลงอัตรานี้ทุกไตรมาสที่ว่างงาน "
            "(ลงไปไม่ต่ำกว่า φ · ทักษะตั้งต้น) "
            "ถ้า skill_dispersion = 0 ทุกคนเริ่มที่ทักษะ 1 แล้วต่างกันเพราะประวัติว่างงาน 0 = ทักษะคงที่ "
            "(เหมือนเดิมทุกบิต) ค่าทดสอบความไว ไม่ได้ calibrate: ผลของการว่างงานนานต่อรายได้ (scarring) "
            "ในข้อมูลจริงมีอยู่ แต่โมเดลนี้ไม่ได้ใช้ขนาดจากข้อมูล"
        ),
        ge=0,
        lt=1,
    )
    skill_recovery_rate: float = param(
        0.05,
        unit="share of gap per quarter employed",
        source=(
            "Plan.md §5.21 (ρ_k): ทุกไตรมาสที่มีงาน (รวมข้าราชการ) ทักษะฟื้นเข้าหาทักษะตั้งต้น "
            "ด้วยสัดส่วนนี้ของส่วนที่หายไป "
            "ใช้เมื่อ δ_k > 0 เท่านั้น ค่าทดสอบความไว ไม่ได้ calibrate"
        ),
        ge=0,
        le=1,
    )
    skill_floor: float = param(
        0.5,
        unit="share of initial skill",
        source=(
            "Plan.md §5.21 (φ): ทักษะที่ใช้ได้ต่ำสุดเป็นสัดส่วนของทักษะตั้งต้น (กันทักษะเป็น 0 ซึ่งทำให้ "
            "ค่าจ้างและ benefit เป็น 0) ใช้เมื่อ δ_k > 0 เท่านั้น ค่าทดสอบความไว ไม่ได้ calibrate"
        ),
        gt=0,
        le=1,
    )


class GovernmentConfig(_Section):
    """นโยบายการคลัง (Plan.md §5.4)"""

    income_tax_rate: float = param(0.20, unit="fraction", source="Plan.md §5.6 (τ_w)", ge=0, lt=1)
    profit_tax_rate: float = param(0.20, unit="fraction", source="Plan.md §5.6 (τ_π)", ge=0, lt=1)
    income_tax_top_surcharge: float = param(
        0.0,
        unit="fraction (marginal, on wage above threshold)",
        source=(
            "Plan.md §5.20 (τ_top): ภาษีเงินได้ค่าจ้างอัตราก้าวหน้า 2 ขั้น: ส่วนของค่าจ้างที่เกิน "
            "θ · ค่าจ้างอ้างอิง เสียเพิ่มอัตรานี้ (อัตราส่วนเพิ่มรวม = τ_w + τ_top) "
            "0 = ภาษีอัตราเดียว (เหมือนเดิมทุกบิต) ค่าทดสอบความไว ไม่ได้ calibrate"
        ),
        ge=0,
        lt=1,
    )
    income_tax_threshold: float = param(
        1.5,
        unit="multiple of reference wage",
        source=(
            "Plan.md §5.20 (θ): เกณฑ์ของขั้นบนเป็นเท่าของค่าจ้างอ้างอิง (ค่าจ้างเฉลี่ยเอกชนต่อคน) "
            "จึงขยับตาม nominal growth ค่าทดสอบความไว ไม่ได้ calibrate (ใช้เมื่อ τ_top > 0 เท่านั้น)"
        ),
        gt=0,
    )
    capital_income_tax_premium: float = param(
        0.0,
        unit="fraction (added to income_tax_rate)",
        source=(
            "Plan.md §5.20 (π_k): อัตราภาษีของรายได้จากทุน (ปันผล, ดอกเบี้ยเงินฝาก) = τ_w + π_k "
            "(ลด τ_w ด้วย intervention ลดทั้งสองอัตราพร้อมกัน) 0 = อัตราเดียวกับค่าจ้าง "
            "(เหมือนเดิมทุกบิต) ค่าทดสอบความไว ไม่ได้ calibrate"
        ),
        ge=0,
        lt=1,
    )
    benefit_replacement_rate: float = param(
        0.40,
        unit="share of average wage",
        source="Plan.md §5.6 (β); Caiani et al. (2016) Table 3 (ω)",
        ge=0,
        le=1,
    )
    public_employment_share: float = param(
        0.20,
        unit="share of labor force",
        source=(
            "Plan.md §5.6 (g_N) ใช้ 0.20 แทน 0.15 ใน Phase 2: โมเดลยังไม่มี investment และ "
            "gov purchases อุปสงค์มีแค่การบริโภค ที่ g_N = 0.15 และ u = 8% สมการ clear ตลาด "
            "(Plan.md §5.9) ให้ markup ≈ 0 ทบทวนใน Phase 4–5 (Caiani ใช้ 0.17)"
        ),
        ge=0,
        lt=1,
    )
    purchases_share: float = param(
        0.0,
        unit="share of initial private output",
        source=(
            "Plan.md §5.4 (γ): G^p = γ · Y^ref โดย Y^ref = a × จำนวนงานภาคเอกชนตอนเริ่ม "
            "baseline = 0 (Phase 2–3 ไม่มี gov purchases: Plan.md §5.9)"
        ),
        ge=0,
    )
    procurement_units: int = param(
        20,
        unit="buyers",
        source=(
            "ค่าชั่วคราว (Plan.md §5.4): จำนวนหน่วยจัดซื้อที่แบ่งงบ G^p เท่ากัน แต่ละหน่วยค้นหา "
            "supplier แบบ HH ยิ่งมากยิ่งกระจายตัว ไม่มีค่าอ้างอิง"
        ),
        ge=1,
    )
    fiscal_rule: str = param(
        "none",
        unit="rule name",
        source="Plan.md §5.4: none | debt_target | deficit_cap (Julia: policy/rules.jl)",
    )
    debt_target_ratio: float = param(
        0.6,
        unit="debt / annual GDP",
        source="Plan.md §5.4 (d*): ค่าชั่วคราว (เกณฑ์ Maastricht) ใช้เมื่อ fiscal_rule = debt_target",
        ge=0,
    )
    deficit_cap_ratio: float = param(
        0.03,
        unit="annual deficit / annual GDP",
        source=(
            "Plan.md §5.4 (def^max): ค่าชั่วคราว (เกณฑ์ Maastricht) ใช้เมื่อ fiscal_rule = deficit_cap "
            "ติดลบได้ (= เป้าเกินดุล)"
        ),
    )
    fiscal_adjustment_speed: float = param(
        0.02,
        unit="share of labor force per unit gap per quarter",
        source="Plan.md §5.4 (φ_d): ค่าชั่วคราว ไม่มีค่าอ้างอิง ต้องผ่าน Morris screening (Phase 7)",
        ge=0,
    )
    public_employment_max_share: float = param(
        0.40,
        unit="share of labor force",
        source="Plan.md §5.4 (g^max): เพดานที่ fiscal rule ขยายข้าราชการได้ ค่าชั่วคราว",
        gt=0,
        lt=1,
    )

    @field_validator("fiscal_rule")
    @classmethod
    def _fiscal_rule_must_be_registered(cls, name: str) -> str:
        return _registered(name, FISCAL_RULES, "fiscal_rule")

    @model_validator(mode="after")
    def _marginal_tax_rates_must_stay_below_one(self) -> GovernmentConfig:
        """อัตราส่วนเพิ่มของขั้นบนและอัตราภาษีรายได้จากทุนต้อง < 1 (ไม่งั้นรายได้สุทธิติดลบ: Plan.md §5.20)"""
        worst = self.income_tax_rate + max(
            self.income_tax_top_surcharge, self.capital_income_tax_premium
        )
        if worst >= 1.0:
            raise ValueError(
                "income_tax_rate + max(income_tax_top_surcharge, capital_income_tax_premium) "
                f"= {worst} ต้อง < 1"
            )
        return self


class InitialConditionsConfig(_Section):
    """ค่าเริ่มต้นแบบง่ายของ Phase 2 (Plan.md §5.9) Phase 8 แทนด้วย steady-state solver"""

    unemployment_rate: float = param(
        0.08,
        unit="share of labor force",
        source="Caiani et al. (2016) Table 3 (u0)",
        ge=0,
        lt=1,
    )
    wage: float = param(
        1.0,
        unit="nominal per worker-quarter",
        source="หน่วยอ้างอิง (numéraire): ตั้ง 1 เพื่อให้ราคาและค่าจ้างอ่านเป็นสัดส่วนได้",
        gt=0,
    )
    firm_deposit_to_wage_bill: float = param(
        1.0,
        unit="quarters of wage bill",
        source="ค่าชั่วคราว (Phase 3): firm ถือเงินฝากพอจ่ายค่าจ้าง 1 ไตรมาส ส่วนที่เกินต้องกู้",
        gt=0,
    )
    loan_to_wage_bill: float = param(
        0.3,
        unit="quarters of wage bill",
        source=(
            "ค่าชั่วคราว (Phase 3): หนี้เริ่มต้นของ firm เล็กพอที่ DSCR ≥ dscr_min ณ markup เริ่มต้น "
            "(Plan.md §5.9): ที่หนี้ 0.8 เท่าผ่อน 8 ไตรมาส DSCR < 1 และธนาคารไม่ปล่อยกู้ใหม่เลย"
        ),
        ge=0,
    )
    loan_to_wage_bill_capital_firms: float | None = param(
        None,
        unit="quarters of wage bill",
        source=(
            "Plan.md §5.9 (ค่าเริ่มต้นแบบ Caiani): หนี้เริ่มต้นของ K-firm เมื่อต่างจาก C-firm "
            "None = ใช้ loan_to_wage_bill เท่ากันทุก firm (กฎเดิมทุกบิต) Caiani et al. (2016) Table 1: "
            "หนี้อยู่ที่ C-firm ≈ 2.1 เท่าของ wage bill ส่วน K-firm ≈ 0.26 เท่า (ไม่มีหลักประกัน) "
            "ถ้ากระจายเท่ากัน K-firm มี leverage ≈ 1 และถูก bank ปฏิเสธทั้งหมดใน period แรก"
        ),
        ge=0,
    )
    consumption_loan_term: int | None = param(
        None,
        unit="quarters",
        source=(
            "Plan.md §5.9: อายุเงินกู้ของหนี้เริ่มต้นของ C-firm (ใช้ทั้งตั้งรุ่นเงินกู้และเงินต้นที่หักใน "
            "OCF ของ profit rate เริ่มต้น) None = banks.loan_term (กฎเดิมทุกบิต) Caiani et al. (2016) "
            "ใช้ η = 20 กับเงินกู้ทุกก้อน (Table 3) ที่ η = 6 หนี้ ≥ 1.5 เท่าของ wage bill ทำให้ "
            "profit rate เริ่มต้นติดลบ เพราะเงินต้น 2L/(η+1) หักออกจาก OCF มากเกินจริง"
        ),
        ge=1,
    )


class BanksConfig(_Section):
    """พฤติกรรมของ bank (Plan.md §5.3) อัตราดอกเบี้ย/spread รับเป็นรายปี แปลงเป็นรายไตรมาสด้วย property"""

    loan_spread_annual: float = param(
        0.02, unit="per year", source="Plan.md §5.3 (μ^L): ค่าชั่วคราว", ge=0
    )
    deposit_spread_annual: float = param(
        0.02, unit="per year", source="Plan.md §5.3 (μ^D): ค่าชั่วคราว", ge=0
    )
    deposit_rate_beta: float = param(
        1.0,
        unit="dimensionless (0–1)",
        source=(
            "Plan.md §5.3 (β_D): r^D = max(0, (r̄ − μ^D) + β_D (r^cb − r̄) + φ_liq gap), "
            "r̄ = policy rate เริ่มต้น ค่า 1 = สูตรเดิม (ปิดไว้) ดอกเบี้ยเงินฝากทวงถามของ NFC "
            "ยูโรโซนตาม MRO ไม่เต็ม: beta สะสม ≈ 0.53 (2005–08) และ ≈ 0.21 (2021–24) "
            "(ECB MIR/FM: configs/targets/euro_area.toml)"
        ),
        ge=0,
        le=1,
    )
    floating_rate_share: float = param(
        0.0,
        unit="fraction (0–1)",
        source=(
            "Plan.md §5.3 (φ_f): ทุกไตรมาสอัตราของเงินกู้ firm ที่ค้างอยู่เลื่อนตาม φ_f · Δr^cb "
            "0 = อัตราคงที่ตลอดอายุสัญญา (ค่าเดิม ปิดไว้) 1 = ลอยตัวเต็ม (อัตราเดิม + การเปลี่ยนของ "
            "policy rate) ค่ากลางคือสัดส่วนเงินกู้ลอยตัวเฉลี่ย ไม่มีตัวเลขรวมที่ยืนยันจากต้นทาง: "
            "งานของ ECB (Vilerts et al. 2025, AnaCredit) ระบุว่าสัดส่วนต่างกันมากระหว่างประเทศ "
            "และ firm ที่มีหนี้ลอยตัวสูงลดการกู้เพื่อลงทุนมากกว่า 4–5% (SUERF) ไม่ใช้กับเงินกู้ HH"
        ),
        ge=0,
        le=1,
    )
    capital_shortfall_premium_annual: float = param(
        0.4,
        unit="per year per unit of capital-ratio gap",
        source="Plan.md §5.3 (φ_CR): ค่าชั่วคราว ต้องผ่าน Morris screening (Phase 7)",
        ge=0,
    )
    leverage_premium_annual: float = param(
        0.04,
        unit="per year per unit of firm leverage",
        source="Plan.md §5.3 (φ_lev): ค่าชั่วคราว",
        ge=0,
    )
    liquidity_premium_annual: float = param(
        0.4,
        unit="per year per unit of liquidity-ratio gap",
        source="Plan.md §5.3 (φ_liq): ค่าชั่วคราว",
        ge=0,
    )
    capital_ratio_target: float = param(
        0.12, unit="NW / RWA", source="Plan.md §5.6 (CR*)", gt=0, lt=1
    )
    capital_ratio_min: float = param(
        0.08,
        unit="NW / RWA",
        source="Plan.md §5.6 (CR̄): วงเงินปล่อยกู้รวม = NW/CR̄ − L และเป้าของ bail-in",
        gt=0,
        lt=1,
    )
    max_firm_leverage: float = param(
        0.9,
        unit="L / (L + NW)",
        source="Plan.md §5.3 (lev^max): ค่าชั่วคราว",
        gt=0,
        lt=1,
    )
    leverage_includes_capital: bool = param(
        False,
        unit="flag",
        source=(
            "Plan.md §3.1, §5.3: True = leverage ของ firm ที่ bank ใช้ปฏิเสธเงินกู้นับมูลค่าทุนใน NW "
            "(NW = D + V^inv + V^cap − L ตามนิยามเดียวกับ insolvency test) False = กฎเดิมทุกบิต "
            "(NW ไม่นับทุน) ถ้าหนี้ของ C-firm ≈ ทุน (โครงสร้างของ Caiani) กฎเดิมให้ NW ติดลบและ "
            "bank ปฏิเสธ C-firm ทั้งหมด"
        ),
    )
    credit_rationing: str = param(
        "leverage",
        unit="rule name",
        source=(
            "Plan.md §5.17: leverage = เพดาน max_firm_leverage (กฎเดิมทุกบิต) "
            "pd = คัดด้วยความน่าจะเป็นผิดนัดจาก OCF ของผู้ขอกู้แบบ Caiani et al. (2016) Eq. 3.13 "
            "และไม่ใช้เพดาน leverage pd_consumption = คัดแบบ pd เฉพาะ C-firm "
            "ส่วน K-firm ใช้เพดาน leverage เดิม"
        ),
    )
    pd_steady_state_probability: float = param(
        0.01,
        unit="per quarter",
        source=(
            "Caiani et al. (2016) A.49–A.50: pr^D = 1% ที่ OCF และ debt service ของ steady state "
            "ใช้หา ς ของโมเดลนี้เมื่อไม่ระบุ pd_risk_aversion_*"
        ),
        gt=0,
        lt=0.5,
    )
    pd_ocf_slope: float = param(
        1.0,
        unit="dimensionless",
        source=(
            "Plan.md §5.17: β ใน pr^D = 1/(1+exp(β·OCF/ds − ς)) "
            "β = 1 คือ Eq. 3.13 ของ Caiani et al. (2016) ตรงตัว (กฎเดิมทุกบิต) "
            "β ไม่ได้อยู่ใน Caiani: เขาตั้ง slope = 1 สำหรับ firm ที่ OCF/ds ≈ 8.5 "
            "firm ของโมเดลนี้ OCF/ds ≈ 0.4 จึงต้องได้ ς ติดลบ ทำให้เพดาน PD หายไปเมื่อดอกเบี้ยขึ้น "
            "(docs/features/credit_pd.md) β > 1 คือการปรับสเกล OCF/ds ให้ ς > 0"
        ),
        gt=0,
    )
    pd_risk_aversion_consumption: float | None = param(
        None,
        unit="dimensionless",
        source=(
            "Plan.md §5.17: ς_c ของ bank ต่อ C-firm None = หาจาก OCF/ds ของ steady state เริ่มต้นตาม "
            "A.49–A.50 ที่ pr^D = pd_steady_state_probability (Caiani: 3.92 ที่ steady state ของเขา)"
        ),
        gt=0,
    )
    pd_risk_aversion_capital: float | None = param(
        None,
        unit="dimensionless",
        source=(
            "Plan.md §5.17: ς_k ของ bank ต่อ K-firm None = หาจาก steady state เริ่มต้นเหมือน ς_c "
            "(Caiani: 21.5)"
        ),
        gt=0,
    )
    pd_capital_expected_cash_flow: bool = param(
        False,
        unit="bool",
        source=(
            "Plan.md §5.17: True = K-firm ถูกประเมิน PD จาก OCF ที่คาด (กำไรขั้นต้นจากยอดขายที่คาด "
            "ซึ่งรวมคำสั่งซื้อของ period นี้ ลบเงินต้นที่ถึงกำหนด) แทน OCF ของ period ก่อน "
            "ใช้เมื่อ credit_rationing = pd เท่านั้น (Caiani 3.11: OCF^e)"
        ),
    )
    pd_ocf_excludes_deposit_interest: bool = param(
        False,
        unit="bool",
        source=(
            "Plan.md §5.17: True = OCF ที่ bank ใช้ใน PD และเพดานภาระหนี้หักดอกเบี้ยเงินฝากที่ firm "
            "ได้รับออก (OCF ที่เหลือคือกระแสเงินสดจากการดำเนินงานและหนี้) เหตุผล: firm ถือเงินฝากมาก "
            "ขึ้นดอกเบี้ยจึงดัน firm ที่กำไรบางข้ามเส้น OCF > 0 ได้ที่ว่างให้กู้เพิ่ม ทำให้ rate_hike ลด "
            "C-firm ล้ม (docs/features/credit_pd.md: ที่มาของผลที่เหลือของ rate_hike) ไม่ได้อยู่ใน Caiani "
            "(Eq. 3.13 ใช้ OCF ตามนิยามของ firm) ใช้เมื่อ credit_rationing ≠ leverage"
        ),
    )
    pd_leverage_weight: float = param(
        0.0,
        unit="logit per unit of firm leverage",
        source=(
            "Plan.md §5.17.1: γ ใน pr^D = 1/(1+exp(β·OCF/ds − ς − γ·lev⁺)) "
            "โดย lev⁺ = leverage หลังกู้ (นิยามเดียวกับ leverage_includes_capital) "
            "0 = Eq. 3.13 เดิมทุกบิต ไม่ได้อยู่ใน Caiani เหตุผล: PD ที่ใช้จริง (Ohlson O-score, "
            "Merton distance-to-default) รวม leverage และใน panel ของโมเดล leverage ทำนายการล้ม "
            "เพิ่มจาก OCF (§10.5 ขั้น 1-P) ς ที่หาจาก steady state หัก "
            "γ·lev₀ ออก ให้ firm ตัวแทนเริ่มที่ pr^0 เท่าเดิม ไม่มีแหล่งข้อมูล ต้อง calibrate "
            "ใช้เมื่อ credit_rationing ≠ leverage"
        ),
        ge=0,
    )
    dscr_min: float = param(
        1.2,
        unit="times",
        source="Plan.md §5.6 (dscr^min) 0 = ปิดเงื่อนไข DSCR (credit channel: §5.7)",
        ge=0,
    )
    loan_term: int = param(8, unit="quarters", source="Plan.md §5.6 (η); ผ่อนเงินต้นเท่ากันทุกงวด", ge=1)
    investment_loan_term: int = param(
        20,
        unit="quarters",
        source="Plan.md §5.12 (η_I): เงินกู้ส่วนลงทุนผ่อนนานกว่าส่วนค่าจ้าง; Caiani et al. (2016) η = 20",
        ge=1,
    )
    dividend_payout: float = param(
        1.0,
        unit="share of after-tax profit",
        source=(
            "Plan.md §5.6 (ρ_b = 0.6) ใช้ 1.0 ใน Phase 4 ด้วยเหตุผลเดียวกับ ρ_f (Plan.md §5.10): "
            "ยังไม่มี investment กำไรสะสมของ bank ไม่มีที่ใช้ แต่ตั้งแต่ bank ถือ bill (ดอกเบี้ย r^B) "
            "กำไรที่เก็บไว้ทำให้ทุน bank โตโดยรัฐต้องขาดดุลมารองรับ หนี้/GDP โตจาก 0.7 เป็น 2.8 ใน 600 ไตรมาส "
            "ที่ 1.0 หนี้/GDP นิ่งที่ ~0.7 (ยังจ่ายปันผลเฉพาะเมื่อ CR ≥ CR*) "
            "ที่ไม่มี nominal growth ต้องใช้ 1.0 baseline.toml ใช้ 0.6 คู่กับ wage_indexation_annual "
            "(Plan.md §5.12)"
        ),
        ge=0,
        le=1,
    )
    reserve_requirement: float = param(
        0.05, unit="share of deposits", source="Plan.md §5.6 (ρ^req)", ge=0, lt=1
    )
    liquidity_target: float = param(
        0.10, unit="reserves / deposits", source="Plan.md §5.6 (LR*)", ge=0, lt=1
    )
    credit_search_partners: int = param(
        3,
        unit="banks",
        source="Plan.md §4 step 3 (Z banks); Caiani et al. (2016) Table 3 (χ_l = 3)",
        ge=1,
    )
    deposit_search_partners: int = param(
        3,
        unit="banks",
        source="Plan.md §4 step 11; Caiani et al. (2016) Table 3 (χ_d = 3)",
        ge=1,
    )
    deposit_choice_intensity: float = param(
        4.62098,
        unit="dimensionless",
        source="Caiani et al. (2016) Table 3 (ε_d = ln 2 / 0.15)",
        gt=0,
    )
    resolution: str = param(
        "bail_out",
        unit="rule name",
        source=(
            "Plan.md §5.3: bank ที่ NW < 0 ถูกแก้ด้วยรัฐเติมทุน (bail_out) หรือตัด deposits "
            "(bail_in) (config.py: RESOLUTION_RULES; Julia: policy/rules.jl)"
        ),
    )
    insured_deposit_limit: float = param(
        0.0,
        unit="nominal per depositor",
        source="Caiani et al. (2016) §3.3: ไม่มีวงเงินประกัน ผู้ฝากทุกรายรับผลขาดทุนตามสัดส่วน (bail_in)",
        ge=0,
    )

    @field_validator("resolution")
    @classmethod
    def _resolution_must_be_registered(cls, name: str) -> str:
        return _registered(name, RESOLUTION_RULES, "banks.resolution")

    @field_validator("credit_rationing")
    @classmethod
    def _credit_rationing_must_be_known(cls, name: str) -> str:
        if name not in _CREDIT_RATIONING:
            msg = f"credit_rationing = {name!r} ต้องเป็นหนึ่งใน {_CREDIT_RATIONING}"
            raise ValueError(msg)
        return name

    size_dispersion: float = param(
        0.0,
        unit="std of log size weight",
        source=(
            "Plan.md §5.18.4 (σ_b): bank มีสัดส่วนลูกค้าเงินฝากและเงินกู้เริ่มต้นไม่เท่ากัน น้ำหนักของ bank b "
            "∝ exp(σ_b z_b) (ผู้ฝากและผู้กู้เลือก bank ตามน้ำหนักนี้ตอนเริ่ม) 0 = เท่ากัน (กฎเดิม เหมือนเดิม"
            "ทุกบิต) ยังไม่มีค่า calibrate จากข้อมูล: ใช้เป็นค่าทดสอบความไวเท่านั้น ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )
    loan_spread_dispersion_annual: float = param(
        0.0,
        unit="std per year (rate)",
        source=(
            "Plan.md §5.18.4 (σ_μ): bank แต่ละแห่งมีส่วนต่างอัตราเงินกู้ของตัวเอง μ_b = μ + ε_b "
            "ε_b ~ N(0, σ_μ²) (ค่าเฉลี่ยเท่าเดิม ไม่ติดลบรวม) firm เลือก bank ที่เสนอราคาถูกสุดในกลุ่มที่สุ่มได้ "
            "0 = เท่ากัน (กฎเดิม เหมือนเดิมทุกบิต) ยังไม่มีค่า calibrate จากข้อมูล ตั้งตอนเริ่มเท่านั้น"
        ),
        ge=0,
    )

    @property
    def loan_spread_dispersion(self) -> float:
        return annual_to_quarterly(self.loan_spread_dispersion_annual)

    @property
    def loan_spread(self) -> float:
        return annual_to_quarterly(self.loan_spread_annual)

    @property
    def deposit_spread(self) -> float:
        return annual_to_quarterly(self.deposit_spread_annual)

    @property
    def capital_shortfall_premium(self) -> float:
        return annual_to_quarterly(self.capital_shortfall_premium_annual)

    @property
    def leverage_premium(self) -> float:
        return annual_to_quarterly(self.leverage_premium_annual)

    @property
    def liquidity_premium(self) -> float:
        return annual_to_quarterly(self.liquidity_premium_annual)

    @model_validator(mode="after")
    def _minimum_capital_must_not_exceed_the_target(self) -> BanksConfig:
        if self.capital_ratio_min > self.capital_ratio_target:
            msg = "capital_ratio_min ต้องไม่เกิน capital_ratio_target"
            raise ValueError(msg)
        return self


def _registered(name: str, registry: tuple[str, ...], field: str) -> str:
    if name not in registry:
        msg = f"{field} = {name!r} ไม่อยู่ใน registry: {sorted(registry)}"
        raise ValueError(msg)
    return name


class CentralBankConfig(_Section):
    """นโยบายการเงินของ CB (Plan.md §5.5) Phase 3 ใช้ policy rate คงที่ (Taylor rule: Phase 4)"""

    policy_rate_annual: float = param(
        0.03, unit="per year", source="Plan.md §5.6 (r̄ = 0.03/4 ต่อไตรมาส)", ge=0
    )
    reserve_spread_annual: float = param(
        0.02,
        unit="per year",
        source="Plan.md §5.5 (s^R): r^R = r^cb − s^R (ติดลบไม่ได้: ตัดที่ 0)",
        ge=0,
    )
    advance_spread_annual: float = param(
        0.01, unit="per year", source="Plan.md §5.5 (s^A): r^A = r^cb + s^A", ge=0
    )
    bond_spread_annual: float = param(
        0.0, unit="per year", source="Plan.md §5.6 (s^B): r^B = r^cb + s^B", ge=0
    )
    rule: str = param(
        "fixed",
        unit="rule name",
        source="Plan.md §5.5: fixed | taylor (config.py: MONETARY_RULES; Julia: policy/rules.jl)",
    )
    natural_rate_annual: float = param(
        0.01,
        unit="per year",
        source="Plan.md §5.5 (r*): ค่าชั่วคราว ใช้เมื่อ rule = taylor",
    )
    inflation_target_annual: float = param(
        0.02,
        unit="per year",
        source="Plan.md §5.5 (π*): ค่าชั่วคราว (ไม่ใช่เป้าของประเทศใด: Plan.md §0) ใช้เมื่อ rule = taylor",
    )
    natural_unemployment: float = param(
        0.08,
        unit="share of labor force",
        source="Plan.md §5.5 (u*): เท่ากับ u เริ่มต้นของ Caiani et al. (2016) Table 3",
        ge=0,
        lt=1,
    )
    taylor_inflation_weight: float = param(
        1.5, unit="dimensionless", source="Plan.md §5.5 (φ_π): Taylor (1993)", ge=0
    )
    taylor_unemployment_weight: float = param(
        0.5,
        unit="dimensionless (u เป็นสัดส่วน)",
        source="Plan.md §5.5 (φ_u): ค่าชั่วคราว ตามแนว Taylor (1993)",
        ge=0,
    )
    smoothing: float = param(
        0.8,
        unit="dimensionless",
        source="Plan.md §5.5 (ρ_r): ค่าชั่วคราว ตามแนวปฏิบัติของ Taylor rule แบบ inertial",
        ge=0,
        lt=1,
    )

    @field_validator("rule")
    @classmethod
    def _rule_must_be_registered(cls, name: str) -> str:
        return _registered(name, MONETARY_RULES, "central_bank.rule")

    @property
    def policy_rate(self) -> float:
        return annual_to_quarterly(self.policy_rate_annual)

    @property
    def reserve_spread(self) -> float:
        return annual_to_quarterly(self.reserve_spread_annual)

    @property
    def advance_spread(self) -> float:
        return annual_to_quarterly(self.advance_spread_annual)

    @property
    def bond_spread(self) -> float:
        return annual_to_quarterly(self.bond_spread_annual)


class OpenEconomyConfig(_Section):
    """Rest of World แบบ aggregate (Plan.md §5.8, Phase 6) ปิดเป็นค่าเริ่มต้น: `enabled = false` ต้องได้ผล
    ตรงกับเศรษฐกิจปิดทุกตัวเลข (ไม่ใช้เลขสุ่ม ไม่มี flow ไม่เปลี่ยนราคา)"""

    enabled: bool = param(
        False,
        unit="flag",
        source="Plan.md §5.8 (open_economy.enabled): เปลี่ยนกลาง run ไม่ได้ (intervention ปฏิเสธ)",
    )
    exchange_rate_initial: float = param(
        1.0,
        unit="domestic currency per foreign currency",
        source=(
            "Plan.md §5.8 (e₀): หน่วยอ้างอิง generic economy ไม่ผูกกับสกุลเงินใด "
            "ราคาต่างประเทศเริ่มต้นตั้งให้ q₀ = 1"
        ),
        gt=0,
    )
    exchange_rate_index: float = param(
        1.0,
        unit="ratio to e₀",
        source=(
            "Plan.md §5.8 (e_t = e₀ × ดัชนี): exogenous = fixed exchange rate โดยนัย ตั้งค่า > 1 ด้วย "
            "intervention เพื่อจำลองค่าเงินอ่อน (e ↑)"
        ),
        gt=0,
    )
    foreign_inflation_annual: float = param(
        0.02,
        unit="per year",
        source=(
            "Plan.md §5.8 (π*): ค่าชั่วคราว = เป้า inflation ในประเทศ (central_bank."
            "inflation_target_annual) ถ้า inflation ในประเทศเฉลี่ยต่างจากนี้ q จะเลื่อนต่อเนื่อง "
            "ให้ตั้งตามที่ calibrate (configs/variants/calibrated_open.toml)"
        ),
    )
    export_price_elasticity: float = param(
        1.0,
        unit="dimensionless",
        source="Plan.md §5.6 (η_x): ค่าชั่วคราว ตามแนว Marshall–Lerner (η_x + η_m > 1) ต้อง calibrate",
        ge=0,
    )
    import_price_elasticity: float = param(
        1.0,
        unit="dimensionless",
        source="Plan.md §5.6 (η_m): ค่าชั่วคราว ต้อง calibrate",
        ge=0,
    )
    import_share: float = param(
        0.2,
        unit="share of household consumption budget",
        source="Plan.md §5.6 (m̄): ส่วนแบ่งการนำเข้าเมื่อ q = 1 ค่าชั่วคราว ต้อง calibrate",
        ge=0,
        lt=1,
    )
    import_share_max: float = param(
        0.6,
        unit="share of household consumption budget",
        source="Plan.md §5.6 (m^max): เพดานของส่วนแบ่งการนำเข้า ค่าชั่วคราว",
        gt=0,
        lt=1,
    )
    export_buyers: int = param(
        20,
        unit="buyers",
        source=(
            "ค่าชั่วคราว (Plan.md §5.8): จำนวนหน่วยซื้อของ RoW ที่แบ่งงบส่งออกเท่ากัน แต่ละหน่วยค้นหา "
            "supplier แบบ HH (เหมือน government.procurement_units) ไม่มีค่าอ้างอิง"
        ),
        ge=1,
    )

    @model_validator(mode="after")
    def _import_share_must_not_exceed_its_cap(self) -> OpenEconomyConfig:
        if self.import_share > self.import_share_max:
            msg = (
                f"import_share ({self.import_share}) ต้องไม่เกิน "
                f"import_share_max ({self.import_share_max})"
            )
            raise ValueError(msg)
        return self

    @property
    def foreign_inflation(self) -> float:
        return annual_to_quarterly(self.foreign_inflation_annual)


class HouseholdCreditConfig(_Section):
    """สินเชื่อครัวเรือน (Plan.md §5.16, Phase 6) ปิดเป็นค่าเริ่มต้น: `enabled = false` ต้องได้ผลตรงกับ
    เศรษฐกิจที่ไม่มีหนี้ครัวเรือนทุกบิต (ไม่มีเงินกู้ ไม่มี flow ไม่ดึงเลขสุ่ม) ทุกค่าไม่ได้ calibrate จากข้อมูล"""

    enabled: bool = param(
        False,
        unit="flag",
        source="Plan.md §5.16 (household_credit.enabled): เปลี่ยนกลาง run ไม่ได้ (intervention ปฏิเสธ)",
    )
    target_debt_to_income: float = param(
        4.0,
        unit="quarters of expected disposable income",
        source=(
            "Plan.md §5.16 (ℓ): ค่าชั่วคราวไม่มีที่มา 4 ไตรมาส = หนี้เท่ารายได้ 1 ปี "
            "(เทียบ: หนี้ครัวเรือนไทย ≈ 87% ของ GDP, ธปท. Q4/2025: ไม่ได้ calibrate กับข้อมูลใด)"
        ),
        ge=0,
    )
    adjustment_speed: float = param(
        0.1,
        unit="fraction of gap/quarter",
        source="Plan.md §5.16 (κ_h): ค่าชั่วคราว ขอกู้ 10% ของส่วนต่างระหว่างหนี้เป้าหมายกับหนี้จริงต่อไตรมาส",
        gt=0,
        le=1,
    )
    max_service_to_income: float = param(
        0.25,
        unit="debt service / expected disposable income per quarter",
        source=(
            "Plan.md §5.16 (θ): เพดาน DSTI ค่าชั่วคราว (macroprudential lever: ปรับด้วย intervention "
            "เช่น household_credit.max_service_to_income)"
        ),
        gt=0,
        le=1,
    )
    loan_term: int = param(
        40,
        unit="quarters",
        source="Plan.md §5.16 (η_h): ผ่อนเงินต้นเท่ากันทุกงวด ค่าชั่วคราว 10 ปี",
        ge=1,
    )
    spread_annual: float = param(
        0.02,
        unit="per year",
        source=(
            "Plan.md §5.16 (μ^H): ส่วนต่างอัตราเงินกู้ครัวเรือนบนอัตราเงินกู้ของ firm (ไม่มี leverage premium)"
        ),
        ge=0,
    )
    spending_share: float = param(
        0.8,
        unit="fraction of new loan",
        source=("Plan.md §5.16 (ψ): ส่วนของเงินกู้ใหม่ที่ใช้จ่ายใน period ที่กู้ ส่วนที่เหลือเป็นเงินฝาก ค่าชั่วคราว"),
        ge=0,
        le=1,
    )
    default_after: int = param(
        4,
        unit="quarters",
        source="Plan.md §5.16: จ่ายภาระหนี้ไม่ครบติดต่อกันกี่ไตรมาสจึงถูกตัดหนี้สูญ ค่าชั่วคราว",
        ge=1,
    )

    @property
    def spread(self) -> float:
        """μ^H รายไตรมาส (แปลงที่นี่จุดเดียว: CLAUDE.md golden rule ข้อ 8)"""
        return annual_to_quarterly(self.spread_annual)


class InterventionConfig(_Section):
    """การเปลี่ยน parameter ตามเวลา (Plan.md §5.11): ตั้ง `parameter` = `value` ตั้งแต่ไตรมาส `start`

    ถึงก่อนไตรมาส `end` (ไม่ระบุ `end` = ถาวร) แล้วกลับเป็นค่าเดิมใน config
    ใช้ได้กับ section firms, households, government, banks, central_bank, open_economy,
    household_credit เท่านั้น
    (ขนาด agent, ความยาว simulation และค่าเริ่มต้นแก้กลาง run ไม่ได้)
    """

    parameter: str = Field(
        json_schema_extra={
            "unit": "section.field",
            "source": "Plan.md §5.11: เช่น government.income_tax_rate",
        }
    )
    start: int = Field(
        ge=0,
        json_schema_extra={"unit": "quarters", "source": "Plan.md §7.1 (t₀): หลัง burn-in"},
    )
    end: int | None = Field(
        default=None,
        json_schema_extra={
            "unit": "quarters",
            "source": "Plan.md §5.11: ไม่ระบุ = ถาวร ระบุ = กลับเป็นค่าเดิมตั้งแต่ไตรมาสนี้",
        },
    )
    value: bool | int | float | str = Field(
        json_schema_extra={"unit": "ตาม parameter", "source": "Plan.md §5.11"}
    )

    @model_validator(mode="after")
    def _end_must_follow_start(self) -> InterventionConfig:
        if self.end is not None and self.end <= self.start:
            msg = f"end ({self.end}) ต้องมากกว่า start ({self.start})"
            raise ValueError(msg)
        return self


class EquityMarketConfig(_Section):
    """ตลาดหุ้นของ firm (Plan.md §5.19) ปิดเป็นค่าเริ่มต้น: `enabled = false` ต้องได้ผลตรงกับเดิมทุกบิต
    (ไม่มี stock/field ใหม่ ไม่ดึงเลขสุ่ม) ทุกค่านอกจาก q₀ ไม่ได้ calibrate จากข้อมูล: เป็นค่าทดสอบความไว"""

    enabled: bool = param(
        False,
        unit="flag",
        source="Plan.md §5.19: เปลี่ยนกลาง run ไม่ได้ (intervention ปฏิเสธ)",
    )
    tobin_q0: float = param(
        1.0,
        unit="market value / book value",
        source=(
            "Plan.md §5.19 (q₀): ราคาตลาดต่อมูลค่าตามบัญชีของหุ้น ณ steady state "
            "(1 = ที่ราคาตามบัญชี ส่วนต่างจาก 1 เป็นผลของอัตราดอกเบี้ยและอัตราปันผลเท่านั้น) "
            "ตั้งตอนเริ่มเท่านั้น"
        ),
        gt=0,
    )
    dividend_smoothing: float = param(
        0.1,
        unit="share per quarter",
        source=(
            "Plan.md §5.19 (λ): ความเร็วที่ปันผลที่คาดไว้ตามปันผลจริงของ firm ทั้งระบบ ค่าทดสอบความไว ไม่มีที่มา"
        ),
        gt=0,
        le=1,
    )
    price_adjustment: float = param(
        0.1,
        unit="share per quarter",
        source=(
            "Plan.md §5.19 (κ): ความเร็วที่ q เข้าหาค่า fundamental ทุกไตรมาส (1 = ทันที) "
            "ค่าทดสอบความไว ไม่มีที่มา"
        ),
        gt=0,
        le=1,
    )
    minimum_yield: float = param(
        0.002,
        unit="per quarter",
        source=(
            "Plan.md §5.19 (y_min): พื้นของอัตราคิดลด r + ρ − g กันราคา fundamental พุ่งเมื่อ "
            "ส่วนต่างเข้าใกล้ 0 (ค่าทางเทคนิค ไม่ใช่ค่าจากข้อมูล)"
        ),
        gt=0,
    )
    wealth_effect: float = param(
        0.15,
        unit="share of α₂",
        source=(
            "Plan.md §5.19 (ε): สัดส่วนของ α₂ (propensity to consume wealth) ที่ใช้กับส่วนต่างของราคาตลาด "
            "กับมูลค่าตามบัญชีของหุ้น 0 = ไม่มี wealth effect (ราคาหุ้นไม่กระทบเศรษฐกิจจริง) "
            "ยังไม่มีค่าอ้างอิงที่ยืนยันได้: ใช้ทดสอบความไว"
        ),
        ge=0,
        le=1,
    )


class AggregateShockConfig(_Section):
    """shock ร่วมของการบริโภค (Plan.md §5.22) ปิดเป็นค่าเริ่มต้น: `consumption_sigma = 0` ต้องได้ผลตรงเดิมทุกบิต
    (ไม่ดึงเลขสุ่ม ไม่มี field ใน dump ไม่มีคอลัมน์ใหม่) ทั้งสองค่ายังไม่ได้ calibrate (แผน: Plan.md §10.4 ข้อ 2)
    section นี้แก้กลาง run ไม่ได้ (ไม่อยู่ใน `MUTABLE_SECTIONS`): shock เป็นส่วนของสภาพแวดล้อม ไม่ใช่นโยบาย
    เพื่อให้ baseline กับ scenario ได้เส้นทาง shock เดียวกัน"""

    consumption_sigma: float = param(
        0.0,
        unit="log points per quarter",
        source=(
            "Plan.md §5.22 (σ_z): ส่วนเบี่ยงเบนมาตรฐานของนวัตกรรม ε ใน z_t = ρ_z z_{t−1} + σ_z ε_t "
            "ซึ่งคูณงบบริโภคของ household ทุกคนด้วย κ_t = exp(z_t − Var(z)/2) 0 = ปิด "
            "ยังไม่ได้ calibrate (§10.4 ข้อ 2: เป้าแอมพลิจูดโครงสร้างของ GDP ที่ไม่ขึ้นกับ N)"
        ),
        ge=0,
    )
    consumption_persistence: float = param(
        0.9,
        unit="share per quarter",
        source=(
            "Plan.md §5.22 (ρ_z): ความคงอยู่ของ shock (AR(1)) ใช้เมื่อ consumption_sigma > 0 เท่านั้น "
            "0.9 = ค่าที่ดีที่สุดของต้นแบบ (docs/validation/out_of_sample.md) ไม่ใช่ค่า calibrate "
            "ต้อง < 1 เพื่อให้ Var(z) = σ_z²/(1 − ρ_z²) มีค่า"
        ),
        ge=0,
        lt=1,
    )
    investment_sigma: float = param(
        0.0,
        unit="log points per quarter",
        source=(
            "Plan.md §5.22.1 (σ_I): ส่วนเบี่ยงเบนมาตรฐานของนวัตกรรม η ใน ζ_t = ρ_I ζ_{t−1} + σ_I η_t "
            "ซึ่งคูณแผนลงทุนของ C-firm ทุกรายด้วย λ_t = exp(ζ_t − Var(ζ)/2) (η อิสระจาก ε ของการบริโภค) "
            "0 = ปิด ยังไม่ได้ calibrate (docs/features/aggregate_shock.md ขั้นที่ 2)"
        ),
        ge=0,
    )
    investment_persistence: float = param(
        0.9,
        unit="share per quarter",
        source=(
            "Plan.md §5.22.1 (ρ_I): ความคงอยู่ของ shock การลงทุน (AR(1)) ใช้เมื่อ investment_sigma > 0 "
            "เท่านั้น ค่าเริ่มต้นเท่า consumption_persistence ไม่ใช่ค่า calibrate ต้อง < 1"
        ),
        ge=0,
        lt=1,
    )


class ModelConfig(_Section):
    """config ทั้งหมดของ `Model(config, seed)` (seed ไม่อยู่ใน config: Plan.md §6.6)"""

    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    firms: FirmsConfig = Field(default_factory=FirmsConfig)
    households: HouseholdsConfig = Field(default_factory=HouseholdsConfig)
    government: GovernmentConfig = Field(default_factory=GovernmentConfig)
    banks: BanksConfig = Field(default_factory=BanksConfig)
    central_bank: CentralBankConfig = Field(default_factory=CentralBankConfig)
    initial: InitialConditionsConfig = Field(default_factory=InitialConditionsConfig)
    open_economy: OpenEconomyConfig = Field(default_factory=OpenEconomyConfig)
    household_credit: HouseholdCreditConfig = Field(default_factory=HouseholdCreditConfig)
    equity_market: EquityMarketConfig = Field(default_factory=EquityMarketConfig)
    aggregate_shock: AggregateShockConfig = Field(default_factory=AggregateShockConfig)
    interventions: list[InterventionConfig] = param(
        [],
        unit="list",
        source="Plan.md §5.11: scenario = baseline + intervention ที่ t₀ (ว่าง = ไม่มี intervention)",
    )

    @model_validator(mode="after")
    def _interventions_must_apply_to_real_parameters(self) -> ModelConfig:
        # import ตอนใช้งาน: policy.interventions ต้อง import config (หลีกเลี่ยง import วน)
        from abm.policy.interventions import validate_interventions

        validate_interventions(self)
        return self

    @model_validator(mode="after")
    def _public_servants_must_fit_in_the_population(self) -> ModelConfig:
        if round(self.government.public_employment_share * self.population.n_households) < 0:
            msg = "public_employment_share ต้องไม่ติดลบ"
            raise ValueError(msg)
        return self


_MAX_EXTENDS_DEPTH = 8


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """รวม dict ซ้อนกัน: ค่าใน override ทับ base (table รวมกันทีละ key, list/ค่าเดี่ยวถูกแทนทั้งก้อน)"""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_toml(path: Path, depth: int = 0) -> dict[str, Any]:
    if depth > _MAX_EXTENDS_DEPTH:
        msg = f"extends ซ้อนเกิน {_MAX_EXTENDS_DEPTH} ชั้น (วนซ้ำหรือไม่?): {path}"
        raise ValueError(msg)
    with path.open("rb") as file:
        raw: dict[str, Any] = tomllib.load(file)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _merge(_read_toml(path.parent / parent, depth + 1), raw)


def load_config(path: Path) -> ModelConfig:
    """โหลดและตรวจ config จากไฟล์ TOML (Plan.md §6.1 ข้อ 6)

    ไฟล์ scenario ใช้ `extends = "../baseline.toml"` (path เทียบกับไฟล์นั้น) เพื่อรับค่าจาก
    baseline แล้วระบุเฉพาะส่วนที่ต่าง ซึ่งทำให้ baseline กับ scenario ต่างกันแค่ที่ตั้งใจ (Plan.md §7.1)

    Raises:
        FileNotFoundError: ไม่พบไฟล์
        tomllib.TOMLDecodeError: TOML ผิดรูปแบบ
        pydantic.ValidationError: มี key ที่ไม่รู้จัก หรือค่าอยู่นอกขอบเขต
    """
    return ModelConfig.model_validate(_read_toml(path))
