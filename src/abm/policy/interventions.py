"""Intervention: เปลี่ยน parameter ตามเวลา ทั้งแบบถาวรและชั่วคราว (Plan.md §5.11)

ใช้เปรียบเทียบนโยบายตามโปรโตคอล §7.1: scenario = baseline + intervention ที่ t₀ ก่อน t₀ ทั้งสอง run
ต้องเหมือนกันทุกประการ (เลขสุ่มผูกกับ (component, period) จึงไม่เพี้ยน: Plan.md §6.1 ข้อ 7)

config เป็น immutable (golden rule ข้อ 10) การเปลี่ยนค่าจึงสร้าง `ModelConfig` ใหม่ทั้งก้อนผ่าน
validation เดิมทุกครั้ง ค่านอกขอบเขตหรือ parameter ที่ไม่มีจริงถูกปฏิเสธตั้งแต่โหลด config
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from abm.config import InterventionConfig, ModelConfig

# section ที่แก้กลาง run ได้ ส่วน simulation / population / initial เป็นโครงสร้างของ run ไม่ใช่นโยบาย
MUTABLE_SECTIONS = frozenset(
    {
        "firms",
        "households",
        "government",
        "banks",
        "central_bank",
        "open_economy",
        "household_credit",
        "equity_market",
    }
)
# parameter ที่เปลี่ยนกลาง run ไม่ได้ แม้อยู่ใน section ที่แก้ได้: เปิด/ปิด RoW เปลี่ยนโครงสร้างของ run และ e₀
# ถูกใช้ตั้ง p*₀ ตอนเริ่ม (เปลี่ยนค่าเงินกลาง run ให้ใช้ `exchange_rate_index`)
FROZEN_PARAMETERS = frozenset(
    {
        "open_economy.enabled",
        "open_economy.exchange_rate_initial",
        "household_credit.enabled",
        "equity_market.enabled",
        "equity_market.tobin_q0",
        "households.owner_fraction",
        "households.owner_equity_share",
        "households.owner_mpc_ratio",
        "households.saving_dispersion",
        "households.skill_dispersion",
        "households.skill_decay_rate",
        "firms.exit_loss_quarters",
        "firms.productivity_dispersion",
        "firms.loan_dispersion",
        "firms.deposit_dispersion",
        "banks.size_dispersion",
        "banks.loan_spread_dispersion_annual",
    }
)


def split_parameter(path: str) -> tuple[str, str]:
    """ "government.income_tax_rate" → ("government", "income_tax_rate")"""
    parts = path.split(".")
    if len(parts) != 2 or not all(parts):
        msg = f"parameter ต้องอยู่ในรูป section.field ได้ {path!r}"
        raise ValueError(msg)
    return parts[0], parts[1]


def set_parameter(config: ModelConfig, path: str, value: bool | int | float | str) -> ModelConfig:
    """config ใหม่ที่ `path` = `value` ผ่าน validation ครบ (ขอบเขต, validator ข้าม field)

    Raises:
        ValueError: section แก้ไม่ได้, ไม่มี field นั้น หรือค่าไม่ผ่าน validation
    """
    section, name = split_parameter(path)
    if path in FROZEN_PARAMETERS:
        msg = f"{path}: เปลี่ยนกลาง run ไม่ได้ (ตั้งใน config ตั้งแต่ต้น)"
        raise ValueError(msg)
    if section not in MUTABLE_SECTIONS:
        msg = f"{path}: แก้กลาง run ได้เฉพาะ section {sorted(MUTABLE_SECTIONS)}"
        raise ValueError(msg)
    current = getattr(config, section)
    if name not in type(current).model_fields:
        msg = f"{path}: ไม่มี parameter ชื่อ {name!r} ใน section {section}"
        raise ValueError(msg)
    data = config.model_dump()
    data[section][name] = value
    return type(config).model_validate(data)


def active_interventions(
    interventions: Sequence[InterventionConfig], period: int
) -> tuple[int, ...]:
    """ลำดับ (index) ของ intervention ที่มีผลใน period นี้: start ≤ t < end"""
    return tuple(
        i
        for i, item in enumerate(interventions)
        if item.start <= period and (item.end is None or period < item.end)
    )


def _apply(config: ModelConfig, items: Sequence[InterventionConfig]) -> ModelConfig:
    for item in items:
        config = set_parameter(config, item.parameter, item.value)
    return config


def effective_config(base: ModelConfig, active: Sequence[int]) -> ModelConfig:
    """config ที่ใช้จริง = base + intervention ที่ active ตามลำดับใน list (ตัวหลังทับตัวก่อน)"""
    return _apply(base, [base.interventions[i] for i in active])


def effective_parameters(base: ModelConfig, active: Sequence[int]) -> ModelConfig:
    """เหมือน `effective_config` แต่ตัด `interventions` ออกจากผล (ค่าของ parameter เท่ากันทุกตัว)

    `effective_config` ส่ง config ที่ยังมี list intervention ทั้งหมดเข้า validation ซ้ำทุกครั้งที่ตั้งค่า
    และ validator ของ `ModelConfig` ตรวจ intervention ทุกตัวอีกรอบ จึงช้าแบบกำลังสองเมื่อมี intervention
    หลายร้อยรายการ (เช่น shock รายไตรมาส: ~26 วินาทีต่อ job) ตารางที่ส่งให้ Julia ใช้เฉพาะค่า parameter
    ซึ่ง list ถูกตรวจแล้วตอนโหลด `base` จึงใช้ฟังก์ชันนี้แทนได้โดยผลไม่เปลี่ยน
    """
    bare = base.model_copy(update={"interventions": []})
    return _apply(bare, [base.interventions[i] for i in active])


def validate_interventions(config: ModelConfig) -> None:
    """ตรวจตอนโหลด config: ทุกชุดที่ active พร้อมกันตลอด timeline ต้องใช้ได้จริง

    ตรวจทุกช่วงเวลาที่ชุด intervention เปลี่ยน (ทุก start และ end) ไม่ใช่ทีละรายการ เพราะ
    บางค่าต้องเปลี่ยนคู่กัน (เช่น capital_ratio_target กับ capital_ratio_min) และเลือกลำดับใน list
    ให้ผ่านทีละขั้น ไม่เช่นนั้นจะพังกลาง run
    """
    if not config.interventions:
        return
    probe = config.model_copy(update={"interventions": []})
    boundaries = {0}
    for item in config.interventions:
        boundaries.add(item.start)
        if item.end is not None:
            boundaries.add(item.end)
    for period in sorted(boundaries):
        active = active_interventions(config.interventions, period)
        try:
            _apply(probe, [config.interventions[i] for i in active])
        except ValueError as error:
            names = [config.interventions[i].parameter for i in active]
            msg = f"intervention ที่ active พร้อมกันที่ไตรมาส {period} ({names}): {error}"
            raise ValueError(msg) from error
