"""Sector, FlowType (แถวของ TFM), RevaluationType: ตารางข้อมูลของระบบบัญชี (Plan.md §3.2)

ตั้งแต่ M7 การบันทึกบัญชี (ledger, payments, SFC checks) อยู่ที่ Julia (`src/julia/ABMEngine/src/accounting/`)
ไฟล์นี้เป็น
**ข้อมูลที่ Python เป็นเจ้าของ** และส่งให้ Julia ผ่าน `render_contract()` (`abm.engine.export`) ด้วย:
sector, flow พร้อม route และ revaluation Python ใช้ตารางเดียวกันตั้งชื่อคอลัมน์ `flow_*` ของ macro
และวาดแผนภาพของ dashboard

Golden rule ข้อ 2: flow ใหม่ต้องครบ 3 อย่าง คือ (1) member ใน `FlowType` (2) route ใน
`FLOW_ROUTES` ซึ่งคือรูปแบบของแถวนั้นใน TFM ว่า sector ไหนจ่ายให้ sector ไหนได้ และ (3) test ยืนยันว่า
SFC ยังผ่าน (`tests/model/test_flows.py` ตรวจว่าทุก FlowType มี route และ label;
`tests/engine/test_engine_contract.py` ตรวจว่า Julia ได้ตารางเดียวกัน)

FlowType เป็นเฉพาะ **flow ที่เปลี่ยน net financial assets ของ sector** (แถวบนของ TFM)
ธุรกรรมที่แค่เปลี่ยนรูปสินทรัพย์ (ปล่อยกู้, ชำระเงินต้น, ซื้อพันธบัตร, advance) ไม่ใช่ FlowType
แต่เป็นแถว Δ ของ TFM ซึ่งคำนวณจากส่วนต่างของ stock (`accounting/instruments.jl`)
"""

from enum import IntEnum


class Sector(IntEnum):
    """คอลัมน์ของ BSM/TFM ค่าเป็น index ของ array ห้ามเปลี่ยนเลข เพิ่ม sector ต่อท้ายเท่านั้น"""

    HOUSEHOLD = 0
    FIRM = 1
    BANK = 2
    GOVERNMENT = 3
    CENTRAL_BANK = 4
    REST_OF_WORLD = 5  # Phase 6 (Plan.md §3.4): คอลัมน์ว่างเสมอเมื่อ open_economy.enabled = false


N_SECTORS = len(Sector)
# sector ที่มี agent ตัวเดียว (index ต้องเป็น 0 เสมอ)
SINGLE_AGENT_SECTORS = frozenset({Sector.GOVERNMENT, Sector.CENTRAL_BANK, Sector.REST_OF_WORLD})
SECTOR_LABELS: dict[Sector, str] = {
    Sector.HOUSEHOLD: "Households",
    Sector.FIRM: "Firms",
    Sector.BANK: "Banks",
    Sector.GOVERNMENT: "Government",
    Sector.CENTRAL_BANK: "Central Bank",
    Sector.REST_OF_WORLD: "Rest of World",
}


class FlowType(IntEnum):
    """แถวของ TFM (Plan.md §3.2) ค่าเป็น index ของ accumulator ห้ามเปลี่ยนเลข"""

    CONSUMPTION = 0
    GOVERNMENT_PURCHASES = 1
    INVESTMENT = 2
    WAGES = 3
    UNEMPLOYMENT_BENEFITS = 4
    INCOME_TAX = 5
    PROFIT_TAX = 6
    DIVIDENDS = 7
    DEPOSIT_INTEREST = 8
    LOAN_INTEREST = 9
    BOND_INTEREST = 10
    RESERVE_INTEREST = 11
    ADVANCE_INTEREST = 12
    CB_PROFIT_TRANSFER = 13
    CAPITAL_TRANSFER_ENTRY = 14
    CAPITAL_TRANSFER_BAILOUT = 15
    EXPORTS = 16
    IMPORTS = 17


N_FLOW_TYPES = len(FlowType)

FLOW_LABELS: dict[FlowType, str] = {
    FlowType.CONSUMPTION: "Consumption",
    FlowType.GOVERNMENT_PURCHASES: "Government purchases",
    FlowType.INVESTMENT: "Investment",
    FlowType.WAGES: "Wages (private + public)",
    FlowType.UNEMPLOYMENT_BENEFITS: "Unemployment benefits",
    FlowType.INCOME_TAX: "Income tax",
    FlowType.PROFIT_TAX: "Profit tax",
    FlowType.DIVIDENDS: "Dividends",
    FlowType.DEPOSIT_INTEREST: "Interest on deposits",
    FlowType.LOAN_INTEREST: "Interest on loans",
    FlowType.BOND_INTEREST: "Interest on bonds",
    FlowType.RESERVE_INTEREST: "Interest on reserves",
    FlowType.ADVANCE_INTEREST: "Interest on advances",
    FlowType.CB_PROFIT_TRANSFER: "CB profit transfer",
    FlowType.CAPITAL_TRANSFER_ENTRY: "Capital transfer: new firm equity",
    FlowType.CAPITAL_TRANSFER_BAILOUT: "Capital transfer: bank bail-out",
    FlowType.EXPORTS: "Exports",
    FlowType.IMPORTS: "Imports",
}

_H, _F, _B, _G, _C, _R = (
    Sector.HOUSEHOLD,
    Sector.FIRM,
    Sector.BANK,
    Sector.GOVERNMENT,
    Sector.CENTRAL_BANK,
    Sector.REST_OF_WORLD,
)

# (sector ผู้จ่าย, sector ผู้รับ) ที่ยอมรับของแต่ละ flow = รูปแบบของแถวใน TFM (Plan.md §3.2)
FLOW_ROUTES: dict[FlowType, frozenset[tuple[Sector, Sector]]] = {
    FlowType.CONSUMPTION: frozenset({(_H, _F)}),
    FlowType.GOVERNMENT_PURCHASES: frozenset({(_G, _F)}),
    FlowType.INVESTMENT: frozenset({(_F, _F)}),
    FlowType.WAGES: frozenset({(_F, _H), (_G, _H)}),
    FlowType.UNEMPLOYMENT_BENEFITS: frozenset({(_G, _H)}),
    FlowType.INCOME_TAX: frozenset({(_H, _G)}),
    FlowType.PROFIT_TAX: frozenset({(_F, _G), (_B, _G)}),
    FlowType.DIVIDENDS: frozenset({(_F, _H), (_B, _H)}),
    FlowType.DEPOSIT_INTEREST: frozenset({(_B, _H), (_B, _F)}),
    FlowType.LOAN_INTEREST: frozenset({(_F, _B), (_H, _B)}),
    FlowType.BOND_INTEREST: frozenset({(_G, _B), (_G, _C)}),
    FlowType.RESERVE_INTEREST: frozenset({(_C, _B)}),
    FlowType.ADVANCE_INTEREST: frozenset({(_B, _C)}),
    # กำไร CB โอนให้ gov ถ้า CB ขาดทุน gov โอนกลับ (Plan.md §5.5)
    FlowType.CB_PROFIT_TRANSFER: frozenset({(_C, _G), (_G, _C)}),
    FlowType.CAPITAL_TRANSFER_ENTRY: frozenset({(_H, _F)}),
    FlowType.CAPITAL_TRANSFER_BAILOUT: frozenset({(_G, _B)}),
    # RoW ซื้อสินค้าส่งออกจาก firm และ HH ซื้อสินค้านำเข้าจาก RoW (Plan.md §3.4, §5.8)
    FlowType.EXPORTS: frozenset({(_R, _F)}),
    FlowType.IMPORTS: frozenset({(_H, _R)}),
}


class RevaluationType(IntEnum):
    """การเปลี่ยนแปลงที่ไม่มีเงินเคลื่อน (Plan.md §3.2) ค่าเป็น index ของ accumulator"""

    LOAN_WRITE_OFF = 0
    BAIL_IN = 1
    INVENTORY_WRITE_OFF = 2
    CAPITAL_WRITE_DOWN = 3
    EQUITY_REVALUATION = 4

    @property
    def is_financial(self) -> bool:
        """True = revaluation ของสินทรัพย์/หนี้ทางการเงิน (รวมทุก sector เป็น 0)
        False = other changes in volume ของสินทรัพย์จริง (เปลี่ยน V)"""
        return self not in (
            RevaluationType.INVENTORY_WRITE_OFF,
            RevaluationType.CAPITAL_WRITE_DOWN,
        )


N_REVALUATION_TYPES = len(RevaluationType)
REVALUATION_LABELS: dict[RevaluationType, str] = {
    RevaluationType.LOAN_WRITE_OFF: "Loan write-off",
    RevaluationType.BAIL_IN: "Bail-in",
    RevaluationType.INVENTORY_WRITE_OFF: "Inventory write-off",
    RevaluationType.CAPITAL_WRITE_DOWN: "Capital write-down (fire sale)",
    RevaluationType.EQUITY_REVALUATION: "Equity revaluation (market price of firm shares)",
}
