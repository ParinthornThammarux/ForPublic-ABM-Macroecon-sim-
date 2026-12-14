"""ชื่อคอลัมน์กระแสเงินระหว่าง sector รายไตรมาส (แถวบนของ TFM: Plan.md §3.2) สำหรับ visualization

Julia engine (`src/julia/ABMEngine/src/observers/metrics.jl`: `flow_matrix_metrics`) คำนวณคอลัมน์
`flow_<ประเภท>_<ผู้จ่าย>_to_<ผู้รับ>` และ `net_lending_<ภาค>` ของทุกไตรมาส จาก flow รายภาคใน ledger และ
`FLOW_ROUTES` (ผู้จ่าย → ผู้รับของแต่ละ flow) ไฟล์นี้เก็บชื่อคอลัมน์ฝั่ง Python (ลำดับ `PAIRS` ต้องตรงกับ Julia:
`test_engine_contract.py` ตรวจว่าทุกคอลัมน์อยู่ใน macro ที่ Julia ส่งกลับ)

- INVESTMENT เป็น firm → firm (ยอดสุทธิรายภาคเป็น 0) จึงใช้ยอดรวมของการลงทุนแทน
- CB_PROFIT_TRANSFER ไปได้สองทิศ (CB → gov เมื่อกำไร, gov → CB เมื่อขาดทุน) แยกตามเครื่องหมาย
"""

from collections.abc import Mapping

import numpy as np

from abm._typing import F64
from abm.accounting.flows import FLOW_ROUTES, FlowType, Sector

FLOW_PREFIX = "flow_"
NET_LENDING_PREFIX = "net_lending_"


def flow_column(flow: FlowType, payer: Sector, receiver: Sector) -> str:
    return f"{FLOW_PREFIX}{flow.name.lower()}_{payer.name.lower()}_to_{receiver.name.lower()}"


def net_lending_column(sector: Sector) -> str:
    return f"{NET_LENDING_PREFIX}{sector.name.lower()}"


# (flow, ผู้จ่าย, ผู้รับ) เรียงตามลำดับของ FlowType แล้วตามภาค: ลำดับคงที่ จึงได้คอลัมน์ชุดเดียวกันทุก run
PAIRS: tuple[tuple[FlowType, Sector, Sector], ...] = tuple(
    (flow, payer, receiver) for flow in FlowType for payer, receiver in sorted(FLOW_ROUTES[flow])
)


def sector_pair_totals(frame: Mapping[str, F64]) -> dict[tuple[Sector, Sector], F64]:
    """รวมทุก flow ของคู่ภาคเดียวกัน (ผู้จ่าย → ผู้รับ) จากคอลัมน์ `flow_*` (ไม่รวมคู่ที่จ่ายภายในภาคเดียวกัน)

    `frame` = mapping ชื่อคอลัมน์ → array ใดก็ได้ที่บวกกันได้ (เช่น ค่าราย period ของ ensemble)"""
    totals: dict[tuple[Sector, Sector], F64] = {}
    for flow, payer, receiver in PAIRS:
        if payer == receiver:
            continue
        values = np.asarray(frame[flow_column(flow, payer, receiver)], dtype=np.float64)
        key = (payer, receiver)
        totals[key] = totals[key] + values if key in totals else values.copy()
    return totals
