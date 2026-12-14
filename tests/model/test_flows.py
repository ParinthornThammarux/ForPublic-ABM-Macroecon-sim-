"""accounting/flows.py: โครงของ TFM (Plan.md §3.2)"""

import pytest

from abm.accounting.flows import (
    FLOW_LABELS,
    FLOW_ROUTES,
    SECTOR_LABELS,
    FlowType,
    RevaluationType,
    Sector,
)


def test_every_flow_type_has_a_tfm_route_and_a_label() -> None:
    """golden rule ข้อ 2: flow ใหม่ต้องมีทั้ง enum, แถวใน TFM (route) และ label"""
    assert set(FLOW_ROUTES) == set(FlowType)
    assert set(FLOW_LABELS) == set(FlowType)
    assert set(SECTOR_LABELS) == set(Sector)
    for flow, routes in FLOW_ROUTES.items():
        assert routes, f"{flow.name} ไม่มี route"


@pytest.mark.parametrize("enum", [FlowType, Sector, RevaluationType])
def test_enum_values_are_contiguous_indices_starting_at_zero(enum: type) -> None:
    assert [int(member) for member in enum] == list(range(len(enum)))


@pytest.mark.parametrize(
    ("flow", "payer", "payee", "allowed"),
    [
        (FlowType.CONSUMPTION, Sector.HOUSEHOLD, Sector.FIRM, True),
        (FlowType.CONSUMPTION, Sector.FIRM, Sector.HOUSEHOLD, False),
        (FlowType.WAGES, Sector.GOVERNMENT, Sector.HOUSEHOLD, True),
        (FlowType.WAGES, Sector.HOUSEHOLD, Sector.FIRM, False),
        (FlowType.INCOME_TAX, Sector.HOUSEHOLD, Sector.GOVERNMENT, True),
        (FlowType.PROFIT_TAX, Sector.BANK, Sector.GOVERNMENT, True),
        (FlowType.PROFIT_TAX, Sector.HOUSEHOLD, Sector.GOVERNMENT, False),
        (FlowType.DEPOSIT_INTEREST, Sector.BANK, Sector.FIRM, True),
        (FlowType.LOAN_INTEREST, Sector.BANK, Sector.FIRM, False),
        (FlowType.BOND_INTEREST, Sector.GOVERNMENT, Sector.CENTRAL_BANK, True),
        (FlowType.RESERVE_INTEREST, Sector.CENTRAL_BANK, Sector.BANK, True),
        (FlowType.ADVANCE_INTEREST, Sector.BANK, Sector.CENTRAL_BANK, True),
        (FlowType.CB_PROFIT_TRANSFER, Sector.CENTRAL_BANK, Sector.GOVERNMENT, True),
        (FlowType.CB_PROFIT_TRANSFER, Sector.GOVERNMENT, Sector.CENTRAL_BANK, True),  # CB ขาดทุน
        (FlowType.CAPITAL_TRANSFER_ENTRY, Sector.HOUSEHOLD, Sector.FIRM, True),
        (FlowType.CAPITAL_TRANSFER_BAILOUT, Sector.GOVERNMENT, Sector.BANK, True),
        (FlowType.CAPITAL_TRANSFER_BAILOUT, Sector.BANK, Sector.GOVERNMENT, False),
    ],
)
def test_routes_follow_the_transaction_flow_matrix_in_plan(
    flow: FlowType, payer: Sector, payee: Sector, allowed: bool
) -> None:
    assert ((payer, payee) in FLOW_ROUTES[flow]) is allowed


def test_only_inventory_and_capital_write_offs_are_real_asset_revaluations() -> None:
    financial = {kind for kind in RevaluationType if kind.is_financial}
    assert financial == {
        RevaluationType.LOAN_WRITE_OFF,
        RevaluationType.BAIL_IN,
        RevaluationType.EQUITY_REVALUATION,
    }
    real = {kind for kind in RevaluationType if not kind.is_financial}
    assert real == {RevaluationType.INVENTORY_WRITE_OFF, RevaluationType.CAPITAL_WRITE_DOWN}
