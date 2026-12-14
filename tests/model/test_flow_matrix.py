"""observers/flow_matrix.py: กระแสเงินระหว่าง sector แยกจาก TFM ได้ครบและตรงกับ ledger (Plan.md §3.2)"""

import numpy as np
import pandas as pd
import pytest

from abm.accounting.flows import FLOW_ROUTES, FlowType, Sector
from abm.config import ModelConfig
from abm.engine.run import run_julia
from abm.observers.flow_matrix import (
    PAIRS,
    flow_column,
    net_lending_column,
    sector_pair_totals,
)

SMALL = {
    "population": {"n_households": 300, "n_cfirms": 15},
    "simulation": {"periods": 16, "burn_in": 4},
}


def run(extra: dict | None = None) -> pd.DataFrame:
    config = ModelConfig.model_validate({**SMALL, **(extra or {})})
    return run_julia(config, 7).macro


@pytest.fixture(scope="module")
def closed() -> pd.DataFrame:
    return run()


def test_every_route_of_the_tfm_becomes_one_column(closed: pd.DataFrame) -> None:
    expected = sum(len(routes) for routes in FLOW_ROUTES.values())
    assert len(PAIRS) == expected
    assert all(flow_column(f, p, r) in closed.columns for f, p, r in PAIRS)
    assert all(net_lending_column(s) in closed.columns for s in Sector)


def test_net_lending_of_all_sectors_sums_to_zero_every_period(closed: pd.DataFrame) -> None:
    """เงินที่ภาคหนึ่งจ่าย อีกภาคหนึ่งต้องได้รับ (SFC): ดุลรวมทุกภาคเป็น 0"""
    total = closed[[net_lending_column(s) for s in Sector]].sum(axis=1)
    scale = closed["gdp_nominal"].abs().max()
    assert total.abs().max() < 1e-9 * scale


def test_recorded_flows_match_known_macro_aggregates(closed: pd.DataFrame) -> None:
    column = flow_column
    investment = closed[column(FlowType.INVESTMENT, Sector.FIRM, Sector.FIRM)]
    np.testing.assert_allclose(investment, closed["investment_nominal"])
    wages = sum(
        closed[column(FlowType.WAGES, payer, Sector.HOUSEHOLD)]
        for payer in (Sector.FIRM, Sector.GOVERNMENT)
    )
    assert (wages > 0).all()
    consumption = closed[column(FlowType.CONSUMPTION, Sector.HOUSEHOLD, Sector.FIRM)]
    assert (consumption > 0).all() and (consumption < closed["gdp_nominal"]).all()
    # เศรษฐกิจปิด: ไม่มีการค้ากับ RoW
    assert (closed[column(FlowType.EXPORTS, Sector.REST_OF_WORLD, Sector.FIRM)] == 0).all()


def test_open_economy_records_trade_between_firms_households_and_the_rest_of_world() -> None:
    frame = run({"open_economy": {"enabled": True}})
    exports = frame[flow_column(FlowType.EXPORTS, Sector.REST_OF_WORLD, Sector.FIRM)]
    imports = frame[flow_column(FlowType.IMPORTS, Sector.HOUSEHOLD, Sector.REST_OF_WORLD)]
    np.testing.assert_allclose(exports, frame["exports_nominal"])
    np.testing.assert_allclose(imports, frame["imports_nominal"])


def test_pair_totals_merge_flows_between_the_same_two_sectors(closed: pd.DataFrame) -> None:
    totals = sector_pair_totals(
        {c: closed[c].to_numpy() for c in closed.columns if c.startswith("flow_")}
    )
    assert (Sector.FIRM, Sector.FIRM) not in totals
    direct = sum(
        closed[flow_column(f, p, r)].to_numpy()
        for f, p, r in PAIRS
        if (p, r) == (Sector.FIRM, Sector.HOUSEHOLD)
    )
    np.testing.assert_allclose(totals[(Sector.FIRM, Sector.HOUSEHOLD)], direct)
