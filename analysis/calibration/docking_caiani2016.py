"""Docking กับ Caiani et al. (2016): เทียบ moment ของวัฏจักรกับ benchmark (Plan.md §7.4)

    uv run python analysis/calibration/docking_caiani2016.py --seeds 25 [--config <ไฟล์ config>]

รันหลาย seed (joblib) ตัด burn-in แล้วคำนวณ moment ต่อ seed ด้วย `abm.observers.moments` (ชุดเดียวกับ
stylized facts ใน Phase 8) เกณฑ์ผ่านคือ **relational equivalence**: ใช้ค่าเฉลี่ยข้าม seed เทียบกับ
เครื่องหมาย/ช่วงของ Caiani ไม่ใช่ค่าตัวเลข (ตัวเลขของ Caiani เป็นข้อมูลอ้างอิงเท่านั้น)
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from abm._typing import F64
from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia_many
from abm.observers.moments import cyclical_moments, firm_size_skewness

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "docking" / "caiani2016.toml"


@dataclass(frozen=True)
class Row:
    name: str
    key: str
    reference: str  # ค่า/ลักษณะของ Caiani (Plan.md §7.4)
    criterion: str
    passes: Callable[[dict[str, float]], bool]


MIN_CREDIT_TO_GDP = 0.01  # ต่ำกว่านี้ไม่มีภาคสินเชื่อให้วัด: แถวที่เกี่ยวกับ credit ไม่นิยาม (นับว่าไม่ผ่าน)

ROWS = (
    Row("σ(C)/σ(Y)", "sigma_c_rel", "0.79", "< 1", lambda m: m["sigma_c_rel"] < 1),
    Row("σ(I)/σ(Y)", "sigma_i_rel", "4.45", "> 1", lambda m: m["sigma_i_rel"] > 1),
    Row("σ(u)/σ(Y)", "sigma_u_rel", "13.25", "> 1", lambda m: m["sigma_u_rel"] > 1),
    Row(
        "corr(I, Y)",
        "corr_i_y",
        "procyclical, coincident",
        "> 0 และ peak lag ∈ {−1, 0, 1}",
        lambda m: m["corr_i_y"] > 0 and abs(m["peak_lag_i_y"]) <= 1,
    ),
    Row("corr(u, Y)", "corr_u_y", "countercyclical", "< 0", lambda m: m["corr_u_y"] < 0),
    Row("corr(C, Y)", "corr_c_y", "procyclical", "> 0", lambda m: m["corr_c_y"] > 0),
    Row(
        "corr(π, Y)",
        "corr_inflation_y",
        "procyclical, lagging",
        "> 0",
        lambda m: m["corr_inflation_y"] > 0,
    ),
    Row(
        "corr(μ, Y) (markup ที่เกิดจริง)",
        "corr_markup_y",
        "countercyclical",
        "< 0",
        lambda m: m["corr_markup_y"] < 0,
    ),
    Row(
        "corr(Δinventory, Y)",
        "corr_inventory_change_y",
        "procyclical",
        "> 0",
        lambda m: m["corr_inventory_change_y"] > 0,
    ),
    Row(
        "corr(inventory/sales, Y)",
        "corr_inventory_to_sales_y",
        "countercyclical",
        "< 0",
        lambda m: m["corr_inventory_to_sales_y"] < 0,
    ),
    Row(
        "corr(bank leverage, Y)",
        "corr_bank_leverage_y",
        "procyclical (0.25)",
        "> 0 (และต้องมีสินเชื่อ)",
        lambda m: m["corr_bank_leverage_y"] > 0 and m["credit_to_gdp_mean"] > MIN_CREDIT_TO_GDP,
    ),
    Row(
        "corr(firm debt, Y)",
        "corr_firm_debt_y",
        "procyclical",
        "> 0 (และต้องมีสินเชื่อ)",
        lambda m: m["corr_firm_debt_y"] > 0 and m["credit_to_gdp_mean"] > MIN_CREDIT_TO_GDP,
    ),
    Row(
        "excess kurtosis ของ output growth",
        "kurtosis_output_growth",
        "leptokurtic",
        "> 0",
        lambda m: m["kurtosis_output_growth"] > 0,
    ),
    Row(
        "skewness ขนาด C-firm",
        "skew_consumption",
        "0.83",
        "> 0",
        lambda m: m["skew_consumption"] > 0,
    ),
    Row("skewness ขนาด K-firm", "skew_capital", "2.88", "> 0", lambda m: m["skew_capital"] > 0),
)


def moments_of_run(
    config: ModelConfig,
    macro: pd.DataFrame,
    units_sold: F64,
    is_capital_firm: NDArray[np.bool_],
) -> dict[str, float]:
    """moment ของ 1 run จาก macro และขนาด firm ตอนจบ"""
    moments = cyclical_moments(macro, config.simulation.burn_in)
    sizes = firm_size_skewness(units_sold, is_capital_firm)
    late = macro.iloc[config.simulation.burn_in :]
    return {
        **moments,
        "skew_consumption": sizes["consumption"],
        "skew_capital": sizes["capital"],
        "unemployment_mean": float(late.unemployment_rate.mean()),
        "inflation_mean": float(late.inflation_yoy.mean()),
        "firm_failure_rate": float(late.firm_failures.sum() / (len(late) * units_sold.size)),
        "loans_to_gdp_end": float(macro.loans_to_gdp.iloc[-1]),
        "loans_to_gdp_start": float(macro.loans_to_gdp.iloc[0]),
    }


def dock(config: ModelConfig, seeds: list[int], jobs: int = -1) -> pd.DataFrame:
    """moment ต่อ seed (แถว = seed)"""
    runs = run_julia_many(config, seeds, jobs)  # worker Julia ขนานกัน ผลเรียงตาม seed
    rows = [moments_of_run(config, r.result.macro, r.units_sold, r.is_capital_firm) for r in runs]
    return pd.DataFrame(rows, index=seeds)


def evaluate(per_seed: pd.DataFrame) -> pd.DataFrame:
    """ตารางผล: ค่าเฉลี่ยข้าม seed, sd, สัดส่วน seed ที่เครื่องหมายตรงเกณฑ์ และผ่าน/ไม่ผ่าน (เกณฑ์ใช้ค่าเฉลี่ย)"""
    mean = per_seed.mean()
    rows = []
    for row in ROWS:
        per = per_seed.apply(lambda r, row=row: row.passes(r.to_dict()), axis=1)
        rows.append(
            {
                "moment": row.name,
                "Caiani (2016)": row.reference,
                "เกณฑ์": row.criterion,
                "เฉลี่ย": mean[row.key],
                "sd": per_seed[row.key].std(),
                "ผ่านรายseed": float(per.mean()),
                "ผ่าน": bool(row.passes(mean.to_dict())),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=None, help="บันทึกผลต่อ seed เป็น JSON")
    args = parser.parse_args()
    config = load_config(args.config)
    per_seed = dock(config, list(range(1, args.seeds + 1)), args.jobs)
    table = evaluate(per_seed)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    extra = [
        "unemployment_mean",
        "inflation_mean",
        "firm_failure_rate",
        "corr_bankruptcy_y",
        "loans_to_gdp_start",
        "loans_to_gdp_end",
    ]
    print("\nสถิติประกอบ (เฉลี่ยข้าม seed):", per_seed[extra].mean().round(4).to_dict())
    print(f"ผ่าน {int(table['ผ่าน'].sum())} จาก {len(table)} แถว")
    if args.out:
        args.out.write_text(json.dumps(per_seed.replace({np.nan: None}).to_dict("index"), indent=1))


if __name__ == "__main__":
    main()
