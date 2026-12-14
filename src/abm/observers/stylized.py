"""Stylized facts 10 ข้อของ Plan.md §7.2: สถิติต่อ run และเกณฑ์ผ่าน

ใช้ฟังก์ชัน moment ชุดเดียวกับ docking กับ Caiani (`observers/moments.py`) ผลต่อ seed คือ dict ของสถิติ
ส่วน "ผ่าน" ตัดสินจากค่าเฉลี่ยข้าม seed (`evaluate`) ตามนิยามเชิงปริมาณใน Plan.md §7.2
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from abm.observers.moments import (
    autocorrelation,
    correlation,
    cyclical_component,
    firm_size_skewness,
    hp_filter,
    relative_std,
)

U_RANGE = (0.02, 0.15)  # Plan.md §7.2 ข้อ 10
INFLATION_RANGE = (-0.02, 0.10)


@dataclass(frozen=True)
class Fact:
    number: int
    name: str
    criterion: str
    passes: Callable[[dict[str, float]], bool]


def _finite(*values: float) -> bool:
    return all(np.isfinite(v) for v in values)


FACTS = (
    Fact(1, "business cycle ต่อเนื่อง", "autocorr(GDP cycle) > 0.6",
         lambda m: _finite(m["autocorr_gdp"]) and m["autocorr_gdp"] > 0.6),
    Fact(2, "relative volatility", "σ(C) < σ(Y) < σ(I)",
         lambda m: _finite(m["sigma_c_rel"], m["sigma_i_rel"])
         and m["sigma_c_rel"] < 1 < m["sigma_i_rel"]),
    Fact(3, "Phillips curve", "corr(π, u) < 0",
         lambda m: _finite(m["corr_pi_u"]) and m["corr_pi_u"] < 0),
    Fact(4, "Okun's law", "corr(Δu, Δlog Y) < 0",
         lambda m: _finite(m["corr_okun"]) and m["corr_okun"] < 0),
    Fact(5, "Beveridge curve", "corr(vacancy, u) < 0",
         lambda m: _finite(m["corr_beveridge"]) and m["corr_beveridge"] < 0),
    Fact(6, "procyclical credit", "corr(loans, Y) > 0",
         lambda m: _finite(m["corr_credit_y"]) and m["corr_credit_y"] > 0),
    Fact(7, "countercyclical bankruptcy", "corr(bankruptcies, Y) < 0",
         lambda m: _finite(m["corr_bankruptcy_y"]) and m["corr_bankruptcy_y"] < 0),
    Fact(8, "firm size right-skewed", "skewness(sales) > 0",
         lambda m: _finite(m["skew_firm_size"]) and m["skew_firm_size"] > 0),
    Fact(9, "firm growth fat tails", "excess kurtosis > 0",
         lambda m: _finite(m["kurtosis_firm_growth"]) and m["kurtosis_firm_growth"] > 0),
    Fact(10, "ช่วงที่สมเหตุสมผล", "u ∈ [2%, 15%], π ∈ [−2%, 10%]",
         lambda m: U_RANGE[0] <= m["unemployment_mean"] <= U_RANGE[1]
         and INFLATION_RANGE[0] <= m["inflation_mean"] <= INFLATION_RANGE[1]),
)  # fmt: skip


def stylized_statistics(
    macro: pd.DataFrame, burn_in: int, firm_sales: np.ndarray, is_capital_firm: np.ndarray
) -> dict[str, float]:
    """สถิติของ 1 run สำหรับ 10 facts (หลังตัด `burn_in`; `firm_sales` = ยอดขายราย firm ไตรมาสสุดท้าย)"""
    data = macro.iloc[burn_in:]
    y = cyclical_component(data["gdp_real"])
    consumption = cyclical_component(data["consumption_real"])
    investment = cyclical_component(data["investment_real"])
    unemployment = hp_filter(data["unemployment_rate"])[1]
    inflation = hp_filter(data["inflation_yoy"].fillna(0.0))[1]
    vacancy = hp_filter(data["vacancy_rate"])[1]
    loans = cyclical_component(data["loans"].clip(lower=1e-6))
    bankruptcies = hp_filter(data["firm_failures"])[1]
    d_u = data["unemployment_rate"].diff().dropna().to_numpy()
    d_y = np.log(data["gdp_real"]).diff().dropna().to_numpy()
    sizes = firm_size_skewness(firm_sales, is_capital_firm)
    growth = data["firm_growth_kurtosis"].dropna()
    return {
        "autocorr_gdp": autocorrelation(y, 1),
        "sigma_c_rel": relative_std(consumption, y),
        "sigma_i_rel": relative_std(investment, y),
        "corr_pi_u": correlation(inflation, unemployment),
        "corr_okun": correlation(d_u, d_y),
        "corr_beveridge": correlation(vacancy, unemployment),
        "corr_credit_y": correlation(loans, y),
        "corr_bankruptcy_y": correlation(bankruptcies, y),
        "skew_firm_size": sizes["consumption"],
        "kurtosis_firm_growth": float(growth.mean()) if len(growth) else float("nan"),
        "unemployment_mean": float(data["unemployment_rate"].mean()),
        "inflation_mean": float(data["inflation_yoy"].mean()),
    }


def evaluate(per_seed: pd.DataFrame) -> pd.DataFrame:
    """ตารางผล: สถิติเฉลี่ยข้าม seed, สัดส่วน seed ที่ผ่านทีละข้อ และผ่าน/ไม่ผ่านจากค่าเฉลี่ย"""
    mean = per_seed.mean().to_dict()
    rows = []
    for fact in FACTS:
        per = per_seed.apply(lambda r, fact=fact: fact.passes(r.to_dict()), axis=1)
        rows.append(
            {
                "#": fact.number,
                "fact": fact.name,
                "เกณฑ์": fact.criterion,
                "ผ่านรายseed": float(per.mean()),
                "ผ่าน": bool(fact.passes(mean)),
            }
        )
    return pd.DataFrame(rows)
