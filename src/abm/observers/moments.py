"""Moment ของวัฏจักรเศรษฐกิจ: HP filter, relative volatility, correlation และ tail (Plan.md §7.2, §7.4)

ใช้ฟังก์ชันชุดเดียวกันทั้งใน docking กับ Caiani et al. (2016) (Phase 5) และ stylized facts (Phase 8)
ทุกฟังก์ชันเป็น pure function บน array/DataFrame ไม่รู้จัก `Model`
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.linalg import spsolve

from abm._typing import F64

HP_LAMBDA_QUARTERLY = 1600.0  # Hodrick–Prescott สำหรับข้อมูลรายไตรมาส (Plan.md §7.2)
DEFAULT_LAGS = tuple(range(-4, 5))


def hp_filter(series: Sequence[float] | F64, lamb: float = HP_LAMBDA_QUARTERLY) -> tuple[F64, F64]:
    """Hodrick–Prescott filter คืน (trend, cycle) แก้ (I + λ D'D) τ = y แบบ sparse

    D คือตัวดำเนินการอนุพันธ์อันดับสอง ความยาวน้อยกว่า 3 ไม่มี trend ให้แยก (trend = ข้อมูลเอง)
    """
    y = np.asarray(series, dtype=np.float64)
    n = y.size
    if n < 3:
        return y.copy(), np.zeros(n)
    diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    system = sparse.identity(n, format="csc") + lamb * (diff.T @ diff)
    trend = np.asarray(spsolve(system, y))
    return trend, y - trend


def cyclical_component(series: Sequence[float] | F64, *, log: bool = True) -> F64:
    """ส่วนที่เป็นวัฏจักรของ series (HP, λ = 1600) ถ้า `log` ใช้ log ก่อน (ส่วนเบี่ยงเบนเป็นสัดส่วน)"""
    y = np.asarray(series, dtype=np.float64)
    if log:
        if np.any(y <= 0):
            msg = "log ของ series ที่มีค่า ≤ 0 ไม่ได้ ตั้ง log=False"
            raise ValueError(msg)
        y = np.log(y)
    return hp_filter(y)[1]


def relative_std(cycle: F64, reference: F64) -> float:
    """σ(x) / σ(y) ของส่วนวัฏจักรสองชุด"""
    denominator = float(np.std(reference, ddof=1))
    return float(np.std(cycle, ddof=1) / denominator) if denominator > 0 else float("nan")


def correlation(x: F64, y: F64) -> float:
    """Pearson correlation (NaN ถ้ามี series ใดที่ไม่แปรผัน)"""
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def cross_correlation(x: F64, y: F64, lag: int) -> float:
    """corr(x_{t+lag}, y_t): lag > 0 = x ตามหลัง y, lag < 0 = x นำ y"""
    if lag > 0:
        return correlation(x[lag:], y[:-lag])
    if lag < 0:
        return correlation(x[:lag], y[-lag:])
    return correlation(x, y)


def correlation_profile(x: F64, y: F64, lags: Sequence[int] = DEFAULT_LAGS) -> dict[int, float]:
    """corr(x_{t+lag}, y_t) ทุก lag ที่ขอ"""
    return {lag: cross_correlation(x, y, lag) for lag in lags}


def peak_lag(profile: Mapping[int, float]) -> int:
    """lag ที่ |correlation| สูงสุด (ใช้ตรวจ "coincident" / "lagging" ของ Plan.md §7.4)"""
    valid = {lag: abs(value) for lag, value in profile.items() if np.isfinite(value)}
    return max(valid, key=valid.__getitem__) if valid else 0


def autocorrelation(x: F64, lag: int = 1) -> float:
    """autocorrelation ที่ lag ที่ระบุ (Plan.md §7.2: GDP ที่กรองแล้ว lag 1 > 0.6)"""
    return cross_correlation(x, x, lag)


def skewness(values: F64) -> float:
    return float(stats.skew(values, bias=False))


def excess_kurtosis(values: F64) -> float:
    """kurtosis − 3 (> 0 = หางหนักกว่า normal)"""
    return float(stats.kurtosis(values, fisher=True, bias=False))


def firm_size_skewness(sales: F64, is_capital_firm: np.ndarray) -> dict[str, float]:
    """skewness ของขนาด firm (ยอดขายหน่วยจริง) แยก C-firm และ K-firm (Plan.md §7.4: right-skewed)"""
    result = {}
    for name, mask in (("consumption", ~is_capital_firm), ("capital", is_capital_firm)):
        result[name] = skewness(sales[mask]) if mask.sum() >= 3 else float("nan")
    return result


def cyclical_moments(macro: pd.DataFrame, burn_in: int) -> dict[str, float]:
    """moment ของวัฏจักรที่ใช้ docking กับ Caiani et al. (2016) (Plan.md §7.4) จาก 1 run

    ตัดช่วง `burn_in` แล้วกรองด้วย HP (λ = 1600) บน log ของ series ที่เป็นบวกเสมอ (GDP, consumption,
    investment, unemployment) ส่วน inflation และ markup ใช้ระดับ ชื่อ key ตรงกับแถวของตารางใน §7.4
    correlation ทั้งหมดเทียบกับ GDP จริง (cycle) ที่ lag 0 เว้นแต่ระบุ
    """
    data = macro.iloc[burn_in:]
    y = cyclical_component(data["gdp_real"])
    consumption = cyclical_component(data["consumption_real"])
    investment = cyclical_component(data["investment_real"])
    unemployment = cyclical_component(data["unemployment_rate"].clip(lower=1e-6))
    inflation = hp_filter(data["inflation_yoy"].fillna(0.0))[1]
    markup = hp_filter(data["markup_realized"])[1]
    inventory_to_sales = hp_filter(data["inventory_to_sales"].ffill().bfill())[1]
    inventory_change = hp_filter(data["inventory_units"].diff().fillna(0.0))[1]
    firm_debt = cyclical_component(data["loans"].clip(lower=1e-6))
    leverage = hp_filter(data["bank_leverage"].ffill().bfill())[1]
    bankruptcies = hp_filter(data["firm_failures"])[1]
    growth = data["gdp_real"].pct_change().dropna().to_numpy()
    investment_profile = correlation_profile(investment, y)
    unemployment_profile = correlation_profile(unemployment, y)
    return {
        "credit_to_gdp_mean": float(data["loans_to_gdp"].mean()),
        "sigma_c_rel": relative_std(consumption, y),
        "sigma_i_rel": relative_std(investment, y),
        "sigma_u_rel": relative_std(unemployment, y),
        "corr_i_y": investment_profile[0],
        "peak_lag_i_y": float(peak_lag(investment_profile)),
        "corr_u_y": unemployment_profile[0],
        "peak_lag_u_y": float(peak_lag(unemployment_profile)),
        "corr_c_y": correlation(consumption, y),
        "corr_inflation_y": correlation(inflation, y),
        "corr_markup_y": correlation(markup, y),
        "corr_inventory_change_y": correlation(inventory_change, y),
        "corr_inventory_to_sales_y": correlation(inventory_to_sales, y),
        "corr_bank_leverage_y": correlation(leverage, y),
        "rel_std_bank_leverage": relative_std(leverage, y),
        "corr_firm_debt_y": correlation(firm_debt, y),
        "corr_bankruptcy_y": correlation(bankruptcies, y),
        "kurtosis_output_growth": excess_kurtosis(growth),
        "autocorrelation_y": autocorrelation(y, 1),
        "sigma_y": float(np.std(y, ddof=1)),
    }
