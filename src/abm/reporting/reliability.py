"""ป้ายความน่าเชื่อถือของ metric และ intervention (Plan.md §7.6)

ฝั่งการเงินเทียบ Caiani et al. (2016): ตัวเลขข้างล่างเป็นของ `calibrated.toml` ที่เป็นฐานของ scenario
ตั้งแต่ 2026-12-02 (ค่าเริ่มต้นแบบ Caiani + calibrate ซ้ำ: docs/calibration/financial_structure.md §10.9
ยืนยัน 25 seed ที่ไตรมาส 300–600)
สินเชื่อ/GDP ≈ 0.26 (Caiani 0.30), capital ratio ของ bank ≈ 0.18 (0.18), หนี้รัฐ/GDP ≈ 0.26 (0.37),
firm ล้ม ≈ 0.14% ต่อปี (ราว 12.5 ครั้งต่อ run โดย C-firm ≈ 4)
ใกล้ Caiani มากขึ้น แต่ **ทุก parameter ฝั่งการเงินไม่ได้ calibrate จากข้อมูลจริง**
และตรวจ robustness ของผลด้านนี้ที่ 100 seed บนฐานนี้แล้ว (2026-12-03: สินเชื่อ/GDP FRAGILE,
ล้มละลายไม่มีสัญญาณ: docs/robustness/robustness_caiani.md)
ผลด้านสินเชื่อ เสถียรภาพการเงิน และเกณฑ์เงินกองทุนจึง **ต้องแสดงพร้อมป้ายเสมอ**
ไม่ให้ถูกอ่านเป็นข้อสรุปเชิงนโยบาย (เศรษฐกิจเปิด calibrated_open.toml ย้ายมาอยู่บนฐานนี้แล้ว 2026-12-02)
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum


class Level(StrEnum):
    OK = "ok"
    CAUTION = "caution"
    UNRELIABLE = "unreliable"


@dataclass(frozen=True)
class Reliability:
    level: Level
    reason: str

    @property
    def label(self) -> str:
        return LEVEL_LABELS[self.level]


LEVEL_LABELS = {
    Level.OK: "Usable",
    Level.CAUTION: "Caution",
    Level.UNRELIABLE: "Unreliable",
}

_REAL = Reliability(
    Level.OK,
    "The aggregate-demand side is close to Caiani and passes docking/stylized facts: direction "
    "and size can be interpreted",
)
_DEBT = Reliability(
    Level.CAUTION,
    "Debt/GDP ≈ 0.26 against Caiani's 0.37 (falls very slowly, ≈ −0.007 per 100 quarters, and "
    "is not calibrated to data): "
    "differences (Δ) can be used, levels cannot",
)
_DISTRIBUTION = Reliability(
    Level.CAUTION,
    "The distribution is not calibrated to data: use only to compare a scenario with baseline",
)
_FINANCIAL = Reliability(
    Level.UNRELIABLE,
    "Close to Caiani now (credit/GDP ≈ 0.26 vs 0.30, CR ≈ 0.18 vs 0.18) "
    "but the financial parameters are not calibrated to data. "
    "Checked at 100 seeds on this base; the credit/GDP result is still FRAGILE: "
    "docs/calibration/financial_structure.md §10.9, docs/robustness/robustness_caiani.md",
)
_FAILURE = Reliability(
    Level.UNRELIABLE,
    "Failure rate ≈ 0.035% per firm-quarter (≈ 0.14% per year, about 12.5 failures per run: "
    "C-firm ≈ 4, K-firm ≈ 8.5). A policy effect on failures is too small to detect at 20 seeds "
    "(docs/robustness/robustness_caiani.md), so there is not enough signal on financial stability",
)

_TRADE = Reliability(
    Level.CAUTION,
    "Trade is simplified (Plan.md §5.8): the exchange rate is exogenous (an implicit fixed "
    "rate) and only consumer goods are imported, "
    "and the trade sensitivities (η_x, η_m, m̄) are provisional and not calibrated: read the "
    "direction of differences, not levels",
)
OPEN_ECONOMY_METRICS = (
    "exports_nominal",
    "exports_real",
    "imports_nominal",
    "imports_real",
    "trade_balance",
    "trade_balance_to_gdp",
    "exports_to_gdp",
    "imports_to_gdp",
    "row_account",
    "real_exchange_rate",
    "exchange_rate",
    "foreign_price",
    "import_share",
)

_BY_METRIC: dict[str, Reliability] = {
    **dict.fromkeys(OPEN_ECONOMY_METRICS, _TRADE),
    "price_domestic": _REAL,
    **{
        m: _REAL
        for m in (
            "gdp_real",
            "gdp_nominal",
            "consumption_real",
            "consumption_nominal",
            "investment_real",
            "investment_nominal",
            "production_real",
            "unemployment_rate",
            "vacancy_rate",
            "inflation_yoy",
            "inflation_qoq",
            "cpi",
            "real_wage",
            "wage_mean",
            "markup_mean",
            "markup_realized",
            "utilization_mean",
            "profit_total",
            "government_deficit",
            "government_deficit_to_gdp",
            "government_purchases_real",
            "government_purchases_nominal",
        )
    },
    "government_debt": _DEBT,
    "government_debt_to_gdp": _DEBT,
    "income_gini": _DISTRIBUTION,
    "wealth_gini": _DISTRIBUTION,
    "firm_failure_rate": _FAILURE,
    "firm_failures": _FAILURE,
    "firm_failures_illiquid": _FAILURE,
    "firm_failures_consumption": _FAILURE,
}
_FINANCIAL_PREFIXES = (
    "loans",
    "credit_",
    "loan_",
    "bank_",
    "firm_leverage",
    "advances",
    "deposit_rate",
    "reserves_to_deposits",
    "money",
    "household_",
)
_DEFAULT = Reliability(
    Level.CAUTION, "The reliability of this metric has not been checked (Plan.md §7.6)"
)


def metric_reliability(metric: str) -> Reliability:
    """ป้ายของ metric (ไม่อยู่ในรายการ = ระวัง: ไม่เคยถูกตรวจ)"""
    if metric in _BY_METRIC:
        return _BY_METRIC[metric]
    if metric.startswith(_FINANCIAL_PREFIXES):
        return _FINANCIAL
    return _DEFAULT


def intervention_warnings(parameters: Iterable[str]) -> list[str]:
    """คำเตือนของ intervention ที่แตะ parameter ฝั่งการเงิน (`section.field`)"""
    warnings: list[str] = []
    for parameter in parameters:
        if parameter.startswith("banks.capital_ratio"):
            warnings.append(
                f"{parameter}: the bank CR (≈ 0.18) is near the requirement, so it does bind, "
                "but bank capital is set by the bank dividend payout (ρ_b ≈ 0.89, found by "
                "searching until the facts pass, "
                "not calibrated to data). "
                "The result shows the direction of the mechanism, not the size of a real "
                "macroprudential policy"
            )
        elif parameter.startswith("household_credit."):
            warnings.append(
                f"{parameter}: household credit is simplified (target debt is tied to income, "
                "default occurs after consecutive missed payments, "
                "there is no foreclosure, and households are not diverse enough), and no "
                "parameter is calibrated to data. "
                "The result shows the mechanism, not the size (Plan.md §5.16)"
            )
        elif parameter.startswith("open_economy."):
            warnings.append(
                f"{parameter}: the foreign sector is simplified (the exchange rate is exogenous, "
                "with no capital flows or foreign debt) "
                "and the trade parameters are not calibrated. The result shows direction and "
                "mechanism, not size"
            )
        elif parameter.startswith(("banks.", "central_bank.")):
            warnings.append(
                f"{parameter}: credit/GDP ≈ 0.26 (Caiani 0.30) "
                "but the credit-channel parameters are not calibrated to data, "
                "and the effect of policy through this channel is still FRAGILE "
                "(docs/robustness/robustness_caiani.md). "
                "Effects through income and interest rates are easier to interpret"
            )
    return warnings


_UNSOURCED_CHANNEL = (
    "The short-run effect of monetary policy on GDP in this model relies almost entirely on "
    "this channel, and its value has no reference source yet "
    "(docs/archive/robustness.md measured on the old base; docs/robustness/robustness_caiani.md "
    "on the current base)"
)


def intervention_notes(items: Iterable[tuple[str, object]]) -> list[str]:
    """คำเตือนของ intervention ที่ขึ้นกับ parameter และค่า (รวม `intervention_warnings`)

    ใช้ในหน้าสร้าง scenario ของ dashboard (Plan.md §7.8)"""
    items = list(items)
    notes = intervention_warnings(parameter for parameter, _ in items)
    for parameter, value in items:
        if parameter in ("households.saving_interest_sensitivity", "firms.cost_channel_share"):
            notes.append(f"{parameter}: {_UNSOURCED_CHANNEL}")
        if parameter == "government.fiscal_rule" and value == "debt_target":
            notes.append(
                "government.fiscal_rule = debt_target: on the old base (calibrated_legacy.toml) "
                "an austerity spiral occurred (unemployment 35–47%) even with no other "
                "intervention. "
                "Not re-measured on the current base. "
                "The result may be an effect of the rule, not of the policy being tested"
            )
    return notes


def limitations(levels: Mapping[str, Reliability] | None = None) -> list[str]:
    """ข้อจำกัดของโมเดลที่ต้องแนบกับทุกรายงาน (Plan.md §8 Phase 8, §10)"""
    items = [
        "A generic closed economy, not calibrated to any country's data (decision gate "
        "2026-11-30): "
        "results are directional relationships and orders of magnitude, not forecasts",
        "The financial side is still unreliable: credit/GDP ≈ 0.26 (Caiani 0.30), bank capital "
        "ratio ≈ 0.18 "
        "(Caiani 0.18), public debt/GDP ≈ 0.26 (Caiani 0.37). Close to Caiani, but the "
        "financial parameters "
        "are not calibrated to data, and policy effects on credit/failures have not passed a "
        "robustness check at 100 seeds",
        "Not fully stationary beyond 600 quarters: unemployment drifts slowly (u 5.0% at "
        "quarters 300–600 → 5.5% at 900–1,200). "
        "Use differences from baseline at the same seed and do not read levels",
        "The calibrated parameters (20 on the current base) have no external reference source, "
        "and the stylized facts "
        "pass on qualitative criteria (the sign of a correlation). Fact 7 (countercyclical "
        "failures) passes in 92% of seeds",
    ]
    if levels and any(m in OPEN_ECONOMY_METRICS for m in levels):
        items.append(
            "Simplified open economy (Plan.md §5.8): the exchange rate is exogenous = an "
            "implicit fixed exchange rate "
            "(domestic inflation is tied to foreign inflation in the long run). Only consumer "
            "goods are imported, "
            "with no imported inputs or capital goods, so there is no cost channel from the "
            "exchange rate, no capital flows, no foreign debt "
            "and no balance-sheet effect; η_x, η_m, m̄ are provisional values that are not "
            "calibrated"
        )
    if levels:
        bad = sorted(m for m, r in levels.items() if r.level is Level.UNRELIABLE)
        if bad:
            items.append("Unreliable metrics in this report: " + ", ".join(bad))
    return items
