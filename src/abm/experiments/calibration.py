"""Calibration ด้วยการค้นหา parameter ให้ผ่าน stylized facts (Plan.md §7.3.1)

ฟังก์ชันเป้าหมายรวม 3 ส่วน: hinge ของ margin ของ fact แต่ละข้อ, ระยะนอกช่องของเป้าระดับ (u, inflation,
ความชันของหนี้สาธารณะ/GDP) และ regularization ถ่วงให้ parameter ใกล้ค่าตั้งต้น ค้นหาด้วย Latin hypercube
แล้วปรับรอบตัวที่ดีที่สุด (ค่าเฉลี่ยข้าม seed ชุดเดียวกันทุกจุด: common random numbers)
"""

import tomllib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import qmc

from abm._typing import F64
from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError
from abm.experiments.sensitivity import (
    Evaluator,
    ParameterRange,
    build_config,
    check_spec_ranges,
    evaluate_design,
    scale_ranges,
)
from abm.observers.stylized import stylized_statistics

QUARTERS_PER_100 = 100.0


@dataclass(frozen=True)
class Target:
    """เงื่อนไขของ fact หนึ่งข้อ: ต้องได้ `sign` × (สถิติ − threshold) ≥ margin (sign = +1: มากกว่า)"""

    statistic: str
    sign: int
    threshold: float
    margin: float
    weight: float = 1.0


# margin ที่ต้องการเหนือเกณฑ์ของ Plan.md §7.2 เพื่อให้ผ่านอย่างไม่เฉียด (fact 7 ไม่อยู่ในเป้าหมาย)
FACT_TARGETS: dict[str, Target] = {
    "f1_autocorrelation": Target("autocorr_gdp", +1, 0.6, 0.1),
    "f2_consumption_less_volatile": Target("sigma_c_rel", -1, 1.0, 0.1),
    "f2_investment_more_volatile": Target("sigma_i_rel", +1, 1.0, 0.5),
    "f3_phillips": Target("corr_pi_u", -1, 0.0, 0.1),
    "f4_okun": Target("corr_okun", -1, 0.0, 0.2),
    "f5_beveridge": Target("corr_beveridge", -1, 0.0, 0.1),
    "f6_credit": Target("corr_credit_y", +1, 0.0, 0.1),
    "f8_firm_size_skew": Target("skew_firm_size", +1, 0.0, 0.2),
    "f9_firm_growth_tails": Target("kurtosis_firm_growth", +1, 0.0, 1.0),
}
STATISTICS = (
    "autocorr_gdp",
    "sigma_c_rel",
    "sigma_i_rel",
    "corr_pi_u",
    "corr_okun",
    "corr_beveridge",
    "corr_credit_y",
    "corr_bankruptcy_y",
    "skew_firm_size",
    "kurtosis_firm_growth",
    "unemployment_mean",
    "inflation_mean",
    "debt_slope",
    "unemployment_drift",
    "markup_drift",
    "bank_capital_drift",
    "credit_to_gdp",
    "bank_capital_ratio",
    "debt_to_gdp",
    "failure_drift",
    "failure_rate",
)
MISSING_PENALTY = 1.0  # สถิติที่นิยามไม่ได้ (NaN) ถูกลงโทษเท่านี้ต่อข้อ


class LevelTargets(BaseModel):
    """เป้าระดับ: |x − center| ≤ half_width (นอกช่องถูกลงโทษกำลังสอง)"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unemployment_center: float = Field(0.08, gt=0, lt=1)
    unemployment_half_width: float = Field(0.04, gt=0)
    # น้ำหนักของโทษว่างงานนอกช่อง (ค่าเริ่มต้น 1 = ผลเดิมทุกบิต) เพิ่มหลัง hhcredit_r6 (2026-12-12): ที่ 1
    # ระยะนอกช่อง ≈ 0.02 ยกกำลังสองเล็กเทียบเป้าการเงินที่คูณ financial_weight optimizer จึงแลกว่างงานกับ
    # สินเชื่อ firm/GDP ได้ฟรีถึงขอบช่อง (r6 จุด 0 ว่างงาน 9.95%: recalibration_2026-12-11.md §10)
    unemployment_weight: float = Field(1.0, gt=0)
    inflation_center: float = 0.025
    inflation_half_width: float = Field(0.025, gt=0)
    debt_slope_max: float = Field(0.05, gt=0)  # |Δ(หนี้/GDP) ต่อ 100 ไตรมาส|
    drift_max: float = Field(0.05, gt=0)  # |ความชันต่อ 100 ไตรมาส| / ค่าเฉลี่ย ของ u และ markup
    # เป้าฝั่งการเงิน (ปิดไว้: None = ไม่นับ spec เดิมให้ผลเดิมทุกบิต) ค่ากลาง ± ครึ่งช่อง ของค่าเฉลี่ยหลัง
    # burn-in เทียบ Caiani et al. (2016) Table 1: สินเชื่อ/GDP 0.296, หนี้รัฐ/GDP 0.370, CR ของ bank 0.18
    credit_to_gdp_center: float | None = Field(None, gt=0)
    credit_to_gdp_half_width: float = Field(0.05, gt=0)
    bank_capital_ratio_center: float | None = Field(None, gt=0)
    bank_capital_ratio_half_width: float = Field(0.03, gt=0)
    debt_to_gdp_center: float | None = Field(None, gt=0)
    debt_to_gdp_half_width: float = Field(0.1, gt=0)
    # ความนิ่งของ CR ของ bank: |ความชันต่อ 100 ไตรมาส| / ค่าเฉลี่ย ของ bank_capital_ratio_median
    # (ปิดไว้: None = ไม่นับ) ใช้กัน config ที่ CR ไหลขึ้นเรื่อยๆ จากกำไรสะสมของ bank
    bank_capital_drift_max: float | None = Field(None, gt=0)
    # ความนิ่งของจำนวน firm ล้ม: |ความชันต่อ 100 ไตรมาส| / ค่าเฉลี่ย ของ firm_failures (ปิดไว้: None = ไม่นับ)
    # ใช้กัน config ที่ firm สะสมเงินทุนช้าๆ จนอัตราล้มลดลงเรื่อยๆ หลัง burn-in (calibrate hhcredit_r3
    # 2026-12-11: จุดที่ผ่านเป้าการเงินที่ 300–600 แต่อัตราล้มลด −21%/100 ไตรมาส ฐาน −1%)
    failure_drift_max: float | None = Field(None, gt=0)
    # น้ำหนักเพิ่มของโทษความไม่นิ่ง (คูณ financial_weight ของ bank_capital_drift และ failure_drift)
    # ค่าเริ่มต้น 1 = ผลเดิมทุกบิต: ที่ 1 โทษเล็กจน optimizer ยอมแลกกับเป้าระดับ (hhcredit_r3)
    stationarity_weight: float = Field(1.0, gt=0)
    # น้ำหนักของเป้าฝั่งการเงิน: ระยะนอกช่องของ ratio เล็ก (≈ 0.05) เมื่อยกกำลังสองเทียบกับ margin ของ fact ไม่ได้
    financial_weight: float = Field(1.0, gt=0)
    # เพดานของสถิติที่ไม่อยู่ในเป้าระดับแต่ optimizer แลกได้อิสระ (ปิดไว้: None = ไม่นับ) โทษ = cap_weight ×
    # (ส่วนเกินสัมพัทธ์ x / max − 1)² เพิ่มหลัง hhcredit_r4 (2026-12-11): จุดที่เข้าเป้าการเงินทำให้ firm ล้ม
    # 1.5–2.1 เท่าของฐาน และ σ(I)/σ(Y) 7.2–7.8 (ฐาน 6.1, สหรัฐฯ 5.2:
    # docs/calibration/recalibration_2026-12-11.md)
    # failure_rate = firm ล้มต่อ firm-ไตรมาส หลัง burn-in
    failure_rate_max: float | None = Field(None, gt=0)
    sigma_i_rel_max: float | None = Field(None, gt=0)
    # เพดาน CR ของ bank (ปิดไว้: None = ไม่นับ) เพิ่มหลังรับ r10 จุด 119 (2026-12-12): ช่อง CR ของเป้า
    # ระดับลงโทษเป็นส่วนต่างสัมบูรณ์กำลังสอง (CR 0.36 เทียบช่อง 0.15–0.21 โดนเพียง 0.23 × financial_weight)
    # optimizer จึงแลก CR สูงกับเป้าอื่นได้ จน capital requirement ของ scenario ไม่จับ (Plan.md §10.8)
    bank_capital_ratio_max: float | None = Field(None, gt=0)
    # พื้นของอัตราล้ม (ปิดไว้: None = ไม่นับ) โทษ = cap_weight × (ส่วนขาดสัมพัทธ์ 1 − x / min)²
    # เพิ่มหลัง hhcredit_r9
    # (2026-12-12): กลไกสินเชื่อใหม่ทำให้ firm ล้มเหลือ 0.08–0.5% ต่อ firm-ไตรมาส จนการล้มสวนวัฏจักรวัดไม่ได้
    failure_rate_min: float | None = Field(None, gt=0)
    cap_weight: float = Field(1.0, gt=0)


class CalibrationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    base: Path
    parameters: list[ParameterRange] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    range_scale: float = Field(0.5, gt=0, le=1)
    n_initial: int = Field(300, ge=2)
    n_refine_rounds: int = Field(1, ge=0)
    n_refine_points: int = Field(100, ge=1)
    top_k: int = Field(10, ge=1)
    refine_sd: float = Field(0.15, gt=0)  # ส่วนของครึ่งช่อง
    regularization: float = Field(0.05, ge=0)
    sample_seed: int = 0
    levels: LevelTargets = Field(default_factory=LevelTargets)
    # fact ที่ไม่นับใน loss (ชื่อใน FACT_TARGETS) ใช้เมื่อค้นหาที่ N ที่ fact นั้นถูก noise ของจำนวน agent กลบ
    # (ข้อ 1, 3 ตกที่ ×1 แต่ผ่านครบที่ ×5: analysis/calibration/facts_by_scale.py)
    # ต้องตรวจ fact ที่ตัดซ้ำที่ N ใหญ่
    excluded_facts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique(self) -> CalibrationSpec:
        names = [p.name for p in self.parameters]
        if len(set(names)) != len(names):
            msg = "ชื่อ parameter ซ้ำใน spec"
            raise ValueError(msg)
        unknown = sorted(set(self.excluded_facts) - set(FACT_TARGETS))
        if unknown:
            msg = f"excluded_facts มีชื่อที่ไม่ใช่ target: {unknown} (มี {sorted(FACT_TARGETS)})"
            raise ValueError(msg)
        return self


def load_calibration_spec(path: Path) -> CalibrationSpec:
    with path.open("rb") as file:
        spec = CalibrationSpec.model_validate(tomllib.load(file))
    return spec.model_copy(update={"base": (path.parent / spec.base).resolve()})


@dataclass(frozen=True)
class LossBreakdown:
    total: float
    facts: float
    levels: float
    prior: float
    failing: tuple[str, ...]  # target ที่ margin ยังไม่ถึง


def fact_margin(target: Target, value: float) -> float:
    """margin ของสถิติ (บวก = ผ่านเกณฑ์ ≥ margin ที่ต้องการแปลว่าผ่านอย่างไม่เฉียด)"""
    return target.sign * (value - target.threshold)


def loss(
    stats: Mapping[str, float],
    levels: LevelTargets,
    theta: Sequence[float] | F64,
    theta0: Sequence[float] | F64,
    widths: Sequence[float] | F64,
    regularization: float,
    excluded_facts: Sequence[str] = (),
) -> LossBreakdown:
    """ฟังก์ชันเป้าหมายของ Plan.md §7.3.1 (ยิ่งต่ำยิ่งดี 0 = ผ่านทุก margin และอยู่ในเป้าระดับ)

    fact ใน `excluded_facts` ไม่นับทั้งใน loss และ `failing`"""
    facts = 0.0
    failing = []
    for name, target in FACT_TARGETS.items():
        if name in excluded_facts:
            continue
        value = stats[target.statistic]
        if not np.isfinite(value):
            facts += target.weight * MISSING_PENALTY
            failing.append(name)
            continue
        shortfall = max(0.0, target.margin - fact_margin(target, value))
        facts += target.weight * shortfall**2
        if shortfall > 0:
            failing.append(name)
    out = 0.0
    for key, center, half, weight in (
        (
            "unemployment_mean",
            levels.unemployment_center,
            levels.unemployment_half_width,
            levels.unemployment_weight,
        ),
        ("inflation_mean", levels.inflation_center, levels.inflation_half_width, 1.0),
    ):
        value = stats[key]
        out += weight * (
            MISSING_PENALTY if not np.isfinite(value) else max(0.0, abs(value - center) - half) ** 2
        )
    for key, limit in (
        ("debt_slope", levels.debt_slope_max),
        ("unemployment_drift", levels.drift_max),
        ("markup_drift", levels.drift_max),
    ):
        value = stats[key]
        out += MISSING_PENALTY if not np.isfinite(value) else max(0.0, abs(value) - limit) ** 2
    for key, limit in (
        ("bank_capital_drift", levels.bank_capital_drift_max),
        ("failure_drift", levels.failure_drift_max),
    ):
        if limit is None:
            continue
        value = stats[key]
        out += (
            levels.financial_weight
            * levels.stationarity_weight
            * (MISSING_PENALTY if not np.isfinite(value) else max(0.0, abs(value) - limit) ** 2)
        )
    for key, cap in (
        ("failure_rate", levels.failure_rate_max),
        ("sigma_i_rel", levels.sigma_i_rel_max),
        ("bank_capital_ratio", levels.bank_capital_ratio_max),
    ):
        if cap is None:
            continue
        value = stats[key]
        out += levels.cap_weight * (
            MISSING_PENALTY if not np.isfinite(value) else max(0.0, value / cap - 1.0) ** 2
        )
    if levels.failure_rate_min is not None:
        value = stats["failure_rate"]
        out += levels.cap_weight * (
            MISSING_PENALTY
            if not np.isfinite(value)
            else max(0.0, 1.0 - value / levels.failure_rate_min) ** 2
        )
    for key, center, half in (
        ("credit_to_gdp", levels.credit_to_gdp_center, levels.credit_to_gdp_half_width),
        (
            "bank_capital_ratio",
            levels.bank_capital_ratio_center,
            levels.bank_capital_ratio_half_width,
        ),
        ("debt_to_gdp", levels.debt_to_gdp_center, levels.debt_to_gdp_half_width),
    ):
        if center is None:
            continue
        value = stats[key]
        out += levels.financial_weight * (
            MISSING_PENALTY if not np.isfinite(value) else max(0.0, abs(value - center) - half) ** 2
        )
    shift = (np.asarray(theta, dtype=float) - np.asarray(theta0, dtype=float)) / np.asarray(
        widths, dtype=float
    )
    prior = regularization * float(np.sum(shift**2))
    return LossBreakdown(facts + out + prior, facts, out, prior, tuple(failing))


def latin_hypercube(parameters: Sequence[ParameterRange], n: int, seed: int) -> F64:
    """n จุด Latin hypercube ในกล่องของ parameter (สุ่มด้วย seed ที่กำหนด)"""
    sampler = qmc.LatinHypercube(d=len(parameters), seed=seed)
    unit = sampler.random(n)
    low = np.array([p.low for p in parameters])
    high = np.array([p.high for p in parameters])
    return qmc.scale(unit, low, high)


def perturb(
    centers: F64, parameters: Sequence[ParameterRange], n: int, sd: float, seed: int
) -> F64:
    """n จุดที่สุ่มรอบ `centers` (วนใช้ทีละจุด) ด้วย Gaussian sd = `sd` × ครึ่งช่อง ตัดให้อยู่ในช่อง"""
    rng = np.random.default_rng(seed)
    low = np.array([p.low for p in parameters])
    high = np.array([p.high for p in parameters])
    half = (high - low) / 2.0
    picks = centers[np.arange(n) % len(centers)]
    return np.clip(picks + rng.normal(size=(n, len(parameters))) * sd * half, low, high)


@dataclass(frozen=True)
class CalibrationEvaluator:
    """รันโมเดลที่ parameter ชุดหนึ่ง คืนสถิติ `STATISTICS` ของ 1 seed (picklable สำหรับ joblib)

    Julia รันผ่าน `evaluate_design` แล้วเรียก `summarize` กับ `failed`
    (เหมือน `ModelEvaluator` ใน sensitivity.py)"""

    spec: CalibrationSpec
    base: ModelConfig

    def config_for(self, values: Mapping[str, float]) -> ModelConfig:
        return build_config(self.base, self.spec.overrides, values)

    def invalid(self) -> F64:
        """เศรษฐกิจเริ่มต้นไม่ได้ (Plan.md §5.9): ทุกสถิติ NaN"""
        return np.full(len(STATISTICS), np.nan)

    def failed(self, kind: str, message: str, seed: int) -> F64:
        """run ล้มเหลวใน engine: SFC พัง = จุดใช้ไม่ได้ (เตือนทุกจุด) ที่เหลือหยุดทั้งการ calibrate"""
        if kind != "sfc":
            raise EngineError(message, kind)
        # จุดที่ run พัง SFC (เศษ float ของบัญชีว่างถูกแก้แล้วด้วยพื้นเศษ float ของ checks.py:
        # docs/calibration/financial_structure.md §10.7–10.9 ที่เหลือคือพังจริง) ถือเป็นจุดใช้ไม่ได้เหมือน
        # init ล้ม และเตือนทุกจุด ไม่ผ่อน tolerance ของ invariant
        warnings.warn(
            f"จุดนี้ถูกปฏิเสธเพราะ SFC พัง (seed {seed}): {message.splitlines()[1].strip()}",
            stacklevel=2,
        )
        return self.invalid()

    def summarize(
        self,
        config: ModelConfig,
        seed: int,
        macro: pd.DataFrame,
        units_sold: F64,
        is_capital_firm: NDArray[np.bool_],
    ) -> F64:
        burn = config.simulation.burn_in
        try:
            stats = stylized_statistics(macro, burn, units_sold, is_capital_firm)
        except ValueError as error:
            # เศรษฐกิจล่ม (GDP/ราคา/การจ้างงาน ≤ 0 จึง log ไม่ได้) ถือเป็นจุดใช้ไม่ได้ ไม่ใช่ข้อผิดพลาดของโปรแกรม
            # และเตือนทุกจุดเหมือนกรณี SFC พัง (ไม่ซ่อน: ถ้าเกิดกับทุกจุดต้องดู range ของ parameter)
            warnings.warn(f"จุดนี้ถูกปฏิเสธเพราะเศรษฐกิจล่ม (seed {seed}): {error}", stacklevel=2)
            return self.invalid()
        late = macro["government_debt_to_gdp"].iloc[burn:].to_numpy()
        stats["debt_slope"] = float(np.polyfit(np.arange(late.size), late, 1)[0] * QUARTERS_PER_100)
        for key, column in (
            ("unemployment_drift", "unemployment_rate"),
            ("markup_drift", "markup_mean"),
        ):
            series = macro[column].iloc[burn:].to_numpy()
            slope = np.polyfit(np.arange(series.size), series, 1)[0] * QUARTERS_PER_100
            stats[key] = float(slope / series.mean()) if series.mean() > 0 else float("nan")
        capital = macro["bank_capital_ratio_median"].iloc[burn:].to_numpy()
        usable = np.isfinite(capital)
        stats["bank_capital_drift"] = (
            float(
                np.polyfit(np.flatnonzero(usable), capital[usable], 1)[0]
                * QUARTERS_PER_100
                / capital[usable].mean()
            )
            if usable.sum() > 2 and capital[usable].mean() > 0
            else float("nan")
        )
        failures = macro["firm_failures"].iloc[burn:].to_numpy(dtype=float)
        # ไม่มี firm ล้มเลยทั้งช่วง = ไม่ไหล (0) ไม่ใช่นิยามไม่ได้
        stats["failure_drift"] = (
            float(
                np.polyfit(np.arange(failures.size), failures, 1)[0]
                * QUARTERS_PER_100
                / failures.mean()
            )
            if failures.mean() > 0
            else 0.0
        )
        stats["failure_rate"] = float(failures.mean() / units_sold.size)
        for key, column in (
            ("credit_to_gdp", "loans_to_gdp"),
            ("bank_capital_ratio", "bank_capital_ratio_median"),
            ("debt_to_gdp", "government_debt_to_gdp"),
        ):
            series = macro[column].iloc[burn:].to_numpy()
            stats[key] = float(np.nanmean(series)) if np.isfinite(series).any() else float("nan")
        return np.array([stats[key] for key in STATISTICS], dtype=float)


def score_points(
    spec: CalibrationSpec,
    parameters: Sequence[ParameterRange],
    points: F64,
    evaluator: Evaluator,
    n_jobs: int,
    theta0: F64,
) -> pd.DataFrame:
    """ตาราง (parameter, สถิติเฉลี่ยข้าม seed, loss, ข้อที่ยังไม่ผ่าน) ของแต่ละจุด"""
    names = [p.name for p in parameters]
    widths = np.array([(p.high - p.low) / 2.0 for p in parameters])
    raw = evaluate_design(evaluator, names, points, spec.seeds, n_jobs)
    rows = []
    for theta, stat_row in zip(points, raw, strict=True):
        stats = dict(zip(STATISTICS, stat_row.tolist(), strict=True))
        result = loss(
            stats, spec.levels, theta, theta0, widths, spec.regularization, spec.excluded_facts
        )
        rows.append(
            {
                **dict(zip(names, theta.tolist(), strict=True)),
                **stats,
                "loss": result.total,
                "loss_facts": result.facts,
                "loss_levels": result.levels,
                "n_failing": len(result.failing),
                "failing": ",".join(result.failing),
            }
        )
    return pd.DataFrame(rows)


def run_calibration(spec: CalibrationSpec, n_jobs: int = -1) -> pd.DataFrame:
    """LHS แล้วปรับรอบตัวที่ดีที่สุด คืนทุกจุดที่ประเมินเรียงจาก loss ต่ำไปสูง (คอลัมน์ `stage`)"""
    base = load_config(spec.base)
    parameters = scale_ranges(spec.parameters, base, spec.range_scale)
    check_spec_ranges(spec.model_copy(update={"parameters": parameters}), base)
    theta0 = np.array(
        [
            float(getattr(getattr(base, p.name.split(".")[0]), p.name.split(".")[1]))
            for p in parameters
        ]
    )
    evaluator = CalibrationEvaluator(spec, base)
    names = [p.name for p in parameters]
    frames = []
    initial = latin_hypercube(parameters, spec.n_initial, spec.sample_seed)
    first = score_points(spec, parameters, np.vstack([theta0, initial]), evaluator, n_jobs, theta0)
    first["stage"] = ["baseline", *["lhs"] * spec.n_initial]
    frames.append(first)
    pool = first
    for round_ in range(spec.n_refine_rounds):
        best = pool.nsmallest(spec.top_k, "loss")[names].to_numpy()
        points = perturb(
            best, parameters, spec.n_refine_points, spec.refine_sd, spec.sample_seed + 1 + round_
        )
        stage = score_points(spec, parameters, points, evaluator, n_jobs, theta0)
        stage["stage"] = f"refine{round_ + 1}"
        frames.append(stage)
        pool = pd.concat(frames, ignore_index=True)
    return pd.concat(frames, ignore_index=True).sort_values("loss", ignore_index=True)


def render_calibrated_config(
    values: Mapping[str, float], base: ModelConfig, extends: str, header: str
) -> str:
    """TOML ที่ `extends` baseline และตั้งเฉพาะ parameter ที่ calibrate (int ปัดเป็นจำนวนเต็ม)"""
    sections: dict[str, dict[str, float | int]] = {}
    for path, value in values.items():
        section, name = path.split(".")
        current = getattr(getattr(base, section), name)
        sections.setdefault(section, {})[name] = (
            round(value) if isinstance(current, int) else float(f"{value:.6g}")
        )
    lines = [header.rstrip(), f'extends = "{extends}"', ""]
    for section, params in sections.items():
        lines.append(f"[{section}]")
        lines.extend(f"{name} = {value}" for name, value in params.items())
        lines.append("")
    return "\n".join(lines)
