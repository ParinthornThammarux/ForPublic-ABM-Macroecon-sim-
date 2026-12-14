"""Sensitivity analysis: Morris screening และ Sobol indices ด้วย SALib (Plan.md §7.3, §7.5)

spec เป็นไฟล์ TOML (`configs/sensitivity/*.toml`): config ฐาน, ช่วงของแต่ละ parameter พร้อมเหตุผล,
output ที่วัด และ seed ที่ใช้ซ้ำทุกจุดออกแบบ (common random numbers ข้ามจุด) ผลของจุดหนึ่งคือค่าเฉลี่ย
ข้าม seed ของสถิติหลัง burn-in
"""

import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from abm._typing import F64
from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError
from abm.observers.moments import cyclical_moments

SENSITIVE_SECTIONS = frozenset(
    {
        "firms",
        "households",
        "government",
        "banks",
        "central_bank",
        "initial",
        "open_economy",
        "household_credit",
        # ขนาด shock ร่วม (§5.22, §5.22.1): calibrate คู่กับโครงสร้างสินเชื่อ (hhcredit_r11, 2026-12-13)
        "aggregate_shock",
    }
)
Evaluator = Callable[[Mapping[str, float], int], F64]


class BatchEvaluator(Protocol):
    """evaluator ที่แยกขั้น "รันโมเดล" (Julia engine) ออกจาก "สรุปผล" (Python)"""

    def config_for(self, values: Mapping[str, float]) -> ModelConfig: ...

    def invalid(self) -> F64: ...

    def summarize(
        self,
        config: ModelConfig,
        seed: int,
        macro: pd.DataFrame,
        units_sold: F64,
        is_capital_firm: NDArray[np.bool_],
    ) -> F64: ...

    def failed(self, kind: str, message: str, seed: int) -> F64: ...


class SensitivityRunError(RuntimeError):
    """run ของจุดออกแบบหนึ่งล้มเหลว (exception ใน model) ไม่ถูกตัดทิ้งเงียบๆ: Plan.md §7.5"""


class ParameterRange(BaseModel):
    """ช่วง [low, high] ของ parameter 1 ตัว (ชื่อ `section.field`) พร้อมเหตุผลของช่วง"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    low: float
    high: float
    reason: str = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _known_section(cls, name: str) -> str:
        parts = name.split(".")
        if len(parts) != 2 or parts[0] not in SENSITIVE_SECTIONS:
            msg = f"{name!r}: ต้องเป็น section.field ของ {sorted(SENSITIVE_SECTIONS)}"
            raise ValueError(msg)
        return name

    @model_validator(mode="after")
    def _low_below_high(self) -> ParameterRange:
        if not self.low < self.high:
            msg = f"{self.name}: low ({self.low}) ต้องน้อยกว่า high ({self.high})"
            raise ValueError(msg)
        return self


class SensitivitySpec(BaseModel):
    """spec ของ sensitivity analysis หนึ่งชุด"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    base: Path
    method: Literal["morris", "sobol"] = "morris"
    parameters: list[ParameterRange] = Field(min_length=1)
    outputs: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Morris
    trajectories: int = Field(10, ge=2)
    levels: int = Field(4, ge=2)
    influence_threshold: float = Field(0.2, gt=0, le=1)
    # Sobol (N ต้องเป็นกำลังของ 2 ตามที่ Saltelli sequence ต้องการ)
    n_samples: int = Field(64, ge=2)
    # หดช่องของทุก parameter เข้าหาค่าใน config ฐาน: [b − s(b − low), b + s(high − b)] (1 = ใช้ช่องเต็ม)
    # ใช้ทำ screening เฉพาะที่รอบ baseline เมื่อช่องเต็มพาเศรษฐกิจไปสู่สภาวะล่ม (Plan.md §8 Phase 7)
    range_scale: float = Field(1.0, gt=0, le=1)
    # parameter ที่ Sobol ใช้ = เฉพาะที่ Morris ในไฟล์นี้จัดว่ามีอิทธิพลสูง (ไม่ระบุ = ทุกตัวใน parameters)
    select_from: Path | None = None
    sample_seed: int = 0

    @field_validator("outputs")
    @classmethod
    def _output_syntax(cls, outputs: list[str]) -> list[str]:
        for name in outputs:
            kind, _, column = name.partition(":")
            if kind not in {"mean", "median", "std", "moment"} or not column:
                msg = (
                    f"output {name!r}: ต้องเป็น mean:<metric>, median:<metric>, std:<metric> "
                    "หรือ moment:<key>"
                )
                raise ValueError(msg)
        return outputs

    @model_validator(mode="after")
    def _consistent(self) -> SensitivitySpec:
        names = [p.name for p in self.parameters]
        if len(set(names)) != len(names):
            msg = "ชื่อ parameter ซ้ำใน spec"
            raise ValueError(msg)
        if self.method == "sobol" and self.n_samples & (self.n_samples - 1):
            msg = f"n_samples = {self.n_samples} ต้องเป็นกำลังของ 2 (Saltelli sequence)"
            raise ValueError(msg)
        return self


def load_spec(path: Path) -> SensitivitySpec:
    """โหลด spec จาก TOML (path ของ `base` และ `select_from` อิงจากโฟลเดอร์ของไฟล์ spec)"""
    with path.open("rb") as file:
        data = tomllib.load(file)
    spec = SensitivitySpec.model_validate(data)
    update: dict[str, Any] = {"base": (path.parent / spec.base).resolve()}
    if spec.select_from is not None:
        update["select_from"] = (path.parent / spec.select_from).resolve()
    return spec.model_copy(update=update)


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def build_config(
    base: ModelConfig, overrides: Mapping[str, Any], values: Mapping[str, float]
) -> ModelConfig:
    """config ของ 1 จุดออกแบบ: base + overrides ของ spec + ค่า parameter (int ปัดเป็นจำนวนเต็ม)

    Raises:
        ValueError: ค่าไม่ผ่าน validation ของ config (ช่วงของ spec ต้องไม่ทำให้เกิดกรณีนี้)
    """
    data = _merge(base.model_dump(), overrides)
    data["interventions"] = []
    for path, value in values.items():
        section, name = path.split(".")
        current = data[section][name]
        data[section][name] = round(value) if isinstance(current, int) else float(value)
    return ModelConfig.model_validate(data)


def check_spec_ranges(spec: SensitivitySpec, base: ModelConfig) -> None:
    """ทุก parameter ที่ low และที่ high (ตัวอื่นอยู่ที่ค่า base) ต้องผ่าน validation และเป็นตัวเลข"""
    reference = build_config(base, spec.overrides, {})
    for p in spec.parameters:
        section, name = p.name.split(".")
        current = getattr(getattr(reference, section), name, None)
        if not isinstance(current, int | float) or isinstance(current, bool):
            msg = f"{p.name}: ไม่ใช่ parameter ตัวเลขใน config (ค่า {current!r})"
            raise ValueError(msg)
        for bound in (p.low, p.high):
            try:
                build_config(base, spec.overrides, {p.name: bound})
            except ValueError as error:
                msg = f"{p.name} = {bound} ไม่ผ่าน validation ของ config: {error}"
                raise ValueError(msg) from error


def output_values(macro: pd.DataFrame, outputs: Sequence[str], burn_in: int) -> F64:
    """สถิติหลัง burn-in ของ run หนึ่ง (NaN ถ้า moment นิยามไม่ได้ เช่น series ไม่แปรผัน)"""
    late = macro.iloc[burn_in:]
    moments: dict[str, float] | None = None
    values = []
    for name in outputs:
        kind, _, column = name.partition(":")
        if kind == "mean":
            values.append(float(late[column].mean()))
        elif kind == "median":
            values.append(float(late[column].median()))
        elif kind == "std":
            values.append(float(late[column].std(ddof=1)))
        else:
            if moments is None:
                try:
                    moments = cyclical_moments(macro, burn_in)
                except ValueError:
                    moments = {}
            values.append(float(moments.get(column, np.nan)))
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class ModelEvaluator:
    """รันโมเดลจริงที่ parameter ชุดหนึ่งและ seed หนึ่ง บน Julia engine (`evaluate_design`)

    แยกเป็นส่วนที่ `evaluate_design` ประกอบกัน: `config_for` (parameter → config), การรันโมเดล (worker
    Julia)
    และ `summarize` (ผลของ run → สถิติ)"""

    spec: SensitivitySpec
    base: ModelConfig

    def config_for(self, values: Mapping[str, float]) -> ModelConfig:
        return build_config(self.base, self.spec.overrides, values)

    def invalid(self) -> F64:
        """output ของจุดที่เศรษฐกิจเริ่มต้นไม่ได้ (steady state ไม่มี markup เป็นบวก): NaN ทุกตัว"""
        return np.full(len(self.spec.outputs), np.nan)

    def summarize(
        self,
        config: ModelConfig,
        seed: int,
        macro: pd.DataFrame,
        units_sold: F64,
        is_capital_firm: NDArray[np.bool_],
    ) -> F64:
        return output_values(macro, self.spec.outputs, config.simulation.burn_in)

    def failed(self, kind: str, message: str, seed: int) -> F64:
        """run ล้มเหลวระหว่างรัน (SFC พัง, ตัวเลือกที่ยังไม่ port ฯลฯ): หยุดทั้งการวิเคราะห์"""
        raise EngineError(message, kind)


def _problem(parameters: Sequence[ParameterRange]) -> dict[str, Any]:
    return {
        "num_vars": len(parameters),
        "names": [p.name for p in parameters],
        "bounds": [[p.low, p.high] for p in parameters],
    }


def _task(evaluator: Evaluator, names: Sequence[str], row: F64, point: int, seed: int) -> F64:
    try:
        return np.asarray(evaluator(dict(zip(names, row.tolist(), strict=True)), seed), dtype=float)
    except Exception as error:
        values = dict(zip(names, np.round(row, 6).tolist(), strict=True))
        msg = f"จุดออกแบบ {point} seed {seed} ล้มเหลว: {error}\nparameter: {values}"
        raise SensitivityRunError(msg) from error


def _evaluate_on_julia(
    evaluator: BatchEvaluator,
    names: Sequence[str],
    design: F64,
    seeds: Sequence[int],
    n_jobs: int,
) -> list[F64]:
    """ทุก (จุด, seed) บน worker Julia: สรุปผลทันทีที่ run เสร็จ (เก็บเฉพาะสถิติ ไม่ถือ macro ทั้งก้อน)"""
    from abm.engine.pool import JobOutcome, get_pool

    for method in ("config_for", "invalid", "summarize", "failed"):
        if not hasattr(evaluator, method):
            msg = f"evaluator นี้ไม่ใช่ BatchEvaluator (ไม่มี {method})"
            raise TypeError(msg)
    tasks = [(i, s) for i in range(design.shape[0]) for s in seeds]
    configs: dict[int, ModelConfig] = {}
    for i in range(design.shape[0]):
        values = dict(zip(names, design[i].tolist(), strict=True))
        try:
            configs[i] = evaluator.config_for(values)
        except Exception as error:
            shown = dict(zip(names, np.round(design[i], 6).tolist(), strict=True))
            msg = f"จุดออกแบบ {i} ล้มเหลว: {error}\nparameter: {shown}"
            raise SensitivityRunError(msg) from error

    def finalize(k: int, outcome: JobOutcome) -> F64:
        point, seed = tasks[k]
        try:
            if outcome.error is not None:
                if outcome.error.kind == "init":
                    return np.asarray(evaluator.invalid(), dtype=float)
                return np.asarray(
                    evaluator.failed(outcome.error.kind, outcome.error.message, seed), dtype=float
                )
            run = outcome.run
            assert run is not None
            return np.asarray(
                evaluator.summarize(
                    configs[point], seed, run.result.macro, run.units_sold, run.is_capital_firm
                ),
                dtype=float,
            )
        except Exception as error:
            shown = dict(zip(names, np.round(design[point], 6).tolist(), strict=True))
            msg = f"จุดออกแบบ {point} seed {seed} ล้มเหลว: {error}\nparameter: {shown}"
            raise SensitivityRunError(msg) from error

    jobs = [(configs[i], s) for i, s in tasks]
    return get_pool(n_jobs).run(jobs, finalize=finalize)  # type: ignore[return-value]


def evaluate_design(
    evaluator: Evaluator,
    names: Sequence[str],
    design: F64,
    seeds: Sequence[int],
    n_jobs: int = -1,
) -> F64:
    """output ของทุกจุดออกแบบ (n_points × n_outputs) = ค่าเฉลี่ยข้าม seed ชุดเดียวกันทุกจุด

    evaluator แบบ `BatchEvaluator` (มี `config_for`/`summarize`) รันโมเดลบน worker Julia (`n_jobs` ตัว)
    แล้วสรุปผลใน Python ส่วน callable ธรรมดา `(parameter, seed) → output` (ใช้ทดสอบด้วยฟังก์ชันที่รู้คำตอบ)
    เรียกตรงๆ ใน Python"""
    tasks = [(i, s) for i in range(design.shape[0]) for s in seeds]
    if hasattr(evaluator, "summarize"):
        runs = _evaluate_on_julia(evaluator, names, design, seeds, n_jobs)
    elif n_jobs == 1:
        runs = [_task(evaluator, names, design[i], i, s) for i, s in tasks]
    else:
        from joblib import Parallel, delayed

        runs = Parallel(n_jobs=n_jobs)(
            delayed(_task)(evaluator, names, design[i], i, s) for i, s in tasks
        )
    stacked = np.stack(runs).reshape(design.shape[0], len(seeds), -1)
    valid = ~np.isnan(stacked)
    count = valid.sum(axis=1)
    total = np.where(valid, stacked, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def impute_missing(y: F64) -> tuple[F64, int]:
    """แทน NaN ด้วยค่าเฉลี่ยของ output นั้นในจุดที่นิยามได้ คืน (y, จำนวนที่แทน)

    ใช้เมื่อ moment นิยามไม่ได้ (เศรษฐกิจล่มจน series เป็น 0) output ที่ไม่มีจุดใดนิยามได้เลย raise
    """
    missing = np.isnan(y)
    if not missing.any():
        return y, 0
    if missing.all(axis=0).any():
        bad = np.flatnonzero(missing.all(axis=0)).tolist()
        msg = f"output คอลัมน์ {bad} เป็น NaN ทุกจุดออกแบบ (นิยามไม่ได้) ตัดออกจาก spec"
        raise ValueError(msg)
    filled = np.where(missing, np.nanmean(y, axis=0, keepdims=True), y)
    return filled, int(missing.sum())


@dataclass(frozen=True)
class SensitivityResult:
    spec: SensitivitySpec
    parameters: tuple[str, ...]
    design: F64
    outputs: F64  # n_points × n_outputs
    indices: pd.DataFrame
    ranking: pd.DataFrame | None
    n_imputed: int
    elapsed_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def influential(self) -> list[str]:
        """parameter ที่ Morris จัดว่ามีอิทธิพลสูง (เรียงจากมากไปน้อย)"""
        if self.ranking is None:
            msg = "ผลของ Sobol ไม่มี ranking แบบ Morris"
            raise ValueError(msg)
        return self.ranking.loc[self.ranking["influential"], "parameter"].tolist()


def morris_analysis(
    problem: Mapping[str, Any],
    design: F64,
    y: F64,
    outputs: Sequence[str],
    levels: int,
    threshold: float,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(indices ต่อ (parameter, output), ranking ต่อ parameter) จากผลของจุดออกแบบ Morris

    คะแนน = max ข้าม output ของ μ*_i / max_j μ*_j (0 ถึง 1) มีอิทธิพลสูงเมื่อคะแนน ≥ threshold
    """
    from SALib.analyze import morris as morris_analyze

    names = list(problem["names"])
    rows = []
    for k, output in enumerate(outputs):
        result = morris_analyze.analyze(
            dict(problem), design, y[:, k], num_levels=levels, seed=seed
        )
        for i, name in enumerate(names):
            rows.append(
                {
                    "parameter": name,
                    "output": output,
                    "mu": float(result["mu"][i]),
                    "mu_star": float(result["mu_star"][i]),
                    "sigma": float(result["sigma"][i]),
                    "mu_star_conf": float(result["mu_star_conf"][i]),
                }
            )
    indices = pd.DataFrame(rows)
    top = indices.groupby("output")["mu_star"].transform("max")
    indices["mu_star_normalized"] = np.where(
        top > 0, indices["mu_star"] / top.where(top > 0, 1.0), 0.0
    )
    best = indices.loc[indices.groupby("parameter")["mu_star_normalized"].idxmax()]
    breadth = (
        indices.assign(above=indices["mu_star_normalized"] >= threshold)
        .groupby("parameter")["above"]
        .sum()
    )
    ranking = (
        best.set_index("parameter")
        .loc[names, ["mu_star_normalized", "output"]]
        .rename(columns={"mu_star_normalized": "score", "output": "driving_output"})
        .assign(n_outputs=breadth)
        .reset_index()
        .sort_values(["score", "n_outputs"], ascending=False, ignore_index=True)
    )
    ranking["influential"] = ranking["score"] >= threshold
    return indices, ranking


def sobol_analysis(
    problem: Mapping[str, Any], y: F64, outputs: Sequence[str], seed: int = 0
) -> pd.DataFrame:
    """S₁ และ S_T (พร้อม CI 95%) ต่อ (parameter, output)"""
    from SALib.analyze import sobol as sobol_analyze

    names = list(problem["names"])
    rows = []
    for k, output in enumerate(outputs):
        if np.ptp(y[:, k]) == 0.0:  # output คงที่ทุกจุด: ไม่มีความแปรปรวนให้แบ่ง (SALib หารด้วย 0)
            for name in names:
                rows.append(
                    {
                        "parameter": name,
                        "output": output,
                        "S1": 0.0,
                        "S1_conf": 0.0,
                        "ST": 0.0,
                        "ST_conf": 0.0,
                    }
                )
            continue
        result = sobol_analyze.analyze(dict(problem), y[:, k], calc_second_order=False, seed=seed)
        for i, name in enumerate(names):
            rows.append(
                {
                    "parameter": name,
                    "output": output,
                    "S1": float(result["S1"][i]),
                    "S1_conf": float(result["S1_conf"][i]),
                    "ST": float(result["ST"][i]),
                    "ST_conf": float(result["ST_conf"][i]),
                }
            )
    return pd.DataFrame(rows)


def scale_ranges(
    parameters: Sequence[ParameterRange], base: ModelConfig, scale: float
) -> list[ParameterRange]:
    """ช่องที่หดเข้าหาค่าใน `base`: [b − s(b − low), b + s(high − b)]

    Raises:
        ValueError: ค่าใน base อยู่นอกช่อง (หดไม่ได้อย่างมีความหมาย)
    """
    if scale == 1.0:
        return list(parameters)
    scaled = []
    for p in parameters:
        section, name = p.name.split(".")
        value = float(getattr(getattr(base, section), name))
        if not p.low <= value <= p.high:
            msg = f"{p.name}: ค่าฐาน {value} อยู่นอกช่อง [{p.low}, {p.high}] หดไม่ได้"
            raise ValueError(msg)
        scaled.append(
            p.model_copy(
                update={
                    "low": value - scale * (value - p.low),
                    "high": value + scale * (p.high - value),
                }
            )
        )
    return scaled


def select_parameters(spec: SensitivitySpec) -> list[ParameterRange]:
    """parameter ที่ใช้จริง: ทั้งหมดใน spec หรือเฉพาะที่ ranking.csv ของ Morris จัดว่าอิทธิพลสูง"""
    if spec.select_from is None:
        return list(spec.parameters)
    ranking = pd.read_csv(spec.select_from)
    chosen = set(ranking.loc[ranking["influential"], "parameter"])
    selected = [p for p in spec.parameters if p.name in chosen]
    if not selected:
        msg = f"ไม่มี parameter ที่อิทธิพลสูงใน {spec.select_from}"
        raise ValueError(msg)
    return selected


def run_sensitivity(
    spec: SensitivitySpec,
    n_jobs: int = -1,
    evaluator: Evaluator | None = None,
) -> SensitivityResult:
    """สร้างจุดออกแบบ รันทุกจุด และวิเคราะห์ (Morris หรือ Sobol ตาม `spec.method`)

    `evaluator` ใช้แทนโมเดลได้ (test ด้วยฟังก์ชันที่รู้คำตอบ) ค่าเริ่มต้นคือ `ModelEvaluator`
    """
    from time import perf_counter

    parameters = select_parameters(spec)
    if evaluator is None:
        base = load_config(spec.base)
        parameters = scale_ranges(parameters, base, spec.range_scale)
        check_spec_ranges(spec.model_copy(update={"parameters": parameters}), base)
        evaluator = ModelEvaluator(spec, base)
    problem = _problem(parameters)
    start = perf_counter()
    if spec.method == "morris":
        from SALib.sample import morris as morris_sample

        design = morris_sample.sample(
            problem, spec.trajectories, num_levels=spec.levels, seed=spec.sample_seed
        )
    else:
        from SALib.sample import sobol as sobol_sample

        design = sobol_sample.sample(
            problem, spec.n_samples, calc_second_order=False, seed=spec.sample_seed
        )
    raw = evaluate_design(evaluator, problem["names"], design, spec.seeds, n_jobs)
    y, n_imputed = impute_missing(raw)
    if spec.method == "morris":
        indices, ranking = morris_analysis(
            problem,
            design,
            y,
            spec.outputs,
            spec.levels,
            spec.influence_threshold,
            spec.sample_seed,
        )
    else:
        indices, ranking = sobol_analysis(problem, y, spec.outputs, spec.sample_seed), None
    return SensitivityResult(
        spec=spec,
        parameters=tuple(problem["names"]),
        design=design,
        outputs=y,
        indices=indices,
        ranking=ranking,
        n_imputed=n_imputed,
        elapsed_seconds=perf_counter() - start,
    )


def render_report(result: SensitivityResult) -> str:
    """รายงาน Markdown ของผล (ภาษาไทย + ศัพท์เทคนิคอังกฤษ)"""
    spec = result.spec
    lines = [
        f"# Sensitivity: {spec.name} ({spec.method})",
        "",
        f"- parameter {len(result.parameters)} ตัว, จุดออกแบบ {result.design.shape[0]} จุด × "
        f"seed {len(spec.seeds)} = {result.design.shape[0] * len(spec.seeds)} runs "
        f"({result.elapsed_seconds / 60:.1f} นาที)",
        f"- output: {', '.join(spec.outputs)}",
        f"- ช่องของ parameter: {spec.range_scale:g} เท่าของช่องใน spec (หดเข้าหาค่า baseline)",
        f"- overrides ของ config ฐาน: {spec.overrides or 'ไม่มี'}",
        f"- ค่า (จุดออกแบบ × output) ที่เริ่มต้นเศรษฐกิจไม่ได้หรือนิยามไม่ได้ แทนด้วยค่าเฉลี่ย: {result.n_imputed}",
        "",
    ]
    if result.ranking is not None:
        lines += [
            "## Morris: คะแนนอิทธิพล (max ข้าม output ของ μ*/max μ*, "
            f"เกณฑ์ ≥ {spec.influence_threshold})",
            "",
            "| อันดับ | parameter | คะแนน | output ที่ขับ | จำนวน output ที่ ≥ เกณฑ์ | อิทธิพลสูง |",
            "|---|---|---|---|---|---|",
        ]
        for i, row in result.ranking.iterrows():
            mark = "✅" if row["influential"] else ""
            lines.append(
                f"| {int(i) + 1} | {row['parameter']} | {row['score']:.3f} | "
                f"{row['driving_output']} | {int(row['n_outputs'])} | {mark} |"
            )
    else:
        lines += [
            "## Sobol: S₁ และ S_T",
            "",
            "| parameter | output | S₁ | S_T |",
            "|---|---|---|---|",
        ]
        for _, row in result.indices.iterrows():
            lines.append(
                f"| {row['parameter']} | {row['output']} | "
                f"{row['S1']:.3f} ± {row['S1_conf']:.3f} | "
                f"{row['ST']:.3f} ± {row['ST_conf']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def save_result(result: SensitivityResult, directory: Path) -> Path:
    """บันทึก design, outputs, indices, ranking และ report.md ลง `directory`"""
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result.design, columns=list(result.parameters)).to_csv(
        directory / "design.csv", index=False
    )
    pd.DataFrame(result.outputs, columns=result.spec.outputs).to_csv(
        directory / "outputs.csv", index=False
    )
    result.indices.to_csv(directory / "indices.csv", index=False)
    if result.ranking is not None:
        result.ranking.to_csv(directory / "ranking.csv", index=False)
    (directory / "report.md").write_text(render_report(result))
    (directory / "spec.json").write_text(result.spec.model_dump_json(indent=1))
    return directory
