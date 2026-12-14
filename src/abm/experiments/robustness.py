"""Robustness ของผลนโยบาย (Plan.md §7.1 "Robustness", §7.7)

ผลนโยบายที่จะสรุปต้อง (ก) มีทิศทางคงเดิมเมื่อเปลี่ยน parameter สำคัญในช่วงที่สมเหตุสมผล และ (ข) ทดสอบกับ
behavioral variant อย่างน้อย 2 แบบ ชั้นนี้รัน scenario เทียบ baseline (seed ชุดเดียวกัน) ซ้ำใน
**variant** หลายแบบ แล้วถามว่าทิศทางของผลต่างตรงกับกรณีฐานหรือไม่ ไม่ได้ถามว่าขนาดเท่ากัน

Variant: parameter ทีละตัวที่ปลายช่อง (low/high), ชุด parameter พร้อมกันแบบ Latin hypercube (interaction),
และ variant เชิงพฤติกรรมที่ระบุใน spec ทุก variant ใช้ seed ชุดเดียวกับกรณีฐาน (CRN) intervention ที่แตะ
parameter ที่ variant เปลี่ยนจะเลื่อนค่าตามผลต่างเดิม (ขนาดการเปลี่ยนนโยบายเท่าเดิม: ขึ้น 2pp ยังขึ้น 2pp)
"""

import json
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

from abm.config import ModelConfig, load_config
from abm.engine.pool import get_pool
from abm.experiments.calibration import latin_hypercube
from abm.experiments.compare import Mode, compare
from abm.experiments.report import OPEN_ECONOMY_METRICS, STANDARD_METRICS
from abm.experiments.runner import Ensemble, baseline_of, run_ensemble
from abm.experiments.sensitivity import ParameterRange, scale_ranges
from abm.reporting.reliability import Level, metric_reliability

BASE_VARIANT = "base"
ALL_METRICS = {**STANDARD_METRICS, **OPEN_ECONOMY_METRICS}
STATUSES = ("confirmed", "weak", "unclear", "reversed")


class VariantSpec(BaseModel):
    """variant เชิงพฤติกรรม: ชุดค่า `section.field` ที่ทับ config (ทั้ง baseline และ scenario)"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    overrides: dict[str, Any] = Field(min_length=1)
    only: list[str] | None = None  # ใช้เฉพาะ scenario ที่ชื่อไฟล์ (stem) อยู่ในรายการนี้


class RobustnessSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    scenarios: list[Path] = Field(min_length=1)
    parameters_from: Path
    n_seeds: int = Field(20, ge=2)
    seed_start: int = Field(1, ge=0)
    horizon: int = Field(40, ge=1)  # ไตรมาสหลัง t₀ ที่รัน
    range_scale: float = Field(0.5, gt=0, le=1)
    n_joint: int = Field(8, ge=0)
    joint_seed: int = 0
    windows: list[tuple[int, int]] = Field(default=[(0, 4), (4, 12), (12, 40)], min_length=1)
    metrics: list[str] = Field(default_factory=lambda: list(STANDARD_METRICS))
    # เกณฑ์ตัดสิน (ค่าที่ผมเลือก ไม่มีแหล่งภายนอก: Plan.md §7.7)
    min_confirmed_share: float = Field(0.75, gt=0, le=1)
    collapse_unemployment: float = Field(0.30, gt=0, le=1)
    variants: list[VariantSpec] = Field(default_factory=list)
    # รันเฉพาะ variant ที่ระบุต่อ scenario (ชื่อไฟล์ stem) เช่น เพื่อยืนยันที่กลับทิศด้วย seed มากขึ้น
    # กรณีฐานรันเสมอ scenario ที่ไม่อยู่ในนี้รันทุก variant
    select: dict[str, list[str]] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> RobustnessSpec:
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names) or BASE_VARIANT in names:
            msg = f"ชื่อ variant ต้องไม่ซ้ำและห้ามใช้ {BASE_VARIANT!r}"
            raise ValueError(msg)
        if any(lo >= hi for lo, hi in self.windows):
            msg = "ช่วงใน windows ต้องเป็น (เริ่ม, จบ) ที่เริ่ม < จบ"
            raise ValueError(msg)
        return self


def load_robustness_spec(path: Path) -> RobustnessSpec:
    """โหลด spec (path ของ scenarios และ parameters_from อิงจากโฟลเดอร์ของไฟล์ spec)"""
    with path.open("rb") as file:
        spec = RobustnessSpec.model_validate(tomllib.load(file))
    return spec.model_copy(
        update={
            "scenarios": [(path.parent / s).resolve() for s in spec.scenarios],
            "parameters_from": (path.parent / spec.parameters_from).resolve(),
        }
    )


def load_parameter_ranges(path: Path) -> list[ParameterRange]:
    """[[parameters]] ของไฟล์ spec อื่น (calibration หรือ sensitivity) เพื่อใช้ช่องชุดเดียวกัน"""
    with path.open("rb") as file:
        data = tomllib.load(file)
    return [ParameterRange.model_validate(p) for p in data["parameters"]]


def is_selected(spec: RobustnessSpec, scenario: str, variant: str) -> bool:
    """variant นี้ต้องรันกับ scenario นี้หรือไม่ (`select` ไม่ระบุ = ทุกตัว กรณีฐานรันเสมอ)"""
    if spec.select is None or variant == BASE_VARIANT or scenario not in spec.select:
        return True
    return variant in spec.select[scenario]


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str  # base | parameter | joint | behavior
    values: Mapping[str, Any]  # section.field → ค่าที่ทับ
    description: str = ""
    only: tuple[str, ...] | None = None

    def applies_to(self, scenario: str) -> bool:
        return self.only is None or scenario in self.only


def _rounded(current: object, value: object) -> object:
    """ค่าที่ใส่ลง config: int ปัดเป็นจำนวนเต็ม ตัวเลขอื่นเป็น float ส่วน str/bool คงเดิม"""
    if isinstance(value, bool | str):
        return value
    return round(value) if isinstance(current, int) else float(value)


def _current(config: ModelConfig, path: str) -> object:
    section, name = path.split(".")
    return getattr(getattr(config, section), name)


def make_variants(
    spec: RobustnessSpec, parameters: Sequence[ParameterRange], reference: ModelConfig
) -> list[Variant]:
    """กรณีฐาน, parameter ทีละตัวที่ low/high ของช่องที่หดแล้ว, ชุดพร้อมกัน และ variant เชิงพฤติกรรม

    variant ที่ค่าหลังปัดเท่ากับค่าฐานทุกตัวถูกตัดทิ้ง (ซ้ำกับกรณีฐาน)"""
    scaled = scale_ranges(parameters, reference, spec.range_scale)
    base_values = {p.name: _current(reference, p.name) for p in scaled}

    def differs(values: Mapping[str, Any]) -> bool:
        return any(
            _rounded(base_values[k], v) != base_values[k]
            for k, v in values.items()
            if k in base_values
        )

    variants = [Variant(BASE_VARIANT, "base", {}, "กรณีฐาน (calibrated.toml)")]
    for p in scaled:
        for end, bound in (("low", p.low), ("high", p.high)):
            values = {p.name: _rounded(base_values[p.name], bound)}
            if differs(values):
                variants.append(Variant(f"{p.name}={end}", "parameter", values, p.reason))
    if spec.n_joint:
        draws = latin_hypercube(scaled, spec.n_joint, spec.joint_seed)
        for i, row in enumerate(draws):
            values = {
                p.name: _rounded(base_values[p.name], x) for p, x in zip(scaled, row, strict=True)
            }
            variants.append(
                Variant(f"joint_{i + 1}", "joint", values, "ทุก parameter พร้อมกัน (Latin hypercube)")
            )
    for v in spec.variants:
        only = tuple(v.only) if v.only is not None else None
        variants.append(Variant(v.name, "behavior", dict(v.overrides), v.description, only))
    return variants


def apply_variant(
    scenario: ModelConfig, variant: Variant, periods: int
) -> tuple[ModelConfig, ModelConfig]:
    """(scenario, baseline) ของ variant: ทับค่า, เลื่อนค่า intervention ตามผลต่างของ parameter เดียวกัน,
    ตั้งความยาว run = `periods`

    Raises:
        ValueError: config ที่ได้ไม่ผ่าน validation (variant นั้นเป็นไปไม่ได้)
    """
    data = scenario.model_dump()
    data["simulation"]["periods"] = periods
    shifts: dict[str, float] = {}
    for path, value in variant.values.items():
        section, name = path.split(".")
        current = data[section][name]
        new = _rounded(current, value)
        if isinstance(new, float) and isinstance(current, int | float):
            shifts[path] = new - float(current)
        data[section][name] = new
    for item in data["interventions"]:
        shift = shifts.get(item["parameter"])
        if shift is not None and isinstance(item["value"], int | float):
            item["value"] = float(item["value"]) + shift
    varied = ModelConfig.model_validate(data)
    return varied, baseline_of(varied)


def window_effects(
    baseline: Ensemble,
    scenario: Ensemble,
    metrics: Sequence[str],
    t0: int,
    windows: Sequence[tuple[int, int]],
    level: float = 0.95,
) -> list[dict[str, Any]]:
    """ผลต่าง scenario − baseline เฉลี่ยในแต่ละช่วงหลัง t₀ ต่อ metric: ค่าเฉลี่ยข้าม seed และ CI แบบ paired t

    ใช้ค่าเฉลี่ยของช่วงต่อ seed ก่อนแล้วจึงหา CI (หน่วยตัวอย่างคือ seed ไม่ใช่ไตรมาส ซึ่งสัมพันธ์กัน)
    ตัวแปรระดับที่เป็นบวกเสมอวัดเป็น % ที่เหลือเป็นผลต่างตรง
    (ตามหน่วยของ `STANDARD_METRICS` และ `OPEN_ECONOMY_METRICS`)
    ก่อน t₀ ต้องเหมือนกันทุกตัวเลข (ตรวจด้วย `compare`: raise CommonRandomNumbersError ถ้าไม่)"""
    n = baseline.n_seeds
    modes: dict[str, Mode] = {
        m: "percent"
        if ALL_METRICS.get(m, ("diff", ""))[0] == "percent" and baseline.metric(m).min() > 0
        else "diff"
        for m in metrics
    }
    compare(baseline, scenario, metrics, t0, modes)  # บังคับตรวจ CRN
    critical = float(stats.t.ppf(0.5 + level / 2, n - 1))
    rows = []
    for m in metrics:
        b, s = baseline.metric(m), scenario.metric(m)
        delta = 100.0 * (s / b - 1.0) if modes[m] == "percent" else s - b
        for lo, hi in windows:
            per_seed = np.nanmean(delta[:, t0 + lo : t0 + hi], axis=1)
            mean = float(per_seed.mean())
            half = critical * float(per_seed.std(ddof=1)) / np.sqrt(n)
            rows.append(
                {
                    "metric": m,
                    "window": f"Q{lo}–{hi - 1}",
                    "mode": modes[m],
                    "mean": mean,
                    "lower": mean - half,
                    "upper": mean + half,
                }
            )
    return rows


def classify(reference: Mapping[str, float], row: Mapping[str, float]) -> str:
    """เทียบ variant กับกรณีฐาน (ผลฐานต้องมีนัยสำคัญ: CI ไม่คร่อม 0)

    confirmed = เครื่องหมายเดียวกันและ CI ไม่คร่อม 0, weak = เครื่องหมายเดียวกันแต่ CI คร่อม 0,
    reversed = เครื่องหมายตรงข้ามและ CI ไม่คร่อม 0, unclear = เครื่องหมายตรงข้ามแต่ CI คร่อม 0"""
    same = np.sign(row["mean"]) == np.sign(reference["mean"])
    significant = row["lower"] > 0 or row["upper"] < 0
    if same:
        return "confirmed" if significant else "weak"
    return "reversed" if significant else "unclear"


def is_significant(row: Mapping[str, float]) -> bool:
    return bool(row["lower"] > 0 or row["upper"] < 0)


def _variant_file(directory: Path, scenario: str, variant: str) -> Path:
    safe = variant.replace("/", "_").replace("=", "-")
    return directory / "variants" / f"{scenario}__{safe}.json"


def run_variant(
    spec: RobustnessSpec,
    scenarios: Mapping[str, ModelConfig],
    variant: Variant,
    n_jobs: int,
) -> dict[str, dict[str, Any]]:
    """รัน variant หนึ่งตัวกับทุก scenario ที่เกี่ยวข้อง คืน {scenario: {status, rows, ...}}

    baseline arm รันครั้งเดียวต่อ variant (ทุก scenario ใช้ร่วมกัน) เศรษฐกิจเริ่มต้นไม่ได้ใน seed ใดก็ตาม
    (Plan.md §5.9) ได้ status = infeasible โดยไม่รัน exception ระหว่างรันไม่ถูกกลืน"""
    seeds = list(range(spec.seed_start, spec.seed_start + spec.n_seeds))
    t0s = {min(i.start for i in c.interventions) for c in scenarios.values()}
    if len(t0s) != 1:
        msg = f"scenario ต้องมี t₀ เดียวกันเพื่อใช้ baseline ร่วม ได้ {sorted(t0s)}"
        raise ValueError(msg)
    t0 = t0s.pop()
    periods = t0 + spec.horizon
    names = [n for n in scenarios if variant.applies_to(n) and is_selected(spec, n, variant.name)]
    built: dict[str, ModelConfig] = {}
    baseline_config: ModelConfig | None = None
    result: dict[str, dict[str, Any]] = {}
    pool = get_pool(n_jobs)
    for name in names:
        try:
            scenario_config, base_config = apply_variant(scenarios[name], variant, periods)
            # เริ่มต้นไม่ได้ → ValueError ตรวจทุก seed เพราะบางตัวเลือกขึ้นกับ seed (เช่น
            # households.saving_dispersion: α₁ ติดลบเฉพาะ seed ที่สุ่มได้ทักษะ/อัตราออมสุดขั้ว)
            for seed in seeds:
                pool.check_initial(base_config, seed)
                pool.check_initial(scenario_config, seed)
        except ValueError as error:
            result[name] = {"status": "infeasible", "message": str(error).splitlines()[0][:200]}
            continue
        built[name] = scenario_config
        baseline_config = baseline_config or base_config
    if not built or baseline_config is None:
        return result
    base = run_ensemble(baseline_config, seeds, n_jobs)
    unemployment = float(np.nanmean(base.metric("unemployment_rate")[:, t0:]))
    metrics = [m for m in spec.metrics if m in base.columns]
    for name, config in built.items():
        scen = run_ensemble(config, seeds, n_jobs)
        result[name] = {
            "status": "ok",
            "baseline_unemployment": unemployment,
            "collapsed": unemployment > spec.collapse_unemployment,
            "rows": window_effects(base, scen, metrics, t0, spec.windows),
        }
    return result


def run_robustness(
    spec: RobustnessSpec,
    directory: Path,
    n_jobs: int = -1,
    progress: Callable[[int, int, str], object] | None = None,
) -> pd.DataFrame:
    """ทุก variant × scenario → ตารางยาว (หนึ่งแถวต่อ variant, scenario, metric, window)

    บันทึกผลของแต่ละ (scenario, variant) ลง `directory/variants/` ทันทีและข้ามที่มีแล้ว (รันต่อหลังหยุดกลางคันได้)
    `progress(เสร็จแล้ว, ทั้งหมด, ชื่อ variant ที่กำลังรัน)` เรียกก่อนแต่ละ variant (ที่รันจริงหรือข้าม) และ
    เมื่อจบ (ชื่อว่าง)"""
    scenarios = {p.stem: load_config(p) for p in spec.scenarios}
    reference = next(iter(scenarios.values()))
    for name, config in scenarios.items():
        if baseline_of(config).model_dump() != baseline_of(reference).model_dump():
            msg = f"{name}: config ฐานต่างจาก scenario อื่นใน spec (ต้องใช้ฐานเดียวกัน)"
            raise ValueError(msg)
    variants = make_variants(spec, load_parameter_ranges(spec.parameters_from), reference)
    (directory / "variants").mkdir(parents=True, exist_ok=True)
    records = []
    todo = [
        (v, [n for n in scenarios if v.applies_to(n) and is_selected(spec, n, v.name)])
        for v in variants
    ]
    todo = [(v, wanted) for v, wanted in todo if wanted]
    for done, (variant, wanted) in enumerate(todo):
        if progress:
            progress(done, len(todo), variant.name)
        missing = [n for n in wanted if not _variant_file(directory, n, variant.name).exists()]
        if missing:
            fresh = run_variant(spec, {n: scenarios[n] for n in wanted}, variant, n_jobs)
            for name, payload in fresh.items():
                _variant_file(directory, name, variant.name).write_text(
                    json.dumps(payload, ensure_ascii=False)
                )
        for name in wanted:
            payload = json.loads(_variant_file(directory, name, variant.name).read_text())
            head = {
                "scenario": name,
                "variant": variant.name,
                "kind": variant.kind,
                "status": payload["status"],
                "collapsed": payload.get("collapsed", False),
                "baseline_unemployment": payload.get("baseline_unemployment", np.nan),
                "message": payload.get("message", ""),
            }
            for row in payload.get("rows", [{}]) if payload["status"] == "ok" else [{}]:
                records.append({**head, **row})
    if progress:
        progress(len(todo), len(todo), "")
    return pd.DataFrame(records)


def summarize(table: pd.DataFrame, min_confirmed_share: float) -> pd.DataFrame:
    """ต่อ (scenario, metric, window): ผลฐาน, จำนวน variant ต่อสถานะ และคำตัดสิน

    ตัดสินเฉพาะที่ผลฐานมีนัยสำคัญ variant ที่เศรษฐกิจล่ม (collapsed) หรือเริ่มต้นไม่ได้ไม่นับในตัวหาร
    (รายงานจำนวนแยก) คำตัดสิน: robust = ไม่มี variant ใดกลับทิศอย่างมีนัยสำคัญและ confirmed ≥ สัดส่วนที่กำหนด,
    fragile = ไม่เข้าเกณฑ์, not_tested = ผลฐานไม่มีนัยสำคัญ (ไม่มีทิศทางให้ตรวจ)"""
    ok = table[table["status"] == "ok"]
    out = []
    for (scenario, metric, window), group in ok.groupby(
        ["scenario", "metric", "window"], sort=False
    ):
        reference = group[group["variant"] == BASE_VARIANT]
        if reference.empty:
            continue
        ref = reference.iloc[0].to_dict()
        tested = group[(group["variant"] != BASE_VARIANT) & ~group["collapsed"]]
        counts = dict.fromkeys(STATUSES, 0)
        reversed_by: list[str] = []
        if is_significant(ref):
            for _, row in tested.iterrows():
                status = classify(ref, row.to_dict())
                counts[status] += 1
                if status == "reversed":
                    reversed_by.append(str(row["variant"]))
        n = int(sum(counts.values()))
        if not is_significant(ref):
            verdict = "not_tested"
        elif n and counts["reversed"] == 0 and counts["confirmed"] / n >= min_confirmed_share:
            verdict = "robust"
        else:
            verdict = "fragile"
        all_variants = table[(table["scenario"] == scenario) & (table["variant"] != BASE_VARIANT)]
        statuses = all_variants.drop_duplicates("variant")
        out.append(
            {
                "scenario": scenario,
                "metric": metric,
                "window": window,
                "reliability": metric_reliability(str(metric)).label,
                "base_mean": ref["mean"],
                "base_lower": ref["lower"],
                "base_upper": ref["upper"],
                "base_significant": is_significant(ref),
                **counts,
                "n_tested": n,
                "n_collapsed": int(statuses["collapsed"].sum()),
                "n_infeasible": int((statuses["status"] == "infeasible").sum()),
                "verdict": verdict,
                "reversed_by": ", ".join(reversed_by),
            }
        )
    return pd.DataFrame(out)


VERDICT_LABELS = {"robust": "robust", "fragile": "FRAGILE", "not_tested": "ไม่มีผลฐาน"}


def render_report(spec: RobustnessSpec, table: pd.DataFrame, summary: pd.DataFrame) -> str:
    """รายงาน Markdown: ออกแบบ, สถานะ variant, คำตัดสินต่อ metric, variant ที่กลับทิศ"""
    labels = {m: label for m, (_, label) in ALL_METRICS.items()}
    variants = table.drop_duplicates(["scenario", "variant"])
    lines = [
        f"# Robustness: {spec.name}",
        "",
        f"- {spec.n_seeds} seed ต่อ variant "
        f"(seed {spec.seed_start}–{spec.seed_start + spec.n_seeds - 1}) "
        f"baseline และ scenario ใช้ seed ชุดเดียวกัน รันถึง {spec.horizon} ไตรมาสหลัง t₀",
        f"- ช่อง parameter หดเข้าหาค่าฐาน {spec.range_scale} เท่าของช่องใน "
        f"`{spec.parameters_from.name}`; ชุดพร้อมกัน {spec.n_joint} ชุด (Latin hypercube)",
        f"- เกณฑ์ **robust**: ไม่มี variant กลับทิศอย่างมีนัยสำคัญ และ confirmed ≥ "
        f"{spec.min_confirmed_share:.0%} ของ variant ที่ใช้ตัดสิน (ค่าที่เลือกเอง ไม่มีแหล่งภายนอก)",
        f"- variant ที่เศรษฐกิจล่ม (u เฉลี่ยของ baseline > {spec.collapse_unemployment:.0%}) "
        "หรือเริ่มต้นไม่ได้ ไม่นับในการตัดสิน แต่รายงานแยก",
    ]
    for scenario, group in variants.groupby("scenario", sort=False):
        bad = group[(group["status"] == "infeasible") | group["collapsed"]]
        lines += ["", f"## {scenario}", ""]
        lines.append(
            f"variant {len(group)} แบบ: ใช้ตัดสินได้ {len(group) - len(bad)}, "
            f"ล่ม {int(group['collapsed'].sum())}, "
            f"เริ่มต้นไม่ได้ {int((group['status'] == 'infeasible').sum())}"
        )
        for _, row in bad.iterrows():
            reason = (
                row["message"]
                if row["status"] == "infeasible"
                else f"u เฉลี่ย {row['baseline_unemployment']:.1%}"
            )
            lines.append(f"  - {row['variant']}: {reason}")
        lines += [
            "",
            "| metric | ป้าย | ช่วง | ผลฐาน | confirmed | weak | unclear | reversed | คำตัดสิน |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in summary[summary["scenario"] == scenario].iterrows():
            lines.append(
                f"| {labels.get(r['metric'], r['metric'])} | {r['reliability']} | {r['window']} | "
                f"{r['base_mean']:+.4f}{'✱' if r['base_significant'] else ''} | "
                + (
                    f"{r['confirmed']} | {r['weak']} | {r['unclear']} | {r['reversed']} | "
                    if r["base_significant"]
                    else "- | - | - | - | "
                )
                + f"{VERDICT_LABELS[r['verdict']]} |"
            )
        flips = summary[(summary["scenario"] == scenario) & (summary["reversed"] > 0)]
        if not flips.empty:
            lines += ["", "**variant ที่กลับทิศอย่างมีนัยสำคัญ**", ""]
            for _, r in flips.iterrows():
                lines.append(
                    f"- {labels.get(r['metric'], r['metric'])} {r['window']}: {r['reversed_by']}"
                )
    return "\n".join(lines) + "\n"


def confirm_reversals(
    original: pd.DataFrame, confirmation: pd.DataFrame, reliable_only: bool = True
) -> pd.DataFrame:
    """เทียบ variant ที่กลับทิศในรันเดิมกับรันยืนยัน (seed ชุดใหม่ มากขึ้น)

    แต่ละแถวคือ (scenario, variant, metric, window) ที่รันเดิมจัดเป็น reversed: `confirmed_reversal` = กลับทิศ
    อย่างมีนัยสำคัญอีกครั้งเทียบกับกรณีฐานของรันยืนยัน (`classify` กับฐานใหม่) และ `new_status` คือสถานะใหม่
    ฐานของรันยืนยันต้องมีนัยสำคัญจึงตัดสินได้ ไม่งั้น `new_status` = `base_not_significant`"""
    keys = ["scenario", "metric", "window"]
    base_old = original[original["variant"] == BASE_VARIANT].set_index(keys)
    base_new = confirmation[confirmation["variant"] == BASE_VARIANT].set_index(keys)
    new = confirmation[confirmation["status"] == "ok"].set_index([*keys, "variant"])
    rows = []
    for _, row in original[original["status"] == "ok"].iterrows():
        key = (row["scenario"], row["metric"], row["window"])
        if row["variant"] == BASE_VARIANT or key not in base_old.index:
            continue
        old_base = base_old.loc[key].to_dict()
        if not is_significant(old_base) or classify(old_base, row.to_dict()) != "reversed":
            continue
        if reliable_only and metric_reliability(str(row["metric"])).level is Level.UNRELIABLE:
            continue
        entry = {
            "scenario": row["scenario"],
            "variant": row["variant"],
            "metric": row["metric"],
            "window": row["window"],
            "old_base": old_base["mean"],
            "old_mean": row["mean"],
        }
        new_key = (*key, row["variant"])
        if key not in base_new.index or new_key not in new.index:
            entry.update(new_status="not_rerun", confirmed_reversal=False)
        else:
            ref, now = base_new.loc[key].to_dict(), new.loc[new_key].to_dict()
            entry.update(
                new_base=ref["mean"],
                new_mean=now["mean"],
                new_lower=now["lower"],
                new_upper=now["upper"],
                new_status=classify(ref, now) if is_significant(ref) else "base_not_significant",
            )
            entry["confirmed_reversal"] = entry["new_status"] == "reversed"
        rows.append(entry)
    return pd.DataFrame(rows)


def scenario_spec_text(template: Path, scenario: Path, parameters_from: Path, name: str) -> str:
    """spec ของ robustness สำหรับ scenario เดียว สร้างจากไฟล์แม่แบบ (เช่น policy.toml)

    ใช้ variant และเกณฑ์ชุดเดียวกับแม่แบบ เปลี่ยนเฉพาะ scenario ที่รัน ที่อยู่ของช่อง parameter (path เต็ม)
    และชื่อ variant แบบ Taylor rule ที่แม่แบบจำกัดให้ใช้กับ tax_cut ใช้กับ scenario นี้ถ้ามันไม่แตะ
    `central_bank.*` (Taylor rule ไม่อ่าน `policy_rate_annual` จึงไม่มีผลต่อ intervention ของ CB)"""
    text = template.read_text()
    config = load_config(scenario)
    touches_cb = any(i.parameter.startswith("central_bank.") for i in config.interventions)
    only = "[]" if touches_cb else json.dumps([scenario.stem])
    text = re.sub(r"^name = .*$", f"name = {json.dumps(name)}", text, count=1, flags=re.M)
    text = re.sub(
        r"^scenarios = .*$", f"scenarios = [{json.dumps(str(scenario))}]", text, count=1, flags=re.M
    )
    text = re.sub(
        r"^parameters_from = .*$",
        f"parameters_from = {json.dumps(str(parameters_from))}",
        text,
        count=1,
        flags=re.M,
    )
    return re.sub(r"^only = \[.*\]$", f"only = {only}", text, flags=re.M)


def count_variants(spec: RobustnessSpec, reference: ModelConfig, scenario: str) -> int:
    """จำนวน variant ที่จะรันกับ scenario นี้ (รวมกรณีฐาน) เพื่อประมาณเวลาและความคืบหน้า"""
    variants = make_variants(spec, load_parameter_ranges(spec.parameters_from), reference)
    return sum(
        1 for v in variants if v.applies_to(scenario) and is_selected(spec, scenario, v.name)
    )
