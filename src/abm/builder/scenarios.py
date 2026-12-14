"""สร้าง scenario จากรายการ parameter ใน schema โดยไม่แก้ TOML เอง (Plan.md §7.8)

draft ถูกตรวจด้วย `ModelConfig` จริงก่อนบันทึก (ขอบเขต, validator ข้าม field, intervention ใช้ได้) และบันทึก
เป็นไฟล์ที่ `abm experiment` อ่านได้เหมือน scenario ที่เขียนมือ ไม่เขียนทับไฟล์เดิม
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.fields import FieldInfo

from abm.config import (
    FISCAL_RULES,
    MONETARY_RULES,
    RESOLUTION_RULES,
    WAGE_RULES,
    ModelConfig,
    load_config,
)
from abm.policy.interventions import FROZEN_PARAMETERS, MUTABLE_SECTIONS
from abm.reporting.glossary import parameter_label
from abm.reporting.reliability import intervention_notes

SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SECTION_ORDER = (
    "firms",
    "households",
    "government",
    "banks",
    "central_bank",
    "open_economy",
    "household_credit",
)
CHOICES: dict[str, tuple[str, ...]] = {
    "firms.wage_rule": tuple(WAGE_RULES),
    "government.fiscal_rule": tuple(FISCAL_RULES),
    "central_bank.rule": tuple(MONETARY_RULES),
    "banks.resolution": tuple(RESOLUTION_RULES),
}
Value = bool | int | float | str


@dataclass(frozen=True)
class ParameterInfo:
    """parameter หนึ่งตัวที่ intervention แก้ได้ พร้อมข้อมูลจาก schema สำหรับแสดงในหน้าตั้งค่า"""

    path: str  # section.field
    kind: Literal["float", "int", "bool", "choice", "text"]
    unit: str
    source: str
    current: Value  # ค่าใน config ฐาน
    default: Value  # ค่า default ของ schema
    lower: float | None = None
    lower_strict: bool = False
    upper: float | None = None
    upper_strict: bool = False
    choices: tuple[str, ...] | None = None

    @property
    def bounds_text(self) -> str:
        if self.lower is None and self.upper is None:
            return ""
        low = "−∞" if self.lower is None else f"{self.lower:g}"
        high = "∞" if self.upper is None else f"{self.upper:g}"
        left = "(" if self.lower_strict or self.lower is None else "["
        right = ")" if self.upper_strict or self.upper is None else "]"
        return f"{left}{low}, {high}{right}"


def _bounds(field: FieldInfo) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in field.metadata:
        for attr, key, strict in (
            ("gt", "lower", True),
            ("ge", "lower", False),
            ("lt", "upper", True),
            ("le", "upper", False),
        ):
            value = getattr(item, attr, None)
            if value is not None:
                result[key] = float(value)
                result[f"{key}_strict"] = strict
    return result


def parameter_catalog(config: ModelConfig) -> list[ParameterInfo]:
    """parameter ที่ intervention แก้กลาง run ได้ (section ใน `MUTABLE_SECTIONS` ไม่รวม
    `FROZEN_PARAMETERS`) เรียงตาม section ข้าม field ที่ค่าปัจจุบันเป็น None (ไม่มีชนิดตัวเลขให้ตั้ง)
    section `open_economy` จะมีเมื่อ config เปิด RoW และ `household_credit` เมื่อเปิดสินเชื่อครัวเรือนเท่านั้น"""
    catalog = []
    for section in SECTION_ORDER:
        if section not in MUTABLE_SECTIONS:
            continue
        if section == "open_economy" and not config.open_economy.enabled:
            continue  # เศรษฐกิจปิด: parameter ของ RoW ไม่มีผล จึงไม่เสนอให้แก้
        if section == "household_credit" and not config.household_credit.enabled:
            continue  # ไม่มีสินเชื่อครัวเรือน: parameter ไม่มีผล
        instance = getattr(config, section)
        for name, field in type(instance).model_fields.items():
            current = getattr(instance, name)
            if current is None:
                continue
            path = f"{section}.{name}"
            if path in FROZEN_PARAMETERS:
                continue
            extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
            if isinstance(current, bool):
                kind = "bool"
            elif isinstance(current, int):
                kind = "int"
            elif isinstance(current, float):
                kind = "float"
            elif isinstance(current, str):
                kind = "choice" if path in CHOICES else "text"
            else:
                continue
            catalog.append(
                ParameterInfo(
                    path=path,
                    kind=kind,
                    unit=str(extra.get("unit", "")),
                    source=str(extra.get("source", "")),
                    current=current,
                    default=field.default,
                    choices=CHOICES.get(path),
                    **_bounds(field),
                )
            )
    return catalog


class InterventionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter: str
    value: Value
    start: int = Field(ge=0)
    end: int | None = None


class PopulationDraft(BaseModel):
    """ขนาด agent ที่ต่างจาก config ฐาน (ไม่ระบุ = ใช้ค่าของฐาน)"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_households: int | None = Field(None, gt=0)
    n_cfirms: int | None = Field(None, gt=0)
    n_kfirms: int | None = Field(None, ge=0)  # 0 = ไม่มี capital sector
    n_banks: int | None = Field(None, gt=0)

    def changes(self) -> dict[str, int]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


POPULATION_PRESETS: dict[str, dict[str, int]] = {
    "Full (as in the base)": {},
    "Half (1,500 / 50 / 10 / 5): the size used for calibration": {
        "n_households": 1500,
        "n_cfirms": 50,
        "n_kfirms": 10,
        "n_banks": 5,
    },
}


class ScenarioDraft(BaseModel):
    """สิ่งที่ผู้ใช้กรอกในหน้าสร้าง scenario"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = ""
    base: Literal["calibrated", "baseline"] = "calibrated"
    horizon: int = Field(100, ge=1)  # ไตรมาสหลัง t₀ ที่รัน
    population: PopulationDraft | None = None
    interventions: list[InterventionDraft] = Field(min_length=1)

    @property
    def t0(self) -> int:
        return min(i.start for i in self.interventions)

    @property
    def periods(self) -> int:
        return self.t0 + self.horizon


def build_config(draft: ScenarioDraft, configs_dir: Path) -> ModelConfig:
    """config ของ scenario = ฐาน + intervention + ความยาว t₀ + horizon (ตรวจด้วย `ModelConfig`)

    Raises:
        ValueError: (รวม pydantic.ValidationError) draft ใช้ไม่ได้
    """
    base = load_config(configs_dir / f"{draft.base}.toml")
    data = base.model_dump()
    data["simulation"]["periods"] = draft.periods
    if draft.population is not None:
        data["population"].update(draft.population.changes())
    data["interventions"] = [
        {"parameter": i.parameter, "start": i.start, "end": i.end, "value": i.value}
        for i in draft.interventions
    ]
    config = ModelConfig.model_validate(data)
    burn_in = config.simulation.burn_in
    for item in draft.interventions:
        if item.start < burn_in:
            msg = (
                f"{item.parameter}: starts at quarter {item.start}, before burn-in ends "
                f"({burn_in}). "
                "The economy has not settled, so differences from baseline cannot be interpreted"
            )
            raise ValueError(msg)
        if item.start >= draft.periods:
            msg = (
                f"{item.parameter}: starts at quarter {item.start}, "
                f"beyond the run length ({draft.periods})"
            )
            raise ValueError(msg)
    return config


def _clean(message: str) -> str:
    """ตัดลิงก์เอกสารของ pydantic ท้ายข้อความ"""
    return re.sub(r"\n\s*For further information.*", "", message)


def validate_draft(draft: ScenarioDraft, configs_dir: Path) -> list[str]:
    """ข้อผิดพลาดที่ทำให้บันทึกหรือรันไม่ได้ (ว่าง = ใช้ได้) ไม่ raise"""
    errors = []
    if not SLUG.fullmatch(draft.name):
        errors.append(
            "The name must use a–z, 0–9, _ or - (start with a letter or digit, at most 64 "
            "characters)"
        )
    elif (configs_dir / "scenarios" / f"{draft.name}.toml").exists():
        errors.append(
            f"A scenario named {draft.name!r} already exists (use another name: the old file is "
            "never overwritten)"
        )
    for item in draft.interventions:
        if item.end is not None and item.end <= item.start:
            errors.append(
                f"{item.parameter}: the end quarter ({item.end}) must be after the start "
                f"({item.start})"
            )
    if errors:
        return errors
    try:
        build_config(draft, configs_dir)
    except ValidationError as error:
        for problem in error.errors():
            where = ".".join(str(p) for p in problem["loc"])
            errors.append(_clean(f"{where}: {problem['msg']}" if where else problem["msg"]))
    except ValueError as error:
        errors.append(_clean(str(error)))
    return errors


def check_feasible(draft: ScenarioDraft, configs_dir: Path, seed: int = 1) -> str | None:
    """None ถ้าเศรษฐกิจเริ่มต้นได้ (ทั้งของ scenario และ baseline) ไม่งั้นคืนเหตุผล

    ตรวจแค่ initialization (Plan.md §5.9: steady state ต้องมี markup เป็นบวก) ไม่รัน simulation"""
    from abm.engine.pool import get_pool
    from abm.experiments.runner import baseline_of

    config = build_config(draft, configs_dir)
    pool = get_pool(1)
    try:
        pool.check_initial(baseline_of(config), seed)
        pool.check_initial(config, seed)
    except ValueError as error:
        return _clean(str(error)).splitlines()[0]
    return None


def scenario_warnings(draft: ScenarioDraft, configs_dir: Path) -> list[str]:
    """คำเตือน (ไม่ขวางการรัน): ค่าใหม่เท่าค่าเดิม (ผลต่างจาก baseline = 0) และป้ายความน่าเชื่อถือ"""
    base = load_config(configs_dir / f"{draft.base}.toml")
    notes = []
    for item in draft.interventions:
        section, _, name = item.parameter.partition(".")
        if getattr(getattr(base, section, None), name, object()) == item.value:
            notes.append(
                f"{parameter_label(item.parameter)}: the new value ({item.value}) "
                "equals the current value in the simulation base, "
                "so this scenario will not differ from the no-policy case (baseline)"
            )
    if draft.population is not None:
        changed = {
            k: v for k, v in draft.population.changes().items() if getattr(base.population, k) != v
        }
        if changed:
            notes.append(
                "Agent counts differ from the base ("
                + ", ".join(f"{k} = {v}" for k, v in changed.items())
                + "): "
                "calibrated.toml is set at 3,000 / 100 / 20 / 10 and checked at half size. "
                "Other sizes may change the dynamics and the variance across seeds; compare "
                "only with a baseline of the same size"
            )
    return notes + intervention_notes((i.parameter, i.value) for i in draft.interventions)


def _toml_value(value: Value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def render_toml(draft: ScenarioDraft) -> str:
    """ไฟล์ scenario: `extends` ฐาน, ความยาว run และ [[interventions]]"""
    lines = [f"# Scenario: {draft.name} (สร้างจาก dashboard: Plan.md §7.8)"]
    for line in draft.description.splitlines():
        lines.append(f"# {line}".rstrip())
    lines += [
        f'extends = "../{draft.base}.toml"',
        "",
        "[simulation]",
        f"periods = {draft.periods}    # t₀ ({draft.t0}) + {draft.horizon} ไตรมาส",
    ]
    if draft.population is not None and draft.population.changes():
        lines += ["", "[population]"]
        lines += [f"{key} = {value}" for key, value in draft.population.changes().items()]
    for item in draft.interventions:
        lines += [
            "",
            "[[interventions]]",
            f"parameter = {json.dumps(item.parameter)}",
            f"start = {item.start}",
        ]
        if item.end is not None:
            lines.append(f"end = {item.end}")
        lines.append(f"value = {_toml_value(item.value)}")
    return "\n".join(lines) + "\n"


def save_scenario(draft: ScenarioDraft, configs_dir: Path) -> Path:
    """บันทึก `configs/scenarios/<ชื่อ>.toml` หลังตรวจแล้วโหลดกลับมาเทียบกับที่ตรวจ

    Raises:
        ValueError: draft ใช้ไม่ได้ (ข้อความรวมทุกข้อผิดพลาด)
    """
    errors = validate_draft(draft, configs_dir)
    if errors:
        raise ValueError("; ".join(errors))
    infeasible = check_feasible(draft, configs_dir)
    if infeasible:
        msg = f"The economy cannot be initialized with these settings: {infeasible}"
        raise ValueError(msg)
    directory = configs_dir / "scenarios"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{draft.name}.toml"
    with path.open("x", encoding="utf-8") as file:  # "x": ไม่เขียนทับ
        file.write(render_toml(draft))
    if load_config(path) != build_config(draft, configs_dir):
        path.unlink()
        msg = "ไฟล์ที่บันทึกโหลดกลับมาไม่ตรงกับ draft (บั๊กของ render_toml)"
        raise RuntimeError(msg)
    return path


def list_scenarios(configs_dir: Path) -> list[Path]:
    """scenario ใน `configs/scenarios/` ที่โหลดได้และมี intervention (รันด้วย `abm experiment` ได้)"""
    found = []
    for path in sorted((configs_dir / "scenarios").glob("*.toml")):
        try:
            if load_config(path).interventions:
                found.append(path)
        except ValueError, OSError:
            continue
    return found


@lru_cache(maxsize=1)
def metric_names() -> tuple[str, ...]:
    """ชื่อ metric ทั้งหมดที่โมเดลบันทึก (ได้จาก run เล็กหนึ่งครั้ง จึงตรงกับคอลัมน์ของ ensemble เสมอ)"""
    from abm.engine.run import run_julia

    config = ModelConfig.model_validate(
        {
            "simulation": {"periods": 3, "burn_in": 1},
            "population": {"n_households": 100, "n_cfirms": 6, "n_kfirms": 2, "n_banks": 2},
        }
    )
    return tuple(run_julia(config, 1).macro.columns)
