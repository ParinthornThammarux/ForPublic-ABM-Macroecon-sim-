"""ส่งออก config ให้ Julia engine และเขียน job bundle (Plan.md §1.5 M2, M7)

- **config:** ทุก parameter (รวมค่าที่ derive เป็นรายไตรมาสแล้วใน `@property` ของ `config.py`) ส่งพร้อม
  schema ของชนิดข้อมูล Julia จึงสร้าง `NamedTuple` จาก schema ได้เอง ไม่มีชื่อหรือค่า parameter พิมพ์ซ้ำ
  ในโค้ด Julia (golden rule ข้อ 6) และ parameter ใหม่ใน `config.py` โผล่ฝั่ง Julia ทันที
- **job:** config + seed + interventions เท่านั้น Julia สร้าง state เริ่มต้นเอง
  (`src/julia/ABMEngine/src/init/simple.jl`)
  ตั้งแต่ M7 Python ไม่มีโมเดลของตัวเองแล้ว จึงไม่ dump state ไป Julia อีก
"""

from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import numpy as np
from pydantic import BaseModel

from abm.accounting.flows import (
    FLOW_LABELS,
    FLOW_ROUTES,
    SECTOR_LABELS,
    FlowType,
    RevaluationType,
    Sector,
)
from abm.config import ModelConfig
from abm.engine.bundle import write_bundle
from abm.policy.interventions import active_interventions, effective_parameters

FORMAT_VERSION = 1

# ---------------------------------------------------------------------------
# contract ของ accounting (flow, route, revaluation)
# ---------------------------------------------------------------------------


def render_contract() -> str:
    """contract ที่ Julia อ่าน (`parse_contract`): sector, flow พร้อม route, revaluation"""
    lines = []
    for sector in Sector:
        lines.append(f"sector|{int(sector)}|{sector.name}|{SECTOR_LABELS[sector]}")
    for flow in FlowType:
        routes = ",".join(f"{int(p)}>{int(q)}" for p, q in sorted(FLOW_ROUTES[flow]))
        lines.append(f"flow|{int(flow)}|{flow.name}|{FLOW_LABELS[flow]}|{routes}")
    for kind in RevaluationType:
        lines.append(f"reval|{int(kind)}|{kind.name}|{int(kind.is_financial)}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# ค่าเดี่ยวและชนิดข้อมูล
# ---------------------------------------------------------------------------

# tag ของค่าเดี่ยว: f8 = float64, i8 = int64, b1 = bool, str = string, none = ไม่มีค่า
# schema ของ config ใช้ tag เดียวกัน (ต่อท้าย "?" = เป็น None ได้)
_ANNOTATION_TAGS: dict[Any, str] = {float: "f8", int: "i8", bool: "b1", str: "str"}

Scalar = tuple[str, Any]  # (tag, ค่าที่แปลงตาม tag แล้ว)


def annotation_tag(annotation: object, where: str) -> str:
    """tag ของชนิดใน annotation (`float`, `int`, `bool`, `str` และ `X | None`); ชนิดอื่นเป็น error"""
    if annotation in _ANNOTATION_TAGS:
        return _ANNOTATION_TAGS[annotation]
    args = get_args(annotation)
    if get_origin(annotation) is not None and type(None) in args and len(args) == 2:
        inner = next(a for a in args if a is not type(None))
        if inner in _ANNOTATION_TAGS:
            return _ANNOTATION_TAGS[inner] + "?"
    msg = f"{where}: ชนิด {annotation!r} ส่งออกให้ Julia ไม่ได้ (รองรับ float, int, bool, str, X | None)"
    raise TypeError(msg)


def coerce(value: object, tag: str, where: str) -> Scalar:
    """แปลงค่าให้ตรง tag โดยไม่ปัดเศษหรือเดา (ค่าที่ไม่ตรงชนิดเป็น error ไม่ใช่การแปลงเงียบ)"""
    if tag.endswith("?"):
        return ("none", None) if value is None else coerce(value, tag[:-1], where)
    if tag == "f8" and isinstance(value, int | float | np.integer | np.floating):
        if not isinstance(value, bool):
            return ("f8", float(value))
    elif tag == "i8" and isinstance(value, int | np.integer) and not isinstance(value, bool):
        return ("i8", int(value))
    elif tag == "b1" and isinstance(value, bool | np.bool_):
        return ("b1", bool(value))
    elif tag == "str" and isinstance(value, str):
        return ("str", value)
    msg = f"{where}: ค่า {value!r} ({type(value).__name__}) ไม่ตรงชนิด {tag}"
    raise TypeError(msg)


def infer(value: object, where: str) -> Scalar:
    """ค่าเดี่ยวที่ไม่มี annotation บอกชนิด: ใช้ชนิดจริงของค่า"""
    if value is None:
        return ("none", None)
    for kind, tag in (
        (bool | np.bool_, "b1"),
        (int | np.integer, "i8"),
        (float | np.floating, "f8"),
        (str, "str"),
    ):
        if isinstance(value, kind):
            return coerce(value, tag, where)
    msg = f"{where}: ส่งออกค่าชนิด {type(value).__name__} ไม่ได้"
    raise TypeError(msg)


def _json_scalar(scalar: Scalar) -> object:
    """ค่าใน header: float ที่ไม่จำกัด (inf, nan) JSON เขียนไม่ได้ จึงห่อเป็น {"$f": "inf" | "-inf" | "nan"}"""
    tag, value = scalar
    if tag == "f8" and not np.isfinite(value):
        return {"$f": "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")}
    return value


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def _sections(config: ModelConfig) -> dict[str, Any]:
    """section ของ config ตามลำดับที่ประกาศ (ทุก field ยกเว้น `interventions`)"""
    result = {}
    for name in type(config).model_fields:
        if name == "interventions":
            continue
        result[name] = getattr(config, name)
    return result


def _section_entries(section: BaseModel, where: str) -> dict[str, tuple[str, Scalar]]:
    """(tag, ค่า) ของทุก field แล้วตามด้วยค่าที่ derive ด้วย `@property` (เช่น `loan_spread` รายไตรมาส)"""
    cls = type(section)
    entries: dict[str, tuple[str, Scalar]] = {}
    for name, info in cls.model_fields.items():
        tag = annotation_tag(info.annotation, f"{where}.{name}")
        entries[name] = (tag, coerce(getattr(section, name), tag, f"{where}.{name}"))
    for name, attribute in vars(cls).items():
        if isinstance(attribute, property):
            hints = get_type_hints(attribute.fget)
            if "return" not in hints:
                msg = f"{where}.{name}: property ต้องมี return annotation (ใช้สร้าง schema ของ Julia)"
                raise TypeError(msg)
            tag = annotation_tag(hints["return"], f"{where}.{name}")
            entries[name] = (tag, coerce(getattr(section, name), tag, f"{where}.{name}"))
    return entries


def config_schema(config: ModelConfig) -> dict[str, dict[str, str]]:
    """schema ของ config: section → field → tag (ชนิดไม่ขึ้นกับค่า จึงเหมือนกันทุก config)"""
    return {
        name: {key: tag for key, (tag, _) in _section_entries(section, name).items()}
        for name, section in _sections(config).items()
    }


def config_scalars(config: ModelConfig) -> dict[str, dict[str, Scalar]]:
    """ค่าของทุก parameter แยกตาม section"""
    return {
        name: {key: value for key, (_, value) in _section_entries(section, name).items()}
        for name, section in _sections(config).items()
    }


def _intervention_entries(config: ModelConfig) -> list[dict[str, object]]:
    return [
        {"parameter": item.parameter, "start": item.start, "end": item.end, "value": item.value}
        for item in config.interventions
    ]


def export_config(config: ModelConfig) -> dict[str, object]:
    """config ที่ resolve แล้ว (extends + default ของ pydantic) เป็น dict พร้อมเขียนเป็น JSON"""
    return {
        "schema": config_schema(config),
        "values": {
            name: {key: _json_scalar(scalar) for key, scalar in values.items()}
            for name, values in config_scalars(config).items()
        },
        "interventions": _intervention_entries(config),
    }


# ---------------------------------------------------------------------------
# metric ที่เทียบแบบประมาณ
# ---------------------------------------------------------------------------

# metric ที่คำนวณผ่าน log/pow ของ numpy ซึ่งใช้ SIMD (SVML/AVX-512) ตามรุ่น CPU: ผลต่างจาก libm ได้ 1 ulp
# (วัดบนเครื่องนี้: log ต่างกับ Julia 0.23%, exp 4.7%, pow 2.7%) ผลของ numpy เองก็ไม่ตรงกันข้ามรุ่น CPU จึง
# เทียบแบบ bit ต่อ bit ไม่ได้: golden macro ของ Python core เทียบที่ rtol 1e-9
# และ Julia ปัดเป็น 10 หลักนัยสำคัญใน digest
APPROXIMATE_METRICS = frozenset({"firm_growth_kurtosis"})


# ---------------------------------------------------------------------------
# เขียนไฟล์
# ---------------------------------------------------------------------------


def _config_table(base: ModelConfig) -> list[dict[str, object]]:
    """config ที่ใช้จริงของทุกชุด intervention ที่ active ตลอด timeline (ชุดที่เปลี่ยนที่ start/end)

    step 1 ฝั่ง Julia เปลี่ยน config ตามเวลาด้วยการเลือกจากตารางนี้ (ค่าที่ derive เช่น รายไตรมาสอยู่ใน
    `@property` ของ `config.py` จึงต้องคำนวณฝั่ง Python: golden rule ข้อ 6) ตารางไม่ถูกนับใน digest เพราะ
    คำนวณได้จาก `base_config` กับ interventions ซึ่งอยู่ใน dump อยู่แล้ว
    """
    boundaries = {0}
    for item in base.interventions:
        boundaries.add(item.start)
        if item.end is not None:
            boundaries.add(item.end)
    seen: dict[tuple[int, ...], dict[str, object]] = {}
    for period in sorted(boundaries):
        active = active_interventions(base.interventions, period)
        if active not in seen:
            seen[active] = export_config(effective_parameters(base, active))["values"]
    return [{"active": list(active), "values": values} for active, values in seen.items()]


def job_header(config: ModelConfig, seed: int, dump_state: bool = False) -> dict[str, object]:
    """header ของ job (M7): config และ seed เท่านั้น Julia สร้าง state เริ่มต้นเอง (`init/simple.jl`)"""
    return {
        "format": FORMAT_VERSION,
        "kind": "job",
        "seed": int(seed),
        "dump_state": bool(dump_state),
        "contract": render_contract(),
        "schema": config_schema(config),
        "config": export_config(config)["values"],
        "base_config": export_config(config)["values"],
        "config_table": _config_table(config),
        "interventions": _intervention_entries(config),
    }


def write_job(path: Path, config: ModelConfig, seed: int, dump_state: bool = False) -> None:
    """เขียน job ของ run หนึ่ง (config + seed ไม่มี state: Julia สร้าง state เริ่มต้นเอง)

    `dump_state` = ให้ Julia แนบ state ทั้งโมเดล ณ ไตรมาสสุดท้ายในผลลัพธ์
    (test และ analysis ที่ดูภายในโมเดล)"""
    write_bundle(path, job_header(config, seed, dump_state), {})
