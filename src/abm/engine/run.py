"""รันโมเดลบน Julia engine จาก Python (Plan.md §1.5 M4, M7)

Python เขียน job (config + seed: `abm.engine.export.write_job`) Julia สร้าง state เริ่มต้นและรันทั้ง run แล้ว
Python อ่านผลกลับเป็น `RunResult` (macro DataFrame + meta) ทำให้ `write_run`, `experiments/`, report และ
dashboard ใช้ต่อได้โดยไม่รู้รายละเอียดของ engine

หลาย run พร้อมกันใช้ worker Julia ค้างอยู่ (`abm.engine.pool`: M5) ไม่จ่าย start ซ้ำต่อ run
"""

import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from abm._typing import F64
from abm.config import ModelConfig
from abm.engine.bundle import read_bundle
from abm.engine.export import write_job
from abm.observers.recorder import RunResult, build_meta

RESULT_FORMAT = 1
ENV_JULIA = "ABM_JULIA"
ENV_PROJECT = "ABM_ENGINE_PROJECT"
WARMUP_SEED = 20261205  # seed ของ state ที่ใช้ warmup ตอน precompile (ค่าใดก็ได้ แต่ต้องคงที่)


class EngineError(RuntimeError):
    """Julia engine รันไม่สำเร็จ (ไม่มี julia, ตัวเลือกที่ยังไม่ port, SFC พัง ฯลฯ) ข้อความมาจาก Julia

    `kind`: unsupported (ชื่อกฎที่ Julia ไม่รู้จัก), sfc (invariant พัง), worker (process ตาย),
    error (อื่นๆ)"""

    def __init__(self, message: str, kind: str = "error") -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class EngineRun:
    """ผลของ 1 run บน Julia: `result` เหมือน `Model.run()` กับข้อมูลที่ analysis ต้องใช้จาก state ตอนจบ"""

    result: RunResult
    units_sold: F64  # ยอดขายของ firm ทุกราย ณ ไตรมาสสุดท้าย (`model.firms.units_sold`)
    is_capital_firm: NDArray[np.bool_]
    final_digest: (
        str  # SHA-256 ของ state ตอนจบ (golden regression: tests/engine/golden_python_core/)
    )
    # state ทั้งโมเดลตอนจบเมื่อขอ `dump_state` (ชื่อแบบ `firms.price`)
    state: dict[str, Any] | None = None


def engine_project() -> Path:
    """โฟลเดอร์ package Julia (`ABM_ENGINE_PROJECT` หรือ `src/julia/ABMEngine` ที่ root ของ repo)"""
    override = os.environ.get(ENV_PROJECT)
    project = (
        Path(override) if override else Path(__file__).resolve().parents[3] / "src/julia/ABMEngine"
    )
    if not (project / "Project.toml").is_file():
        msg = f"ไม่พบ Julia engine ที่ {project} (ตั้ง {ENV_PROJECT} ถ้าอยู่ที่อื่น)"
        raise EngineError(msg)
    return project


def find_julia() -> str:
    """คำสั่ง `julia` (`ABM_JULIA` หรือที่หาเจอใน PATH)"""
    julia = os.environ.get(ENV_JULIA) or shutil.which("julia")
    if julia is None:
        msg = f"ไม่พบ julia ใน PATH (ติดตั้ง Julia หรือตั้ง {ENV_JULIA}) engine=julia ใช้ไม่ได้"
        raise EngineError(msg)
    return julia


# state ที่ใช้ warmup: (ชื่อไฟล์, config ฐานใต้ configs/, section ที่เปิดเพิ่ม)
# ไฟล์แรกคือเส้นทางหลัก (calibrated.toml)
# ไฟล์ที่สองเปิดตัวเลือกที่ปิดไว้ทั้งสามพร้อมกัน (RoW, สินเชื่อครัวเรือน, คัดสินเชื่อด้วย PD: Plan.md §1.5 M6) เพื่อ
# precompile ฟังก์ชันของตัวเลือกเหล่านั้นด้วย ไม่ต้องจ่าย JIT ตอน run แรกที่ใช้ตัวเลือก
WARMUP_STATES: tuple[tuple[str, str, dict[str, dict[str, object]]], ...] = (
    ("state.bundle", "calibrated.toml", {}),
    (
        "options.bundle",
        "variants/calibrated_credit_pd.toml",
        {
            "open_economy": {"enabled": True, "foreign_inflation_annual": 0.034},
            "household_credit": {"enabled": True},
        },
    ),
)


def ensure_warmup(project: Path | None = None) -> Path | None:
    """สร้าง/อัปเดต `warmup/*.bundle` ใน package Julia (state จริงของ config ใน `WARMUP_STATES`)

    Julia ใช้ไฟล์เหล่านี้รัน economy สั้นๆ ตอน precompile เพื่อเก็บโค้ดที่คอมไพล์แล้วไว้ใน cache (ไม่ต้องจ่าย JIT
    ≈ 18 วินาทีทุก process) ไฟล์เปลี่ยนเฉพาะเมื่อ bytes ต่างจากเดิม (schema ของ config หรือ state เปลี่ยน)
    Julia จึง precompile ใหม่เฉพาะตอนนั้น คืน path ของไฟล์แรก (None ถ้าไม่มี config ฐานให้สร้าง: เช่นติดตั้งแบบ
    package โดยไม่มี repo ซึ่งแค่ช้าลงตอนเริ่ม ไม่ผิด)"""
    from abm.config import load_config

    project = project or engine_project()
    configs = Path(__file__).resolve().parents[3] / "configs"
    if not (configs / WARMUP_STATES[0][1]).is_file():
        return None
    (project / "warmup").mkdir(exist_ok=True)
    first: Path | None = None
    for name, base, enable in WARMUP_STATES:
        values = load_config(configs / base).model_dump()
        for section, update in enable.items():
            values[section] = {**values[section], **update}
        target = project / "warmup" / name
        first = first or target
        with tempfile.TemporaryDirectory(prefix="abm-warmup-") as tmp:
            fresh = Path(tmp) / name
            write_job(fresh, ModelConfig.model_validate(values), WARMUP_SEED)
            if not target.is_file() or target.read_bytes() != fresh.read_bytes():
                shutil.copyfile(fresh, target)
    return first


def _state_of(header: dict[str, Any], arrays: dict[str, Any]) -> dict[str, Any]:
    """state ที่ Julia แนบมา: array ตามชื่อ, ค่าเดี่ยวตัวเลข/บูลเป็นค่าเดียว, ข้อความ/None จาก header"""
    scalars = set(header["state_scalars"])
    state: dict[str, Any] = {}
    for key, value in arrays.items():
        if not key.startswith("state."):
            continue
        name = key[len("state.") :]
        state[name] = value[0].item() if name in scalars else value
    state.update(header["state_text"])
    return state


def read_run(path: Path, config: ModelConfig, seed: int, wall: float) -> EngineRun:
    """อ่าน bundle ผลลัพธ์ของ run หนึ่ง (`wall` = เวลารวมของงานนี้รวมการส่งไฟล์และ IO)"""
    header, arrays = read_bundle(path)
    if header.get("format") != RESULT_FORMAT or header.get("kind") != "run":
        msg = (
            f"ผลลัพธ์จาก Julia รูปแบบไม่ตรง (format={header.get('format')}, kind={header.get('kind')})"
        )
        raise EngineError(msg)
    if header["seed"] != seed:
        msg = f"ผลลัพธ์เป็นของ seed {header['seed']} ไม่ใช่ {seed}"
        raise EngineError(msg)
    macro = pd.DataFrame(arrays["macro"], columns=header["columns"], dtype=np.float64)
    macro.index.name = "t"
    meta = build_meta(config, seed, float(header["elapsed_seconds"]))
    meta["engine"] = "julia"
    meta["julia"] = header["julia_version"]
    meta["engine_wall_seconds"] = round(wall, 3)  # ตั้งแต่ส่งงานถึง worker จนได้ผล รวมอ่าน/เขียนไฟล์
    return EngineRun(
        result=RunResult(macro=macro, meta=meta),
        units_sold=arrays["final.firms.units_sold"],
        is_capital_firm=arrays["final.firms.is_capital_firm"],
        final_digest=header["final_digest"],
        state=_state_of(header, arrays) if "state_scalars" in header else None,
    )


def run_julia_many(
    config: ModelConfig, seeds: Sequence[int], n_jobs: int = -1, dump_state: bool = False
) -> list[EngineRun]:
    """รัน `config` ด้วยทุก seed บน worker Julia ขนานกัน (ผลเรียงตาม `seeds` ไม่ขึ้นกับ `n_jobs`)

    state เริ่มต้นของแต่ละ seed สร้างที่ Julia (`init/simple.jl`) run ใดพัง (SFC ไม่ผ่าน ฯลฯ) raise
    `EngineError` พร้อมข้อความจาก Julia เศรษฐกิจเริ่มต้นไม่ได้ raise `ValueError`"""
    from abm.engine.pool import get_pool

    seeds = [int(s) for s in seeds]
    if not seeds:
        msg = "ต้องมี seed อย่างน้อย 1 ตัว"
        raise ValueError(msg)
    outcomes = get_pool(n_jobs).run([(config, seed) for seed in seeds], dump_state=dump_state)
    return [outcome.unwrap() for outcome in outcomes]


def run_julia(config: ModelConfig, seed: int) -> RunResult:
    """รัน 1 run บน Julia engine (macro + meta)"""
    return run_julia_many(config, [seed], n_jobs=1)[0].result


def run_julia_state(config: ModelConfig, seed: int) -> EngineRun:
    """รัน 1 run แล้วเก็บ state ทั้งโมเดลตอนจบด้วย (`EngineRun.state`: ชื่อเหมือน `firms.price`,
    `ledger.stocks.hh_deposit`)"""
    return run_julia_many(config, [seed], n_jobs=1, dump_state=True)[0]
