"""สะพาน Python → Julia (`abm.engine`): bundle, schema ของ config, job (Plan.md §1.5 M2, M7)

ฝั่ง Julia อ่านไฟล์เดียวกัน (`src/julia/ABMEngine/test/runtests.jl`) ไฟล์นี้ตรวจฝั่ง Python ล้วน
จึงรันได้โดยไม่ต้องมี julia
"""

import json
from pathlib import Path

import numpy as np
import pytest

from abm.config import ModelConfig, load_config
from abm.engine.bundle import dtype_tag, read_bundle, write_bundle
from abm.engine.export import (
    coerce,
    config_schema,
    export_config,
    infer,
    job_header,
    write_job,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


def test_bundle_round_trip_is_bit_exact(tmp_path: Path) -> None:
    arrays = {
        "float": np.array([-0.0, np.nan, np.inf, -np.inf, 5e-324, 1.7976931348623157e308]),
        "int": np.array([-(2**62), -2, 0, 7, 2**62], dtype=np.int64),
        "bool": np.array([True, False, True]),
        "matrix": np.arange(6.0).reshape(2, 3),
        "empty": np.zeros(0),
    }
    path = tmp_path / "x.bundle"
    write_bundle(path, {"note": "ทดสอบ", "n": 3}, arrays)
    header, back = read_bundle(path)
    assert header == {"note": "ทดสอบ", "n": 3}
    assert set(back) == set(arrays)
    for name, array in arrays.items():
        assert back[name].shape == array.shape
        assert back[name].dtype == array.dtype
        assert back[name].tobytes() == array.tobytes()  # รวมเครื่องหมายของศูนย์และ bit ของ NaN


def test_bundle_rejects_unsupported_dtypes_and_reserved_header_key(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="float32"):
        write_bundle(tmp_path / "a", {}, {"x": np.zeros(2, dtype=np.float32)})
    with pytest.raises(TypeError, match="int32"):
        dtype_tag(np.zeros(2, dtype=np.int32))
    with pytest.raises(ValueError, match="arrays"):
        write_bundle(tmp_path / "b", {"arrays": 1}, {})
    (tmp_path / "c").write_bytes(b"not a bundle at all")
    with pytest.raises(ValueError, match="magic"):
        read_bundle(tmp_path / "c")


# ---------------------------------------------------------------------------
# ค่าเดี่ยว
# ---------------------------------------------------------------------------


def test_coerce_is_strict_about_types() -> None:
    assert coerce(3, "f8", "x") == ("f8", 3.0)
    assert coerce(np.float64(0.5), "f8", "x") == ("f8", 0.5)
    assert coerce(None, "f8?", "x") == ("none", None)
    assert coerce(2, "i8?", "x") == ("i8", 2)
    for value, tag in [(True, "f8"), (True, "i8"), (2.0, "i8"), ("1", "f8"), (1, "b1"), (1, "str")]:
        with pytest.raises(TypeError):
            coerce(value, tag, "x")
    with pytest.raises(TypeError, match="ส่งออกค่าชนิด list"):
        infer([1], "x")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_schema_covers_every_field_and_derived_property() -> None:
    config = ModelConfig()
    schema = config_schema(config)
    assert set(schema) == set(type(config).model_fields) - {"interventions"}
    for name in schema:
        part = getattr(config, name)
        for field in type(part).model_fields:
            assert field in schema[name], f"{name}.{field} ไม่อยู่ใน schema"
    # ค่าที่ derive รายไตรมาสส่งมาด้วย (Julia ไม่คำนวณเอง: golden rule ข้อ 6, 8)
    assert schema["banks"]["loan_spread"] == "f8"
    assert schema["central_bank"]["policy_rate"] == "f8"
    assert schema["firms"]["target_profit_rate"] == "f8?"
    assert schema["initial"]["consumption_loan_term"] == "i8?"
    assert set(schema["simulation"].values()) <= {"i8", "b1"}


def test_config_values_match_the_pydantic_objects() -> None:
    config = load_config(CONFIGS / "calibrated.toml")
    values = export_config(config)["values"]
    assert values["banks"]["loan_spread"] == config.banks.loan_spread
    assert values["central_bank"]["policy_rate"] == config.central_bank.policy_rate
    assert values["population"]["n_households"] == config.population.n_households
    assert values["firms"]["target_profit_rate"] == config.firms.target_profit_rate
    json.dumps(values, allow_nan=False)  # เขียนเป็น JSON ได้โดยไม่มี inf/nan


def test_config_exports_interventions_in_order() -> None:
    config = load_config(CONFIGS / "scenarios" / "rate_hike.toml")
    exported = export_config(config)["interventions"]
    assert [item["parameter"] for item in exported] == [i.parameter for i in config.interventions]
    assert exported[0]["start"] == config.interventions[0].start


# ---------------------------------------------------------------------------
# job
# ---------------------------------------------------------------------------


def test_a_job_carries_config_and_seed_but_no_state(tmp_path: Path) -> None:
    config = load_config(CONFIGS / "scenarios" / "rate_hike.toml")
    path = tmp_path / "run.job"
    write_job(path, config, 7, dump_state=True)
    header, arrays = read_bundle(path)
    assert arrays == {}  # state เริ่มต้นสร้างที่ Julia
    assert (header["kind"], header["seed"], header["dump_state"]) == ("job", 7, True)
    assert header == json.loads(json.dumps(job_header(config, 7, dump_state=True)))
    assert "flow|" in header["contract"]
    assert [item["parameter"] for item in header["interventions"]] == [
        i.parameter for i in config.interventions
    ]
    # ตารางของ config ที่ใช้จริงแต่ละช่วงของ intervention: ก่อน t₀ และหลัง t₀ (2 ชุด)
    assert len(header["config_table"]) == 2
