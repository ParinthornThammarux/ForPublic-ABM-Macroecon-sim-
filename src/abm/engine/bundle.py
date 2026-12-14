"""ไฟล์ bundle: header JSON + บล็อกไบนารีของ array (Python ↔ Julia: Plan.md §1.5, §10)

ใช้ส่ง config กับ state ให้ Julia (M2) และรับผลกลับ (M4) โดยไม่ผ่าน text ทำให้ float64 ตรงทุกบิต
(รวม inf/nan ที่ JSON เขียนไม่ได้) รูปแบบ (ต้องตรงกับ `src/julia/ABMEngine/src/bundle.jl`):

    "ABMBND01"            8 byte
    header_length         uint64 little-endian
    header                JSON UTF-8 (เติมช่องว่างให้ยาวเป็นพหุคูณของ 8)
    blob                  array ต่อกันเรียงตามลำดับใน header["arrays"] (แต่ละตัวเริ่มที่ offset ที่ระบุ)

`header["arrays"][name] = {"dtype": "f8" | "i8" | "b1", "shape": [...], "offset": byte ภายใน blob}`
array เก็บแบบ C-order little-endian; b1 เก็บเป็น 1 byte (0/1)
"""

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"ABMBND01"
_ALIGN = 8
_DTYPES = {"f8": np.dtype("<f8"), "i8": np.dtype("<i8"), "b1": np.dtype("u1")}


def dtype_tag(array: np.ndarray) -> str:
    """ชื่อ dtype ใน bundle ของ array (float64, int64, bool เท่านั้น: ชนิดอื่นเป็น error)"""
    if array.dtype == np.float64:
        return "f8"
    if array.dtype == np.int64:
        return "i8"
    if array.dtype == np.bool_:
        return "b1"
    msg = f"bundle รับเฉพาะ float64/int64/bool ได้ {array.dtype}"
    raise TypeError(msg)


def _payload(array: np.ndarray, tag: str) -> bytes:
    return np.ascontiguousarray(array, dtype=_DTYPES[tag]).tobytes()


def write_bundle(path: Path, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """เขียน bundle: `header` คือ JSON ของผู้เรียก (ห้ามมี key "arrays": ตัว writer ใส่ให้)"""
    if "arrays" in header:
        msg = "header['arrays'] สงวนไว้ให้ตัวเขียน"
        raise ValueError(msg)
    index: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, array in arrays.items():
        tag = dtype_tag(array)
        payload = _payload(array, tag)
        index[name] = {"dtype": tag, "shape": list(array.shape), "offset": offset}
        pad = -len(payload) % _ALIGN
        chunks.append(payload + b"\0" * pad)
        offset += len(payload) + pad
    text = json.dumps({**header, "arrays": index}, allow_nan=False, separators=(",", ":"))
    encoded = text.encode("utf-8")
    encoded += b" " * (-len(encoded) % _ALIGN)
    with path.open("wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<Q", len(encoded)))
        file.write(encoded)
        for chunk in chunks:
            file.write(chunk)


def read_bundle(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """อ่าน bundle คืน (header โดยไม่มี "arrays", array ตามชื่อ)"""
    raw = path.read_bytes()
    if raw[: len(MAGIC)] != MAGIC:
        msg = f"{path} ไม่ใช่ bundle (magic ไม่ตรง)"
        raise ValueError(msg)
    (length,) = struct.unpack_from("<Q", raw, len(MAGIC))
    start = len(MAGIC) + 8
    header = json.loads(raw[start : start + length].decode("utf-8"))
    blob = memoryview(raw)[start + length :]
    arrays: dict[str, np.ndarray] = {}
    for name, entry in header.pop("arrays").items():
        dtype = _DTYPES[entry["dtype"]]
        shape = tuple(entry["shape"])
        count = int(np.prod(shape, dtype=np.int64))
        data = np.frombuffer(blob, dtype=dtype, count=count, offset=entry["offset"]).reshape(shape)
        arrays[name] = data.astype(bool) if entry["dtype"] == "b1" else data.copy()
    return header, arrays
