"""ตาราง parameter ทุกตัวของ config: ค่า default, หน่วย, แหล่งที่มา (Plan.md §8 Phase 8)

    uv run python analysis/tools/parameter_table.py [--config configs/baseline.toml]

อ่านจาก schema ของ pydantic (`config.py`) ที่บังคับให้ทุก parameter มี `unit` และ `source` และอ่านค่าที่ใช้จริง
จากไฟล์ config ที่ระบุ ถ้ามีผล Morris (`outputs/morris_*/ranking.csv`) จะแสดงว่าตัวไหนอิทธิพลสูง
ตัวที่แหล่งที่มาเป็น "ค่าชั่วคราว" หรือไม่มีการอ้างอิง จะถูกแยกรายงานท้ายตาราง
"""

import argparse
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from abm.config import ModelConfig, load_config

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = (
    "simulation",
    "population",
    "firms",
    "households",
    "government",
    "banks",
    "central_bank",
    "initial",
    "open_economy",
)
PROVISIONAL_MARKERS = ("ชั่วคราว", "ไม่มีแหล่งอ้างอิง", "TODO")


def morris_labels(root: Path) -> dict[str, str]:
    """parameter → 'ทั้งสอง' / 'ช่องเต็ม' / 'ช่องหด' / 'ไม่ถึงเกณฑ์' (ว่างถ้าไม่มีผล Morris)"""
    wide, local = (
        root / "outputs/morris_baseline/ranking.csv",
        root / "outputs/morris_local/ranking.csv",
    )
    if not (wide.exists() and local.exists()):
        return {}
    w = pd.read_csv(wide).set_index("parameter")["influential"]
    lo = pd.read_csv(local).set_index("parameter")["influential"]
    return {
        p: "ทั้งสอง" if w[p] and lo[p] else "ช่องเต็ม" if w[p] else "ช่องหด" if lo[p] else "ไม่ถึงเกณฑ์"
        for p in w.index
    }


def rows(config: ModelConfig, morris: dict[str, str]) -> list[dict[str, str]]:
    result = []
    for section in SECTIONS:
        model: BaseModel = getattr(config, section)
        for name, field in type(model).model_fields.items():
            extra = field.json_schema_extra or {}
            source = str(extra.get("source", "")) if isinstance(extra, dict) else ""
            unit = str(extra.get("unit", "")) if isinstance(extra, dict) else ""
            result.append(
                {
                    "parameter": f"{section}.{name}",
                    "ค่า": repr(getattr(model, name)),
                    "default": repr(field.default),
                    "หน่วย": unit,
                    "แหล่งที่มา": source,
                    "Morris": morris.get(f"{section}.{name}", ""),
                }
            )
    return result


def provisional(table: list[dict[str, str]]) -> list[str]:
    return [
        r["parameter"]
        for r in table
        if not r["แหล่งที่มา"] or any(m in r["แหล่งที่มา"] for m in PROVISIONAL_MARKERS)
    ]


def render(table: list[dict[str, str]]) -> str:
    lines = [
        "# ตาราง parameter ของโมเดล",
        "",
        "สร้างโดย `analysis/tools/parameter_table.py` จาก schema ใน `config.py` (อย่าแก้มือ)",
        "",
        "| parameter | ค่า | default | หน่วย | แหล่งที่มา | Morris |",
        "|---|---|---|---|---|---|",
    ]
    for r in table:
        cells = [r["parameter"], r["ค่า"], r["default"], r["หน่วย"], r["แหล่งที่มา"], r["Morris"]]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    pending = provisional(table)
    lines += [
        "",
        f"**ที่มายังเป็นค่าชั่วคราวหรือไม่มีการอ้างอิง ({len(pending)} จาก {len(table)} ตัว):** "
        + (", ".join(f"`{p}`" for p in pending) or "ไม่มี"),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.toml")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "model" / "parameters.md")
    args = parser.parse_args()
    table = rows(load_config(args.config), morris_labels(ROOT))
    args.out.write_text(render(table))
    print(f"เขียน {args.out}: {len(table)} parameter, ที่มาชั่วคราว {len(provisional(table))} ตัว")


if __name__ == "__main__":
    main()
