"""สร้างตัวอย่างของ `x ** y`, `exp`, `log` จาก libm ของเครื่องนี้ (ใช้ `math` ของ Python ซึ่งเรียก libm ตรงๆ)

    uv run python src/julia/ABMEngine/test/make_libm_fixtures.py

ใช้ตรวจ `ABMEngine.python_pow/libm_exp/libm_log` (real exchange rate ของ RoW ยกกำลัง elasticity: Plan.md §5.8
และ PD ของการคัดสินเชื่อ: §5.17) ผลขึ้นกับ libm ของเครื่องจึงไม่ commit ไฟล์ (`.gitignore`) และต้องมีตัวอย่างหลักพัน:
`^`, `exp`, `log` ของ Julia ต่างจาก glibc 1 ulp เป็นบางค่า (pow ราว 1%, exp ราว 5%)

fixture ของ RNG, ผลรวม numpy และ ledger (`rng_cases.txt`, `sum_cases.txt`, `ledger_cases.txt`, `contract.txt`)
สร้างจาก Python core ก่อนลบ (tag `python-core-final`) และ commit ไว้ ไม่ต้องสร้างใหม่
"""

import math
import sys
from pathlib import Path

import numpy as np

LIBM_OUT = Path(__file__).parent / "fixtures" / "libm_cases.txt"


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _log(x: float) -> float:
    if x > 0.0:
        return math.log(x)
    return -math.inf if x == 0.0 else math.nan


def render_libm() -> str:
    rng = np.random.default_rng(2027)
    exponents = (0.83, -1.27, 0.5, -0.5, 1.5, 2.0, -0.7, 1.0, -1.0, 0.0)
    lines = []
    for _ in range(4000):
        x = float(rng.uniform(0.3, 3.0))
        y = float(exponents[int(rng.integers(0, len(exponents)))])
        lines.append(f"pow {x!r} {y!r} => {x**y!r}")
    for x in (1.0, 0.0, 1.0000000000000002, 0.9999999999999999, 2.0, 4.0):
        for y in (0.83, -1.27, 0.5, 1.0, -1.0, 0.0):
            if x == 0.0 and y < 0:
                continue
            lines.append(f"pow {x!r} {y!r} => {x**y!r}")
    exps = np.concatenate(
        [rng.uniform(-30.0, 30.0, 4000), [0.0, -0.0, 700.0, -700.0, 1.0, -1.0, 1e-300, 36.0]]
    )
    for x in exps:
        lines.append(f"exp {float(x)!r} => {_exp(float(x))!r}")
    logs = np.concatenate([rng.uniform(1e-6, 1e3, 4000), [1.0, 1e-12, 1e12, 0.5, 2.0, 1e-300]])
    for x in logs:
        lines.append(f"log {float(x)!r} => {_log(float(x))!r}")
    return "\n".join(lines) + "\n"


def main(out: Path = LIBM_OUT) -> None:
    out.parent.mkdir(exist_ok=True)
    out.write_text(render_libm())
    print(f"เขียน {out}", file=sys.stderr)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else LIBM_OUT)
