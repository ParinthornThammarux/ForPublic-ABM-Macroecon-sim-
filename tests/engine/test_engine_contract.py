"""สัญญาระหว่าง Python (config, flows, observers) กับ Julia engine
(`src/julia/ABMEngine/`, Plan.md §1.5
M7)

Python เป็นเจ้าของ schema ของ config และตาราง flow (TFM) ส่วน Julia เป็นเจ้าของโมเดล test
เหล่านี้กันสองฝั่งหลุดจากกัน:

- ชื่อกฎนโยบายที่ `config.py` ยอมรับต้องเท่ากับที่ Julia รองรับ (ไม่งั้น config ผ่านแต่ Julia ปฏิเสธตอนรัน)
- `contract.txt` (ตาราง flow/sector ที่ Julia ฝังไว้) ต้องตรงกับ `accounting/flows.py` ปัจจุบัน
- ทุก parameter ใน `config.py` ต้องมีคนอ่านใน Julia หรือประกาศว่าใช้เฉพาะตอนแปลงหน่วย (Plan.md §1.5 M6:
ห้ามเงียบ)
- คอลัมน์ `flow_*` / `net_lending_*` ที่ Python คาดหวังต้องอยู่ใน macro ที่ Julia ส่งกลับ
- ชุด test ของ Julia (`runtests.jl`: accounting, กฎพฤติกรรม, ตลาด, golden regression 23 run) ผ่าน
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from abm.accounting.flows import Sector
from abm.config import FISCAL_RULES, MONETARY_RULES, RESOLUTION_RULES, ModelConfig
from abm.engine.export import config_schema, render_contract
from abm.engine.run import ensure_warmup, run_julia
from abm.observers.flow_matrix import PAIRS, flow_column, net_lending_column

ENGINE = Path(__file__).resolve().parents[2] / "src" / "julia" / "ABMEngine"
TEST_DIR = ENGINE / "test"
FIXTURES = TEST_DIR / "fixtures"


def julia_tuple(name: str) -> tuple[str, ...]:
    source = (ENGINE / "src" / "run.jl").read_text()
    match = re.search(rf"const {name} = \(([^)]*)\)", source)
    assert match is not None, f"ไม่พบ {name} ใน run.jl"
    return tuple(re.findall(r'"([^"]+)"', match.group(1)))


@pytest.mark.parametrize(
    ("julia_name", "python_rules"),
    [
        ("SUPPORTED_MONETARY_RULES", MONETARY_RULES),
        ("SUPPORTED_FISCAL_RULES", FISCAL_RULES),
        ("SUPPORTED_RESOLUTION_RULES", RESOLUTION_RULES),
    ],
)
def test_the_rule_names_the_config_accepts_are_the_ones_julia_supports(
    julia_name: str, python_rules: tuple[str, ...]
) -> None:
    assert julia_tuple(julia_name) == python_rules


def test_the_flow_contract_embedded_in_julia_matches_the_python_tables() -> None:
    assert (FIXTURES / "contract.txt").read_text() == render_contract()


# parameter ที่ Julia ไม่ได้อ่านโดยชื่อ: ใช้เฉพาะตอนแปลงหน่วยที่ `config.py` (รายปี → รายไตรมาส: Julia
# อ่านค่ารายไตรมาส)
# หรือใช้ตอนวิเคราะห์ผลฝั่ง Python
ANNUAL_OR_ANALYSIS_ONLY = frozenset(
    {
        "simulation.burn_in",  # ใช้ตอนวิเคราะห์ผล (moments, stylized facts) ไม่ใช่ตอน run
        "firms.wage_indexation_annual",
        "banks.loan_spread_annual",
        "banks.loan_spread_dispersion_annual",
        "banks.deposit_spread_annual",
        "banks.capital_shortfall_premium_annual",
        "banks.leverage_premium_annual",
        "banks.liquidity_premium_annual",
        "central_bank.reserve_spread_annual",
        "central_bank.advance_spread_annual",
        "central_bank.bond_spread_annual",
        "open_economy.foreign_inflation_annual",
        "household_credit.spread_annual",
    }
)


def test_every_config_parameter_is_read_by_julia_or_declared_annual_or_analysis_only() -> None:
    """parameter ใหม่ใน `config.py` ที่ Julia ไม่เคยอ่านจะถูกรัน "เงียบๆ" ด้วยค่าที่ไม่มีผล: ต้อง port หรือขึ้นรายการ

    Julia อ่าน config เป็น NamedTuple จาก schema ที่ Python ส่งมา (ไม่มีชื่อ parameter ในโค้ด) จึงไม่รู้เองว่า
    มี field ที่ไม่มีใครใช้ test นี้เทียบชื่อใน schema กับชื่อที่ปรากฏในโค้ด Julia"""
    source = "\n".join(
        path.read_text()
        for path in (ENGINE / "src").rglob("*.jl")
        if path.name != "config.jl"  # ตัวอ่าน schema ทั่วไป ไม่ใช่การใช้ parameter
    )
    unused = {
        f"{section}.{name}"
        for section, fields in config_schema(ModelConfig()).items()
        for name in fields
        if not re.search(rf"\b{re.escape(name)}\b", source)
    }
    assert unused == ANNUAL_OR_ANALYSIS_ONLY, (
        f"ไม่ถูกอ่านใน Julia แต่ไม่ได้ประกาศไว้: {sorted(unused - ANNUAL_OR_ANALYSIS_ONLY)}; "
        f"ประกาศไว้แต่ Julia อ่านแล้ว (ลบออกจากรายการ): {sorted(ANNUAL_OR_ANALYSIS_ONLY - unused)}"
    )


@pytest.mark.skipif(shutil.which("julia") is None, reason="ไม่มี julia ใน PATH")
def test_the_macro_from_julia_has_every_flow_and_net_lending_column_python_expects() -> None:
    config = ModelConfig.model_validate(
        {
            "population": {"n_households": 200, "n_cfirms": 10, "n_kfirms": 2, "n_banks": 3},
            "simulation": {"periods": 8, "burn_in": 2},
        }
    )
    macro = run_julia(config, 1).macro
    assert all(flow_column(f, p, r) in macro.columns for f, p, r in PAIRS)
    assert all(net_lending_column(s) in macro.columns for s in Sector)


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("julia") is None, reason="ไม่มี julia ใน PATH")
def test_the_julia_test_suite_passes(tmp_path: Path) -> None:
    libm = tmp_path / "libm_cases.txt"
    subprocess.run(
        [sys.executable, str(TEST_DIR / "make_libm_fixtures.py"), str(libm)],
        check=True,
        capture_output=True,
    )
    ensure_warmup(ENGINE)  # precompile ของ package เก็บโค้ดที่ warm แล้ว: ไม่ต้องจ่าย JIT ≈ 18 วินาที
    result = subprocess.run(
        ["julia", f"--project={ENGINE}", str(TEST_DIR / "runtests.jl")],
        env={**os.environ, "ABM_LIBM_FIXTURES": str(libm)},
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
