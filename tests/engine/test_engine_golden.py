"""Golden macro ของ Python core (tag `python-core-final`) เทียบกับ Julia engine (Plan.md §1.5 M7)

`tests/engine/golden_python_core/macro_<config>_seed<N>.csv.gz` คือ macro 600 ไตรมาสที่ Python core
สร้างไว้ก่อนลบ
ทุกคอลัมน์ต้องตรงทุกบิต ยกเว้น `firm_growth_kurtosis` ที่ numpy กับ Julia ต่างกันที่ log/pow 1 ulp (เทียบ rtol
1e-9)
ชุด digest ของ state ทั้งโมเดลต่อไตรมาส (23 run) ตรวจที่ฝั่ง Julia
(`src/julia/ABMEngine/test/run_parity.jl`)
"""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from abm.config import load_config
from abm.engine.export import APPROXIMATE_METRICS
from abm.engine.run import run_julia

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "golden_python_core"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("julia") is None, reason="ไม่มี julia ใน PATH"),
]

CONFIGS = {
    "calibrated": ROOT / "configs" / "variants" / "calibrated_no_subagents.toml",
    "calibrated_open": ROOT / "configs" / "variants" / "calibrated_open.toml",
}
CASES = [(config, seed) for config in ("calibrated", "calibrated_open") for seed in (42, 7)]


@pytest.mark.parametrize(("config", "seed"), CASES)
def test_julia_macro_equals_the_python_core_macro_of_the_golden_fixture(
    config: str, seed: int
) -> None:
    expected = pd.read_csv(GOLDEN / f"macro_{config}_seed{seed}.csv.gz", index_col="t")
    got = run_julia(load_config(CONFIGS[config]), seed).macro
    assert list(got.columns) == list(expected.columns)
    assert len(got) == len(expected) == 600
    exact = [c for c in expected.columns if c not in APPROXIMATE_METRICS]
    pd.testing.assert_frame_equal(got[exact], expected[exact], check_exact=True, check_dtype=False)
    for column in APPROXIMATE_METRICS:
        pd.testing.assert_series_equal(got[column], expected[column], rtol=1e-9, check_dtype=False)
