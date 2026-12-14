"""Stylized facts ของ Phase 8 (Plan.md §7.2, §8): `pytest -m slow`

ตรวจ config ที่ calibrate แล้ว (`configs/calibrated.toml`) ที่ขนาดเป้าหมายและ baseline เดิมเป็นกลุ่มเทียบ
เกณฑ์ผ่านคือ ≥ 8 จาก 10 ข้อ (ตัดสินจากค่าเฉลี่ยข้าม seed) เหมือน acceptance ของ Phase 8
"""

import importlib.util
from pathlib import Path

import pytest

from abm.config import load_config
from abm.observers.stylized import evaluate

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "analysis" / "calibration" / "stylized_facts.py"
SEEDS = [1, 2, 3, 4, 5, 6]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def facts_module():  # noqa: ANN201
    spec = importlib.util.spec_from_file_location("stylized_facts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def calibrated(facts_module):  # noqa: ANN001, ANN201
    config = load_config(ROOT / "configs" / "calibrated.toml")
    return facts_module.run_facts(config, SEEDS, jobs=6)


@pytest.fixture(scope="module")
def calibrated_open(facts_module):  # noqa: ANN001, ANN201
    config = load_config(ROOT / "configs" / "variants" / "calibrated_open.toml")
    return facts_module.run_facts(config, SEEDS, jobs=6)


@pytest.fixture(scope="module")
def baseline(facts_module):  # noqa: ANN001, ANN201
    config = load_config(ROOT / "configs" / "baseline.toml")
    return facts_module.run_facts(config, SEEDS, jobs=6)


def test_calibrated_economy_passes_at_least_eight_of_ten_stylized_facts(calibrated) -> None:  # noqa: ANN001
    table = evaluate(calibrated)
    assert int(table["ผ่าน"].sum()) >= 8, table.to_string()


def test_the_facts_the_calibration_targets_hold_in_most_seeds_not_just_on_average(
    calibrated,
) -> None:  # noqa: ANN001
    table = evaluate(calibrated).set_index("#")
    for number in (1, 2, 4, 5, 6, 9, 10):  # ข้อที่ไม่ใช่ข้อที่ผ่านเฉียด
        assert table.loc[number, "ผ่านรายseed"] >= 0.8, table.to_string()


def test_the_business_cycle_is_persistent_and_investment_is_the_most_volatile(calibrated) -> None:  # noqa: ANN001
    assert calibrated["autocorr_gdp"].mean() > 0.6
    assert calibrated["sigma_c_rel"].mean() < 1.0 < calibrated["sigma_i_rel"].mean()


def test_calibration_improves_on_the_uncalibrated_baseline(calibrated, baseline) -> None:  # noqa: ANN001
    before = int(evaluate(baseline)["ผ่าน"].sum())
    after = int(evaluate(calibrated)["ผ่าน"].sum())
    assert after >= before + 2, (before, after)
    assert calibrated["autocorr_gdp"].mean() > baseline["autocorr_gdp"].mean() + 0.5


def test_levels_stay_in_the_ranges_the_calibration_targets(calibrated) -> None:  # noqa: ANN001
    assert 0.04 <= calibrated["unemployment_mean"].mean() <= 0.12
    assert 0.0 <= calibrated["inflation_mean"].mean() <= 0.05


def test_the_open_economy_passes_at_least_eight_of_ten_facts_and_the_robust_ones_in_every_seed(
    calibrated_open,
) -> None:  # noqa: ANN001
    """เปิด RoW แล้วผ่าน 9 จาก 10 (ตกข้อ 7 ที่แยกจากศูนย์ไม่ได้อยู่แล้ว)

    ดู docs/calibration/calibration_phase8.md"""
    table = evaluate(calibrated_open)
    assert int(table["ผ่าน"].sum()) >= 8, table.to_string()
    by_number = table.set_index("#")
    for number in (2, 4, 10):
        assert by_number.loc[number, "ผ่านรายseed"] == 1.0, table.to_string()
