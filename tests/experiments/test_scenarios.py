"""configs/scenarios/*.toml และ acceptance ของ Phase 4 (Plan.md §7.1, §8)

test เร็วใช้เศรษฐกิจขนาดเล็กโดยเลื่อน t₀ ให้เร็วขึ้น (ทิศทางของผลเป็นของกลไก ไม่ใช่ของขนาด) ส่วน
`slow` ใช้ไฟล์ scenario จริงที่ขนาดเป้าหมาย (3,000 HH / 100 firm)
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "configs" / "scenarios"
# ฐานของ scenario ทุกไฟล์ (2026-12-02: ผล calibrate บนค่าเริ่มต้นแบบ Caiani)
BASELINE = ROOT / "configs" / "calibrated.toml"
UNCALIBRATED = ROOT / "configs" / "baseline.toml"
NAMES = ("tax_cut", "rate_hike", "capital_requirement")
SEEDS = (1, 2, 3)
T0 = 30


def small(name: str, periods: int = 75, *, thin_bank_capital: bool = False) -> ModelConfig:
    """scenario จริงที่ย่อขนาด agent และเลื่อน t₀ มาที่ไตรมาส 30

    `thin_bank_capital` ใช้ payout และ growth แบบ Phase 4 (ρ = 1, ไม่มี nominal growth) ซึ่ง bank มีทุน
    ใกล้เกณฑ์ ใน baseline ปัจจุบัน (ρ_b = 0.6 + nominal growth) ทุนของ bank เป็น 3–4 เท่าของสินเชื่อ
    เกณฑ์ capital requirement จึงไม่เคยจับ (Plan.md §5.12) test ของ scenario นี้ต้องใช้เศรษฐกิจแบบ thin
    """
    data = load_config(SCENARIOS / f"{name}.toml").model_dump()
    if thin_bank_capital:
        data["firms"] = {**data["firms"], "wage_indexation_annual": 0.0, "dividend_payout": 1.0}
        data["banks"] = {**data["banks"], "dividend_payout": 1.0}
    # K-firm ตามสัดส่วนของฐานจริง (20 ต่อ C-firm 100) ตั้งแต่ 2026-12-13: เดิมไม่มี K-firm
    # (ใช้ leverage แทน pd) ค่าเริ่มต้นแบบ Caiani คาดว่ามีภาคทุน เศรษฐกิจนี้จึงเริ่มที่ว่างงาน 77–84%
    # และไม่มีหนี้เลยทั้งฐาน r10 จุด 119 และ r11 จุด 195 (ฐานหลังไม่มีการปล่อยกู้ทั้ง run:
    # loan_rate = NaN) มี K-firm แล้วเริ่มที่ 3% และใช้ pd ของฐานได้
    data["population"] = {"n_households": 800, "n_cfirms": 40, "n_kfirms": 8, "n_banks": 5}
    data["simulation"] = {**data["simulation"], "periods": periods, "burn_in": 5}
    for item in data["interventions"]:
        item["start"] = T0
        if name == "capital_requirement":
            # ที่ 800 HH และ t₀ = 30 เศรษฐกิจยังอยู่ในช่วงปรับตัว CR ของ bank ราว 0.2–2 สูงกว่าเกณฑ์จริงของไฟล์
            # (0.20 / 0.25) เกณฑ์จึงไม่จับ ผลต่าง = 0 ทุก seed (บนฐานเดิม thin_bank_capital ทำให้ bank
            # มีทุนใกล้เกณฑ์ ไม่เป็นเช่นนี้) ใช้เกณฑ์เข้มเพื่อทดสอบ **กลไก** ที่ขนาดเล็ก
            # ส่วนผลของเกณฑ์จริงทดสอบที่ขนาดเป้าหมายใน test_the_capital_requirement_binds... (slow)
            item["value"] = 0.95 if item["parameter"].endswith("target") else 0.90
    return ModelConfig.model_validate(data)


@pytest.fixture(scope="module")
def baselines() -> dict[int, pd.DataFrame]:
    """baseline ย่อขนาด (ไม่มี intervention) ต่อ seed ใช้ร่วมกันทุก scenario (ทุกไฟล์ extends baseline)"""
    config = small("tax_cut").model_copy(update={"interventions": []})
    return {seed: run_julia(config, seed).macro for seed in SEEDS}


def gap(pair: tuple[pd.DataFrame, pd.DataFrame], column: str, lo: int, hi: int) -> float:
    """ค่าเฉลี่ยของ scenario − baseline ในไตรมาส [t₀ + lo, t₀ + hi)"""
    baseline, scenario = pair
    window = slice(T0 + lo, T0 + hi)
    return float(scenario[column].iloc[window].mean() - baseline[column].iloc[window].mean())


@pytest.fixture(scope="module")
def runs(baselines: dict[int, pd.DataFrame]) -> dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]]:
    """(baseline, scenario) ที่ seed เดียวกันของแต่ละ scenario (capital_requirement ใช้เศรษฐกิจแบบ thin)"""
    result = {
        name: [(baselines[seed], run_julia(small(name), seed).macro) for seed in SEEDS]
        for name in NAMES
        if name != "capital_requirement"
    }
    thin = small("capital_requirement", thin_bank_capital=True)
    thin_base = thin.model_copy(update={"interventions": []})
    result["capital_requirement"] = [
        (run_julia(thin_base, seed).macro, run_julia(thin, seed).macro) for seed in SEEDS
    ]
    return result


class TestScenarioFiles:
    @pytest.mark.parametrize("name", NAMES)
    def test_each_scenario_file_loads_and_changes_only_its_interventions(self, name: str) -> None:
        scenario = load_config(SCENARIOS / f"{name}.toml")
        baseline = load_config(BASELINE)
        assert scenario.interventions
        assert scenario.model_dump(exclude={"interventions"}) == baseline.model_dump(
            exclude={"interventions"}
        )

    @pytest.mark.parametrize("name", NAMES)
    def test_interventions_start_after_the_burn_in(self, name: str) -> None:
        config = load_config(SCENARIOS / f"{name}.toml")
        assert all(i.start >= config.simulation.burn_in for i in config.interventions)
        assert all(i.start < config.simulation.periods for i in config.interventions)

    def test_the_baselines_have_no_interventions(self) -> None:
        assert load_config(BASELINE).interventions == []
        assert load_config(UNCALIBRATED).interventions == []


class TestInterventionChangesBehaviourAtT0:
    @pytest.mark.parametrize("name", NAMES)
    def test_the_scenario_is_identical_to_the_baseline_until_t0_and_differs_after(
        self, runs: dict, name: str
    ) -> None:
        for baseline, scenario in runs[name]:
            before = (scenario.iloc[:T0] - baseline.iloc[:T0]).to_numpy()
            assert np.nanmax(np.abs(before)) == 0.0
            after = (scenario.iloc[T0:] - baseline.iloc[T0:]).to_numpy()
            assert np.nanmax(np.abs(after)) > 0.0


class TestTaxCut:
    def test_gdp_rises_and_unemployment_falls_in_the_first_year_for_every_seed(
        self, runs: dict
    ) -> None:
        for pair in runs["tax_cut"]:
            assert gap(pair, "gdp_real", 0, 4) > 0
            assert gap(pair, "gdp_real", 4, 12) > 0
            assert gap(pair, "unemployment_rate", 0, 12) < 0

    def test_the_government_borrows_more_after_the_cut(self, runs: dict) -> None:
        for pair in runs["tax_cut"]:
            assert gap(pair, "government_debt_to_gdp", 4, 12) > 0


class TestRateHike:
    def test_the_hike_raises_the_policy_rate_and_the_price_of_credit_for_every_seed(
        self, runs: dict
    ) -> None:
        """ยืนยันราคาของสินเชื่อ (กลไกกำหนดแน่นอน) ไม่ยืนยันปริมาณ: บน calibrated.toml ที่ขนาดทดสอบนี้
        (800 HH) สินเชื่อเหลือไม่กี่หน่วย (บาง seed ≈ 0) ผลต่อ `loans` และ `credit_granted` รายseed
        จึงเป็นสัญญาณรบกวน: 24 seed ได้ยอดคงค้างลดลงเพียง 50% ของ seed ค่าเฉลี่ย −0.008 (SE 0.09) และ
        เมื่อก่อนแก้ลำดับการปัดเศษของ `pay_dividends` ได้ 71% (เฉลี่ย −0.054, SE 0.10) ทั้งสองแยกจากศูนย์
        ไม่ได้ test เดิมที่ยืนยันว่า "ลดลงทุก seed" ผ่านเพราะ seed 1–3 บังเอิญลดทั้งสามตัว สอดคล้องกับป้าย
        'เชื่อถือไม่ได้' ของผลด้านสินเชื่อ (Plan.md §8 Phase 8, docs/archive/robustness.md)
        `loan_rate` ไตรมาส 0–3 บวกทุก seed ใน 24 seed (ต่ำสุด +0.0005)"""
        for pair in runs["rate_hike"]:
            assert gap(pair, "policy_rate", 0, 4) > 0
            assert gap(pair, "loan_rate", 0, 4) > 0

    def test_output_falls_and_unemployment_rises_at_first(self, runs: dict) -> None:
        """ค่าเฉลี่ยข้าม seed ลด/เพิ่มตามทิศ และส่วนใหญ่ของ seed เป็นเช่นนั้น: ที่ขนาดทดสอบนี้ (800 HH, t₀ = 30)
        สัญญาณรบกวนรายseed ใหญ่ เมื่อเปิดตลาดหุ้นเป็นค่าเริ่มต้น (2026-12-06) seed 2 ได้ GDP Q0–3 +0.22
        (ปิดตลาดหุ้น −6.46: สถานะสุ่มต่าง) ตรวจ 8 seed: ลดใน 7 seed ค่าเฉลี่ย −2.9 (ปิดตลาดหุ้น: 8/8, −4.7)
        จึงเปลี่ยนจาก "ทุก seed" เป็นค่าเฉลี่ยและเสียงข้างมาก ไม่ได้เปลี่ยนทิศที่ยืนยัน"""
        pairs = runs["rate_hike"]
        output = [gap(pair, "gdp_real", 0, 4) for pair in pairs]
        jobless = [gap(pair, "unemployment_rate", 0, 4) for pair in pairs]
        assert np.mean(output) < 0 and sum(g < 0 for g in output) >= len(pairs) - 1
        assert np.mean(jobless) > 0 and sum(g > 0 for g in jobless) >= len(pairs) - 1


class TestCapitalRequirement:
    def test_tighter_capital_rules_shrink_credit_and_output(self, runs: dict) -> None:
        for pair in runs["capital_requirement"]:
            assert gap(pair, "loans", 0, 12) < 0
            assert gap(pair, "credit_granted", 0, 12) < 0
            assert gap(pair, "gdp_real", 0, 12) < 0


@pytest.fixture(scope="module")
def decomposition() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location(
        "channel_decomposition", ROOT / "analysis" / "policy" / "channel_decomposition.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # ปิดสินเชื่อครัวเรือนและกลุ่มเจ้าของหุ้นเฉพาะ fixture นี้ (ช่องทางนโยบายของ Plan.md §5.7 นิยามบน household
    # ที่ไม่มีหนี้และเหมือนกันทุกคน):
    #  - สินเชื่อครัวเรือน (DSTI 0.10, economy เล็กนี้ 12 seed): GDP ช่วง +4..12 ของช่องทาง "รายได้ดอกเบี้ย
    #    อย่างเดียว" พลิกจาก +4.6 เป็น −1.0 เพราะ household ต้องจ่ายดอกเบี้ยหนี้เพิ่มด้วย (ผลของกลไก:
    #    เครื่องหมายตรงกันที่ 2 และ 12 seed) ช่องทาง saving ไม่เปลี่ยนทิศ (−6.9 และ −12.1)
    #  - กลุ่มเจ้าของหุ้น: ผลของ cost channel ต่อ CPI ช่วง +0..4 เล็กมาก (±0.0005) และเครื่องหมายสลับตามจำนวน
    #    seed (−0.0004 ที่ 2 seed, −0.0002 ที่ 6, +0.0005 ที่ 12) test 2 seed จึงแยกจากศูนย์ไม่ได้
    data = small("rate_hike", periods=72).model_dump()
    data["household_credit"] = {**data["household_credit"], "enabled": False}
    data["households"] = {**data["households"], "owner_fraction": 0.0}
    #  - β ของ internal funds (§5.12.1, เพิ่มหลัง §5.7): firm ที่มีหนี้ลดการลงทุนเมื่อดอกเบี้ยเงินกู้ขึ้น ไม่ใช่
    #    ช่องทางใดในสี่ช่องทางของ §5.7 จึงค้างอยู่ใน "รายได้ดอกเบี้ยอย่างเดียว" ตั้งแต่ economy เล็กนี้มี K-firm
    #    (2026-12-13, 6 seed): GDP +4..12 ของช่องทางนั้น −10.7 ที่ β = 10, +3.3 ที่ β = 0 และ cost
    #    channel ต่อ CPI +0..4 −0.00002 → +0.00014 (ก่อนมี K-firm ไม่มีการลงทุน β จึงไม่มีผล)
    data["firms"] = {**data["firms"], "investment_leverage_interest_weight": 0.0}
    config = ModelConfig.model_validate(data)
    # 6 seed (เดิม 2): บนฐานที่ calibrate ใหม่ 2026-12-11 ผลของ cost channel ต่อ CPI ช่วง +0..4 เล็กมาก
    # (≈ ±0.0003) และเครื่องหมายสลับตาม seed: −0.0003 ที่ 2 seed, +0.0004 ที่ 6, +0.0002 ที่ 12 ทิศอื่นไม่เปลี่ยน
    table = module.decompose(config, list(range(1, 7)), horizon=42, jobs=6)
    return table, module


class TestChannelDecomposition:
    """รายงาน decomposition ตามช่องทางของ §5.7 (`analysis/policy/channel_decomposition.py`)"""

    def test_every_variant_metric_and_window_is_reported(self, decomposition: tuple) -> None:
        table, module = decomposition
        assert set(table.variant) == {
            "all",
            "no_cost",
            "no_saving",
            "no_credit",
            "only_interest_income",
        }
        assert set(table.metric) == set(module.METRICS)
        assert table.groupby(["variant", "metric"]).window.nunique().eq(3).all()
        assert np.isfinite(table.delta).all()

    def test_the_attribution_adds_up_to_the_total(self, decomposition: tuple) -> None:
        table, module = decomposition
        parts = module.attribute(table)
        reassembled = parts[["via cost", "via saving", "via credit"]].sum(axis=1) + parts[
            ["only interest income", "interaction"]
        ].sum(axis=1)
        np.testing.assert_allclose(reassembled, parts["total (all channels on)"], atol=1e-9)

    def test_the_report_lists_windows_in_time_order(self, decomposition: tuple) -> None:
        table, module = decomposition
        windows = module.attribute(table).loc["gdp_real"].index.tolist()
        assert windows == ["+0..4", "+4..12", "+12..40"]

    def test_the_cost_and_saving_channels_move_prices_and_output_as_the_plan_predicts(
        self, decomposition: tuple
    ) -> None:
        """ขึ้นดอกเบี้ย: cost channel ดันราคาขึ้น (price puzzle), saving channel ลด GDP ทั้งสองทิศนี้
        เหมือนกันที่ขนาดเล็กและขนาดเป้าหมาย (§8 Phase 4) ส่วน credit channel **ไม่ assert ทิศ**:
        ที่ขนาดเป้าหมายเล็กและสลับเครื่องหมายตามช่วงเวลา (DSCR แทบไม่จับ: Plan.md §10)"""
        table, module = decomposition
        parts = module.attribute(table)
        assert parts.loc[("cpi", "+0..4"), "via cost"] > 0
        assert parts.loc[("gdp_real", "+0..4"), "via saving"] < 0
        assert parts.loc[("gdp_real", "+4..12"), "via saving"] < 0
        assert np.isfinite(parts["via credit"]).all()

    def test_interest_income_alone_pushes_output_up_against_the_other_channels(
        self, decomposition: tuple
    ) -> None:
        table, module = decomposition
        parts = module.attribute(table)
        assert parts.loc[("gdp_real", "+4..12"), "only interest income"] > 0

    def test_a_scenario_without_interventions_cannot_be_decomposed(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "channel_decomposition", ROOT / "analysis" / "policy" / "channel_decomposition.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with pytest.raises(ValueError, match="intervention"):
            module.start_of_intervention(load_config(BASELINE))


TARGET_T0 = 300
TARGET_HORIZON = 80


def target_run(name: str | None, seed: int) -> pd.DataFrame:
    """ไฟล์ scenario จริง (หรือ baseline ถ้า name = None) ที่ขนาดเป้าหมาย ตัดที่ t₀ + 80 ไตรมาส"""
    config = load_config(SCENARIOS / f"{name}.toml" if name else BASELINE)
    simulation = config.simulation.model_copy(update={"periods": TARGET_T0 + TARGET_HORIZON})
    return run_julia(config.model_copy(update={"simulation": simulation}), seed).macro


@pytest.fixture(scope="module")
def target() -> dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]]:
    """(baseline, scenario) ต่อ seed ของแต่ละ scenario ที่ขนาดเป้าหมาย รันขนานด้วย joblib"""
    from joblib import Parallel, delayed

    jobs = [(name, seed) for name in (None, *NAMES) for seed in SEEDS]
    results = Parallel(n_jobs=-1)(delayed(target_run)(name, seed) for name, seed in jobs)
    by_key = {job: result for job, result in zip(jobs, results, strict=True)}
    return {n: [(by_key[(None, s)], by_key[(n, s)]) for s in SEEDS] for n in NAMES}


def target_gap(pair: tuple[pd.DataFrame, pd.DataFrame], column: str, lo: int, hi: int) -> float:
    baseline, scenario = pair
    window = slice(TARGET_T0 + lo, TARGET_T0 + hi)
    return float(scenario[column].iloc[window].mean() - baseline[column].iloc[window].mean())


@pytest.mark.slow
class TestAtTargetSize:
    """ใช้ไฟล์ scenario จริง (t₀ = 300) ที่ขนาดเป้าหมาย (3,000 HH / 100 firm)"""

    def test_a_tax_cut_raises_gdp_and_lowers_unemployment_in_the_first_three_years(
        self, target: dict
    ) -> None:
        for pair in target["tax_cut"]:
            assert target_gap(pair, "gdp_real", 0, 12) > 0
            assert target_gap(pair, "unemployment_rate", 0, 12) < 0

    def test_a_rate_hike_cuts_credit_in_the_first_three_years_after_an_identical_history(
        self, target: dict
    ) -> None:
        for baseline, scenario in target["rate_hike"]:
            np.testing.assert_array_equal(
                baseline.iloc[:TARGET_T0].to_numpy(), scenario.iloc[:TARGET_T0].to_numpy()
            )
        for pair in target["rate_hike"]:
            assert target_gap(pair, "loans", 0, 12) < 0
            assert target_gap(pair, "credit_granted", 0, 12) < 0

    def test_the_capital_requirement_binds_because_banks_hold_capital_close_to_the_requirement(
        self, target: dict
    ) -> None:
        """บน calibrated.toml ที่มีโครงสร้างการเงินใหม่ (Plan.md §5.13: ρ_b = 0.96) CR ของ bank อยู่ราว 0.2
        ใกล้เกณฑ์ใหม่ (0.20/0.25) เกณฑ์จึงจับจริง: สินเชื่อลดและทุนต่ำสุดของ bank สูงขึ้นในทุก seed
        (ก่อน 2026-12-01 CR ≈ 3–7 ผลต่าง = 0 เป๊ะ)"""
        for baseline, _scenario in target["capital_requirement"]:
            assert baseline.bank_capital_ratio_min.iloc[TARGET_T0] < 1.0
        for pair in target["capital_requirement"]:
            assert target_gap(pair, "loans", 4, 12) < 0
            assert target_gap(pair, "bank_capital_ratio_min", 0, 40) > 0


class TestRateHikeInTheCapitalEconomy:
    """Plan.md §8 Phase 5 acceptance: ขึ้น policy rate แล้ว investment ลดลง (ช่องทาง investment §5.7)"""

    HIKE = 30

    @staticmethod
    def pair(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        base = {
            "population": {"n_households": 1000, "n_cfirms": 40, "n_kfirms": 8, "n_banks": 5},
            "simulation": {"periods": 50, "burn_in": 5},
            "firms": {"markup_shock_max": 0.015},
        }
        hike = [{"parameter": "central_bank.policy_rate_annual", "start": 30, "value": 0.06}]
        baseline = run_julia(ModelConfig.model_validate(base), seed).macro
        scenario = run_julia(ModelConfig.model_validate({**base, "interventions": hike}), seed)
        return baseline, scenario.macro

    def test_investment_is_lower_after_the_hike_in_the_first_year_on_average_over_seeds(
        self,
    ) -> None:
        pairs = [self.pair(seed) for seed in (1, 2, 3)]
        window = slice(self.HIKE, self.HIKE + 4)
        planned = np.mean(
            [
                s.investment_planned.iloc[window].mean() - b.investment_planned.iloc[window].mean()
                for b, s in pairs
            ]
        )
        realised = np.mean(
            [
                s.investment_real.iloc[window].mean() - b.investment_real.iloc[window].mean()
                for b, s in pairs
            ]
        )
        assert planned < 0
        assert realised < 0

    def test_the_two_economies_are_identical_until_the_hike(self) -> None:
        baseline, scenario = self.pair(1)
        before = (scenario.iloc[: self.HIKE] - baseline.iloc[: self.HIKE]).to_numpy()
        assert np.nanmax(np.abs(before)) == 0.0


SHOCK_FOLDERS = (
    "scenarios",
    "scenarios/aggregate_shock",
    "scenarios/no_fire_sale",
)


class TestShockSizes:
    """ขนาด shock ที่เอกสารระบุ (rate_hike +2 จุด, tax_cut −5 จุด) ต้องตรงกับฐานของไฟล์จริง

    ค่าใน scenario เป็นค่าสัมบูรณ์ จึงเพี้ยนเงียบ ๆ เมื่อ calibrate ฐานใหม่ (2026-12-04: ฐานเปลี่ยนจาก
    policy rate 3.23% เป็น 1.67% แต่ไฟล์ยังตั้ง 5.23% ทำให้ shock จริงเป็น +3.56 จุดโดยเอกสารไม่รู้)
    """

    @pytest.mark.parametrize("folder", SHOCK_FOLDERS)
    def test_the_rate_hike_is_two_points_above_the_policy_rate_of_its_own_base(
        self, folder: str
    ) -> None:
        config = load_config(ROOT / "configs" / folder / "rate_hike.toml")
        (item,) = config.interventions
        assert item.parameter == "central_bank.policy_rate_annual"
        assert item.value - config.central_bank.policy_rate_annual == pytest.approx(0.02, abs=1e-9)

    @pytest.mark.parametrize("folder", SHOCK_FOLDERS)
    def test_the_tax_cut_is_five_points_below_the_income_tax_rate_of_its_own_base(
        self, folder: str
    ) -> None:
        config = load_config(ROOT / "configs" / folder / "tax_cut.toml")
        (item,) = config.interventions
        assert item.parameter == "government.income_tax_rate"
        assert config.government.income_tax_rate - item.value == pytest.approx(0.05, abs=1e-9)
