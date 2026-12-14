"""Scenario สำเร็จรูปสำหรับหน้าสร้าง scenario ของ dashboard (Plan.md §7.8)

ตัวอย่างหนึ่งชุด = คำถามนโยบาย + รายการ intervention (parameter, ค่าใหม่, ช่วงเวลา) บนฐาน `calibrated.toml`
กดเลือกแล้ว dashboard เติมฟอร์มให้ ผู้ใช้แก้ค่าได้ก่อนรัน (ไม่รันเอง) ตัวอย่างไม่ได้เก็บผลลัพธ์ที่คาดไว้:
ผลมาจากการรันจริงเท่านั้น และป้ายความน่าเชื่อถือมาจาก `experiments/reliability.py` เหมือน scenario อื่น

ค่าเริ่ม (`start`) ว่างหมายถึงไตรมาสหลัง burn-in ของฐาน (ตามโปรโตคอล §7.1: ก่อน t₀ ต้องเหมือน baseline)
ส่วน `duration` ว่างหมายถึงถาวร ไม่งั้นคืนค่าเดิมหลังครบกี่ไตรมาส
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from abm.builder.scenarios import SLUG, InterventionDraft, Value
from abm.config import ModelConfig
from abm.reporting.reliability import intervention_notes

Group = Literal["fiscal", "monetary"]
GROUP_TITLES: dict[Group, str] = {"fiscal": "Fiscal", "monetary": "Monetary"}


@dataclass(frozen=True)
class PresetChange:
    """การเปลี่ยน parameter หนึ่งตัวของตัวอย่าง"""

    parameter: str
    value: Value
    duration: int | None = None  # ไตรมาส; None = ถาวร


@dataclass(frozen=True)
class Preset:
    slug: str  # ชื่อไฟล์ scenario ตั้งต้น (a–z, 0–9, _, -)
    title: str
    group: Group
    question: str  # คำถามนโยบายที่ตัวอย่างนี้ตอบ (ภาษาคน)
    changes: tuple[PresetChange, ...]
    horizon: int = 100  # ไตรมาสหลัง t₀ ที่รัน
    # มีผลใน docs/robustness/robustness_caiani.md สำหรับค่านี้พอดีบนฐาน calibrated.toml ปัจจุบัน
    # (2026-12-02: ฐานเปลี่ยนจาก calibrated_legacy.toml ผลเดิมของภาษี 15% / policy rate 5% ใช้ไม่ได้อีก
    # ผลใหม่ใช้ −5 / +2 จุด = ภาษี 13.74% / policy rate 3.67% (ปรับขนาดจริง 2026-12-04)
    # ซึ่งไม่ใช่ค่าของตัวอย่างใด)
    robustness_checked: bool = False


PRESETS: tuple[Preset, ...] = (
    Preset(
        "tax_cut_15",
        "Cut income tax → 15%",
        "fiscal",
        "What happens to GDP, employment, inflation and public debt if income tax is cut "
        "permanently?",
        (PresetChange("government.income_tax_rate", 0.15),),
    ),
    Preset(
        "tax_hike_25",
        "Raise income tax → 25%",
        "fiscal",
        "If income tax is raised permanently, how much does the budget balance improve, and "
        "what does it cost in GDP and employment?",
        (PresetChange("government.income_tax_rate", 0.25),),
    ),
    Preset(
        "tax_cut_temporary",
        "Cut income tax temporarily for 1 year",
        "fiscal",
        "Cut the tax to 15% for only 4 quarters, then restore it. How long do the effects last "
        "after the measure ends?",
        (PresetChange("government.income_tax_rate", 0.15, duration=4),),
    ),
    Preset(
        "benefit_up_50",
        "Raise unemployment benefit → 50% of the average wage",
        "fiscal",
        "Is expanding unemployment benefits worth the extra public debt, and how does it affect "
        "consumption?",
        (PresetChange("government.benefit_replacement_rate", 0.5),),
    ),
    Preset(
        "public_jobs_25",
        "Raise public employment → 25% of the labor force",
        "fiscal",
        "If the government hires more, how much does unemployment fall and how much does "
        "spending rise?",
        (PresetChange("government.public_employment_share", 0.25),),
    ),
    Preset(
        "gov_purchases_3pct",
        "Government buys from private firms → 3% of output",
        "fiscal",
        "Add demand directly from the government (starting from 0). What is the government "
        "spending multiplier?",
        (PresetChange("government.purchases_share", 0.03),),
    ),
    Preset(
        "tax_cut_benefit_up",
        "Cut tax + raise unemployment benefit (2 parameters)",
        "fiscal",
        "Two policies at once: do they reinforce or offset each other (compare with the two "
        "single examples above)?",
        (
            PresetChange("government.income_tax_rate", 0.15),
            PresetChange("government.benefit_replacement_rate", 0.5),
        ),
    ),
    Preset(
        "tax_cut_deficit_cap",
        "Cut tax under a deficit cap of 1% of GDP",
        "fiscal",
        "If the government must keep fiscal discipline at the same time, how do the effects of "
        "the tax cut on GDP and public debt change? "
        "(docs/archive/robustness.md: the effect on debt/GDP reverses direction with this cap)",
        (
            PresetChange("government.income_tax_rate", 0.15),
            PresetChange("government.fiscal_rule", "deficit_cap"),
            PresetChange("government.deficit_cap_ratio", 0.01),
        ),
    ),
    Preset(
        "rate_hike_5",
        "Raise the policy rate → 5%",
        "monetary",
        "If the policy rate is raised permanently, how much does short-run GDP fall (the effect "
        "relies almost entirely on the household saving channel: "
        "docs/archive/robustness.md)",
        (PresetChange("central_bank.policy_rate_annual", 0.05),),
    ),
)


def preset_by_slug(slug: str) -> Preset:
    for preset in PRESETS:
        if preset.slug == slug:
            return preset
    msg = f"No example named {slug!r}"
    raise KeyError(msg)


def resolve(preset: Preset, base: ModelConfig) -> list[InterventionDraft]:
    """intervention ของตัวอย่างบนฐาน `base`: เริ่มหลัง burn-in และคืนค่าเดิมเมื่อครบ `duration`"""
    start = base.simulation.burn_in
    return [
        InterventionDraft(
            parameter=change.parameter,
            value=change.value,
            start=start,
            end=None if change.duration is None else start + change.duration,
        )
        for change in preset.changes
    ]


def current_values(preset: Preset, base: ModelConfig) -> dict[str, Value]:
    """ค่าปัจจุบันของแต่ละ parameter ในฐาน (ไว้แสดง "ค่าเดิม → ค่าใหม่")"""
    values: dict[str, Value] = {}
    for change in preset.changes:
        section, _, name = change.parameter.partition(".")
        values[change.parameter] = getattr(getattr(base, section), name)
    return values


def has_warnings(preset: Preset) -> bool:
    """มีคำเตือนเรื่องความน่าเชื่อถือ (ช่องทางสินเชื่อ, ช่องทางที่ไม่มีแหล่งอ้างอิง ฯลฯ)"""
    return bool(intervention_notes((c.parameter, c.value) for c in preset.changes))


def free_name(slug: str, configs_dir: Path) -> str:
    """ชื่อ scenario ที่ยังไม่มีไฟล์ (`slug`, `slug-2`, `slug-3`, …): ไม่เขียนทับของเดิม"""
    taken = {p.stem for p in (configs_dir / "scenarios").glob("*.toml")}
    candidate, n = slug, 1
    while candidate in taken:
        n += 1
        candidate = f"{slug}-{n}"
    if not SLUG.fullmatch(candidate):
        msg = f"The name {candidate!r} does not match the scenario format"
        raise ValueError(msg)
    return candidate
