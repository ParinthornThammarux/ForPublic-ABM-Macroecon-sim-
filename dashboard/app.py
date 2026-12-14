"""Dashboard หน้าเดียว (Plan.md §7.6, §7.8, §7.9): `uv run abm dashboard`

ซ้าย: ตั้งค่าและรันการทดลอง (สร้าง scenario ใหม่หรือเลือกที่มี, ขนาด agent, seed, metric เพิ่มเติม, robustness)
พร้อมความคืบหน้าของงาน ขวา: ผลของการทดลองที่เลือก (ตัวเลขสรุป, ตารางทิศทาง, impulse response, baseline เทียบ
scenario, ตัวคูณสะสม, robustness) งานที่รันเสร็จแล้วจะถูกเลือกเป็นผลที่แสดงให้อัตโนมัติ

อ่านผลจาก `outputs/` (ตัวแปร `ABM_OUTPUTS`) และบันทึก scenario ที่ `configs/scenarios/` (`ABM_CONFIGS`)
ตัวเลขทุกตัวมาจาก `abm.experiments.results` ชุดเดียวกับรายงาน HTML กราฟสร้างใน `abm.reporting.viz`
"""

import os
import time
import tomllib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from abm.builder.jobs import (
    ACTIVE,
    JobBusyError,
    JobStatus,
    cancel_job,
    estimate_seconds,
    list_jobs,
    log_tail,
    read_status,
    start_job,
    start_robustness,
)
from abm.builder.presets import (
    GROUP_TITLES,
    PRESETS,
    Preset,
    current_values,
    free_name,
    preset_by_slug,
    resolve,
)
from abm.builder.scenarios import (
    POPULATION_PRESETS,
    InterventionDraft,
    ParameterInfo,
    PopulationDraft,
    ScenarioDraft,
    list_scenarios,
    metric_names,
    parameter_catalog,
    save_scenario,
    scenario_warnings,
    validate_draft,
)
from abm.config import ModelConfig, load_config
from abm.experiments import Ensemble
from abm.experiments.report import STANDARD_METRICS, WINDOWS, clip_windows, window_table
from abm.experiments.results import (
    ExperimentResult,
    discover,
    load_experiment,
)
from abm.experiments.robustness import RobustnessSpec, count_variants, scenario_spec_text
from abm.reporting import viz, viz_motion
from abm.reporting.glossary import (
    PARAMETER_TEXT,
    READING_GUIDE,
    SECTION_TEXT,
    parameter_help,
    parameter_label,
    percent_text,
    section_title,
    unit_text,
    window_text,
    years_text,
)
from abm.reporting.html_report import render_html_report

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS = ROOT_DIR / "docs"
KPI_METRICS = ("gdp_real", "unemployment_rate", "inflation_yoy", "government_debt_to_gdp")
GRID_DEFAULT = (
    "gdp_real",
    "consumption_real",
    "unemployment_rate",
    "inflation_yoy",
    "real_wage",
    "government_debt_to_gdp",
)
MULTIPLIER_METRICS = (
    "gdp_real",
    "gdp_nominal",
    "consumption_real",
    "investment_real",
    "government_deficit",
    "government_purchases_real",
)
CUSTOM = "Custom"
JOB_ICON = {"starting": "⏳", "running": "🏃", "done": "✅", "failed": "❌", "cancelled": "⏹"}
NEW, EXISTING = "Create new", "Use an existing scenario"

CSS = """
<style>
.block-container { padding-top: 1.6rem; max-width: 1560px; }
h1, h2, h3, h4 { letter-spacing: -.01em; }
.block-container h4 { margin-top: 1.5rem; }
.card { border: 1px solid rgba(128,128,128,.22); border-top: 3px solid rgba(128,128,128,.5);
        border-radius: 16px; padding: 14px 16px 12px; background: rgba(128,128,128,.05);
        box-shadow: 0 1px 3px rgba(0,0,0,.07); height: 100%; }
.card.up { border-top-color: var(--abm-blue); }
.card.down { border-top-color: var(--abm-red); }
.card .label { font-size: .84rem; opacity: .78; margin-bottom: 2px; }
.card .value { font-size: 1.7rem; font-weight: 650; line-height: 1.2; letter-spacing: -.01em;
               white-space: nowrap; }
.card .unit { font-size: .95rem; font-weight: 500; opacity: .7; margin-left: 3px; }
.card .spark { margin: 6px 0 2px; }
.card .sub { font-size: .78rem; opacity: .7; margin-top: 2px; }
.callout { border-left: 4px solid var(--abm-blue); background: rgba(128,128,128,.07);
           border-radius: 0 12px 12px 0; padding: 12px 18px; margin: 6px 0 16px;
           line-height: 1.85; }
.callout .quiet { opacity: .7; font-size: .9rem; }
.chip { display: inline-block; border: 1px solid rgba(128,128,128,.35); border-radius: 999px;
        padding: 2px 11px; margin: 0 6px 6px 0; font-size: .85rem; }
.tag { font-size: .75rem; opacity: .8; }
.step { display: flex; align-items: center; gap: .6rem; margin: 1.3rem 0 .3rem; }
.step .num { background: var(--abm-blue, #257de0); color: #fff; border-radius: 50%; width: 1.7rem;
             height: 1.7rem; display: inline-flex; align-items: center; justify-content: center;
             font-weight: 650; font-size: .95rem; flex: none; }
.step .ttl { font-weight: 650; font-size: 1.1rem; }
.guide dt { font-weight: 650; margin-top: .6rem; }
.guide dd { margin: 0 0 0 .2rem; opacity: .85; }
.hero h1 { margin-bottom: .2rem; letter-spacing: -.02em; }
.panel-title { font-weight: 650; margin: 14px 0 2px; }
.empty { border: 1px dashed rgba(128,128,128,.45); border-radius: 14px; padding: 48px 24px;
         text-align: center; opacity: .85; }
button[role="tab"] p { font-size: 1rem; font-weight: 600; }
</style>
"""


def theme_name() -> str:
    try:
        return str(st.context.theme.type or "light")
    except AttributeError, RuntimeError:
        return "light"


# --------------------------------------------------------------------------------------
# แคช


@st.cache_data(show_spinner=False)
def cached_experiment(directory: str, mtime: float) -> ExperimentResult:
    return load_experiment(Path(directory))


@st.cache_data(show_spinner=False)
def cached_report(directory: str, mtime: float) -> str:
    return render_html_report(cached_experiment(directory, mtime))


@st.cache_data(show_spinner="Loading ensemble…")
def cached_ensembles(directory: str, mtime: float) -> tuple[Ensemble, Ensemble]:
    return cached_experiment(directory, mtime).load_ensembles()


@st.cache_data(show_spinner="Preparing flows between sectors…")
def cached_flow_data(directory: str, mtime: float) -> viz_motion.FlowData:
    base, scen = cached_ensembles(directory, mtime)
    return viz_motion.flow_data(base, scen, cached_experiment(directory, mtime).meta.t0)


# --------------------------------------------------------------------------------------
# ซ้าย: ตั้งค่าและรัน


def touched_sections(parameters: Iterable[str]) -> dict[str, int]:
    """section → จำนวน parameter ที่ถูกแก้ (ไว้ไฮไลต์ภาคของโมเดล)"""
    counts: dict[str, int] = {}
    for parameter in parameters:
        section_name = parameter.split(".")[0]
        counts[section_name] = counts.get(section_name, 0) + 1
    return counts


def initial(key: str, **default: object) -> dict[str, object]:
    """ค่าเริ่มต้นของ widget เฉพาะเมื่อ key ยังไม่มีใน session state: ถ้าตั้งทั้งสองทาง (เช่น ตัวอย่างสำเร็จรูป
    เติมฟอร์มผ่าน state) Streamlit จะเตือนว่าค่า default กับค่าใน state ซ้อนกัน"""
    return {} if key in st.session_state else default


def value_input(info: ParameterInfo, key: str, where=st) -> bool | int | float | str:  # noqa: ANN001
    """ช่องกรอกค่าตามชนิดของ parameter (ค่าเริ่มต้น = ค่าปัจจุบันของ config ฐาน)"""
    if info.kind == "bool":
        return where.checkbox("New value", **initial(key, value=bool(info.current)), key=key)
    if info.kind == "choice" and info.choices:
        index = info.choices.index(str(info.current)) if str(info.current) in info.choices else 0
        return where.selectbox("New value", info.choices, **initial(key, index=index), key=key)
    if info.kind == "text":
        return where.text_input("New value", **initial(key, value=str(info.current)), key=key)
    low = None if info.lower is None or info.lower_strict else info.lower
    high = None if info.upper is None or info.upper_strict else info.upper
    if info.kind == "int":
        return int(
            where.number_input(
                "New value",
                **initial(key, value=int(info.current)),
                step=1,
                min_value=None if low is None else int(low),
                max_value=None if high is None else int(high),
                key=key,
            )
        )
    step = float(f"{max(abs(float(info.current)) * 0.05, 1e-4):.1g}")
    return float(
        where.number_input(
            "New value",
            **initial(key, value=float(info.current)),
            step=step,
            min_value=low,
            max_value=high,
            format="%.6g",
            key=key,
        )
    )


def population_input(base_config: ModelConfig) -> PopulationDraft | None:
    """ขนาด agent: ใช้ค่าของฐาน, ขนาดที่ใช้ calibrate หรือกำหนดเอง (None = ใช้ค่าของฐาน)"""
    choice = st.selectbox(
        "Size of the simulated economy (households / firms / banks)",
        [*POPULATION_PRESETS, CUSTOM],
        key="b-pop",
        help=(
            "A smaller size runs faster but each run is noisier, and the defaults are only "
            "tuned at full size"
        ),
    )
    if choice != CUSTOM:
        changes = POPULATION_PRESETS[choice]
        return PopulationDraft(**changes) if changes else None
    current = base_config.population
    fields = [
        ("n_households", "Households"),
        ("n_cfirms", "C-firm"),
        ("n_kfirms", "K-firm"),
        ("n_banks", "bank"),
    ]
    columns = st.columns(2)
    values = {
        name: int(
            columns[i % 2].number_input(
                label,
                0 if name == "n_kfirms" else 1,
                value=int(getattr(current, name)),
                step=1,
                key=f"b-pop-{name}",
            )
        )
        for i, (name, label) in enumerate(fields)
    }
    return PopulationDraft(**values)


def scenario_preview(
    items: list[InterventionDraft], catalog: dict[str, ParameterInfo], horizon: int
) -> None:
    """ภาพของ scenario ที่กำลังสร้าง: แถบเวลาของแต่ละ parameter และภาคของโมเดลที่ถูกแตะ"""
    pal = viz.palette(theme_name())
    rows = [
        viz.TimelineRow(i.parameter, catalog[i.parameter].current, i.value, i.start, i.end)
        for i in items
    ]
    with st.expander("Scenario overview", expanded=True):
        st.plotly_chart(
            viz.intervention_timeline(rows, min(i.start for i in items) + horizon, pal),
            width="stretch",
            key="b-timeline",
            config={"displayModeBar": False},
        )
        st.markdown(
            viz.sector_map_svg(touched_sections(i.parameter for i in items), pal),
            unsafe_allow_html=True,
        )


def apply_preset(slug: str, configs: str) -> None:
    """เติมฟอร์มสร้าง scenario ด้วยตัวอย่างสำเร็จรูป (ใช้เป็น `on_click`: รันก่อนวาด widget ของ rerun
    ถัดไป จึงตั้งค่า session state ของ widget ได้) ไม่รันเอง ผู้ใช้แก้ค่าได้ก่อนกด **รัน**"""
    preset = preset_by_slug(slug)
    configs_dir = Path(configs)
    state = st.session_state
    state["b-base"] = "calibrated"
    state["b-pop"] = next(iter(POPULATION_PRESETS))
    state["b-n"] = len(preset.changes)
    state["b-name"] = free_name(preset.slug, configs_dir)
    state["b-desc"] = preset.question
    state["b-horizon"] = preset.horizon
    for i, item in enumerate(resolve(preset, load_config(configs_dir / "calibrated.toml"))):
        state[f"b-{i}-sec"] = item.parameter.split(".")[0]
        state[f"b-{i}-param"] = item.parameter
        state[f"b-{i}-value-{item.parameter}"] = item.value
        state[f"b-{i}-start"] = item.start
        state[f"b-{i}-end"] = item.end or 0
    st.toast(f"Loaded “{preset.title}”. You can edit the values before running")


def preset_card(preset: Preset, base: ModelConfig, configs: Path) -> None:
    olds = current_values(preset, base)
    lines = []
    for change, item in zip(preset.changes, resolve(preset, base), strict=True):
        name = parameter_label(change.parameter).split(" (")[0]
        old, new = olds[change.parameter], change.value
        if isinstance(old, float) or isinstance(new, float):
            old, new = f"{old:.4g}", f"{new:.4g}"
        scope = "" if item.end is None else f" (temporary, {item.end - item.start} quarters)"
        lines.append(f"{name}: {old} → **{new}**{scope}")
    with st.container(border=True):
        head = st.columns([3, 1], vertical_alignment="center")
        head[0].markdown(f"**{preset.title}**")
        head[1].button(
            "Use",
            key=f"preset-{preset.slug}",
            on_click=apply_preset,
            args=(preset.slug, str(configs)),
            width="stretch",
        )
        st.caption(preset.question)
        st.markdown("  \n".join(lines))
        st.caption("Robustness checked" if preset.robustness_checked else "Robustness not checked")


def preset_gallery(configs: Path) -> None:
    """ตัวอย่างสำเร็จรูปแยกตามกลุ่มนโยบาย: กด **ใช้** เพื่อเติมฟอร์มด้านล่าง

    การ์ดอยู่ในกล่องเลื่อนความสูงคงที่ (ไม่ดันฟอร์มลงไปไกล) และแกลเลอรีพับเองหลังเลือกตัวอย่างแล้ว
    (เมื่อฟอร์มมีชื่ออยู่) เพื่อให้เห็นฟอร์มที่เติมแล้วทันที"""
    base = load_config(configs / "calibrated.toml")
    with st.expander(
        "Start from a ready-made example", expanded=not st.session_state.get("b-name")
    ):
        st.caption(
            "Press **Use** to fill the form below. You can edit values or add parameters before "
            "running"
        )
        tabs = st.tabs(list(GROUP_TITLES.values()))
        for tab, group in zip(tabs, GROUP_TITLES, strict=True):
            with tab, st.container(height=420, border=False):
                for preset in (p for p in PRESETS if p.group == group):
                    preset_card(preset, base, configs)


def section_of(path: str | None) -> str | None:
    return path.split(".")[0] if path else None


def options_in(catalog: dict[str, ParameterInfo], section: str) -> list[str]:
    """parameter ของหมวดหนึ่ง เรียงตามลำดับในพจนานุกรม (ตัวที่เป็นนโยบายโดยตรงก่อน)"""
    rank = {path: i for i, path in enumerate(PARAMETER_TEXT)}
    found = [p for p in catalog if section_of(p) == section]
    return sorted(found, key=lambda p: rank.get(p, len(rank)))


def step_heading(number: str, title: str, hint: str = "") -> None:
    st.markdown(
        f'<div class="step"><span class="num">{number}</span>'
        f'<span class="ttl">{title}</span></div>',
        unsafe_allow_html=True,
    )
    if hint:
        st.caption(hint)


def change_text(info: ParameterInfo, value: object) -> str:
    """ค่าใหม่เทียบค่าเดิมเป็นคำ: "= 15% (ต่ำกว่าเดิม 26.8%)" ว่างเมื่อไม่ใช่ตัวเลข"""
    old = info.current
    numeric = (
        isinstance(value, int | float)
        and isinstance(old, int | float)
        and not isinstance(value, bool)
    )
    if not numeric:
        return ""
    parts = [percent_text(value, info.unit)] if percent_text(value, info.unit) else []
    if old:
        change = (value - old) / abs(old) * 100  # type: ignore[operator]
        if round(change, 1) != 0:
            parts.append(f"{'higher' if change > 0 else 'lower'} than before by {abs(change):.1f}%")
        else:
            parts.append("unchanged")
    return " · ".join(parts)


def parameter_block(
    i: int, count: int, catalog: dict[str, ParameterInfo], burn_in: int
) -> InterventionDraft:
    """ช่องแก้ค่าหนึ่งรายการ: หมวด → ค่า → คำอธิบาย → ค่าใหม่/ช่วงเวลา"""
    state = st.session_state
    sec_key, param_key = f"b-{i}-sec", f"b-{i}-param"
    if sec_key not in state:
        state[sec_key] = section_of(state.get(param_key)) or "government"
    with st.container(border=True):
        st.markdown(f"**{'Parameter to change' if count == 1 else f'Parameter {i + 1}'}**")
        section = st.selectbox(
            "Section",
            [name for name in SECTION_TEXT if options_in(catalog, name)],
            format_func=section_title,
            key=sec_key,
            help="Choose a section first, then the parameter to change in it",
        )
        options = options_in(catalog, section)
        if state.get(param_key) not in options:
            state.pop(param_key, None)  # เปลี่ยนหมวดแล้วค่าเดิมไม่อยู่ในหมวดใหม่: เริ่มที่ตัวแรก
        path = st.selectbox(
            "Parameter to change",
            options,
            format_func=parameter_label,
            key=param_key,
            help="You can type to search. The technical name is shown under the box",
        )
        info = catalog[path]
        st.caption(f"`{path}`")
        if parameter_help(path):
            st.markdown(parameter_help(path))
        bounds = f" · allowed: {info.bounds_text}" if info.bounds_text else ""
        hint = percent_text(info.current, info.unit)
        st.caption(
            f"Current value **{info.current}**{f' ({hint[2:]})' if hint else ''}{bounds} · "
            f"unit: {unit_text(info.unit)}",
            help=f"Source: {info.source}",
        )
        columns = st.columns([1.3, 1, 1.1])
        value = value_input(info, key=f"b-{i}-value-{path}", where=columns[0])
        start = int(
            columns[1].number_input(
                "Start at quarter",
                min_value=0,
                **initial(f"b-{i}-start", value=burn_in),
                key=f"b-{i}-start",
                help="The quarter the policy takes effect. It cannot be before quarter "
                f"{burn_in} (the first part of the simulation is a settling-in period and is "
                "discarded)",
            )
        )
        end = int(
            columns[2].number_input(
                "Until quarter",
                min_value=0,
                **initial(f"b-{i}-end", value=0),
                key=f"b-{i}-end",
                help=(
                    "0 = permanent. A number restores the old value at that quarter (a "
                    "temporary policy)"
                ),
            )
        )
        change = change_text(info, value)
        if change:
            st.caption(f"New value {change}")
    return InterventionDraft(parameter=path, value=value, start=start, end=end or None)


def builder_form(configs: Path) -> ScenarioDraft | None:
    """ฟอร์มสร้าง scenario: ชื่อ + จำนวนค่าที่แก้ + ช่องแก้ค่าแต่ละรายการ ส่วนขั้นสูงอยู่ในกล่องพับ
    คืน draft (None ถ้ากรอกยังไม่ครบหรือชนิดไม่ถูก)"""
    # ค่าที่อยู่ในกล่องขั้นสูงแต่ต้องใช้ก่อนวาด widget: อ่านจาก state (ค่าจาก rerun ก่อนหน้า)
    base = st.session_state.get("b-base", "calibrated")
    base_config = load_config(configs / f"{base}.toml")
    catalog = {p.path: p for p in parameter_catalog(base_config)}
    head = st.columns([2, 1], vertical_alignment="bottom")
    name = head[0].text_input(
        "Scenario name",
        key="b-name",
        placeholder="e.g. tax_cut_15",
        help="Use only a–z, 0–9, _ or -. This is the file name saved in configs/scenarios/",
    )
    count = int(
        head[1].number_input(
            "How many parameters to change at once",
            1,
            10,
            **initial("b-n", value=1),
            key="b-n",
            help=(
                "You can combine several policies (up to 10), e.g. cut tax + raise unemployment "
                "benefit"
            ),
        )
    )
    items = [
        parameter_block(i, count, catalog, base_config.simulation.burn_in) for i in range(count)
    ]
    with st.expander("Advanced: length, size of the simulated economy, simulation base"):
        description = st.text_input("Note (optional)", key="b-desc")
        columns = st.columns(2)
        columns[0].selectbox(
            "Simulation base",
            ["calibrated", "baseline"],
            key="b-base",
            format_func=lambda b: {
                "calibrated": "calibrated (tuned to pass the stylized facts: recommended)",
                "baseline": "baseline (not tuned)",
            }[b],
            help=(
                "The starting parameters of the simulated economy before the policy (Plan.md §8 "
                "Phase 8)"
            ),
        )
        horizon = int(
            columns[1].number_input(
                "Quarters to simulate after the policy starts",
                20,
                600,
                **initial("b-horizon", value=100),
                key="b-horizon",
                help=(
                    "Shorter runs are faster (results match a long run exactly). "
                    "The report looks at results up to quarter 39"
                ),
            )
        )
        population = population_input(base_config)
    scenario_preview(items, catalog, horizon)
    try:
        return ScenarioDraft(
            name=name,
            description=description,
            base=base,
            horizon=horizon,
            population=population,
            interventions=items,
        )
    except ValueError:
        return None


def run_options() -> dict:
    """ตัวเลือกการรันที่ไม่ใช่จำนวน seed: seed แรก, process ขนาน, ตัวคูณสะสม, metric เพิ่มเติม"""
    columns = st.columns(2)
    seed_start = int(
        columns[0].number_input(
            "First seed",
            0,
            value=1,
            key="r-seed",
            help=(
                "The first run uses this seed and each next run adds 1. Keep the value to "
                "reproduce results"
            ),
        )
    )
    jobs = columns[1].selectbox(
        "CPU cores to use",
        [-1, 1, 2, 4, 8],
        format_func=lambda j: "all cores" if j < 0 else str(j),
        key="r-jobs",
    )
    multiplier = None
    if st.checkbox(
        "Compute the cumulative multiplier (sum of differences in y ÷ sum of differences in x)",
        key="r-mult",
    ):
        pair = st.columns(2)
        y = pair[0].selectbox("y (numerator)", MULTIPLIER_METRICS, key="r-my")
        x = pair[1].selectbox("x (denominator)", MULTIPLIER_METRICS, index=4, key="r-mx")
        multiplier = (y, x)
    extra = st.multiselect(
        "Other variables to compare",
        [m for m in metric_names() if m not in STANDARD_METRICS],
        format_func=viz.metric_label,
        key="r-extra",
    )
    return {
        "jobs": int(jobs),
        "seed_start": seed_start,
        "multiplier": multiplier,
        "extra": tuple(extra),
    }


def robustness_panel(configs: Path, root: Path, scenario: Path) -> None:
    """ตรวจ robustness ของ scenario ที่เลือก (variant ชุดเดียวกับ robustness/policy.toml: Plan.md §7.7)"""
    template = configs / "robustness" / "policy.toml"
    ranges = configs / "calibration" / "phase8.toml"
    with st.expander("Check how robust the result is (robustness: slow, tens of minutes)"):
        if not (template.is_file() and ranges.is_file()):
            st.info(
                "`robustness/policy.toml` and `calibration/phase8.toml` were not found in the "
                "config"
            )
            return
        n_seeds = int(st.number_input("Seeds per variant", 2, 200, 20, key="rb-seeds"))
        text = scenario_spec_text(template, scenario, ranges, f"{scenario.stem}-robustness")
        text = text.replace("n_seeds = 20", f"n_seeds = {n_seeds}", 1)
        try:
            spec = RobustnessSpec.model_validate(tomllib.loads(text))
            n_variants = count_variants(spec, load_config(scenario), scenario.stem)
        except ValueError as error:
            st.info(
                "Robustness can only be checked for scenarios whose base is calibrated.toml "
                f"(the parameter range must cover the base value): {str(error).splitlines()[0]}"
            )
            return
        periods = load_config(scenario).simulation.periods
        estimate = estimate_seconds(root, n_variants * n_seeds, min(periods, 340))
        st.caption(
            f"{n_variants} variant × {n_seeds} seed × 2 arm"
            + (f" ≈ {estimate / 60:.0f} min" if estimate else "")
            + " · does the direction of the effect stay the same when parameters/behavior change?"
        )
        if st.button("Run robustness check", key="rb-start"):
            try:
                directory = start_robustness(scenario, root, text, n_variants)
            except JobBusyError as error:
                st.error(str(error))
            else:
                st.session_state["watch"] = directory.name
                st.success(f"Started: {directory.name}")


def setup_panel(configs: Path, root: Path) -> None:
    st.markdown("### Set up the experiment")
    st.caption(
        "Simulate the economy two ways with the same random numbers: one where nothing is done "
        "(baseline) "
        "and one with your policy, then see how much they differ"
    )
    job_card(root)
    step_heading("1", "Choose a starting policy")
    mode = st.radio(
        "Where the scenario comes from",
        [NEW, EXISTING],
        horizontal=True,
        key="mode",
        label_visibility="collapsed",
    )
    scenario_path: Path | None = None
    draft: ScenarioDraft | None = None
    errors: list[str] = []
    if mode == NEW:
        preset_gallery(configs)
        step_heading(
            "2",
            "Adjust the policy",
            "Edit the values you want, or add other parameters at the same time",
        )
        draft = builder_form(configs)
        if draft is None:
            errors = ["Fill in every field"]
        else:
            saved = configs / "scenarios" / f"{draft.name}.toml"
            if draft.name and draft.name == st.session_state.get("last_saved") and saved.exists():
                scenario_path = saved
                st.success(f"Saved `{saved.name}` (press **Run** to run it)")
            else:
                errors = validate_draft(draft, configs) if draft.name else ["Enter a scenario name"]
                for warning in scenario_warnings(draft, configs):
                    st.warning(warning)
    else:
        scenarios = list_scenarios(configs)
        if not scenarios:
            st.info("There is no scenario in `configs/scenarios/` yet. Create one above")
        else:
            names = [p.stem for p in scenarios]
            last = st.session_state.get("last_saved")
            index = st.selectbox(
                "Choose a scenario you created before",
                range(len(names)),
                format_func=lambda i: names[i],
                index=names.index(last) if last in names else 0,
                key="r-scenario",
            )
            scenario_path = scenarios[index]
    config = None
    if scenario_path is not None or draft is not None:
        config = load_config(scenario_path or configs / f"{draft.base}.toml")  # type: ignore[union-attr]
        if draft is not None and scenario_path is None:
            config = config.model_copy(
                update={
                    "simulation": config.simulation.model_copy(update={"periods": draft.periods})
                }
            )
    for error in errors if mode == NEW and draft is not None else []:
        st.error(error)
    ready = config is not None and not (mode == NEW and errors)
    step_heading("3", "Run the simulation")
    row = st.columns([1, 1.5], vertical_alignment="bottom")
    runs = int(
        row[0].number_input(
            "Number of simulation runs",
            2,
            1000,
            100,
            key="r-runs",
            help="Each run uses different random numbers (seed). More runs give more certain "
            "results (narrower confidence intervals) but take longer. "
            "We suggest 20 runs to try things out and 100 runs for results you will actually use",
        )
    )
    clicked = row[1].button(
        "▶ Run the simulation", type="primary", key="run", disabled=not ready, width="stretch"
    )
    estimate = estimate_seconds(root, runs, config.simulation.periods) if config else None
    if estimate:
        st.caption(f"About {estimate / 60:.0f} min (based on the time of earlier runs)")
    elif not ready:
        st.caption("Cannot run yet: fix the red messages above first")
    with st.expander("Advanced run options"):
        options = {"runs": runs, **run_options()}
    if clicked:
        launch(configs, root, draft if mode == NEW else None, scenario_path, options)
    if scenario_path is not None:
        robustness_panel(configs, root, scenario_path)


def launch(
    configs: Path,
    root: Path,
    draft: ScenarioDraft | None,
    scenario_path: Path | None,
    options: dict,
) -> None:
    """บันทึก scenario ใหม่ (ถ้าเป็นแบบสร้างใหม่และยังไม่บันทึก) แล้วเริ่มงานรัน"""
    try:
        if draft is not None and scenario_path is None:
            scenario_path = save_scenario(draft, configs)
            st.session_state["last_saved"] = scenario_path.stem
        assert scenario_path is not None
        directory = start_job(
            scenario_path,
            root,
            options["runs"],
            options["jobs"],
            options["seed_start"],
            options["multiplier"],
            options["extra"],
        )
    except JobBusyError as error:
        st.error(str(error))
    except (ValueError, OSError) as error:
        st.error(str(error))
    else:
        st.session_state["watch"] = directory.name
        st.toast(f"Started: {directory.name}")
        st.rerun()


# --------------------------------------------------------------------------------------
# งานที่รัน


def format_duration(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes} min {sec} s" if minutes else f"{sec} s"


def show_job(directory: Path, status: JobStatus) -> None:
    with st.container(border=True):
        st.markdown(f"{JOB_ICON.get(status.state, '')} **{directory.name}** · {status.state}")
        st.progress(
            min(status.fraction, 1.0),
            text=(
                f"variant {status.done}/{status.total}: {status.phase or 'starting'}"
                if status.kind == "robustness"
                else f"{status.phase or 'starting'}: {status.done}/{status.total} run"
            ),
        )
        elapsed = (status.finished or time.time()) - status.started
        eta = status.eta_seconds()
        caption = f"Elapsed {format_duration(elapsed)}"
        if eta is not None:
            caption += f" · about {format_duration(eta)} left"
        st.caption(caption)
        if status.message:
            (st.error if status.state == "failed" else st.info)(status.message)
        if status.state in ACTIVE and st.button("Cancel", key=f"cancel-{directory.name}"):
            cancel_job(directory)
            st.rerun()
        with st.expander("log"):
            st.code(log_tail(directory) or "(empty)")


def _job_card(root: Path) -> None:
    watch = st.session_state.get("watch")
    jobs = list_jobs(root)
    active = [(d, s) for d, s in jobs if s.state in ACTIVE]
    if watch and not active:
        status = read_status(root / watch)
        st.session_state.pop("watch", None)
        if status is not None and status.state == "done" and status.kind != "robustness":
            st.session_state["focus"] = watch
            st.rerun()
    for directory, status in active:
        show_job(directory, status)
    recent = [(d, s) for d, s in jobs if s.state not in ACTIVE][:3]
    if recent and not active:
        failed = [(d, s) for d, s in recent if s.state in ("failed", "cancelled")][:1]
        for directory, status in failed:
            show_job(directory, status)


def job_card(root: Path) -> None:
    """ความคืบหน้างานที่กำลังรัน (ดึงสถานะทุก 2 วินาทีเฉพาะเมื่อมีงานรันอยู่)"""
    active = any(s.state in ACTIVE for _, s in list_jobs(root))
    st.fragment(run_every="2s" if active else None)(_job_card)(root)


# --------------------------------------------------------------------------------------
# ขวา: ผล


def kpi_card(
    result: ExperimentResult, metric: str, window: tuple[int, int], pal: viz.Palette
) -> str:
    """การ์ดตัวเลขสรุปของ metric: ผลเฉลี่ยในช่วง, ความไม่แน่นอน และ sparkline"""
    c = result.comparisons.get(metric)
    if c is None:
        return ""
    effect = viz.window_effect(c, window)
    arrow = {"up": "▲", "down": "▼", "flat": "●"}[effect.direction]
    factor, unit = viz.display_scale(metric, c.mode)
    digits = viz.effect_digits(metric)
    note = "clear effect ✱" if effect.significant else "cannot tell if there is an effect"
    return (
        f'<div class="card {effect.direction}"><div class="label">'
        f"{viz.metric_label(metric)}</div>"
        f'<div class="value">{arrow} {effect.mean * factor:+.{digits}f}'
        f'<span class="unit">{unit.strip()}</span></div>'
        f'<div class="spark">{viz.sparkline_svg(c, window, pal)}</div>'
        f'<div class="sub">uncertainty ± {effect.half_width * factor:.{digits}f}{unit}'
        f" · {note}</div></div>"
    )


@st.cache_data(show_spinner=False)
def _level_means(directory: str, stamp: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """ค่าเฉลี่ยข้าม seed ราย period ของ (baseline, scenario) ของ metric ที่แสดงเป็นค่าจริง (Gini) ไม่ใช่ผลต่าง
    `stamp` = เวลาแก้ไฟล์ผล ใช้ให้ cache หมดอายุเมื่อรันผลใหม่ทับโฟลเดอร์เดิม"""
    root = Path(directory)
    baseline, scenario = Ensemble.load(root / "baseline"), Ensemble.load(root / "scenario")
    return {
        metric: (
            np.nanmean(baseline.metric(metric), axis=0),
            np.nanmean(scenario.metric(metric), axis=0),
        )
        for metric in viz.LEVEL_METRICS
        if metric in baseline.columns
    }


def level_means(result: ExperimentResult) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    stamp = (result.directory / "experiment.json").stat().st_mtime
    return _level_means(str(result.directory), stamp)


def result_header(result: ExperimentResult) -> None:
    meta = result.meta
    st.markdown(f'<div class="hero"><h1>{meta.name}</h1></div>', unsafe_allow_html=True)
    chips = "".join(
        f'<span class="chip" title="{i.parameter}">{parameter_label(i.parameter)}: {i.before} → '
        f"<b>{i.value}</b> · from quarter {i.start}"
        f"{'' if i.end is None else f' to {i.end}'}</span>"
        for i in meta.interventions
    )
    crn = (
        "✓ same random numbers (CRN passed)"
        if meta.pre_t0_max_abs == 0.0
        else f"✗ CRN broken ({meta.pre_t0_max_abs:.2g})"
    )
    chips += f'<span class="chip">{len(meta.seeds)} runs · {meta.n_periods} quarters · {crn}</span>'
    st.markdown(chips, unsafe_allow_html=True)
    if meta.pre_t0_max_abs != 0.0:
        st.error(
            "CRN broken: the two sides differ before the policy starts (max "
            f"{meta.pre_t0_max_abs:.3g}), "
            "so the results cannot be interpreted"
        )
    with st.expander("How to read this page"):
        st.markdown(
            '<dl class="guide">'
            + "".join(
                f"<dt>{term}</dt><dd>{meaning}</dd>"
                for term, meaning in READING_GUIDE
                if "Reliability" not in term
            )
            + "</dl>",
            unsafe_allow_html=True,
        )


def section(title: str, caption: str = "") -> None:
    st.markdown(f"#### {title}")
    if caption:
        st.caption(caption)


def summary_callout(result: ExperimentResult, window: tuple[int, int], name: str) -> str:
    """สรุปผลของช่วงที่เลือกเป็นประโยค: ผลที่ชัดเจนทางสถิติ (เรียงตามความชัด) และที่ยังบอกไม่ได้"""
    found, quiet = viz.plain_summary(result.comparisons, window, GRID_DEFAULT)
    parts = []
    if found:
        parts.append(
            f"<b>Summary, {name}</b>, compared with the no-policy case (baseline): "
            + " · ".join(f"<b>{item}</b>" for item in found)
        )
    else:
        parts.append(
            f"<b>Summary, {name}</b>: cannot tell whether this policy affects the main variables"
        )
    if quiet:
        parts.append(
            '<span class="quiet">Cannot tell whether there is an effect: '
            + " · ".join(quiet)
            + "</span>"
        )
    return f'<div class="callout">{"<br>".join(parts)}</div>'


def kpi_section(result: ExperimentResult, pal: viz.Palette) -> None:
    horizon = next(iter(result.comparisons.values())).mean.size - result.meta.t0
    windows = clip_windows(WINDOWS, horizon)
    names = [f"Q{lo}–{hi - 1}" for lo, hi in windows]
    texts = {name: window_text(lo, hi) for name, (lo, hi) in zip(names, windows, strict=True)}
    st.caption("Which period after the policy start to look at")
    chosen = st.radio(
        "Period after the policy start",
        names,
        index=len(names) - 1,
        horizontal=True,
        key="kpi-window",
        format_func=texts.get,
        label_visibility="collapsed",
    )
    window = windows[names.index(chosen)]
    st.markdown(summary_callout(result, window, years_text(*window)), unsafe_allow_html=True)
    metrics = [m for m in KPI_METRICS if m in result.comparisons]
    columns = st.columns(len(metrics))
    for column, metric in zip(columns, metrics, strict=True):
        column.markdown(kpi_card(result, metric, window, pal), unsafe_allow_html=True)


def impulse_section(result: ExperimentResult, pal: viz.Palette) -> None:
    section(
        "How the effect changes over time",
        "The difference of the scenario from baseline in each quarter (mean over all runs) · "
        "blue band = 95% confidence interval "
        "· vertical dotted line = the quarter the policy starts",
    )
    available = list(result.comparisons)
    default = [m for m in GRID_DEFAULT if m in available]
    metrics = st.multiselect(
        "metric",
        available,
        default=default,
        format_func=viz.metric_label,
        key="metrics",
        label_visibility="collapsed",
    )
    for row in range(0, len(metrics), 2):
        columns = st.columns(2)
        for column, metric in zip(columns, metrics[row : row + 2], strict=False):
            c = result.comparisons[metric]
            with column:
                st.plotly_chart(
                    viz.impulse_figure(c, viz.metric_label(metric), pal),
                    width="stretch",
                    key=f"ir-{metric}",
                    config={"displayModeBar": False},
                )


def paths_section(result: ExperimentResult, pal: viz.Palette) -> None:
    section("baseline vs scenario", "Mean across seeds and the 5–95% range, for any metric")
    base, scen = cached_ensembles(str(result.directory), result.directory.stat().st_mtime)
    columns = [c for c in base.columns if not viz_motion.is_flow_column(c)]
    metric = st.selectbox(
        "metric",
        columns,
        index=columns.index("gdp_real"),
        format_func=viz.metric_label,
        key="paths-metric",
        label_visibility="collapsed",
    )
    st.plotly_chart(
        viz.paths_figure(
            base.metric(metric), scen.metric(metric), result.meta.t0, viz.metric_label(metric), pal
        ),
        width="stretch",
        key="paths",
        config={"displayModeBar": False},
    )


def flow_section(result: ExperimentResult, pal: viz.Palette) -> None:
    section(
        "Flows between sectors",
        "How money flows between sectors under the policy: press ▶ or drag the slider to a "
        "quarter of interest · "
        "line thickness = size of the flow as % of quarterly GDP (mean over runs and a "
        "4-quarter moving average)",
    )
    directory, mtime = str(result.directory), result.directory.stat().st_mtime
    base, scen = cached_ensembles(directory, mtime)
    if not (viz_motion.has_flow_data(base) and viz_motion.has_flow_data(scen)):
        st.info(
            "This result was run before the model recorded flows by sector, so it cannot be shown. "
            "Re-run this scenario (the same name is fine) and this chart will appear"
        )
        return
    view = st.radio(
        "View",
        list(viz_motion.VIEW_LABELS),
        format_func=viz_motion.VIEW_LABELS.get,
        horizontal=True,
        key="flow-view",
    )
    horizon = min(60, result.meta.n_periods - result.meta.t0 - 1)
    st.plotly_chart(
        viz_motion.flow_network_figure(cached_flow_data(directory, mtime), view, pal, last=horizon),
        width="stretch",
        key=f"flow-{view}",
        config={"displayModeBar": False},
    )
    st.caption(
        "Firm investment (firm → firm) is not shown because it does not cross sectors · dashed "
        "= lines passing through banks or the central bank"
    )


def phase_section(result: ExperimentResult, pal: viz.Palette) -> None:
    section(
        "Economic cycles",
        "The path of two variables plotted against each other (mean over runs, 4-quarter moving "
        "average) · "
        "dotted gray = baseline · blue = scenario from the quarter the policy starts · ◆ = "
        "policy start",
    )
    base, scen = cached_ensembles(str(result.directory), result.directory.stat().st_mtime)
    custom = "Choose variables yourself"
    plane = st.selectbox(
        "Relationship",
        [*viz_motion.PHASE_PLANES, custom],
        key="phase-plane",
        label_visibility="collapsed",
    )
    if plane == custom:
        options = [
            c
            for c in (*base.columns, *viz_motion.DERIVED_METRICS)
            if not viz_motion.is_flow_column(c)
        ]
        left, right = st.columns(2)
        x_metric = left.selectbox(
            "Horizontal axis",
            options,
            index=options.index("unemployment_rate"),
            format_func=viz_motion.phase_metric_label,
            key="phase-x",
        )
        y_metric = right.selectbox(
            "Vertical axis",
            options,
            index=options.index("inflation_yoy"),
            format_func=viz_motion.phase_metric_label,
            key="phase-y",
        )
    else:
        x_metric, y_metric = viz_motion.PHASE_PLANES[plane]
    horizon = min(60, result.meta.n_periods - result.meta.t0 - 1)
    st.plotly_chart(
        viz_motion.phase_figure(base, scen, result.meta.t0, x_metric, y_metric, pal, last=horizon),
        width="stretch",
        key="phase",
        config={"displayModeBar": False},
    )


def motion_section(result: ExperimentResult, pal: viz.Palette) -> None:
    flow_section(result, pal)
    phase_section(result, pal)


def sensitivity_dirs(root: Path) -> list[Path]:
    """โฟลเดอร์ผล Morris/Sobol ใต้ root (มี `indices.csv`) ใหม่สุดก่อน"""
    found = [p.parent for p in root.glob("*/indices.csv")]
    return sorted(found, key=lambda p: (p / "indices.csv").stat().st_mtime, reverse=True)


def sensitivity_section(root: Path, pal: viz.Palette) -> None:
    directories = sensitivity_dirs(root)
    if not directories:
        return
    section(
        "Which parameters affect the result most",
        "Results of Morris/Sobol screening of the whole model (independent of the selected "
        "scenario) · "
        "use it to see which parameter's uncertainty to be careful about when interpreting "
        "policy results",
    )
    chosen = st.selectbox(
        "Analysis result", directories, format_func=lambda p: p.name, key="sens-dir"
    )
    indices = pd.read_csv(chosen / "indices.csv")
    if viz_motion.sensitivity_kind(indices) is None:
        st.info("This indices.csv is not in a recognized Morris or Sobol format")
        return
    outputs = list(dict.fromkeys(indices["output"]))
    output = st.selectbox(
        "Variable measured",
        outputs,
        format_func=viz_motion.output_label,
        key="sens-output",
    )
    figure = viz_motion.tornado_figure(indices, output, pal)
    if figure is not None:
        st.plotly_chart(figure, width="stretch", key="tornado", config={"displayModeBar": False})


def robustness_dirs(root: Path, name: str) -> list[Path]:
    found = [p for p in root.glob(f"{name}-robustness*") if (p / "variants.csv").is_file()]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def robustness_section(root: Path, result: ExperimentResult, pal: viz.Palette) -> None:
    directories = robustness_dirs(root, result.meta.name)
    if not directories:
        st.info(
            "**Robustness** = try many different parameter values and model assumptions and see "
            "whether the "
            "**direction** of the result stays the same. This scenario has not been checked "
            "yet: choose it on the left and open "
            "**Check how robust the result is** (takes tens of minutes)"
        )
        return
    section(
        "Robustness of the result",
        "Try changing parameter values and model assumptions · each row = one variant · "
        "blue = same direction as before · red = reversed direction (only variables whose main "
        "effect is statistically clear)",
    )
    directory = directories[0]
    table = pd.read_csv(directory / "variants.csv")
    scenario = result.meta.name
    figure = viz.robustness_matrix(table, scenario, pal)
    if figure is None:
        st.info("Nothing to show: the base result is not significant or every variant failed")
    else:
        st.plotly_chart(figure, width="stretch", key="robustness", config={"displayModeBar": False})
    report = directory / "report.md"
    if report.is_file():
        with st.expander("Robustness report"):
            st.markdown(report.read_text(encoding="utf-8"))


def results_panel(root: Path) -> None:
    experiments = discover(root)
    if not experiments:
        st.markdown(
            '<div class="empty"><h3>No experiment results yet</h3>'
            "<b>1</b> choose an example policy on the left (or build your own) → <b>2</b> "
            "adjust the values → "
            "<b>3</b> press <b>Run the simulation</b><br>Results appear here automatically when "
            "the run finishes</div>",
            unsafe_allow_html=True,
        )
        return
    experiments = sorted(
        experiments, key=lambda p: (p / "experiment.json").stat().st_mtime, reverse=True
    )
    names = [p.name for p in experiments]
    focus = st.session_state.pop("focus", None)
    if focus in names:  # งานที่เพิ่งเสร็จ: เลือกให้อัตโนมัติ
        st.session_state["experiment"] = experiments[names.index(focus)]
    chosen = st.selectbox(
        "Experiment result", experiments, format_func=lambda p: p.name, key="experiment"
    )
    result = cached_experiment(str(chosen), chosen.stat().st_mtime)
    pal = viz.palette(theme_name())
    st.markdown(
        f"<style>:root {{ --abm-blue: {pal.blue}; --abm-red: {pal.red}; }}</style>",
        unsafe_allow_html=True,
    )
    result_header(result)
    st.download_button(
        "Download HTML report",
        cached_report(str(chosen), chosen.stat().st_mtime),
        file_name=f"{result.name}.html",
        mime="text/html",
        key="download",
    )
    overview, over_time, motion, robust, docs = st.tabs(
        ["Overview", "Over time", "Animations", "Robustness", "Documents"]
    )
    with overview:
        kpi_section(result, pal)
        left, right = st.columns([1.6, 1], gap="medium")
        with left:
            section(
                "Summary table by period",
                "Blue = up · red = down · dark color and ✱ = statistically clear effect (the "
                "95% confidence interval excludes 0 "
                "in every quarter of the window) · faded = cannot tell · Q = quarters after the "
                "policy start "
                "· the Gini rows show the scenario's Gini (0–1); color and ✱ still show the "
                "direction of the difference from baseline "
                "(the base value and the difference are in the tooltip)",
            )
            st.plotly_chart(
                viz.effect_heatmap(
                    window_table(result.comparisons),
                    result.comparisons,
                    pal,
                    levels=level_means(result),
                ),
                width="stretch",
                key="heatmap",
                config={"displayModeBar": False},
            )
        with right:
            section(
                "Sectors the scenario touches",
                "Sectors with a changed parameter (highlighted in blue)",
            )
            st.markdown(
                viz.sector_map_svg(
                    touched_sections(i.parameter for i in result.meta.interventions), pal
                ),
                unsafe_allow_html=True,
            )
    with over_time:
        impulse_section(result, pal)
        paths_section(result, pal)
        if result.multiplier is not None:
            section("Cumulative multiplier", "CI = bootstrap across seeds")
            st.plotly_chart(
                viz.multiplier_figure(result.multiplier, pal),
                width="stretch",
                key="multiplier",
                config={"displayModeBar": False},
            )
    with motion:
        motion_section(result, pal)
    with robust:
        robustness_section(root, result, pal)
        sensitivity_section(root, pal)
    with docs:
        documents = sorted(DOCS.rglob("*.md")) if DOCS.is_dir() else []
        if documents:
            with st.expander("Documents"):
                doc = st.selectbox(
                    "File",
                    documents,
                    format_func=lambda p: p.relative_to(DOCS).as_posix(),
                    key="doc",
                )
                st.markdown(doc.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(
        page_title="SFC-ABM",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    root = Path(
        st.sidebar.text_input(
            "Results folder", os.environ.get("ABM_OUTPUTS", "outputs"), key="root"
        )
    )
    configs = Path(os.environ.get("ABM_CONFIGS", ROOT_DIR / "configs"))
    st.sidebar.caption(f"config: `{configs}`")
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        setup_panel(configs, root)
    with right:
        results_panel(root)


main()
