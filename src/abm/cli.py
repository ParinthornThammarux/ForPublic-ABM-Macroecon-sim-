"""Command-line interface (Plan.md §6.6)

`run` (Phase 2), `experiment` และ `sensitivity` (Phase 7) ใช้งานได้ทั้งหมด exit code: 2 = config/spec
ไม่ถูกต้อง, 1 = รันไม่ได้ (เช่น เศรษฐกิจเริ่มต้นไม่ได้หรือ run ล้มเหลว)
"""

from pathlib import Path
from typing import Annotated, NoReturn

import numpy as np
import typer
from pydantic import ValidationError

from abm import __version__
from abm.config import load_config
from abm.engine.run import EngineError, run_julia
from abm.observers.recorder import write_run

app = typer.Typer(
    name="abm",
    help="SFC-ABM: จำลองเศรษฐกิจมหภาคเพื่อวิเคราะห์นโยบายการคลังและการเงิน",
    no_args_is_help=True,
    add_completion=False,
)


ConfigArg = Annotated[
    Path,
    typer.Argument(exists=True, dir_okay=False, readable=True, help="ไฟล์ config (TOML)"),
]


def _print_version(show: bool) -> None:
    if show:
        typer.echo(f"abm {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_print_version, is_eager=True, help="แสดงเวอร์ชัน"),
    ] = False,
) -> None:
    """SFC-ABM command-line interface"""


SUMMARY_COLUMNS = {
    "unemployment_rate": "อัตราว่างงาน",
    "inflation_yoy": "inflation (y/y)",
    "gdp_real": "GDP จริง",
    "markup_mean": "markup เฉลี่ย",
    "investment_real": "investment จริง",
    "utilization_mean": "การใช้กำลังการผลิต",
    "real_wage": "ค่าจ้างจริง",
    "government_deficit_to_gdp": "ดุลงบประมาณ/GDP (ต่อไตรมาส)",
    "government_debt_to_gdp": "หนี้สาธารณะ/GDP",
}


def _fail(message: str, code: int = 2) -> NoReturn:
    typer.secho(message, err=True, fg=typer.colors.RED)
    raise typer.Exit(code=code)


@app.command()
def run(
    config: ConfigArg,
    seed: Annotated[int, typer.Option(min=0, help="seed ของ RNG (Plan.md §6.1 ข้อ 7)")] = 42,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="โฟลเดอร์ผลลัพธ์ (ค่าเริ่มต้น outputs/<config>-seed<N>)"),
    ] = None,
) -> None:
    """รัน 1 simulation แล้วบันทึก macro.parquet และ meta.json ลงโฟลเดอร์ผลลัพธ์"""
    try:
        model_config = load_config(config)
    except ValidationError as error:
        _fail(f"config ไม่ถูกต้อง ({config}):\n{error}")
    try:
        result = run_julia(model_config, seed)
    except (ValueError, EngineError) as error:
        _fail(f"รันไม่ได้: {error}", code=1)
    directory = write_run(result, output or Path("outputs") / f"{config.stem}-seed{seed}")

    macro = result.macro.iloc[model_config.simulation.burn_in :]
    typer.echo(
        f"รันครบ {len(result.macro)} ไตรมาสใน {result.meta['elapsed_seconds']:.1f} วินาที "
        f"(Julia {result.meta['julia']})"
    )
    typer.echo(f"ค่าเฉลี่ยหลัง burn-in ({model_config.simulation.burn_in} ไตรมาส):")
    for column, label in SUMMARY_COLUMNS.items():
        typer.echo(f"  {label:<32}{np.nanmean(macro[column]):>12.4f}")
    typer.echo(f"บันทึกผลที่ {directory}")


@app.command()
def experiment(
    config: ConfigArg,
    runs: Annotated[int, typer.Option(min=1, help="จำนวน seed (Monte Carlo)")] = 100,
    jobs: Annotated[int, typer.Option(help="จำนวน process ขนาน (-1 = ทุก core)")] = -1,
    seed_start: Annotated[int, typer.Option(min=0, help="seed แรก (ใช้ seed ต่อเนื่อง)")] = 1,
    multiplier_x: Annotated[
        str | None,
        typer.Option(help="metric ตัวหารของตัวคูณสะสม เช่น government_purchases_real"),
    ] = None,
    multiplier_y: Annotated[
        str, typer.Option(help="metric ตัวตั้งของตัวคูณสะสม (หน่วยเดียวกับตัวหาร)")
    ] = "gdp_real",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="โฟลเดอร์ผลลัพธ์ (ค่าเริ่มต้น outputs/<config>-experiment)"),
    ] = None,
    status_file: Annotated[
        Path | None,
        typer.Option(help="เขียนความคืบหน้าเป็น JSON ลงไฟล์นี้ (ใช้โดย dashboard: Plan.md §7.8)"),
    ] = None,
    metric: Annotated[
        list[str] | None,
        typer.Option(help="metric เพิ่มเติมที่จะเทียบ (ผลต่างตรง) ใช้ซ้ำได้ นอกเหนือจากชุดมาตรฐาน §7.1"),
    ] = None,
) -> None:
    """รัน scenario เทียบกับ baseline ด้วย seed ชุดเดียวกัน (Plan.md §7.1, §7.5)

    baseline = config เดียวกันที่ตัด [[interventions]] ออก เก็บ ensemble ของทั้งสองฝั่ง ตาราง Δ̄ พร้อม CI
    กราฟ impulse response และ report.md ลงโฟลเดอร์ผลลัพธ์
    """
    from time import perf_counter

    from abm.builder.jobs import JobWriter
    from abm.experiments import (
        baseline_of,
        compare,
        comparison_frame,
        cumulative_multiplier,
        plot_impulse_response,
        run_ensemble,
    )
    from abm.experiments.report import (
        OPEN_ECONOMY_METRICS,
        STANDARD_METRICS,
        render_comparison_report,
    )
    from abm.experiments.results import META_FILE, build_meta, save_multiplier

    writer = JobWriter(status_file, config.stem, str(config), runs) if status_file else None

    def fail(message: str, code: int = 2) -> NoReturn:
        if writer:
            writer.fail(message)
        _fail(message, code)

    try:
        scenario_config = load_config(config)
    except ValidationError as error:
        fail(f"config ไม่ถูกต้อง ({config}):\n{error}")
    if not scenario_config.interventions:
        fail(f"{config} ไม่มี [[interventions]] ให้เทียบกับ baseline (ใช้ `abm run` แทน)")
    t0 = min(item.start for item in scenario_config.interventions)
    seeds = list(range(seed_start, seed_start + runs))
    directory = output or Path("outputs") / f"{config.stem}-experiment"
    start = perf_counter()
    try:
        base = run_ensemble(
            baseline_of(scenario_config),
            seeds,
            jobs,
            progress=(lambda n: writer.progress("baseline", 0, n)) if writer else None,
        )
        scen = run_ensemble(
            scenario_config,
            seeds,
            jobs,
            progress=(lambda n: writer.progress("scenario", runs, n)) if writer else None,
        )
        standard = {**STANDARD_METRICS}
        if scenario_config.open_economy.enabled:
            standard.update(OPEN_ECONOMY_METRICS)
        metrics = [m for m in standard if m in base.columns]
        unknown = [m for m in metric or [] if m not in base.columns]
        if unknown:
            fail(f"ไม่มี metric {unknown} (ดูชื่อที่ถูกต้องใน ensemble.parquet)")
        metrics += [m for m in dict.fromkeys(metric or []) if m not in metrics]
        # ตัวแปรระดับที่เป็น 0 ใน baseline (เช่น investment ในเศรษฐกิจที่ไม่มี K-firm) วัดเป็น % ไม่ได้
        modes = {
            m: "percent"
            if standard.get(m, ("diff", ""))[0] == "percent" and base.metric(m).min() > 0
            else "diff"
            for m in metrics
        }
        comparisons = compare(base, scen, metrics, t0, modes)
    except (ValueError, EngineError) as error:
        fail(f"รันไม่ได้: {error}", code=1)
    multiplier = None
    if multiplier_x:
        horizon = min(20, base.n_periods - t0)
        try:
            multiplier = cumulative_multiplier(base, scen, multiplier_y, multiplier_x, t0, horizon)
        except (KeyError, ValueError) as error:
            fail(f"คำนวณตัวคูณสะสมไม่ได้: {error}", code=1)
    wall = perf_counter() - start
    base.save(directory / "baseline")
    scen.save(directory / "scenario")
    comparison_frame(comparisons).to_csv(directory / "comparison.csv", index=False)
    pair = (multiplier_y, multiplier_x) if multiplier_x else None
    meta = build_meta(config.stem, config, scenario_config, base, comparisons, pair, wall)
    (directory / META_FILE).write_text(meta.to_json())
    if multiplier is not None:
        save_multiplier(multiplier, directory)
    plot_impulse_response(comparisons, directory / "impulse_response.png")
    labels = {m: standard[m][1] if m in standard else m for m in metrics}
    report = render_comparison_report(
        config.stem, base, scen, comparisons, labels, multiplier=multiplier, wall_seconds=wall
    )
    (directory / "report.md").write_text(report)
    if writer:
        writer.finish()
    typer.echo(report)
    typer.echo(f"บันทึกผลที่ {directory}")


@app.command()
def sensitivity(
    spec: ConfigArg,
    jobs: Annotated[int, typer.Option(help="จำนวน process ขนาน (-1 = ทุก core)")] = -1,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="โฟลเดอร์ผลลัพธ์ (ค่าเริ่มต้น outputs/<spec>)"),
    ] = None,
) -> None:
    """Morris screening หรือ Sobol indices ตาม spec (Plan.md §7.3, §7.5)"""
    from abm.experiments.sensitivity import (
        SensitivityRunError,
        load_spec,
        render_report,
        run_sensitivity,
        save_result,
    )

    try:
        loaded = load_spec(spec)
    except (ValidationError, ValueError) as error:
        _fail(f"spec ไม่ถูกต้อง ({spec}):\n{error}")
    try:
        result = run_sensitivity(loaded, n_jobs=jobs)
    except (SensitivityRunError, ValueError, EngineError) as error:
        _fail(f"รันไม่ได้: {error}", code=1)
    directory = save_result(result, output or Path("outputs") / spec.stem)
    typer.echo(render_report(result))
    typer.echo(f"บันทึกผลที่ {directory}")


@app.command()
def report(
    directory: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="โฟลเดอร์ผลของ `abm experiment`")
    ],
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            exists=True,
            dir_okay=False,
            help="scenario ที่ใช้รัน (จำเป็นเฉพาะผลก่อน Phase 9 ที่ไม่มี experiment.json)",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="ไฟล์ HTML (ค่าเริ่มต้น <โฟลเดอร์>/report.html)"),
    ] = None,
    multiplier_x: Annotated[
        str | None, typer.Option(help="คำนวณตัวคูณสะสมใหม่จาก ensemble (ผลก่อน Phase 9)")
    ] = None,
    multiplier_y: Annotated[str, typer.Option(help="ตัวตั้งของตัวคูณสะสม")] = "gdp_real",
) -> None:
    """สร้างรายงาน HTML ไฟล์เดียวจากผลของ `abm experiment` (Plan.md §7.6)

    พิมพ์เป็น PDF ได้ด้วย "Save as PDF" ของ browser
    """
    from abm.experiments import Ensemble, cumulative_multiplier
    from abm.experiments.results import (
        COMPARISON_FILE,
        META_FILE,
        _comparisons_from_csv,
        build_meta,
        load_experiment,
        pre_t0_difference,
        save_multiplier,
    )
    from abm.reporting.html_report import render_html_report

    meta_path = directory / META_FILE
    if not meta_path.exists():
        if config is None:
            _fail(f"{directory} ไม่มี {META_FILE} (ผลก่อน Phase 9): ระบุ --config <scenario.toml>")
        try:
            scenario_config = load_config(config)
        except ValidationError as error:
            _fail(f"config ไม่ถูกต้อง ({config}):\n{error}")
        if not scenario_config.interventions:
            _fail(f"{config} ไม่มี [[interventions]]")
        base = Ensemble.load(directory / "baseline")
        scen = Ensemble.load(directory / "scenario")
        t0 = min(item.start for item in scenario_config.interventions)
        pre = pre_t0_difference(base, scen, t0)
        comparisons = _comparisons_from_csv(directory / COMPARISON_FILE, t0, base.n_seeds, pre)
        pair = (multiplier_y, multiplier_x) if multiplier_x else None
        if pair:
            horizon = min(20, base.n_periods - t0)
            save_multiplier(
                cumulative_multiplier(base, scen, multiplier_y, multiplier_x or "", t0, horizon),
                directory,
            )
        meta = build_meta(directory.name, config, scenario_config, base, comparisons, pair)
        meta_path.write_text(meta.to_json())
        typer.echo(f"สร้าง {meta_path}")
    result = load_experiment(directory)
    path = output or directory / "report.html"
    path.write_text(render_html_report(result), encoding="utf-8")
    typer.echo(f"บันทึกรายงานที่ {path}")


@app.command()
def robustness(
    spec: ConfigArg,
    jobs: Annotated[int, typer.Option(help="จำนวน process ขนาน (-1 = ทุก core)")] = -1,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="โฟลเดอร์ผลลัพธ์ (ค่าเริ่มต้น outputs/robustness-<spec>)"),
    ] = None,
    status_file: Annotated[
        Path | None,
        typer.Option(help="เขียนความคืบหน้า (จำนวน variant) เป็น JSON ลงไฟล์นี้ (ใช้โดย dashboard)"),
    ] = None,
) -> None:
    """ตรวจว่าทิศทางของผลนโยบายคงเดิมเมื่อเปลี่ยน parameter และพฤติกรรม (Plan.md §7.1, §7.7)

    รันซ้ำที่ผลของ variant ที่เสร็จแล้วจะถูกข้าม (หยุดกลางคันแล้วรันต่อได้)
    """
    from abm.builder.jobs import JobWriter
    from abm.experiments.robustness import (
        load_robustness_spec,
        render_report,
        run_robustness,
        summarize,
    )

    writer = (
        JobWriter(status_file, spec.stem, str(spec), 0, total=1, kind="robustness")
        if status_file
        else None
    )

    def fail(message: str, code: int = 2) -> NoReturn:
        if writer:
            writer.fail(message)
        _fail(message, code)

    try:
        loaded = load_robustness_spec(spec)
    except (ValidationError, ValueError) as error:
        fail(f"spec ไม่ถูกต้อง ({spec}):\n{error}")
    directory = output or Path("outputs") / f"robustness-{spec.stem}"

    def progress(done: int, total: int, name: str) -> None:
        if writer:
            writer.status.total = total
            writer.progress(name or "เสร็จสิ้น", 0, done)
        if name:
            typer.echo(f"[{done + 1}/{total}] {name}")

    try:
        table = run_robustness(loaded, directory, jobs, progress=progress)
    except (ValueError, EngineError) as error:
        fail(f"รันไม่ได้: {error}", code=1)
    summary = summarize(table, loaded.min_confirmed_share)
    table.to_csv(directory / "variants.csv", index=False)
    summary.to_csv(directory / "summary.csv", index=False)
    report = render_report(loaded, table, summary)
    (directory / "report.md").write_text(report)
    if writer:
        writer.finish()
    typer.echo(report)
    typer.echo(f"บันทึกผลที่ {directory}")


@app.command()
def dashboard(
    port: Annotated[int, typer.Option(min=1024, max=65535, help="พอร์ตของเว็บ")] = 8501,
    outputs: Annotated[
        Path | None,
        typer.Option(help="โฟลเดอร์ผล (ค่าเริ่มต้น outputs/ ใต้โฟลเดอร์ปัจจุบัน; ตัวแปร ABM_OUTPUTS)"),
    ] = None,
    configs: Annotated[
        Path | None,
        typer.Option(help="โฟลเดอร์ config ที่มี calibrated.toml และ scenarios/ (ตัวแปร ABM_CONFIGS)"),
    ] = None,
    headless: Annotated[bool, typer.Option(help="ไม่เปิด browser เอง")] = False,
) -> None:
    """เปิด dashboard: ดูผล, สร้าง scenario และรันเบื้องหลัง (Plan.md §7.6, §7.8)"""
    import os
    import subprocess
    import sys

    app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    if not app_path.is_file():
        _fail(f"ไม่พบ {app_path} (dashboard ใช้ได้เมื่อติดตั้งจาก repo ด้วย `uv sync`)", code=1)
    env = dict(os.environ)
    if outputs is not None:
        env["ABM_OUTPUTS"] = str(outputs.resolve())
    if configs is not None:
        env["ABM_CONFIGS"] = str(configs.resolve())
    from abm.reporting.viz import DARK, LIGHT

    command = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port),
        "--server.headless", "true" if headless else "false",
        "--browser.gatherUsageStats", "false",
        # สีหลักของ widget ใช้ฟ้าเดียวกับกราฟ (แดงในกราฟ = ลดลง จึงไม่ควรเป็นสีของปุ่มที่เลือก)
        "--theme.light.primaryColor", LIGHT.blue,
        "--theme.dark.primaryColor", DARK.blue,
    ]  # fmt: skip
    typer.echo(f"เปิด dashboard ที่ http://localhost:{port} (กด Ctrl+C เพื่อปิด)")
    raise typer.Exit(subprocess.call(command, env=env))  # noqa: S603
