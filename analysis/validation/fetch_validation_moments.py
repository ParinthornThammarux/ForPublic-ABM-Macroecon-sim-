"""ดึง moment ของวัฏจักรสินเชื่อและความสูญเสียของสหรัฐฯ เพื่อ validation นอกตัวอย่าง

    uv run python analysis/validation/fetch_validation_moments.py

รายละเอียด: docs/validation/out_of_sample.md เขียน `configs/validation/united_states.toml`
(ห้ามแก้มือ) moment ชุดนี้ **ไม่เคยอยู่ใน loss ของ calibrator** (ใช้ stylized facts 9 ข้อ
กับเป้าระดับของสินเชื่อ/GDP, CR, หนี้รัฐ: `abm.experiments.calibration`) จึงใช้เป็นชุดตรวจ
(held-out) ได้ ห้ามเอาไปใส่ใน loss โดยไม่หาชุดตรวจชุดใหม่

นิยามอยู่ที่ `abm.observers.validation_moments` (ใช้ร่วมกับฝั่งโมเดล) HP filter λ = 1600
ช่วงเวลา 1985Q1–2019Q4 (ตัดโควิด) ช่วงความไม่แน่นอน = moving-block bootstrap ของ cycle
ที่จับคู่กัน (ไม่ resample ก่อนกรอง) block 20 ไตรมาส 2,000 ครั้ง seed คงที่ 2.5–97.5 percentile
"""

import csv
import io
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np

from abm._typing import F64
from abm.observers.validation_moments import credit_loss_moments, cycles, moments_from_cycles

START, END = "1985-01-01", "2019-10-01"  # ไตรมาสแรก/สุดท้าย (วันแรกของไตรมาส)
BLOCK = 20
REPS = 2000
BOOT_SEED = 20261205
OUT = Path("configs/validation/united_states.toml")


def fred(series: str) -> list[tuple[str, float]]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    request = urllib.request.Request(url, headers={"Accept": "text/csv"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        text = response.read().decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))[1:]
    return [(d, float(v)) for d, v in rows if v not in ("", ".")]


def quarter_start(day: str) -> str:
    year, month = int(day[:4]), int(day[5:7])
    return f"{year:04d}-{3 * ((month - 1) // 3) + 1:02d}-01"


def quarterly_mean(rows: list[tuple[str, float]]) -> dict[str, float]:
    """ค่าเฉลี่ยรายไตรมาส (เฉพาะไตรมาสที่มีข้อมูลครบ 3 เดือน)"""
    buckets: dict[str, list[float]] = {}
    for day, value in rows:
        buckets.setdefault(quarter_start(day), []).append(value)
    return {q: float(np.mean(v)) for q, v in buckets.items() if len(v) == 3}


def window(series: dict[str, float]) -> F64:
    keys = sorted(k for k in series if START <= k <= END)
    return np.array([series[k] for k in keys])


DEFINITIONS = {
    "corr_loss_y_lag0": "corr(cycle ของ charge-off ธุรกิจ, cycle ของ GDP จริง) ที่ lag 0 (คาดว่าติดลบ)",
    "corr_loss_y_lag2": "corr(loss_{t+2}, y_t): ความสูญเสียตามหลัง GDP 2 ไตรมาส",
    "corr_loss_y_lag4": "corr(loss_{t+4}, y_t): ความสูญเสียตามหลัง GDP 4 ไตรมาส",
    "autocorr_loss_cycle": "autocorrelation lag 1 ของ cycle ของอัตรา charge-off",
    "cv_loss_rate": "ส่วนเบี่ยงเบนมาตรฐาน / ค่าเฉลี่ย ของอัตรา charge-off (ระดับ ไม่ใช่ cycle: วัดความกระตุก)",
    "rel_sigma_loans": "σ(cycle ของ log สินเชื่อ C&I) / σ(cycle ของ log GDP จริง)",
    "corr_loans_y_lead4": "corr(loans_{t-4}, y_t): สินเชื่อนำ GDP 4 ไตรมาส",
    "corr_loans_y_lag4": "corr(loans_{t+4}, y_t): สินเชื่อตามหลัง GDP 4 ไตรมาส",
}


def main() -> None:
    gdp = {quarter_start(d): v for d, v in fred("GDPC1")}
    loans = quarterly_mean(fred("BUSLOANS"))
    loss = {quarter_start(d): v for d, v in fred("CORBLACBS")}
    keys = sorted(k for k in gdp if START <= k <= END and k in loans and k in loss)
    expected = (int(END[:4]) - int(START[:4])) * 4 + 4
    if len(keys) != expected:
        msg = f"ข้อมูลไม่ครบ: ได้ {len(keys)} ไตรมาส ต้องการ {expected}"
        raise SystemExit(msg)
    y_log = np.log([gdp[k] for k in keys])
    loans_log = np.log([loans[k] for k in keys])
    loss_rate = np.array([loss[k] for k in keys]) / 100.0  # % ต่อปี → สัดส่วนต่อปี

    y_cycle, loans_cycle, loss_cycle = cycles(y_log, loans_log, loss_rate)
    point = credit_loss_moments(y_log, loans_log, loss_rate)

    # moving-block bootstrap ของ cycle ที่จับคู่กัน (resample ทุกชุดด้วย index เดียวกัน)
    # ไม่ resample ข้อมูลระดับก่อนกรอง เพราะแนวโน้มจะขาดเป็นช่วงและ HP filter ให้ cycle ผิด
    rng = np.random.default_rng(BOOT_SEED)
    n = len(keys)
    starts = n - BLOCK + 1
    draws: dict[str, list[float]] = {name: [] for name in point}
    for _ in range(REPS):
        index = np.concatenate(
            [np.arange(s, s + BLOCK) for s in rng.integers(0, starts, size=-(-n // BLOCK))]
        )[:n]
        sample = moments_from_cycles(
            y_cycle[index], loans_cycle[index], loss_cycle[index], loss_rate[index]
        )
        for name, value in sample.items():
            draws[name].append(value)

    lines = [
        "# Moment ของวัฏจักรสินเชื่อ/ความสูญเสียของสหรัฐฯ สำหรับ validation นอกตัวอย่าง",
        "# สร้างโดย analysis/validation/fetch_validation_moments.py (ห้ามแก้มือ)",
        "[meta]",
        'country = "united_states"',
        f'retrieved = "{date.today().isoformat()}"',
        f'window = "{keys[0][:4]}Q1-{keys[-1][:4]}Q4"',
        f"n_quarters = {len(keys)}",
        'source = "Board of Governors (BUSLOANS, CORBLACBS) และ BEA (GDPC1) via FRED"',
        'filter = "HP lambda=1600; GDP/สินเชื่อแบบ log, charge-off แบบระดับ"',
        f'bootstrap = "moving-block, block={BLOCK}, reps={REPS}, seed={BOOT_SEED}"',
        "",
    ]
    for name, value in point.items():
        sample = np.array(draws[name])
        sample = sample[np.isfinite(sample)]
        lo, hi = np.percentile(sample, [2.5, 97.5])
        lines += [
            "[[moment]]",
            f'name = "{name}"',
            f'definition = "{DEFINITIONS[name]}"',
            f"value = {value:.6f}",
            f"ci_lo = {lo:.6f}",
            f"ci_hi = {hi:.6f}",
            "",
        ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"เขียน {OUT} ({len(point)} moment, {len(keys)} ไตรมาส)")
    for name, value in point.items():
        sample = np.array(draws[name])
        lo, hi = np.percentile(sample[np.isfinite(sample)], [2.5, 97.5])
        print(f"  {name:<22} {value:8.4f}  CI [{lo:7.4f}, {hi:7.4f}]")


if __name__ == "__main__":
    main()
