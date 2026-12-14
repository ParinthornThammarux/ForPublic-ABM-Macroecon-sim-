"""เปรียบเทียบ scenario กับ baseline แบบจับคู่ seed (Plan.md §7.1, §7.5)

Δ_{s,t} = x^S − x^B ต่อ seed (หรือ % deviation) แล้วเฉลี่ยข้าม seed พร้อม CI แบบ paired t ก่อน t₀
สองรันต้องเหมือนกันทุกตัวเลข (common random numbers) ถ้าไม่ใช่จะ raise เพราะผลต่างหลัง t₀ ตีความไม่ได้
"""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from abm._typing import F64
from abm.experiments.runner import Ensemble

Mode = Literal["diff", "percent"]


class CommonRandomNumbersError(ValueError):
    """baseline กับ scenario ต่างกันก่อน t₀ (CRN เสีย หรือ config ต่างกันก่อน t₀)"""


@dataclass(frozen=True)
class Comparison:
    """ผลต่าง scenario − baseline ของ 1 metric ราย period (index 0 = ไตรมาสแรกของ run)"""

    metric: str
    mode: Mode
    t0: int
    n_seeds: int
    mean: F64
    sd: F64
    lower: F64
    upper: F64
    pre_t0_max_abs: float  # max |x^S − x^B| ก่อน t₀ (ต้องเป็น 0)

    @property
    def periods(self) -> F64:
        """ไตรมาสสัมพัทธ์กับ t₀ (0 = ไตรมาสแรกที่ intervention มีผล)"""
        return np.arange(self.mean.size) - self.t0

    def window_mean(self, start: int, stop: int) -> float:
        """ค่าเฉลี่ยของ Δ̄ ในช่วง [t₀ + start, t₀ + stop)"""
        return float(np.nanmean(self.mean[self.t0 + start : self.t0 + stop]))


@dataclass(frozen=True)
class Multiplier:
    """ตัวคูณสะสม M(h) ที่ h = 1..H ไตรมาสหลัง t₀ พร้อม CI แบบ bootstrap ข้าม seed"""

    y: str
    x: str
    horizons: F64
    value: F64
    lower: F64
    upper: F64


def _paired(baseline: Ensemble, scenario: Ensemble) -> tuple[Ensemble, Ensemble]:
    if baseline.columns != scenario.columns:
        msg = "baseline กับ scenario มี metric ไม่ตรงกัน"
        raise ValueError(msg)
    if set(baseline.seeds) != set(scenario.seeds):
        msg = "จับคู่ไม่ได้: seed ของ baseline และ scenario ไม่ใช่ชุดเดียวกัน (§7.1)"
        raise ValueError(msg)
    if baseline.n_periods != scenario.n_periods:
        msg = "baseline กับ scenario มีจำนวนไตรมาสต่างกัน"
        raise ValueError(msg)
    if baseline.seeds == scenario.seeds:
        return baseline, scenario
    order = [scenario.seeds.index(s) for s in baseline.seeds]
    reordered = Ensemble(
        baseline.seeds,
        scenario.columns,
        scenario.values[order],
        scenario.config_hash,
        scenario.elapsed_seconds,
    )
    return baseline, reordered


def compare(
    baseline: Ensemble,
    scenario: Ensemble,
    metrics: Sequence[str],
    t0: int,
    mode: Mode | Mapping[str, Mode] = "diff",
    level: float = 0.95,
) -> dict[str, Comparison]:
    """Δ̄_t และ CI ของแต่ละ metric (`mode` ระบุทั้งหมดหรือรายตัว: "diff" ผลต่างตรง, "percent" %)

    Raises:
        CommonRandomNumbersError: สองรันต่างกันก่อน t₀
        ValueError: จับคู่ไม่ได้, t₀ อยู่นอก run หรือ % ของ baseline ที่ ≤ 0
    """
    baseline, scenario = _paired(baseline, scenario)
    if not 0 < t0 < baseline.n_periods:
        msg = f"t0 = {t0} ต้องอยู่ในช่วง 1 ถึง {baseline.n_periods - 1}"
        raise ValueError(msg)
    n = baseline.n_seeds
    critical = float(stats.t.ppf(0.5 + level / 2, n - 1)) if n > 1 else float("nan")
    result: dict[str, Comparison] = {}
    for name in metrics:
        metric_mode: Mode = mode if isinstance(mode, str) else mode.get(name, "diff")  # type: ignore[assignment]
        b, s = baseline.metric(name), scenario.metric(name)
        raw = s - b
        # NaN ที่ตรงกันทั้งสองรัน (เช่น inflation y/y ใน 4 ไตรมาสแรก) ไม่นับว่าต่างกัน
        same = (raw[:, :t0] == 0.0) | (np.isnan(s[:, :t0]) & np.isnan(b[:, :t0]))
        pre = float(np.max(np.where(same, 0.0, np.nan_to_num(np.abs(raw[:, :t0]), nan=np.inf))))
        if pre != 0.0:
            msg = (
                f"{name}: baseline กับ scenario ต่างกันก่อน t₀ = {t0} (max |Δ| = {pre:.3g}) "
                "ตรวจว่า seed ตรงกัน config เหมือนกันก่อน t₀ และไม่มีการดึงเลขสุ่มขนาดไม่คงที่"
            )
            raise CommonRandomNumbersError(msg)
        if metric_mode == "percent":
            if np.any(b <= 0):
                msg = f"{name}: โหมด percent ต้องการ baseline > 0 ทุก period"
                raise ValueError(msg)
            delta = 100.0 * (s / b - 1.0)
        else:
            delta = raw
        mean = delta.mean(axis=0)
        sd = delta.std(axis=0, ddof=1) if n > 1 else np.full(delta.shape[1], np.nan)
        half = critical * sd / np.sqrt(n)
        result[name] = Comparison(name, metric_mode, t0, n, mean, sd, mean - half, mean + half, pre)
    return result


def comparison_frame(comparisons: Mapping[str, Comparison]) -> pd.DataFrame:
    """ตารางยาว: (metric, period สัมพัทธ์กับ t₀) → mean, sd, lower, upper"""
    frames = []
    for name, c in comparisons.items():
        frames.append(
            pd.DataFrame(
                {
                    "metric": name,
                    "mode": c.mode,
                    "period": c.periods,
                    "mean": c.mean,
                    "sd": c.sd,
                    "lower": c.lower,
                    "upper": c.upper,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def cumulative_multiplier(
    baseline: Ensemble,
    scenario: Ensemble,
    y: str,
    x: str,
    t0: int,
    horizon: int,
    n_bootstrap: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Multiplier:
    """M(h) = Σ_{t=t₀}^{t₀+h−1} Δ̄y / Σ Δ̄x สำหรับ h = 1..`horizon` (Plan.md §7.5)

    ผู้เรียกต้องเลือก `y` และ `x` ที่หน่วยเดียวกัน (เช่น gdp_real กับ government_purchases_real)
    ค่าที่ตัวหารเป็น 0 พอดีคืน NaN CI ได้จาก bootstrap ข้าม seed (สุ่มด้วย `numpy.random.Generator`
    ที่รับ `seed` จึงทำซ้ำได้)
    """
    baseline, scenario = _paired(baseline, scenario)
    if horizon < 1 or t0 + horizon > baseline.n_periods:
        msg = f"horizon = {horizon} เกินความยาวของ run หลัง t₀ = {t0}"
        raise ValueError(msg)
    window = slice(t0, t0 + horizon)
    dy = np.cumsum((scenario.metric(y) - baseline.metric(y))[:, window], axis=1)
    dx = np.cumsum((scenario.metric(x) - baseline.metric(x))[:, window], axis=1)

    def ratio(num: F64, den: F64) -> F64:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den == 0.0, np.nan, num / den)

    value = ratio(dy.mean(axis=0), dx.mean(axis=0))
    n = baseline.n_seeds
    if n > 1:
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, n, size=(n_bootstrap, n))
        boot = ratio(dy[picks].mean(axis=1), dx[picks].mean(axis=1))
        tail = 100.0 * (1.0 - level) / 2.0
        with warnings.catch_warnings():
            # ตัวหารเป็น 0 ในทุกการสุ่ม → ทั้งคอลัมน์เป็น NaN ซึ่งหมายถึงตัวคูณนิยามไม่ได้ ไม่ใช่ข้อผิดพลาด
            warnings.simplefilter("ignore", RuntimeWarning)
            lower = np.nanpercentile(boot, tail, axis=0)
            upper = np.nanpercentile(boot, 100.0 - tail, axis=0)
    else:
        lower = upper = np.full(horizon, np.nan)
    return Multiplier(y, x, np.arange(1, horizon + 1, dtype=np.float64), value, lower, upper)


def plot_impulse_response(
    comparisons: Mapping[str, Comparison],
    path: Path,
    pre: int = 8,
    post: int | None = None,
    titles: Mapping[str, str] | None = None,
) -> Path:
    """กราฟ impulse response: Δ̄ พร้อมแถบ CI ต่อ metric (แกน x = ไตรมาสสัมพัทธ์กับ t₀)"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(comparisons)
    columns = min(3, len(names))
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.2 * rows), squeeze=False)
    for ax, name in zip(axes.ravel(), names, strict=False):
        c = comparisons[name]
        lo = max(0, c.t0 - pre)
        hi = c.mean.size if post is None else min(c.mean.size, c.t0 + post)
        x = c.periods[lo:hi]
        ax.fill_between(x, c.lower[lo:hi], c.upper[lo:hi], alpha=0.25, linewidth=0)
        ax.plot(x, c.mean[lo:hi], linewidth=1.4)
        ax.axhline(0.0, color="grey", linewidth=0.6)
        ax.axvline(0.0, color="grey", linewidth=0.6, linestyle=":")
        label = (titles or {}).get(name, name)
        ax.set_title(f"{label} ({'%' if c.mode == 'percent' else 'Δ'})", fontsize=10)
        ax.set_xlabel("quarters from t₀")
    for ax in axes.ravel()[len(names) :]:
        ax.set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
