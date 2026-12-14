"""σ ของ cycle ตัวแปรเศรษฐกิจจริงของโมเดลเทียบสหรัฐฯ 1985Q1–2019Q4 (ต่อจาก credit_volatility.py)

    uv run python analysis/validation/real_cycle_volatility.py --seeds 12 --jobs 8

σ = ส่วนเบี่ยงเบนมาตรฐานของ cycle HP (λ = 1600) ของ log (ว่างงานใช้ระดับ) ข้อมูลจริงจาก FRED:
GDPC1, PCECC96 (บริโภคจริง), GPDIC1 (ลงทุนภาคเอกชนจริง), UNRATE (รายเดือน → เฉลี่ยรายไตรมาส)
เป็นการวัดที่ไม่เคยเป็นเป้า calibrate (calibrator ใช้เฉพาะอัตราส่วนสัมพัทธ์)
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import WINDOW, WINDOW_STARTS, run, summary
from fetch_validation_moments import END, START, fred, quarter_start, quarterly_mean

from abm.config import load_config
from abm.observers.moments import hp_filter


def real_series() -> dict[str, np.ndarray]:
    def quarterly(name: str) -> dict[str, float]:
        return {quarter_start(d): v for d, v in fred(name)}

    gdp, cons, inv = quarterly("GDPC1"), quarterly("PCECC96"), quarterly("GPDIC1")
    unemployment = quarterly_mean(fred("UNRATE"))
    keys = sorted(k for k in gdp if START <= k <= END and k in cons and k in inv)
    keys = [k for k in keys if k in unemployment]
    return {
        "gdp": np.array([gdp[k] for k in keys]),
        "consumption": np.array([cons[k] for k in keys]),
        "investment": np.array([inv[k] for k in keys]),
        "unemployment": np.array([unemployment[k] for k in keys]) / 100.0,
    }


def sigma(series: np.ndarray, *, log: bool) -> float:
    x = np.log(series) if log else series
    return float(np.std(hp_filter(x)[1], ddof=1))


def model_sigma(ensemble: object, name: str, *, log: bool) -> np.ndarray:
    out = []
    for row in ensemble.metric(name):
        for start in WINDOW_STARTS:
            w = row[start : start + WINDOW]
            out.append(sigma(w, log=log) if (not log or np.all(w > 0)) else np.nan)
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--scale", type=int, default=1, help="คูณจำนวน agent (noise รายตัวควรลดลง)")
    args = parser.parse_args()
    real = real_series()
    base = load_config(args.config)
    overrides = {}
    if args.scale != 1:
        overrides["population"] = {
            k: v * args.scale for k, v in base.population.model_dump().items()
        }
    ensemble = run(base, args.seeds, args.jobs, **overrides)
    print(f"ประชากร x{args.scale}, {args.seeds} seed")
    rows = (
        ("GDP จริง", "gdp", "gdp_real", True),
        ("บริโภคจริง", "consumption", "consumption_real", True),
        ("ลงทุนจริง", "investment", "investment_real", True),
        ("อัตราว่างงาน (ระดับ)", "unemployment", "unemployment_rate", False),
    )
    print("| ตัวแปร | σ สหรัฐฯ | σ โมเดล มัธยฐาน [p5, p95] | โมเดล/จริง |\n|---|---|---|---|")
    for label, real_key, model_key, log in rows:
        r = sigma(real[real_key], log=log)
        m = model_sigma(ensemble, model_key, log=log)
        print(f"| {label} | {r:.4f} | {summary(m)} | {np.nanmedian(m) / r:.2f} |")


if __name__ == "__main__":
    main()
