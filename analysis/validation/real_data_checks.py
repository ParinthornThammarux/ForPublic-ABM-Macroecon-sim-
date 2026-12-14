"""ตรวจข้อมูลจริงสองอย่างก่อนสรุปผล validation (Plan.md §10.3 ข้อ 2)

    uv run python analysis/validation/real_data_checks.py

1. ความหน่วงระหว่างอัตราค้างชำระ (DRBLACBS) กับ charge-off (CORBLACBS) ของสินเชื่อธุรกิจ
   (lag ที่ cross-correlation สูงสุด)
   ใช้ **เฉพาะครึ่งแรก 1985Q1–2002Q4** และเป็นแค่การเช็กความสอดคล้อง ไม่ใช่อินพุตของ W
   (charge-off ตัวเดียวกับชุดตรวจ จึงรั่วบางส่วน ถ้าใช้กำหนด W ต้องใช้ครึ่งหลังเป็นชุดตรวจเท่านั้น)
2. ความนิ่งของ moment จริงข้ามช่วงเวลา: 1985–2009 เทียบ 2010–2019 (cycle กรอง HP ทั้ง 140 ไตรมาสก่อนแล้วค่อยแบ่ง
   เพื่อไม่ให้ขอบของ filter ปนในช่วงสั้น) ช่วง CI = moving-block bootstrap (block 10) ของ cycle ที่จับคู่กัน
"""

import numpy as np
from fetch_validation_moments import END, START, fred, quarter_start, quarterly_mean

from abm.observers.moments import cross_correlation, hp_filter
from abm.observers.validation_moments import MOMENT_NAMES, cycles, moments_from_cycles

BLOCK, REPS, SEED = 10, 2000, 20261205


def series() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gdp = {quarter_start(d): v for d, v in fred("GDPC1")}
    loans = quarterly_mean(fred("BUSLOANS"))
    charge = {quarter_start(d): v for d, v in fred("CORBLACBS")}
    delinquent = {quarter_start(d): v for d, v in fred("DRBLACBS")}
    keys = sorted(k for k in gdp if START <= k <= END and k in loans and k in charge)
    keys = [k for k in keys if k in delinquent]
    return (
        keys,
        np.log([gdp[k] for k in keys]),
        np.log([loans[k] for k in keys]),
        np.array([charge[k] for k in keys]) / 100.0,
        np.array([delinquent[k] for k in keys]) / 100.0,
    )


def lag_check(keys: list[str], charge: np.ndarray, delinquent: np.ndarray) -> None:
    half = [i for i, k in enumerate(keys) if k < "2003-01-01"]
    co = hp_filter(charge)[1][half]
    dq = hp_filter(delinquent)[1][half]
    print(
        f"== 1. ความหน่วง delinquency → charge-off "
        f"(ครึ่งแรก {keys[half[0]][:4]}–2002, {len(half)} ไตรมาส)"
    )
    for lag in range(-2, 7):
        print(
            f"  corr(charge-off_(t+{lag}), delinquency_t) = {cross_correlation(co, dq, lag):6.3f}"
        )


def stability(keys: list[str], y_log: np.ndarray, loans_log: np.ndarray, loss: np.ndarray) -> None:
    y, loans, loss_cycle = cycles(y_log, loans_log, loss)
    early = np.array([k < "2010-01-01" for k in keys])
    parts = {"1985–2009": np.flatnonzero(early), "2010–2019": np.flatnonzero(~early)}
    rng = np.random.default_rng(SEED)
    print("\n== 2. ความนิ่งของ moment จริงข้ามช่วงเวลา (จุด [CI 95%])")
    print("| moment | " + " | ".join(f"{p} ({len(i)} ไตรมาส)" for p, i in parts.items()) + " |")
    print("|---|" + "---|" * len(parts))
    table: dict[str, dict[str, str]] = {name: {} for name in MOMENT_NAMES}
    for part, idx in parts.items():
        point = moments_from_cycles(y[idx], loans[idx], loss_cycle[idx], loss[idx])
        n = len(idx)
        draws: dict[str, list[float]] = {name: [] for name in MOMENT_NAMES}
        for _ in range(REPS):
            starts = rng.integers(0, n - BLOCK + 1, size=-(-n // BLOCK))
            take = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]
            sample = moments_from_cycles(
                y[idx][take], loans[idx][take], loss_cycle[idx][take], loss[idx][take]
            )
            for name, value in sample.items():
                draws[name].append(value)
        for name in MOMENT_NAMES:
            values = np.array(draws[name])
            lo, hi = np.percentile(values[np.isfinite(values)], [2.5, 97.5])
            table[name][part] = f"{point[name]:.2f} [{lo:.2f}, {hi:.2f}]"
    for name in MOMENT_NAMES:
        print(f"| {name} | " + " | ".join(table[name][p] for p in parts) + " |")


def main() -> None:
    keys, y_log, loans_log, charge, delinquent = series()
    lag_check(keys, charge, delinquent)
    stability(keys, y_log, loans_log, charge)


if __name__ == "__main__":
    main()
