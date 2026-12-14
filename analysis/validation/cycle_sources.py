"""หาที่มาของความผันผวนเกินของ GDP/ลงทุน/ว่างงาน (ต่อจาก real_cycle_volatility.py)

    uv run python analysis/validation/cycle_sources.py --seeds 12 --jobs 8

ไม่แก้โค้ดโมเดล ผลเป็น **การสำรวจ** ไม่ใช่การ calibrate
ส่วน A: ความผันผวนอยู่ย่านความถี่ไหน (< 6, 6–32, > 32 ไตรมาส) เทียบข้อมูลจริง
ส่วน B: การลงทุนอธิบายความผันผวนของ GDP เท่าไร (Cov(Y, ส่วนประกอบ)/Var(Y) ของ cycle ระดับ)
ส่วน C: ปิด/ปรับช่องทางทีละตัวใน config กฎอ่านผลที่ตั้งก่อนรัน: ช่องทางถือว่า "เกี่ยวข้อง" เมื่อ
  σ(GDP) ลดเกิน 25% จากฐาน โดยว่างงานเฉลี่ยขยับไม่เกิน 1.5 จุดเปอร์เซ็นต์ (ถ้าเศรษฐกิจเปลี่ยนระดับ
  เทียบกับฐานไม่ได้ รายงานแต่ไม่สรุป)
"""

import argparse
from pathlib import Path

import numpy as np
from credit_volatility import WINDOW, WINDOW_STARTS, run
from fetch_validation_moments import END, START, fred, quarter_start
from real_cycle_volatility import real_series

from abm.config import ModelConfig, load_config
from abm.observers.moments import hp_filter

BANDS = (("< 6 ไตรมาส", 0.0, 6.0), ("6–32 ไตรมาส", 6.0, 32.0), ("> 32 ไตรมาส", 32.0, 1e9))
RELEVANT_DROP = 0.25
MAX_U_SHIFT = 0.015


def band_shares(cycle: np.ndarray) -> list[float]:
    """ส่วนของความแปรปรวนในแต่ละย่านความถี่ (periodogram ของ cycle; ตัดค่าเฉลี่ย)"""
    x = cycle - cycle.mean()
    power = np.abs(np.fft.rfft(x)) ** 2
    freq = np.fft.rfftfreq(len(x))[1:]
    power = power[1:]
    period = 1.0 / freq
    total = power.sum()
    return [float(power[(period >= lo) & (period < hi)].sum() / total) for _, lo, hi in BANDS]


def model_windows(ensemble: object, name: str, *, log: bool) -> list[np.ndarray]:
    out = []
    for row in ensemble.metric(name):
        for start in WINDOW_STARTS:
            w = row[start : start + WINDOW]
            if log and not np.all(w > 0):
                continue
            out.append(hp_filter(np.log(w) if log else w)[1])
    return out


def part_a(ensemble: object) -> None:
    real = real_series()
    rows = (
        ("GDP", "gdp", "gdp_real", True),
        ("ลงทุน", "investment", "investment_real", True),
        ("ว่างงาน", "unemployment", "unemployment_rate", False),
    )
    print("== A. ส่วนของความแปรปรวนของ cycle ตามย่านความถี่")
    print("| ตัวแปร | | " + " | ".join(b[0] for b in BANDS) + " |\n|---|---|---|---|---|")
    for label, rk, mk, log in rows:
        r = real[rk]
        shares = band_shares(hp_filter(np.log(r) if log else r)[1])
        model = np.mean([band_shares(c) for c in model_windows(ensemble, mk, log=log)], axis=0)
        print(f"| {label} | สหรัฐฯ | " + " | ".join(f"{s:.0%}" for s in shares) + " |")
        print("| | โมเดล | " + " | ".join(f"{s:.0%}" for s in model) + " |")


def level_cycle(x: np.ndarray) -> np.ndarray:
    return hp_filter(x)[1]


def part_b(ensemble: object) -> None:
    gdp = {quarter_start(d): v for d, v in fred("GDPC1")}
    cons = {quarter_start(d): v for d, v in fred("PCECC96")}
    inv = {quarter_start(d): v for d, v in fred("GPDIC1")}
    keys = sorted(k for k in gdp if START <= k <= END and k in cons and k in inv)
    y, c, i = (np.array([m[k] for k in keys]) for m in (gdp, cons, inv))
    yc, cc, ic = level_cycle(y), level_cycle(c), level_cycle(i)
    rc = yc - cc - ic
    var = np.var(yc, ddof=1)
    real_shares = [float(np.cov(yc, x)[0, 1] / var) for x in (cc, ic, rc)]
    shares = []
    for g, cons_m, inv_m in zip(
        ensemble.metric("gdp_real"),
        ensemble.metric("consumption_real"),
        ensemble.metric("investment_real"),
        strict=True,
    ):
        for start in WINDOW_STARTS:
            sl = slice(start, start + WINDOW)
            yw, cw, iw = (level_cycle(a[sl]) for a in (g, cons_m, inv_m))
            v = np.var(yw, ddof=1)
            shares.append([np.cov(yw, x)[0, 1] / v for x in (cw, iw, yw - cw - iw)])
    model = np.median(np.array(shares), axis=0)
    print("\n== B. สัดส่วนของ Var(GDP) ที่มาจากแต่ละส่วนประกอบ (Cov(Y, ส่วน)/Var(Y) ของ cycle ระดับ)")
    print("| | บริโภค | ลงทุน | ที่เหลือ (รัฐ/สต็อก/อื่น) |\n|---|---|---|---|")
    print("| สหรัฐฯ | " + " | ".join(f"{s:.0%}" for s in real_shares) + " |")
    print("| โมเดล (มัธยฐาน) | " + " | ".join(f"{s:.0%}" for s in model) + " |")


def trial_stats(ensemble: object) -> tuple[float, float, float, float]:
    sy = np.nanmedian([np.std(c, ddof=1) for c in model_windows(ensemble, "gdp_real", log=True)])
    si = np.nanmedian(
        [np.std(c, ddof=1) for c in model_windows(ensemble, "investment_real", log=True)]
    )
    su = np.nanmedian(
        [np.std(c, ddof=1) for c in model_windows(ensemble, "unemployment_rate", log=False)]
    )
    mean_u = float(np.nanmean(ensemble.metric("unemployment_rate")[:, 300:]))
    return float(sy), float(si), float(su), mean_u


def trials(base: ModelConfig) -> list[tuple[str, dict]]:
    f = base.firms
    return [
        ("ฐาน", {}),
        (
            "investment_profit_weight = 0 (γ1: ช่องกำไร)",
            {"firms": {"investment_profit_weight": 0.0}},
        ),
        (
            "investment_utilization_weight = 0 (γ2: ช่องการใช้กำลังผลิต)",
            {"firms": {"investment_utilization_weight": 0.0}},
        ),
        (
            "expectation_speed × 0.5 (คาดยอดขายช้าลง)",
            {"firms": {"expectation_speed": f.expectation_speed * 0.5}},
        ),
        (
            "expectation_speed × 1.5 (คาดยอดขายเร็วขึ้น)",
            {"firms": {"expectation_speed": min(1.0, f.expectation_speed * 1.5)}},
        ),
        (
            "markup_shock_max × 0.5",
            {"firms": {"markup_shock_max": f.markup_shock_max * 0.5}},
        ),
        ("wage_shock_max × 0.5", {"firms": {"wage_shock_max": f.wage_shock_max * 0.5}}),
        ("max_firm_leverage = 0.99 (เพดานสินเชื่อหลวม)", {"banks": {"max_firm_leverage": 0.99}}),
        (
            "inventory_target × 2 (สต็อกกันชนมากขึ้น)",
            {"firms": {"inventory_target": f.inventory_target * 2}},
        ),
    ]


def part_c(base: ModelConfig, seeds: int, jobs: int) -> None:
    print("\n== C. ปิด/ปรับช่องทางทีละตัว (การสำรวจ ไม่ใช่ calibrate; σ = มัธยฐานข้ามหน้าต่าง)")
    print("| การเปลี่ยน | σ(GDP) | σ(ลงทุน) | σ(ว่างงาน) | ว่างงานเฉลี่ย | ΔσGDP | สรุปตามกฎ |")
    print("|---|---|---|---|---|---|---|")
    ref: tuple[float, float, float, float] | None = None
    for label, overrides in trials(base):
        try:
            stats = trial_stats(run(base, seeds, jobs, **overrides))
        except Exception as error:  # noqa: BLE001  เศรษฐกิจล่ม/SFC พัง: รายงานไม่ปิดบัง
            print(f"| {label} | รันไม่ได้: {str(error)[:60]} | | | | | |", flush=True)
            continue
        if ref is None:
            ref = stats
        delta = stats[0] / ref[0] - 1.0
        shifted = abs(stats[3] - ref[3]) > MAX_U_SHIFT
        verdict = (
            "เทียบไม่ได้ (ระดับเปลี่ยน)"
            if shifted
            else ("เกี่ยวข้อง" if delta < -RELEVANT_DROP else "ไม่เกี่ยวข้อง")
        )
        if label == "ฐาน":
            verdict = "-"
        print(
            f"| {label} | {stats[0]:.4f} | {stats[1]:.4f} | {stats[2]:.4f} | {stats[3]:.3f} "
            f"| {delta:+.0%} | {verdict} |",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    base = load_config(args.config)
    ensemble = run(base, args.seeds, args.jobs)
    part_a(ensemble)
    part_b(ensemble)
    part_c(base, args.seeds, args.jobs)


if __name__ == "__main__":
    main()
