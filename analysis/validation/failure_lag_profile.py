"""การล้มของ firm นำหรือตาม cycle GDP กี่ไตรมาส: โมเดลเทียบข้อมูลจริง (Plan.md §10.3)

    uv run python -u analysis/validation/failure_lag_profile.py

ที่มา: ช่องว่าง "การล้มไม่นำ GDP" ที่ยังเหลือหลังวัด loss rate (docs/validation/out_of_sample.md ท้ายไฟล์)
ใช้ข้อมูลรายไตรมาสที่ failure_profile.py ถ่ายไว้แล้ว (outputs/failure_profile/{A,B,C}/periods_<seed>.csv:
×10, seed 101–108, ไตรมาส 300–599) ไม่รัน engine ใหม่ ไม่แก้โมเดลและไม่ calibrate
ข้อมูลจริงใช้ไฟล์ที่ real_failure_cycle.py เก็บไว้แล้ว (UK Insolvency Service × ONS; Eurostat sts_rb_q)

**นิยามและเกณฑ์ที่ลงทะเบียนก่อนรัน (ไม่ปรับหลังเห็นผล)**
1. cycle: HP (λ = 1600) ของ log จำนวนล้มและของ log GDP จริง (นิยามเดียวกับ real_failure_cycle.py)
   โมเดล: จำนวนล้ม = fail_c + fail_k ต่อไตรมาส ใช้ log(จำนวน + 0.5) กับทุก seed เพราะ design B บาง seed
   มีไตรมาสที่ไม่มีใครล้ม (ค่าเฉลี่ย ≈ 9 ราย/ไตรมาส) ชุดตรวจซ้ำ: เฉพาะ seed ที่ไม่มีไตรมาสศูนย์ ใช้ log(จำนวน)
2. โปรไฟล์ lag: corr(cycle ล้มที่ t+k, cycle GDP ที่ t) k = −4…+8 (นิยามเดียวกับ `lag_profile` ของข้อมูลจริง)
   k < 0 = การล้มเกิดก่อน GDP (นำ) k > 0 = ล้มตามหลัง GDP
3. ตัวชี้วัดตัดสิน **LeadIndex = ค่าเฉลี่ย corr ที่ k ∈ {−2, −1} − ค่าเฉลี่ย corr ที่ k ∈ {+1, +2}**
   ติดลบ = ล้มนำ (corr ที่ฝั่งนำติดลบกว่าฝั่งตาม) ศูนย์ = สมมาตรรอบ lag 0 ไม่มี lead
   (UK ก่อน COVID: ≈ −0.48 จากโปรไฟล์ที่วัดไว้แล้ว) รายงานเสริม (ไม่ใช้ตัดสิน): k ที่ corr ต่ำสุด, corr0
4. CI ของโมเดล: เฉลี่ย LeadIndex ข้าม 8 seed ใช้ช่วงความเชื่อมั่น t (df = 7, 95%) เป็นหลัก (bootstrap ข้าม seed
   แสดงเทียบ แต่ n = 8 ต่ำเกินจะเชื่อ percentile) CI ของข้อมูลจริง: moving-block bootstrap (บล็อก 8, 2000 ครั้ง,
   seed 0) โดยนับเฉพาะคู่ (t, t+k) ที่อยู่ในบล็อกเดียวกัน (ไม่ข้ามรอยต่อบล็อก)
5. ข้อมูลจริงแบบ "lead ยืนยัน" ต่อเมื่อ **ทั้งสาม** เป็นจริง: UK รวมทุกประเภท ก่อน COVID (2000Q1–2019Q4)
   CI บน < 0, UK ทั้งช่วงตัด 2020–21 CI บน < 0, และมัธยฐาน LeadIndex ข้ามประเทศ Eurostat < 0
   มิฉะนั้น "ไม่ชี้ขาด"
   (กฎเดียวกับ real_failure_cycle.py: ถ้าแหล่งข้อมูลขัดกัน ห้ามเลือกชุดที่ถูกใจ)
6. โมเดล (ตัดสินที่คู่ B และ C; A รายงานเสริม): "มี lead" ถ้า CI บน < 0; "ไม่มี lead ระดับ UK" ถ้า CI ล่าง >
   LeadIndex ของ UK ก่อน COVID (จุดประมาณ); นอกนั้น "ไม่ชี้ขาด"
7. ข้อสรุปช่องว่าง: "ช่องว่างยืนยัน" = ข้อมูลจริง lead ยืนยัน และโมเดล B กับ C "ไม่มี lead ระดับ UK" ทั้งคู่;
   "ไม่มีช่องว่าง" = โมเดล B กับ C "มี lead" ทั้งคู่; ข้อมูลจริงไม่ยืนยัน → "ช่องว่างไม่ยืนยัน"; มิฉะนั้น "ไม่ชี้ขาด"
**รายงานเสริมที่ระบุก่อนรัน (ไม่ใช้ตัดสิน):** LeadIndex แยกตามสาเหตุที่บันทึกไว้ (illiquid = illiquid_only + both,
insolvent = insolvent_only + both) และเฉพาะ C-firm
ข้อจำกัดที่ทราบก่อนรัน: C เป็นคลื่นภาษีคาบ 24 ไตรมาสที่ผมกำหนดเอง (phase ของการล้มจึงสะท้อนช่องทางภาษีเป็นหลัก)
และที่ N ขนาดนี้การล้มราว 9 รายต่อไตรมาสจึงมี noise ของเหตุการณ์สูง (ดูความกว้างของ CI)
ผล: outputs/failure_profile/result_lag.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loss_decomposition import BOOTSTRAP, SEEDS
from real_failure_cycle import (
    BLOCK,
    UK_PRE_COVID,
    aligned,
    cycles,
    lag_profile,
    uk_gdp,
    uk_insolvencies,
)
from scipy import stats

from abm.observers.moments import hp_filter

OUT = Path("outputs/failure_profile")
REAL = Path("outputs/real_failure_cycle/result.json")
LAGS = tuple(range(-4, 9))
LEAD, LAG = (-2, -1), (1, 2)
COVID = ("2020-Q1", "2021-Q4")


def lead_index(profile: dict[int, float]) -> float:
    return float(np.mean([profile[k] for k in LEAD]) - np.mean([profile[k] for k in LAG]))


def lead_index_of(cf: np.ndarray, cg: np.ndarray, keep: np.ndarray | None = None) -> dict:
    keep = np.ones(cg.size, dtype=bool) if keep is None else keep
    profile = lag_profile(cf, cg, keep)
    best = min(profile, key=lambda k: profile[k])
    return {
        "profile": profile,
        "lead_index": lead_index(profile),
        "k_min": int(best),
        "corr_min": float(profile[best]),
        "corr0": float(profile[0]),
    }


def model_series(cycle: str, seed: int, column: str, shift: float = 0.5) -> tuple:
    periods = pd.read_csv(OUT / cycle / f"periods_{seed}.csv")
    cg = hp_filter(np.log(periods["gdp_real"].to_numpy()))[1]
    count = column_count(periods, column)
    return hp_filter(np.log(count + shift))[1], cg, count


def column_count(periods: pd.DataFrame, column: str) -> np.ndarray:
    if column == "total":
        return (periods["fail_c"] + periods["fail_k"]).to_numpy(dtype=float)
    if column == "c_firm":
        return periods["fail_c"].to_numpy(dtype=float)
    if column == "illiquid":
        return (periods["illiquid_only"] + periods["both"]).to_numpy(dtype=float)
    if column == "insolvent":
        return (periods["insolvent_only"] + periods["both"]).to_numpy(dtype=float)
    raise ValueError(column)


def model_summary(cycle: str, column: str, *, exclude_zero_seeds: bool = False) -> dict:
    rows = []
    for seed in SEEDS:
        shift = 0.0 if exclude_zero_seeds else 0.5
        periods = pd.read_csv(OUT / cycle / f"periods_{seed}.csv")
        if exclude_zero_seeds and (column_count(periods, column) <= 0).any():
            continue
        cf, cg, _ = model_series(cycle, seed, column, shift)
        rows.append(lead_index_of(cf, cg))
    index = np.array([r["lead_index"] for r in rows])
    n = index.size
    mean = float(index.mean())
    half = float(stats.t.ppf(0.975, n - 1) * index.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    rng = np.random.default_rng(0)
    boot = [index[rng.integers(0, n, n)].mean() for _ in range(BOOTSTRAP)]
    mean_profile = {k: float(np.mean([r["profile"][k] for r in rows])) for k in LAGS}
    best = min(mean_profile, key=lambda k: mean_profile[k])
    return {
        "n_seeds": int(n),
        "lead_index_mean": mean,
        "lead_index_ci_t": [mean - half, mean + half],
        "lead_index_ci_bootstrap": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "lead_index_per_seed": [float(x) for x in index],
        "mean_profile": mean_profile,
        "k_min": int(best),
        "corr_min": float(mean_profile[best]),
        "corr0": float(mean_profile[0]),
    }


def block_ci(cf: np.ndarray, cg: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
    """LeadIndex ของข้อมูลจริง: moving-block bootstrap นับเฉพาะคู่ที่อยู่ในบล็อกเดียวกัน"""
    rng = np.random.default_rng(0)
    n = cg.size
    starts = np.arange(n - BLOCK + 1)
    draws = []
    for _ in range(BOOTSTRAP):
        pick = rng.choice(starts, size=-(-n // BLOCK))
        corr = {}
        for k in (*LEAD, *LAG):
            x, y = [], []
            for s in pick:
                for j in range(BLOCK):
                    t, u = s + j, s + j + k
                    if 0 <= j + k < BLOCK and keep[t] and keep[u]:
                        x.append(cf[u])
                        y.append(cg[t])
            corr[k] = np.corrcoef(x, y)[0, 1] if len(x) > 8 else np.nan
        draws.append(lead_index(corr))
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def uk_measure(fail: dict, gdp: dict, span: tuple[str, str], drop_covid: bool) -> dict:
    quarters, log_fail, log_gdp = aligned(fail, gdp, *span)
    cf, cg = cycles(log_fail, log_gdp)
    keep = np.array(
        [not (COVID[0] <= q <= COVID[1]) if drop_covid else True for q in quarters], dtype=bool
    )
    result = lead_index_of(cf, cg, keep)
    result["lead_index_ci"] = block_ci(cf, cg, keep)
    result["n"] = int(keep.sum())
    return result


def real_reference() -> dict:
    uk_fail, _ = uk_insolvencies(False)
    gdp = uk_gdp(False)
    last = max(q for q in uk_fail["total"] if q in gdp)
    out = {
        "uk_pre_covid": uk_measure(uk_fail["total"], gdp, UK_PRE_COVID, False),
        "uk_full_ex_covid": uk_measure(uk_fail["total"], gdp, ("2000-Q1", last), True),
    }
    saved = json.loads(REAL.read_text())["eurostat"]
    index = {}
    for geo, value in saved.items():
        if geo.startswith(("EA", "EU")) or value is None:
            continue
        lags = {int(k): v for k, v in value["lags"].items()}
        if all(np.isfinite(lags[k]) for k in (*LEAD, *LAG)):
            index[geo] = lead_index(lags)
    values = np.array(list(index.values()))
    out["eurostat"] = {
        "n_countries": int(values.size),
        "median": float(np.median(values)),
        "n_negative": int((values < 0).sum()),
        "per_country": index,
    }
    return out


def real_confirmed(real: dict) -> tuple[bool, dict]:
    parts = {
        "uk_pre_covid": real["uk_pre_covid"]["lead_index_ci"][1] < 0,
        "uk_full_ex_covid": real["uk_full_ex_covid"]["lead_index_ci"][1] < 0,
        "eurostat_median": real["eurostat"]["median"] < 0,
    }
    return all(parts.values()), parts


def model_verdict(summary: dict, uk_point: float) -> str:
    low, high = summary["lead_index_ci_t"]
    if high < 0:
        return "มี lead"
    if low > uk_point:
        return "ไม่มี lead ระดับ UK"
    return "ไม่ชี้ขาด"


def gap_verdict(confirmed: bool, verdicts: dict[str, str]) -> str:
    if not confirmed:
        return "ช่องว่างไม่ยืนยัน (ข้อมูลจริงไม่ยืนยัน lead ครบทั้งสามชุด)"
    if all(v == "ไม่มี lead ระดับ UK" for v in verdicts.values()):
        return "ช่องว่างยืนยัน"
    if all(v == "มี lead" for v in verdicts.values()):
        return "ไม่มีช่องว่าง"
    return "ไม่ชี้ขาด"


def show_profile(label: str, profile: dict) -> None:
    print(f"   {label:24s} " + " ".join(f"{k:+d}:{profile[k]:+.2f}" for k in LAGS))


def main() -> None:
    real = real_reference()
    print("== ข้อมูลจริง (LeadIndex: ติดลบ = ล้มนำ GDP) ==")
    for key, label in (
        ("uk_pre_covid", "UK ก่อน COVID"),
        ("uk_full_ex_covid", "UK ทั้งช่วงตัด 2020–21"),
    ):
        r = real[key]
        print(
            f"{label:26s} n={r['n']:3d} LeadIndex={r['lead_index']:+.2f} "
            f"[{r['lead_index_ci'][0]:+.2f}, {r['lead_index_ci'][1]:+.2f}]  "
            f"corr0={r['corr0']:+.2f}  k ที่ต่ำสุด={r['k_min']:+d} ({r['corr_min']:+.2f})"
        )
        show_profile("โปรไฟล์ lag", r["profile"])
    e = real["eurostat"]
    print(
        f"Eurostat {e['n_countries']} ประเทศ: LeadIndex มัธยฐาน {e['median']:+.2f} "
        f"ติดลบ {e['n_negative']}/{e['n_countries']}"
    )
    confirmed, parts = real_confirmed(real)
    print(f"ข้อมูลจริง lead ยืนยัน (ต้องครบสามข้อ): {confirmed}  {parts}\n")

    uk_point = real["uk_pre_covid"]["lead_index"]
    result: dict = {"real": real, "real_confirmed": confirmed, "real_parts": parts, "model": {}}
    verdicts: dict[str, str] = {}
    for cycle in ("A", "B", "C"):
        print(f"== โมเดล คู่ {cycle} ({len(SEEDS)} seed, ×10) ==")
        result["model"][cycle] = {}
        for column in ("total", "c_firm", "illiquid", "insolvent"):
            s = model_summary(cycle, column)
            result["model"][cycle][column] = s
            low, high = s["lead_index_ci_t"]
            blo, bhi = s["lead_index_ci_bootstrap"]
            print(
                f" {column:10s} LeadIndex={s['lead_index_mean']:+.2f} "
                f"t-CI [{low:+.2f}, {high:+.2f}] boot [{blo:+.2f}, {bhi:+.2f}]  "
                f"corr0={s['corr0']:+.2f}  "
                f"k ต่ำสุด={s['k_min']:+d} ({s['corr_min']:+.2f})"
            )
            if column == "total":
                show_profile("โปรไฟล์ lag (เฉลี่ย seed)", s["mean_profile"])
                print(
                    "   LeadIndex รายseed: "
                    + " ".join(f"{x:+.2f}" for x in s["lead_index_per_seed"])
                )
        if cycle in ("B", "C"):
            verdicts[cycle] = model_verdict(result["model"][cycle]["total"], uk_point)
            print(f" -> ตัดสินคู่ {cycle}: {verdicts[cycle]}")
        check = model_summary(cycle, "total", exclude_zero_seeds=True)
        result["model"][cycle]["total_no_zero_seeds"] = check
        print(
            f" ตรวจซ้ำ (เฉพาะ seed ไม่มีไตรมาสศูนย์ n={check['n_seeds']}, log จำนวน): "
            f"LeadIndex={check['lead_index_mean']:+.2f} "
            f"[{check['lead_index_ci_t'][0]:+.2f}, {check['lead_index_ci_t'][1]:+.2f}]"
        )
        print()
    result["verdicts"] = verdicts
    result["gap"] = gap_verdict(confirmed, verdicts)
    print("ข้อสรุปช่องว่าง:", result["gap"], verdicts)
    (OUT / "result_lag.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
