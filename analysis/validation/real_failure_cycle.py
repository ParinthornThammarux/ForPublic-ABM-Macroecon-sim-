"""วัดความเป็นวัฏจักรของการล้มละลายของ firm จากข้อมูลจริง (ที่ไม่ใช่สหรัฐฯ) เป็นเป้าให้โมเดล (Plan.md §10.3)

    uv run python analysis/validation/real_failure_cycle.py            # วัด (cache ข้อมูลใน outputs/)
    uv run python analysis/validation/real_failure_cycle.py --refresh  # ดึงข้อมูลใหม่

ที่มา: Plan.md §10.3 ตั้งเกณฑ์ "จำนวนล้มช่วง GDP แย่สุด 25% ÷ ดีสุด 25% ≥ 1.5" เป็น **เกณฑ์ภายในของการสำรวจ**
ไม่ได้มาจากข้อมูลจริง และ configs/targets/*.toml มี [[gap]] "อัตราล้มละลายของ firm: ยังไม่ได้ดึง" สคริปต์นี้ปิดช่องนั้น
โดยดึงจากต้นทางเท่านั้น (ไม่ใส่ตัวเลขจากความจำ) และใช้ชุดที่ **ไม่ใช่สหรัฐฯ 1985–2019** (ชุดนั้นเป็น held-out
ของชุดตรวจ loss ของ bank: docs/validation/out_of_sample.md)

แหล่งข้อมูล (ทั้งหมดเป็นข้อมูลสาธารณะ ดึงด้วยโปรแกรม):
 - UK Insolvency Service "Company Insolvency Statistics" (Long-Run Series CSV: รายเดือน ปรับฤดูกาล
   อังกฤษและเวลส์ 2000–) คู่กับ ONS ABMI (GDP จริง รายไตรมาส ปรับฤดูกาล) — **ชุดหลัก** ยาวและคลุมวิกฤต 2008
 - Eurostat `sts_rb_q` (ดัชนีจำนวนการประกาศล้มละลาย รายไตรมาส ปรับฤดูกาล 2015–) คู่กับ `namq_10_gdp`
   (CLV_I15, SCA) — **ชุดรอง** สั้น (≈ 45 ไตรมาส) และมี COVID อยู่ตรงกลาง

**เกณฑ์ที่ตั้งก่อนรัน (ไม่ปรับหลังเห็นผล)**
1. ตัวชี้วัด (นิยามเดียวกับที่ใช้ฝั่งโมเดลใน cycle_amplitude.py / side_effects.py):
   cycle ของ GDP = HP (λ = 1600) ของ log GDP จริง; cycle ของการล้ม = HP ของ log จำนวนล้ม
   (ส่วนเบี่ยงเบนเป็นสัดส่วน
   จาก trend: ตัด trend ของจำนวนบริษัทออก)
   (ก) **ความไว β** = Cov(cycle ล้ม, cycle GDP) / Var(cycle GDP) = % ที่จำนวนล้มเปลี่ยนต่อ cycle GDP +1%
       (ค่าลบ = ล้มมากช่วงเศรษฐกิจแย่) (ข) corr ที่ lag 0 และโปรไฟล์ lag −4…+8 (บวก = ล้มตามหลัง GDP)
   (ค) อัตราส่วนล้มแย่÷ดี = ค่าเฉลี่ย exp(cycle ล้ม) ในไตรมาสที่ cycle GDP ต่ำสุด 25% ÷ สูงสุด 25%
2. ช่วงข้อมูล: UK ชุดหลัก = 2000Q1–2019Q4 (ก่อน COVID: ช่วงที่การล้มไม่ถูกมาตรการพิเศษของรัฐบิดเบือนตามที่ผมคาด แต่ยัง
   ไม่ได้เปิดอ่านต้นฉบับมาตรการ) รายงานเสริม: 2000Q1–2026Q2 ทั้งช่วง และตัด 2020Q1–2021Q4 ออกตอนคำนวณ
   (HP ทำบนช่วงเต็มก่อนตัด) Eurostat: 2015Q1– ทุกประเทศที่มีครบและไม่มีไตรมาสศูนย์ ตัด 2020Q1–2021Q4 ตอนคำนวณ
3. CI 95%: moving-block bootstrap ข้ามไตรมาส (บล็อก 8 ไตรมาส, 2000 ครั้ง, seed คงที่) ของ UK; Eurostat
   รายงานมัธยฐาน
   และช่วงข้ามประเทศ
4. การอ่านผลเทียบโมเดล (ที่ตั้งไว้ก่อน): โมเดลที่ cycle ระดับสหรัฐฯ (cycle_amplitude.py: ความไว −11%, ล้มแย่÷ดี
   1.3,
   corr −0.3)
   - **"โมเดลอ่อนเกิน"** ถ้า CI ของ β จริง (UK ก่อน COVID) อยู่ต่ำกว่าความไวของโมเดลทั้งช่วง (|β| จริงใหญ่กว่า)
   - **"โมเดลสอดคล้อง"** ถ้า CI ของ β จริง คลุมความไวของโมเดล
   - **"โมเดลแรงเกิน"** ถ้า CI อยู่เหนือ (|β| จริงเล็กกว่า)
   - ถ้า UK ก่อน COVID กับมัธยฐาน Eurostat ได้เครื่องหมายต่างกัน = **ไม่ชี้ขาด** ห้ามเลือกชุดที่ถูกใจ
**แหล่งที่สาม (เพิ่มหลังเห็นผลข้อ 1–4 ของ UK และ Eurostat รายไตรมาส: UK ก่อน COVID β ลบ แต่ Eurostat รายไตรมาส
β ≈ 0 ถึงบวก จึง "ไม่ชี้ขาด" ตามข้อ 4; แหล่งนี้เพิ่มเพื่อแก้ทางตันนั้น ไม่ใช่เกณฑ์ที่ตั้งก่อนเห็นผลทั้งหมด เกณฑ์ข้อ 6
เขียนก่อนรันแหล่งนี้)**
6. Eurostat `bd_9eg_l_form_r2` (employer business demography รายปี 2004–2019 ตัด 2020)
   อัตราเลิกกิจการของ employer
   enterprises `V97030` (ตรวจรหัสจากข้อมูล: DE 2012 V11930 ÷ V11910 = 113,105 ÷ 1,373,969 = 8.23% =
   V97030)
   NACE B-N_X_K642 legal form TOTAL คู่กับ GDP จริงรายปี `nama_10_gdp` (CLV_I15)
   **นี่คือการเลิกกิจการ (exit) ไม่ใช่การล้มละลาย** จึงเป็นหลักฐานรองของทิศทางและขนาดเท่านั้น
   วัด: panel ส่วนต่างอันดับหนึ่ง Δln(death rate) ถดถอยบน Δln(GDP) (country fixed effects:
   หักค่าเฉลี่ยรายประเทศ)
   ใช้ประเทศที่มีส่วนต่างที่ต่อเนื่อง ≥ 6 ปี; CI 95% bootstrap ข้ามประเทศ 2000 ครั้ง; รายงาน β ที่ GDP ปีเดียวกัน (หลัก)
   และที่ GDP ปีก่อนหน้า (เสริม) ตีความ: ถ้าการล้ม = β × cycle และ trend โตคงที่ (ถูกหักด้วย FE) สัมประสิทธิ์ส่วนต่าง
   = β
   เดียวกับข้อ 1(ก) อ่านผล: UK ก่อน COVID กับแหล่งนี้เครื่องหมายเดียวกันและ CI ซ้อนกัน = **ชี้ไปทางเดียวกัน**;
   ต่างเครื่องหมาย
   หรือ CI ของแหล่งนี้คลุมศูนย์ = **ยังไม่ชี้ขาดเรื่องขนาด** (ข้อสรุปที่ไม่ขึ้นกับเครื่องหมายคือ "ไม่มีแหล่งไหนสนับสนุนอัตราส่วน
   ≥ 1.5")
5. ระดับ: อัตรา insolvency ต่อ 10,000 บริษัทต่อปี (12-month rolling ของ UK) รายงานช่วงที่มี;
   **ตัวส่วนคือบริษัทที่จดทะเบียน
   (รวมบริษัทไม่มีพนักงาน/ไม่ดำเนินกิจการ) ไม่ใช่ firm ที่จ้างงาน** จึงเทียบกับอัตราล้มของโมเดลได้เป็นขอบเขตเท่านั้น
"""

import argparse
import csv
import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

from abm.observers.moments import hp_filter

RAW = Path("outputs/real_failure_cycle")
LAGS = tuple(range(-4, 9))
BOOTSTRAP, BLOCK = 2000, 8
COVID = ("2020-Q1", "2021-Q4")
UK_PRE_COVID = ("2000-Q1", "2019-Q4")
UK_RELEASE = "company-insolvencies-october-2026"
# ความไวของโมเดลที่ cycle ระดับสหรัฐฯ และที่ไม่มี shock (cycle_amplitude.py, side_effects.py)
MODEL_SENSITIVITY = {
    "ไม่มี shock": -4.4,
    "cycle ระดับสหรัฐฯ (ภาษี)": -11.4,
    "cycle ระดับสหรัฐฯ (MPC)": -10.7,
}
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data"


def get(url: str, name: str, refresh: bool) -> str:
    """ดึง URL แล้วเก็บใน outputs/ (cache) ทำซ้ำได้โดยไม่ต้องดึงใหม่"""
    path = RAW / name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        text = response.read().decode("utf-8-sig")
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def quarter_label(year: int, quarter: int) -> str:
    return f"{year}-Q{quarter}"


def quarters_between(first: str, last: str) -> list[str]:
    y, q = int(first[:4]), int(first[-1])
    out = []
    while quarter_label(y, q) <= last:
        out.append(quarter_label(y, q))
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def uk_insolvencies(refresh: bool) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """(อนุกรมรายไตรมาสของ total/compulsory ปรับฤดูกาล, อัตราต่อ 10,000 บริษัท 12 เดือนรายเดือน)"""
    api = f"https://www.gov.uk/api/content/government/statistics/{UK_RELEASE}"
    content = json.loads(get(api, "uk_release.json", refresh))
    link = next(
        a["url"]
        for a in content["details"]["attachments"]
        if a.get("title", "").startswith("Long-Run Series in CSV")
    )
    text = get(link, "uk_long_run.csv", refresh)
    monthly: dict[str, dict[str, list[float]]] = {}
    rate: dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(text)):
        year, month = int(row["year"]), int(row["month"])
        label = quarter_label(year, (month - 1) // 3 + 1)
        for key, column in (("total", "total_ew_sa"), ("compulsory", "compliq_ew_sa")):
            if re.fullmatch(r"-?\d+(\.\d+)?", row[column]):
                monthly.setdefault(key, {}).setdefault(label, []).append(float(row[column]))
        if re.fullmatch(r"\d+(\.\d+)?", row["tot_rate_ew"]):
            rate[f"{year}-{month:02d}"] = float(row["tot_rate_ew"])
    series = {
        key: {q: sum(v) for q, v in by_q.items() if len(v) == 3} for key, by_q in monthly.items()
    }
    return series, rate


def uk_gdp(refresh: bool) -> dict[str, float]:
    text = get(
        "https://www.ons.gov.uk/generator?format=csv&uri=/economy/grossdomesticproductgdp"
        "/timeseries/abmi/ukea",
        "uk_gdp_abmi.csv",
        refresh,
    )
    out = {}
    for row in csv.reader(io.StringIO(text)):
        match = re.fullmatch(r"(\d{4}) Q([1-4])", row[0]) if row else None
        if match:
            out[quarter_label(int(match[1]), int(match[2]))] = float(row[1])
    return out


def eurostat_panel(
    refresh: bool,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    fail_csv = get(
        f"{EUROSTAT}/sts_rb_q/Q.BKRT.B-S_X_O_S94.SCA.I21.?format=SDMX-CSV&startPeriod=2015-Q1",
        "eurostat_bankruptcies.csv",
        refresh,
    )
    gdp_csv = get(
        f"{EUROSTAT}/namq_10_gdp/Q.CLV_I15.SCA.B1GQ.?format=SDMX-CSV&startPeriod=2010-Q1",
        "eurostat_gdp.csv",
        refresh,
    )
    fail: dict[str, dict[str, float]] = {}
    gdp: dict[str, dict[str, float]] = {}
    for text, target in ((fail_csv, fail), (gdp_csv, gdp)):
        for row in csv.DictReader(io.StringIO(text)):
            if row["OBS_VALUE"] != "":  # ค่าว่าง = ไม่มีข้อมูล (ไม่ใช่ศูนย์)
                target.setdefault(row["geo"], {})[row["TIME_PERIOD"]] = float(row["OBS_VALUE"])
    return fail, gdp


def eurostat_annual(
    refresh: bool,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    """(อัตราเลิกกิจการ V97030 ของ employer enterprises, GDP จริง CLV_I15) รายปี รายประเทศ"""
    death_csv = get(
        f"{EUROSTAT}/bd_9eg_l_form_r2/A.V97030.TOTAL.B-N_X_K642.?format=SDMX-CSV"
        "&startPeriod=2004&endPeriod=2019",
        "eurostat_employer_death_rate.csv",
        refresh,
    )
    gdp_csv = get(
        f"{EUROSTAT}/nama_10_gdp/A.CLV_I15.B1GQ.?format=SDMX-CSV&startPeriod=2003&endPeriod=2019",
        "eurostat_gdp_annual.csv",
        refresh,
    )
    out: list[dict[str, dict[int, float]]] = []
    for text in (death_csv, gdp_csv):
        by_geo: dict[str, dict[int, float]] = {}
        for row in csv.DictReader(io.StringIO(text)):
            if row["OBS_VALUE"] != "":
                by_geo.setdefault(row["geo"], {})[int(row["TIME_PERIOD"])] = float(row["OBS_VALUE"])
        out.append(by_geo)
    return out[0], out[1]


def annual_panel(deaths: dict[str, dict[int, float]], gdp: dict[str, dict[int, float]]) -> dict:
    """panel ส่วนต่างอันดับหนึ่ง: Δln(death rate) ~ Δln(GDP) หัก FE รายประเทศ; CI bootstrap ข้ามประเทศ"""
    blocks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for geo, rate in deaths.items():
        if geo not in gdp:
            continue
        years = sorted(y for y in rate if y - 1 in rate and y in gdp[geo] and y - 1 in gdp[geo])
        if len(years) < 6 or any(rate[y] <= 0 for y in years):
            continue
        d_fail = np.array([np.log(rate[y] / rate[y - 1]) for y in years])
        d_gdp = np.array([np.log(gdp[geo][y] / gdp[geo][y - 1]) for y in years])
        lagged = [y - 1 in gdp[geo] and y - 2 in gdp[geo] for y in years]
        d_lag = np.array(
            [
                np.log(gdp[geo][y - 1] / gdp[geo][y - 2]) if ok else np.nan
                for y, ok in zip(years, lagged, strict=True)
            ]
        )
        blocks[geo] = (d_fail, d_gdp, d_lag)

    def slope(countries: list[str], which: int) -> float:
        num = den = 0.0
        for geo in countries:
            f, g = blocks[geo][0], blocks[geo][which]
            ok = ~np.isnan(g)
            if ok.sum() < 3:
                continue
            f, g = f[ok] - f[ok].mean(), g[ok] - g[ok].mean()
            num += float((f * g).sum())
            den += float((g * g).sum())
        return 100.0 * num / den if den > 0 else float("nan")

    names = sorted(blocks)
    rng = np.random.default_rng(0)
    result: dict = {"countries": names, "n_obs": int(sum(b[0].size for b in blocks.values()))}
    for label, which in (("same_year", 1), ("previous_year", 2)):
        draws = [
            slope([names[i] for i in rng.integers(0, len(names), len(names))], which)
            for _ in range(BOOTSTRAP)
        ]
        low, high = np.nanpercentile(draws, [2.5, 97.5])
        result[label] = {"beta": slope(names, which), "ci": (float(low), float(high))}
    return result


def aligned(
    fail: dict[str, float], gdp: dict[str, float], first: str, last: str
) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """ไตรมาสที่ต่อเนื่องครบทั้งสองชุดในช่วง [first, last] (ไม่ครบ/ล้มเป็นศูนย์ → None)"""
    quarters = [q for q in quarters_between(first, last) if q in fail and q in gdp]
    full = quarters_between(quarters[0], quarters[-1]) if quarters else []
    if len(quarters) < 24 or quarters != full:
        return None
    f = np.array([fail[q] for q in quarters])
    g = np.array([gdp[q] for q in quarters])
    if (f <= 0).any() or (g <= 0).any():
        return None
    return quarters, np.log(f), np.log(g)


def cycles(log_fail: np.ndarray, log_gdp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return hp_filter(log_fail)[1], hp_filter(log_gdp)[1]


def statistics(cf: np.ndarray, cg: np.ndarray) -> dict[str, float]:
    """β (% ต่อ cycle GDP +1%), corr lag 0, ล้มแย่÷ดี (cf, cg ผ่านการตัดไตรมาสที่ไม่ใช้แล้ว)"""
    n = cg.size // 4
    order = np.argsort(cg)
    ratio = float(np.exp(cf[order[:n]]).mean() / np.exp(cf[order[-n:]]).mean())
    return {
        "beta": float(100.0 * np.cov(cf, cg)[0, 1] / np.var(cg, ddof=1) * 0.01),
        "corr0": float(np.corrcoef(cf, cg)[0, 1]),
        "ratio": ratio,
    }


def lag_profile(cf: np.ndarray, cg: np.ndarray, keep: np.ndarray) -> dict[int, float]:
    """corr(cf ที่ t+k, cg ที่ t) ใช้เฉพาะคู่ที่ทั้งสองไตรมาสอยู่ในชุดที่ใช้"""
    out = {}
    for k in LAGS:
        t = np.arange(max(0, -k), min(cg.size, cg.size - k))
        t = t[keep[t] & keep[t + k]]
        out[k] = float(np.corrcoef(cf[t + k], cg[t])[0, 1]) if t.size > 8 else float("nan")
    return out


def block_bootstrap(cf: np.ndarray, cg: np.ndarray) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(0)
    n = cg.size
    starts = np.arange(n - BLOCK + 1)
    draws: dict[str, list[float]] = {"beta": [], "corr0": [], "ratio": []}
    for _ in range(BOOTSTRAP):
        pick = rng.choice(starts, size=-(-n // BLOCK))
        index = (pick[:, None] + np.arange(BLOCK)).ravel()[:n]
        s = statistics(cf[index], cg[index])
        for key in draws:
            draws[key].append(s[key])
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in draws.items()}


def measure(
    fail: dict[str, float], gdp: dict[str, float], span: tuple[str, str], drop_covid: bool = False
) -> dict | None:
    data = aligned(fail, gdp, *span)
    if data is None:
        return None
    quarters, log_fail, log_gdp = data
    cf, cg = cycles(log_fail, log_gdp)
    keep = (
        np.array([not (COVID[0] <= q <= COVID[1]) for q in quarters])
        if drop_covid
        else (np.ones(len(quarters), dtype=bool))
    )
    result = statistics(cf[keep], cg[keep])
    result["n"] = int(keep.sum())
    result["sigma_gdp"] = float(cg[keep].std(ddof=1))
    result["sigma_fail"] = float(cf[keep].std(ddof=1))
    result["lags"] = lag_profile(cf, cg, keep)
    result["ci"] = block_bootstrap(cf[keep], cg[keep])
    return result


def show(name: str, r: dict | None) -> None:
    if r is None:
        print(f"{name:34s} ข้อมูลไม่ครบ")
        return
    lo, hi = r["ci"]["beta"]
    print(
        f"{name:34s} n={r['n']:3d}  σ(GDP)={r['sigma_gdp']:.4f}  σ(ล้ม)={r['sigma_fail']:.3f}  "
        f"β={r['beta']:+7.1f}% [{lo:+.1f}, {hi:+.1f}]  corr0={r['corr0']:+.2f} "
        f"[{r['ci']['corr0'][0]:+.2f}, {r['ci']['corr0'][1]:+.2f}]  "
        f"แย่÷ดี={r['ratio']:.2f} [{r['ci']['ratio'][0]:.2f}, {r['ci']['ratio'][1]:.2f}]"
    )


def show_lags(r: dict | None) -> None:
    if r:
        print("   lag " + " ".join(f"{k:+d}:{v:+.2f}" for k, v in r["lags"].items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    uk_fail, uk_rate = uk_insolvencies(args.refresh)
    gdp = uk_gdp(args.refresh)
    last = max(q for q in uk_fail["total"] if q in gdp)
    results: dict[str, dict | None] = {}

    print(f"== UK (อังกฤษและเวลส์; ปรับฤดูกาล; ข้อมูลถึง {last}) ==")
    for key, label in (("total", "รวมทุกประเภท"), ("compulsory", "compulsory liquidation")):
        for name, span, drop in (
            ("ก่อน COVID 2000Q1–2019Q4", UK_PRE_COVID, False),
            ("ทั้งช่วง", ("2000-Q1", last), False),
            ("ทั้งช่วง ตัด 2020–21", ("2000-Q1", last), True),
        ):
            tag = f"UK {label} | {name}"
            results[tag] = measure(uk_fail[key], gdp, span, drop)
            show(tag, results[tag])
            if key == "total" and name.startswith("ก่อน"):
                show_lags(results[tag])

    rates = {m: v for m, v in uk_rate.items()}
    if rates:
        months = sorted(rates)
        peak = max(rates, key=rates.get)
        print(
            f"\nอัตรา insolvency ต่อ 10,000 บริษัท (12 เดือน): มีข้อมูล {months[0]}–{months[-1]}; "
            f"เฉลี่ย {np.mean(list(rates.values())):.1f}, ต่ำสุด {min(rates.values()):.1f}, "
            f"สูงสุด {rates[peak]:.1f} ({peak}) → {rates[peak] / 100:.2f}%/ปี ที่จุดสูงสุด"
        )

    fail, g = eurostat_panel(args.refresh)
    print("\n== Eurostat (sts_rb_q × namq_10_gdp; ปรับฤดูกาล; ตัด 2020–21 ตอนคำนวณ) ==")
    panel = {}
    for geo in sorted(fail):
        if geo in g:
            r = measure(fail[geo], g[geo], ("2015-Q1", "2026-Q4"), drop_covid=True)
            if r is not None:
                panel[geo] = r
    for geo in ("EA20", "EU27_2020"):
        if geo in panel:
            show(f"Eurostat {geo}", panel[geo])
            show_lags(panel[geo])
    countries = {k: v for k, v in panel.items() if not k.startswith(("EA", "EU"))}
    if countries:
        betas = np.array([v["beta"] for v in countries.values()])
        corrs = np.array([v["corr0"] for v in countries.values()])
        ratios = np.array([v["ratio"] for v in countries.values()])
        print(
            f"ข้าม {len(countries)} ประเทศ: β มัธยฐาน {np.median(betas):+.1f}% "
            f"[ต่ำสุด {betas.min():+.1f}, สูงสุด {betas.max():+.1f}], ประเทศที่ β < 0: "
            f"{int((betas < 0).sum())}/{betas.size}; corr0 มัธยฐาน {np.median(corrs):+.2f}; "
            f"แย่÷ดี มัธยฐาน {np.median(ratios):.2f}"
        )
    deaths, gdp_annual = eurostat_annual(args.refresh)
    annual = annual_panel(deaths, gdp_annual)
    print(
        f"\n== Eurostat รายปี: อัตราเลิกกิจการ employer enterprises 2004–2019 "
        f"({len(annual['countries'])} ประเทศ, {annual['n_obs']} ส่วนต่าง) =="
    )
    for label, name in (("same_year", "GDP ปีเดียวกัน"), ("previous_year", "GDP ปีก่อนหน้า")):
        a = annual[label]
        print(f"β ({name}) = {a['beta']:+.1f}% [{a['ci'][0]:+.1f}, {a['ci'][1]:+.1f}]")

    RAW.mkdir(parents=True, exist_ok=True)
    out = {
        "uk": results,
        "eurostat": panel,
        "eurostat_annual": annual,
        "model_sensitivity": MODEL_SENSITIVITY,
    }
    (RAW / "result.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\nบันทึก {RAW / 'result.json'}")


if __name__ == "__main__":
    main()
