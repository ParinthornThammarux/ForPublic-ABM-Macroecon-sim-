"""ดึงข้อมูลสาธารณะแล้วสร้างเป้าฝั่งการเงินรายประเทศ `configs/targets/<ประเทศ>.toml` (Plan.md §7.3.2)

    uv run python analysis/calibration/fetch_financial_targets.py --out configs/targets

ช่วงเป้าของแต่ละ series = ค่าต่ำสุด–สูงสุดของค่าเฉลี่ยรายปีในช่วง 2010–ปีเต็มล่าสุด (ไม่ใช่ค่าเดียว: โมเดลเป็น
เศรษฐกิจ generic จึงต้องอยู่ในช่วงที่ประเทศนั้นเคยผ่านจริง)
แหล่ง: FRED (Fed charge-off, C&I loans, GDP), ECB Data Portal
(BSI สินเชื่อ NFC, MNA GDP), IMF DataMapper (หนี้รัฐบาลทั่วไป/GDP), BIS (สินเชื่อ NFC ทุกผู้ให้กู้ / GDP) และตัวเลขที่
อ่านจากประกาศของ ECB/BOT ด้วยมือ (ระบุ URL และข้อความที่อ้าง)
`scored = false` = ไม่นำไปตัดสินผ่าน/ไม่ผ่าน (นิยามต่าง
จากตัวชี้วัดในโมเดล) ข้อมูลที่ดึงไม่ได้/ไม่ได้ยืนยันถูกบันทึกเป็น `[[gap]]` ไม่ใส่ตัวเลขที่เดาเอง
"""

import argparse
import csv
import io
import json
import statistics
import time
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

FIRST_YEAR = 2010
LAST_FULL_YEAR = 2025  # series รายไตรมาส/เดือนมีครบปีนี้ (ตรวจใน `annual`)


def get(url: str) -> str:
    request = urllib.request.Request(url, headers={"Accept": "text/csv, application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return response.read().decode("utf-8")


def fred(series: str) -> list[tuple[str, float]]:
    text = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")
    rows = list(csv.reader(io.StringIO(text)))[1:]
    return [(d, float(v)) for d, v in rows if v not in ("", ".")]


def annual(rows: list[tuple[str, float]], per_year: int) -> dict[int, float]:
    """ค่าเฉลี่ยรายปี (เฉพาะปีที่มีข้อมูลครบ per_year ค่า)"""
    by_year: dict[int, list[float]] = defaultdict(list)
    for label, value in rows:
        by_year[int(label[:4])].append(value)
    return {
        y: statistics.mean(v)
        for y, v in by_year.items()
        if len(v) == per_year and FIRST_YEAR <= y <= LAST_FULL_YEAR
    }


def ecb(key: str) -> list[tuple[str, float]]:
    text = get(
        f"https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod=2009-01"
    )
    return [(r["TIME_PERIOD"], float(r["OBS_VALUE"])) for r in csv.DictReader(io.StringIO(text))]


def bis_nfc_credit(country: str) -> dict[int, float]:
    key = f"Q.{country}.N.A.M.770.A"
    text = get(f"https://stats.bis.org/api/v1/data/WS_TC/{key}?format=csv")
    rows = [(r["TIME_PERIOD"], float(r["OBS_VALUE"])) for r in csv.DictReader(io.StringIO(text))]
    return {y: v / 100 for y, v in annual(rows, 4).items()}


def imf_debt(code: str) -> dict[int, float]:
    data = json.loads(get("https://www.imf.org/external/datamapper/api/v1/GGXWDG_NGDP"))
    values = data["values"]["GGXWDG_NGDP"][code]
    return {int(y): v / 100 for y, v in values.items() if FIRST_YEAR <= int(y) <= 2024}


def ecb_monthly(key: str) -> dict[str, float]:
    """series รายเดือนของ ECB (ป้ายเดือน YYYY-MM → ค่า) หน่วงเวลาเล็กน้อยกันถูกจำกัดอัตราเรียก"""
    time.sleep(3)
    return dict(ecb(key))


def mro_monthly() -> dict[str, float]:
    """อัตรา MRO ที่ใช้ในแต่ละเดือน: series ของ ECB ให้เฉพาะวันที่เปลี่ยนอัตรา จึงต่อค่าเดิมไปข้างหน้า"""
    changes = sorted(ecb("FM/B.U2.EUR.4F.KR.MRR_FR.LEV"))
    months = sorted(m for m in ecb_monthly("MIR/M.U2.B.A2I.AM.R.A.2240.EUR.N"))
    out: dict[str, float] = {}
    for month in months:
        current = [v for d, v in changes if d[:7] <= month]
        if current:
            out[month] = current[-1]
    return out


def model_input(parameter: str, value: float, concept: str, source: str, series: str) -> str:
    """ค่าที่ใส่ใน config เป็นข้อมูลโครงสร้างของประเทศ (ไม่ได้ calibrate): สัดส่วนต่อปี"""
    return (
        "[[input]]\n"
        f'parameter = "{parameter}"\n'
        f"value = {value:.5g}\n"
        f'concept = "{concept}"\n'
        f'series = "{series}"\n'
        f'source = "{source}"\n'
    )


def euro_area_spreads() -> list[str]:
    """ส่วนต่างดอกเบี้ย bank ยูโรโซนเทียบ MRO (เฉลี่ย 2010–2025) ใช้เป็น banks.*_spread_annual"""
    mro = mro_monthly()
    loan = ecb_monthly("MIR/M.U2.B.A2I.AM.R.A.2240.EUR.N")
    deposit = ecb_monthly("MIR/M.U2.B.L21.A.R.A.2250.EUR.N")
    months = [m for m in sorted(mro) if m in loan and m in deposit and m[:4] <= str(LAST_FULL_YEAR)]
    loan_spread = statistics.mean(loan[m] - mro[m] for m in months) / 100
    deposit_spread = statistics.mean(mro[m] - deposit[m] for m in months) / 100
    source = "ECB Data Portal (MIR, FM)"
    return [
        model_input(
            "banks.loan_spread_annual",
            loan_spread,
            "ต้นทุนการกู้ของ NFC (บริษัท) ลบ MRO เฉลี่ยรายเดือน 2010–2025",
            source,
            "MIR.M.U2.B.A2I.AM.R.A.2240.EUR.N − FM.B.U2.EUR.4F.KR.MRR_FR.LEV",
        ),
        model_input(
            "banks.deposit_spread_annual",
            deposit_spread,
            "MRO ลบดอกเบี้ยเงินฝากเมื่อทวงถามของครัวเรือน เฉลี่ยรายเดือน 2010–2025",
            source,
            "FM.B.U2.EUR.4F.KR.MRR_FR.LEV − MIR.M.U2.B.L21.A.R.A.2250.EUR.N",
        ),
    ]


def ecb_since(key: str, start: str) -> dict[str, float]:
    """series ของ ECB ตั้งแต่เดือน start (ข้ามค่าว่าง) หน่วงเวลาเล็กน้อยกันถูกจำกัดอัตราเรียก"""
    time.sleep(3)
    text = get(
        f"https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod={start}"
    )
    return {
        r["TIME_PERIOD"]: float(r["OBS_VALUE"])
        for r in csv.DictReader(io.StringIO(text))
        if r["OBS_VALUE"] != ""
    }


# ช่วงขึ้นดอกเบี้ยของ ECB ที่ใช้วัด deposit beta: (ป้าย, เดือนก่อนขึ้น, เดือนหลังขึ้นครบ) แต่ละช่วงเลือกให้
# MRO คงที่ตลอดหน้าต่าง (2005–08: 2.00 → 4.25 ก่อนลดเดือน ต.ค. 2008;
# 2021–24: 0.00 → 4.50 ก่อนลดเดือน มิ.ย. 2024)
HIKE_CYCLES = (
    ("2005-2008", ("2005-09", "2005-11"), ("2008-07", "2008-09")),
    ("2021-2024", ("2021-10", "2021-12"), ("2024-01", "2024-03")),
)


def euro_area_deposit_betas() -> list[str]:
    """deposit beta สะสม = Δ(ดอกเบี้ยเงินฝากทวงถาม) / Δ(MRO) ก่อน–หลังรอบขึ้นดอกเบี้ย (Plan.md §5.3)"""
    changes = sorted(
        list(ecb_since("FM/B.U2.EUR.4F.KR.MRR_MBR.LEV", "2003-01").items())
        + list(ecb_since("FM/B.U2.EUR.4F.KR.MRR_FR.LEV", "2003-01").items())
    )
    nfc = ecb_since("MIR/M.U2.B.L21.A.R.A.2240.EUR.N", "2003-01")
    households = ecb_since("MIR/M.U2.B.L21.A.R.A.2250.EUR.N", "2003-01")

    def mro(month: str) -> float:
        return [v for d, v in changes if d[:7] <= month][-1]

    def mean_over(window: tuple[str, str], series: dict[str, float] | None) -> float:
        months = [m for m in sorted(nfc) if window[0] <= m <= window[1]]
        return statistics.mean(mro(m) if series is None else series[m] for m in months)

    out = []
    for label, before, after in HIKE_CYCLES:
        d_policy = mean_over(after, None) - mean_over(before, None)
        for sector, series, code in (
            ("NFC (บริษัท)", nfc, "2240"),
            ("ครัวเรือน", households, "2250"),
        ):
            beta = (mean_over(after, series) - mean_over(before, series)) / d_policy
            out.append(
                computed_reference(
                    f"deposit_beta_{'nfc' if code == '2240' else 'households'}_{label}",
                    beta,
                    concept=(
                        f"Δดอกเบี้ยเงินฝากทวงถามใหม่ของ{sector} / ΔMRO รอบขึ้นดอกเบี้ย {label} "
                        f"(MRO +{d_policy:.2f} จุด; หน้าต่างก่อน {before[0]}..{before[1]} "
                        f"หลัง {after[0]}..{after[1]})"
                    ),
                    source="ECB Data Portal (MIR, FM)",
                    series=(
                        f"MIR.M.U2.B.L21.A.R.A.{code}.EUR.N / "
                        "FM.B.U2.EUR.4F.KR.MRR_FR.LEV และ MRR_MBR.LEV (MBR ก่อน ต.ค. 2008)"
                    ),
                    why="โมเดลไม่มี metric นี้ (วัดจาก pass-through ของโมเดลใน scenario rate_hike แทน)",
                )
            )
    return out


def target(
    metric: str,
    values: dict[int, float],
    *,
    scale: float,
    concept: str,
    source: str,
    series: str,
    scored: bool,
    comparability: str,
) -> str:
    years = sorted(values)
    lo, hi = min(values.values()), max(values.values())
    return (
        "[[target]]\n"
        f'metric = "{metric}"  # ตัวชี้วัดของโมเดล คูณ scale ก่อนเทียบ\n'
        f"scale = {scale}\n"
        f"lo = {lo:.5g}\n"
        f"hi = {hi:.5g}\n"
        f"mean = {statistics.mean(values.values()):.5g}\n"
        f'window = "{years[0]}-{years[-1]}"\n'
        f'concept = "{concept}"\n'
        f'series = "{series}"\n'
        f'source = "{source}"\n'
        f"scored = {str(scored).lower()}\n"
        f'comparability = "{comparability}"\n'
    )


def manual(metric: str, value: float, concept: str, source: str, quote: str, why: str) -> str:
    return (
        "[[reference]]\n"
        f'metric = "{metric}"\n'
        f"value = {value}\n"
        f'concept = "{concept}"\n'
        f'source = "{source}"\n'
        f'quote = "{quote}"\n'
        f'not_scored_because = "{why}"\n'
    )


def range_reference(
    metric: str,
    values: dict[int, float],
    *,
    concept: str,
    source: str,
    series: str,
    why: str,
) -> str:
    """ตัวเลขอ้างอิงแบบช่วง (ค่าเฉลี่ยรายปีต่ำสุด–สูงสุด) ที่ไม่นับคะแนน: โมเดลยังไม่มี metric ตรงกัน"""
    years = sorted(values)
    return (
        "[[reference]]\n"
        f'metric = "{metric}"\n'
        f"value = {statistics.mean(values.values()):.5g}\n"
        f"lo = {min(values.values()):.5g}\n"
        f"hi = {max(values.values()):.5g}\n"
        f'window = "{years[0]}-{years[-1]}"\n'
        f'concept = "{concept}"\n'
        f'series = "{series}"\n'
        f'source = "{source}"\n'
        f'not_scored_because = "{why}"\n'
    )


def computed_reference(
    metric: str, value: float, *, concept: str, source: str, series: str, why: str
) -> str:
    """ตัวเลขอ้างอิงค่าเดียวที่คำนวณจากข้อมูลที่ดึงมา (ไม่ใช่ข้อความที่อ้างจากประกาศ) ไม่นับคะแนน"""
    return (
        "[[reference]]\n"
        f'metric = "{metric}"\n'
        f"value = {value:.3g}\n"
        f'concept = "{concept}"\n'
        f'series = "{series}"\n'
        f'source = "{source}"\n'
        f'not_scored_because = "{why}"\n'
    )


def gap(item: str, why: str) -> str:
    return f'[[gap]]\nitem = "{item}"\nwhy = "{why}"\n'


def header(country: str, name: str, note: str) -> str:
    return (
        f"# เป้าฝั่งการเงินของ {name}: "
        "สร้างโดย analysis/calibration/fetch_financial_targets.py (ห้ามแก้มือ)\n"
        f'[meta]\ncountry = "{country}"\nretrieved = "{date.today().isoformat()}"\n'
        f'note = "{note}"\n'
    )


GOV_DEBT = "หนี้รัฐบาลทั่วไป (gross) / GDP; โมเดลวัดหนี้สุทธิของรัฐ (−สินทรัพย์สุทธิ) จึงเป็นขอบล่างของ gross"
IMF_URL = "https://www.imf.org/external/datamapper/api/v1/GGXWDG_NGDP (GGXWDG_NGDP)"


def united_states() -> str:
    charge = {y: v / 100 for y, v in annual(fred("CORBLACBS"), 4).items()}
    gdp = annual(fred("GDP"), 4)
    ci = annual(fred("BUSLOANS"), 12)
    ci_gdp = {y: ci[y] / gdp[y] for y in ci if y in gdp}
    # Z.1 (ล้านดอลลาร์, ระดับรายไตรมาส) เทียบกับสินเชื่อธนาคาร: BUSLOANS เป็นพันล้านดอลลาร์ จึงคูณ 1000
    deposits = annual(fred("NCBCDTQ027S"), 4)
    bank_loans_nec = annual(fred("BLNECLBSNNCB"), 4)
    deposits_to_nec = {y: deposits[y] / bank_loans_nec[y] for y in deposits if y in bank_loans_nec}
    deposits_to_ci = {y: deposits[y] / (ci[y] * 1000) for y in deposits if y in ci}
    deposit_source = "Board of Governors Financial Accounts (Z.1) และ H.8 via FRED"
    parts = [
        header(
            "united_states",
            "สหรัฐอเมริกา",
            "ธนาคารพาณิชย์ทุกแห่ง; เศรษฐกิจนี้ใช้ตลาดทุนมาก สินเชื่อธนาคารจึงต่ำกว่าของโมเดล",
        ),
        target(
            "loan_loss_rate",
            charge,
            scale=4.0,
            concept="charge-off สุทธิของสินเชื่อธุรกิจ (net of recoveries) ต่อปี เป็นสัดส่วนของสินเชื่อ",
            source="Board of Governors of the Federal Reserve System via FRED",
            series="CORBLACBS (SA, annualized %, quarterly)",
            scored=True,
            comparability="loan_loss_rate ของโมเดลคือความสูญเสียของ bank/สินเชื่อต่อไตรมาส (×4 = ต่อปี)",
        ),
        target(
            "government_debt_to_gdp",
            imf_debt("USA"),
            scale=1.0,
            concept=GOV_DEBT,
            source=IMF_URL,
            series="GGXWDG_NGDP/USA",
            scored=True,
            comparability="gross ของ IMF สูงกว่าหนี้สุทธิของโมเดลเสมอ จึงเป็นเป้าแบบเข้มงวดสำหรับโมเดล",
        ),
        target(
            "loans_to_gdp",
            ci_gdp,
            scale=1.0,
            concept="สินเชื่อ C&I ของธนาคารพาณิชย์ / GDP (ไม่รวม CRE และตราสารหนี้ของ firm)",
            source="Board of Governors via FRED; BEA GDP via FRED",
            series="BUSLOANS (monthly, $bn) / GDP",
            scored=False,
            comparability="ขอบล่างเท่านั้น: สินเชื่อธนาคารต่อ firm ทั้งหมดสูงกว่านี้ (รวม CRE) จึงไม่ให้คะแนน",
        ),
        range_reference(
            "firm_deposits_to_bank_loans",
            deposits_to_ci,
            concept="เงินฝากและเงินสดรวมของ NFC (Z.1) / สินเชื่อ C&I ของธนาคารพาณิชย์ (H.8) เฉลี่ยรายปี",
            source=deposit_source,
            series="NCBCDTQ027S (ล้านดอลลาร์) / (BUSLOANS (พันล้านดอลลาร์) × 1000)",
            why=(
                "โมเดลไม่มี metric นี้; เงินฝากรวมของ NFC ไม่ได้อยู่ที่ธนาคารที่ให้กู้ทั้งหมด "
                "และตัวหารต่างกัน (ดู firm_deposits_to_bank_loans_nec)"
            ),
        ),
        range_reference(
            "firm_deposits_to_bank_loans_nec",
            deposits_to_nec,
            concept="เงินฝากและเงินสดรวมของ NFC / เงินกู้จากสถาบันรับฝากเงิน n.e.c. ที่ NFC เป็นหนี้ (Z.1)",
            source=deposit_source,
            series="NCBCDTQ027S / BLNECLBSNNCB (ทั้งคู่ล้านดอลลาร์)",
            why="นิยามหนี้ธนาคารแคบกว่า C&I จึงให้อัตราส่วนสูงกว่า; ใช้เป็นช่วงบนของความไม่แน่นอนของตัวหาร",
        ),
        gap("LGD", "ยังไม่ได้อ่านตัวเลข LGD ของสินเชื่อธุรกิจสหรัฐฯ จากต้นทางที่ยืนยันได้"),
        gap("อัตราล้มละลายของ firm", "ยังไม่ได้ดึงข้อมูลจำนวน firm ที่ล้มต่อจำนวน firm ทั้งหมด"),
    ]
    return "\n".join(parts)


def euro_area() -> str:
    loans = annual(ecb("BSI/M.U2.N.A.A20.A.1.U2.2240.Z01.E"), 12)
    gdp_q = ecb("MNA/Q.Y.I9.W2.S1.S1.B.B1GQ._Z._Z._Z.EUR.V.N")
    gdp_year: dict[int, list[float]] = defaultdict(list)
    for label, value in gdp_q:
        gdp_year[int(label[:4])].append(value)
    ratio = {
        y: loans[y] / sum(gdp_year[y]) for y in loans if y in gdp_year and len(gdp_year[y]) == 4
    }
    ssm = "https://www.bankingsupervision.europa.eu/press/pr/date/2025/html/ssm.pr250320~d59cb011c5.en.html"
    parts = [
        header("euro_area", "ยูโรโซน", "ธนาคารเป็นแหล่งทุนหลักของ firm (สินเชื่อ NFC ต่อ GDP สูงกว่าสหรัฐฯ)"),
        target(
            "loans_to_gdp",
            ratio,
            scale=1.0,
            concept="สินเชื่อของ MFI (ไม่รวม Eurosystem) ต่อ NFC คงค้าง / GDP รายปี (euro area 20)",
            source="ECB Data Portal (BSI, MNA)",
            series=(
                "BSI.M.U2.N.A.A20.A.1.U2.2240.Z01.E / MNA.Q.Y.I9.W2.S1.S1.B.B1GQ._Z._Z._Z.EUR.V.N"
            ),
            scored=True,
            comparability="ตรงกับ loans_to_gdp ของโมเดล (สินเชื่อ bank → firm ต่อ GDP รายปี)",
        ),
        target(
            "government_debt_to_gdp",
            imf_debt("EURO"),
            scale=1.0,
            concept=GOV_DEBT,
            source=IMF_URL,
            series="GGXWDG_NGDP/EURO",
            scored=True,
            comparability="gross ของ IMF สูงกว่าหนี้สุทธิของโมเดล",
        ),
        manual(
            "npl_ratio_nfc",
            0.0352,
            "NPL ratio ของสินเชื่อ NFC (stock ที่ค้างอยู่ / สินเชื่อทั้งหมด) Q4 2024 significant institutions",
            ssm,
            "the NPL ratio for loans to non-financial corporations (NFCs) was 3.52%",
            "เป็น stock ไม่ใช่ flow การผิดนัดต่อปี โมเดลไม่มี NPL stock",
        ),
        manual(
            "cet1_ratio",
            0.1586,
            "CET1 / risk-weighted assets รวม significant institutions Q4 2024",
            ssm,
            "The aggregate Common Equity Tier 1 (CET1) ratio stood at 15.86%",
            "ถ่วงน้ำหนักความเสี่ยง ต่างจาก NW/loans ของโมเดล",
        ),
        gap(
            "อัตราผิดนัด/charge-off แบบ flow", "ECB ไม่ได้เผยแพร่ charge-off ของสินเชื่อ NFC เป็นอนุกรมที่หาเจอ"
        ),
        gap("LGD", "รายงาน EBA benchmarking มีแต่รูปกราฟ ไม่ได้ให้ระดับ LGD ของ corporate ในข้อความ"),
        gap("อัตราล้มละลายของ firm", "ยังไม่ได้ดึงข้อมูล Eurostat"),
        *euro_area_spreads(),
        *euro_area_deposit_betas(),
    ]
    return "\n".join(parts)


def thailand() -> str:
    bot = "https://www.bot.or.th/en/news-and-media/news/news-20250218.html"
    parts = [
        header(
            "thailand",
            "ไทย",
            "ข้อมูลฝั่งสินเชื่อธุรกิจของ BOT เปิดเผยได้น้อยกว่าสองประเทศแรก ส่วนใหญ่เป็นตัวเลขอ้างอิง",
        ),
        target(
            "government_debt_to_gdp",
            imf_debt("THA"),
            scale=1.0,
            concept=GOV_DEBT,
            source=IMF_URL,
            series="GGXWDG_NGDP/THA",
            scored=True,
            comparability="gross ของ IMF สูงกว่าหนี้สุทธิของโมเดล",
        ),
        target(
            "loans_to_gdp",
            bis_nfc_credit("TH"),
            scale=1.0,
            concept="สินเชื่อทุกผู้ให้กู้ (รวมตราสารหนี้ของ firm และข้ามพรมแดน) ต่อ NFC / GDP",
            source="BIS total credit statistics",
            series="WS_TC Q.TH.N.A.M.770.A",
            scored=False,
            comparability="ขอบบนเท่านั้น: สินเชื่อธนาคารต่อ firm น้อยกว่านี้ จึงไม่ให้คะแนน",
        ),
        manual(
            "npl_ratio_banking_system",
            0.0278,
            "NPL (stage 3) / สินเชื่อทั้งระบบธนาคารพาณิชย์ไทย Q4 2024",
            bot,
            "reducing the NPL ratio to 2.78%",
            "เป็น stock และรวมสินเชื่อครัวเรือน โมเดลไม่มี NPL stock",
        ),
        gap("อัตราผิดนัด/charge-off แบบ flow", "ยังไม่พบอนุกรมสาธารณะของ BOT ที่ดึงได้ด้วยโปรแกรม"),
        gap("สินเชื่อธนาคารต่อ firm / GDP", "ยังไม่พบตัวเลขสินเชื่อธุรกิจของธนาคารพาณิชย์ที่ยืนยันจากต้นทาง"),
        gap("LGD", "ไม่พบข้อมูลสาธารณะ"),
        gap("อัตราล้มละลายของ firm", "ยังไม่ได้ดึงข้อมูล"),
    ]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("configs/targets"))
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["united_states", "euro_area", "thailand"],
        help="สร้างเฉพาะประเทศที่ระบุ (ใช้เมื่อแหล่งของประเทศอื่นใช้งานไม่ได้ชั่วคราว)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, build in (
        ("united_states", united_states),
        ("euro_area", euro_area),
        ("thailand", thailand),
    ):
        if args.only and name not in args.only:
            continue
        path = args.out / f"{name}.toml"
        path.write_text(build() + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main()
