"""ดึงตัวเลขจริงว่า bank เสียกี่ % เมื่อ firm ล้ม และคุณภาพสินเชื่อตามวัฏจักรไหม (Plan.md §10.3)

    uv run python analysis/validation/real_loss_severity.py            # ใช้ cache ใน outputs/
    uv run python analysis/validation/real_loss_severity.py --refresh  # ดึงข้อมูลใหม่

ที่มา: ขั้น 1 ของแผนแก้การล้มของ firm (docs/validation/out_of_sample.md) พบว่าในโมเดล
bank เสีย λ ≈ 87% ของหนี้ค้างทุกครั้งที่ firm ล้ม และ λ ไม่ขยับตามวัฏจักร แต่ไม่มีเป้า LGD จากข้อมูลจริง
(configs/targets/*.toml มี [[gap]] LGD) สคริปต์นี้ดึงจากต้นทางเท่านั้น (World Bank API) ไม่ใส่ตัวเลขจากความจำ

ข้อมูล (ทั้งหมดผ่าน https://api.worldbank.org/v2 และตัด "ภูมิภาครวม" ออกด้วยรายชื่อประเทศของ API):
 - Doing Business `RESLV.ISV.RCOV.RT` recovery rate (เซนต์ต่อดอลลาร์ ที่เจ้าหนี้มีหลักประกันเก็บคืนได้ในกระบวนการ
   ล้มละลาย) ปี 2003–2019: LGD ที่เทียบกับโมเดลได้ = 1 − recovery ÷ 100
 - GFDD `GFDD.SI.07` provisions ÷ NPL (%) และ `GFDD.SI.02` NPL ÷ สินเชื่อรวม (%) ปี 1998–2020
 - WDI `NY.GDP.MKTP.KD.ZG` การเติบโตของ GDP จริง (%)

**เกณฑ์ที่ตั้งก่อนรัน (ไม่ปรับหลังเห็นผล)**
1. ระดับ LGD: ค่าเฉลี่ยปี 2015–2019 ของ 1 − recovery ÷ 100 รายประเทศ กลุ่มที่รายงาน: ไทย, ยูโรโซน 19 ประเทศ
   (สมาชิกช่วง 2015–2019; รายชื่อตั้งเอง), ทุกประเทศ **ไม่รวมสหรัฐฯ** (มัธยฐานและควอร์ไทล์)
   ตัวเทียบ: λ ของโมเดล = 87.5% (ฐานปัจจุบัน) และ 94.6% (ฐานก่อนเปิดสินเชื่อครัวเรือน/PD/เจ้าของ)
   อ่านผลต่อกลุ่มยูโรโซน: "สูงกว่าข้อมูลทุกประเทศ" ถ้า λ > ค่าสูงสุดของ 19 ประเทศ, "ต่ำกว่าทุกประเทศ" ถ้า < ค่าต่ำสุด,
   นอกนั้น "อยู่ในช่วงของข้อมูล" (ตัดสินแยกกับไทยด้วยค่าของไทยเอง)
   ข้อจำกัดที่รู้ก่อนรัน: recovery rate ของ Doing Business เป็นตัวชี้วัดเชิงกระบวนการของกรณีมาตรฐาน (ผมจำได้ ยังไม่ได้
   ยืนยันจาก metadata) ไม่ใช่ loss จริงของสินเชื่อชุดใดชุดหนึ่ง และโครงการเลิกทำหลังพบความผิดปกติของข้อมูลบางประเทศ
   (ผมจำได้ ไม่ได้เปิดต้นฉบับ)
2. ทุนสำรอง ÷ NPL: ค่าเฉลี่ยรายประเทศปี 2015–2020 แล้วสรุปข้ามประเทศ (ไทย, ยูโรโซน, ทุกประเทศไม่รวมสหรัฐฯ)
   รายงานอย่างเดียว ไม่มีคำตัดสิน
   (โมเดลไม่มี stock ของ NPL และ provision จึงไม่มีตัวเทียบตรง)
3. วัฏจักรของคุณภาพสินเชื่อ: panel ส่วนต่างอันดับหนึ่ง Δ(NPL ÷ สินเชื่อ) [จุดเปอร์เซ็นต์] ถดถอยบน GDP growth ปีเดียวกัน
   และปีก่อนหน้า (ถดถอยร่วมกัน) พร้อม country fixed effects ช่วง 1998–2019 (ตัด 2020) ประเทศที่มีส่วนต่าง ≥ 6 ปี
   ไม่รวมสหรัฐฯ CI 95% bootstrap ข้ามประเทศ 2000 ครั้ง ตัดสินจากผลรวมสัมประสิทธิ์สองตัว:
   **ตามวัฏจักรชัด** ถ้า CI ของผลรวมอยู่ต่ำกว่า 0 ทั้งช่วง ชุดย่อย: ทุกประเทศ และยูโรโซน 19 ประเทศ
   robustness (กำหนดก่อนรัน): ตัดส่วนต่างที่ |ΔNPL| > 10 จุด
   NPL ครอบคลุมสินเชื่อทุกชนิดของระบบธนาคาร (รวมครัวเรือน) และเป็น stock ไม่ใช่ flow
   จึงเทียบกับ loss ต่อไตรมาสของโมเดลตรงๆ ไม่ได้ ใช้ตอบเฉพาะว่า "คุณภาพสินเชื่อจริงตามวัฏจักรหรือไม่"
   (เพิ่มหลังเห็นผล: รายงานระดับ NPL เฉลี่ยของตัวอย่างเพื่อใช้ประกอบขนาดของสัมประสิทธิ์ ไม่ใช่เกณฑ์ตัดสิน)
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

RAW = Path("outputs/real_loss_severity")
API = "https://api.worldbank.org/v2"
BOOTSTRAP = 2000
MODEL_LAMBDA = {"ฐานปัจจุบัน": 0.875, "ฐานก่อนเปิดสินเชื่อครัวเรือน/PD/เจ้าของ": 0.946}
EURO_AREA = (
    *("AUT", "BEL", "CYP", "DEU", "ESP", "EST", "FIN", "FRA", "GRC", "IRL"),
    *("ITA", "LTU", "LUX", "LVA", "MLT", "NLD", "PRT", "SVK", "SVN"),
)
EXCLUDED = {"USA"}  # ชุดของสหรัฐฯ ใช้เป็น held-out ของชุดตรวจ loss (out_of_sample.md)
INDICATORS = {
    "recovery": ("RESLV.ISV.RCOV.RT", 1),
    "provision_npl": ("GFDD.SI.07", 32),
    "npl": ("GFDD.SI.02", 32),
    "growth": ("NY.GDP.MKTP.KD.ZG", 2),
}


def fetch(url: str, name: str, refresh: bool) -> list:
    path = RAW / name
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        text = response.read().decode("utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return json.loads(text)


def countries(refresh: bool) -> set[str]:
    """รหัส ISO3 ของประเทศจริง (ตัดกลุ่มรวม เช่น ภูมิภาค/ระดับรายได้ ที่ API ติดป้าย Aggregates)"""
    data = fetch(f"{API}/country?format=json&per_page=400", "countries.json", refresh)
    return {c["id"] for c in data[1] if c["region"]["value"] != "Aggregates"}


def series(key: str, real: set[str], refresh: bool) -> dict[str, dict[int, float]]:
    code, source = INDICATORS[key]
    url = (
        f"{API}/country/all/indicator/{code}?format=json&per_page=20000"
        f"&date=1995:2024&source={source}"
    )
    out: dict[str, dict[int, float]] = {}
    for row in fetch(url, f"{code}.json", refresh)[1]:
        iso = row["countryiso3code"]
        if row["value"] is not None and iso in real:
            out.setdefault(iso, {})[int(row["date"])] = float(row["value"])
    return out


def window_mean(data: dict[str, dict[int, float]], first: int, last: int) -> dict[str, float]:
    out = {}
    for iso, by_year in data.items():
        values = [v for y, v in by_year.items() if first <= y <= last]
        if values:
            out[iso] = float(np.mean(values))
    return out


def quantiles(values: list[float]) -> str:
    q = np.percentile(values, [0, 25, 50, 75, 100])
    return (
        f"n={len(values)} ต่ำสุด {q[0]:.1f} | Q1 {q[1]:.1f} | มัธยฐาน {q[2]:.1f} | "
        f"Q3 {q[3]:.1f} | สูงสุด {q[4]:.1f}"
    )


def level_section(data: dict[str, dict[str, dict[int, float]]]) -> dict:
    print("== 1) ระดับ LGD ที่เทียบกับ λ ของโมเดล: 1 − recovery rate (ค่าเฉลี่ย 2015–2019) ==")
    recovery = window_mean(data["recovery"], 2015, 2019)
    lgd = {iso: 1.0 - v / 100.0 for iso, v in recovery.items() if iso not in EXCLUDED}
    euro = {iso: v for iso, v in lgd.items() if iso in EURO_AREA}
    result = {"all": lgd, "euro_area": euro, "thailand": lgd.get("THA")}
    print("ทุกประเทศ (ไม่รวมสหรัฐฯ) LGD % :", quantiles([100 * v for v in lgd.values()]))
    print("ยูโรโซน 19 ประเทศ LGD %       :", quantiles([100 * v for v in euro.values()]))
    for iso in sorted(euro, key=euro.get):
        print(f"   {iso} {100 * euro[iso]:.1f}", end="")
    print()
    if "THA" in lgd:
        thai = lgd["THA"]
        print(f"ไทย LGD = {100 * thai:.1f}%  (recovery {100 * (1 - thai):.1f} เซนต์/ดอลลาร์)")
    for name, value in MODEL_LAMBDA.items():
        if euro:
            where = (
                "สูงกว่าข้อมูลทุกประเทศ"
                if value > max(euro.values())
                else "ต่ำกว่าทุกประเทศ"
                if value < min(euro.values())
                else "อยู่ในช่วงของข้อมูล"
            )
            rank = sum(v > value for v in euro.values())
            print(
                f"โมเดล λ ({name}) = {100 * value:.1f}% → เทียบยูโรโซน: {where} "
                f"(ประเทศที่สูงกว่า {rank}/19)"
            )
        if "THA" in lgd:
            side = "สูงกว่า" if value > lgd["THA"] else "ต่ำกว่า"
            print(f"   เทียบไทย ({100 * lgd['THA']:.1f}%): {side}")
    return result


def provision_section(data: dict[str, dict[str, dict[int, float]]]) -> dict:
    print("\n== 2) ทุนสำรอง ÷ NPL (%) ค่าเฉลี่ยรายประเทศ ปี 2015–2020 ==")
    cover = {
        i: v for i, v in window_mean(data["provision_npl"], 2015, 2020).items() if i not in EXCLUDED
    }
    euro = [v for i, v in cover.items() if i in EURO_AREA]
    print("ทุกประเทศ (ไม่รวมสหรัฐฯ):", quantiles(list(cover.values())))
    print("ยูโรโซน                  :", quantiles(euro) if euro else "ไม่มีข้อมูล")
    if "THA" in cover:
        print(f"ไทย = {cover['THA']:.1f}%")
    return {"all": cover}


def panel_blocks(
    npl: dict[str, dict[int, float]],
    growth: dict[str, dict[int, float]],
    members: set[str] | None,
    trim: float | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    blocks = {}
    for iso, by_year in npl.items():
        if iso in EXCLUDED or (members is not None and iso not in members) or iso not in growth:
            continue
        rows = []
        for y in range(1999, 2020):
            if y in by_year and y - 1 in by_year and y in growth[iso] and y - 1 in growth[iso]:
                d = by_year[y] - by_year[y - 1]
                if trim is None or abs(d) <= trim:
                    rows.append((d, growth[iso][y], growth[iso][y - 1]))
        if len(rows) >= 6:
            arr = np.array(rows)
            arr = arr - arr.mean(axis=0)  # country fixed effects
            blocks[iso] = (arr[:, 1:], arr[:, 0])
    return blocks


def fit(blocks: dict[str, tuple[np.ndarray, np.ndarray]], picks: list[str]) -> np.ndarray:
    xtx = sum(blocks[c][0].T @ blocks[c][0] for c in picks)
    xty = sum(blocks[c][0].T @ blocks[c][1] for c in picks)
    return np.linalg.solve(xtx, xty)


def cyclicality_section(data: dict[str, dict[str, dict[int, float]]]) -> dict:
    print("\n== 3) คุณภาพสินเชื่อตามวัฏจักรไหม: ΔNPL (จุด) ~ GDP growth ปีเดียวกัน + ปีก่อน ==")
    out = {}
    rng = np.random.default_rng(0)
    for label, members, trim in (
        ("ทุกประเทศ (ไม่รวมสหรัฐฯ)", None, None),
        ("ยูโรโซน 19", set(EURO_AREA), None),
        ("ทุกประเทศ ตัด |ΔNPL| > 10 จุด", None, 10.0),
        ("ยูโรโซน ตัด |ΔNPL| > 10 จุด", set(EURO_AREA), 10.0),
    ):
        blocks = panel_blocks(data["npl"], data["growth"], members, trim)
        names = sorted(blocks)
        if len(names) < 5:
            print(f"{label}: ประเทศไม่พอ ({len(names)})")
            continue
        beta = fit(blocks, names)
        draws = np.array(
            [
                fit(blocks, [names[i] for i in rng.integers(0, len(names), len(names))])
                for _ in range(BOOTSTRAP)
            ]
        )
        total = draws.sum(axis=1)
        lo, hi = np.percentile(total, [2.5, 97.5])
        verdict = "ตามวัฏจักรชัด" if hi < 0 else "ไม่ชัด (CI คลุม 0 หรืออยู่เหนือ 0)"
        n_obs = sum(b[1].size for b in blocks.values())
        level = float(
            np.mean([v for c in names for y, v in data["npl"][c].items() if 1998 <= y <= 2019])
        )
        print(
            f"{label}: {len(names)} ประเทศ {n_obs} ส่วนต่าง | ปีเดียวกัน {beta[0]:+.2f} | "
            f"ปีก่อน {beta[1]:+.2f} | ผลรวม {beta.sum():+.2f} [{lo:+.2f}, {hi:+.2f}] "
            f"จุด NPL ต่อ GDP growth +1 จุด → {verdict} | NPL เฉลี่ยของตัวอย่าง {level:.1f}%"
        )
        out[label] = {
            "npl_level": level,
            "countries": len(names),
            "n": n_obs,
            "beta": beta.tolist(),
            "sum": float(beta.sum()),
            "ci": [float(lo), float(hi)],
            "verdict": verdict,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    real = countries(args.refresh)
    data = {key: series(key, real, args.refresh) for key in INDICATORS}
    result = {
        "level": level_section(data),
        "provision": provision_section(data),
        "cyclicality": cyclicality_section(data),
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "result.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nบันทึก {RAW / 'result.json'}")


if __name__ == "__main__":
    main()
