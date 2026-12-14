"""วัดผลของการเปิด fire sale ต่อ λ และต่อวัฏจักรของ loss (Plan.md §10.3, §5.15; ผู้ใช้สั่ง 2026-12-10)

    uv run python analysis/validation/fire_sale_check.py --jobs 10

ที่มา: ขั้น 1 (loss_decomposition.py) พบว่าในฐานปัจจุบัน bank เสีย λ ≈ 87% ของหนี้ค้างเมื่อ firm ล้ม และ λ ไม่ขยับตาม
วัฏจักร ต้นเหตุคือ `firms.fire_sale = false` (bank ได้คืนจากเงินฝากเท่านั้น) ขณะที่ข้อมูลจริง
   (real_loss_severity.py)
ให้ LGD ของเจ้าหนี้มีหลักประกันในยูโรโซน 10–66% และไทย 31% สคริปต์นี้เปิด fire sale ในสำเนา config
(`configs/variants/calibrated_fire_sale.toml` ต่างจาก calibrated.toml บรรทัดเดียว) ที่ ×10
   แล้ววัดเทียบฐานเดิมคู่ seed เดียวกัน
**ไม่แก้ calibrated.toml ไม่ calibrate ใหม่** และ fire sale เปลี่ยนพลวัตของโมเดล (ทุนของ firm ที่ล้มถูกตัดมูลค่า)
จึงรายงานผลข้างเคียงด้วย

config 6 ชุด ×10 seed 101–108 (ไตรมาส 300–600) เป็นคู่ ปิด/เปิด fire sale:
  A/A' ไม่มี shock ร่วม; B/B' shock ร่วม 2 ตัว (`variants/calibrated_aggregate_shock_investment.toml`);
  C/C' คลื่นภาษีรายได้ A = 0.02 (cycle_amplitude.py) ชุด "ปิด" ต้องซ้ำผลของ loss_decomposition.py ตรงทุกหลัก
  (สคริปต์ตรวจโดยเทียบกับ outputs/loss_decomposition/result.json ถ้ามี)

**เกณฑ์ที่ตั้งก่อนรัน (ไม่ปรับหลังเห็นผล)**
1. ระดับ λ (ΣLoss ÷ ΣExposure ของ 8 seed × ไตรมาส 300–600) เทียบช่วง LGD ของเจ้าหนี้มีหลักประกันในยูโรโซน
   19 ประเทศ
   [10.4%, 66.1%] และไทย 31.4% (outputs/real_loss_severity/result.json): "อยู่ในช่วงยูโรโซน" ถ้าอยู่ในช่วง,
   "ยังสูงกว่าช่วง" ถ้า > 66.1%, "ต่ำกว่าช่วง" ถ้า < 10.4% (ข้อมูลจริงเป็นกรณีมีหลักประกัน/กรณีมาตรฐาน จึงเป็นเพียงกรอบ
   ไม่ใช่เป้าที่ต้องเท่ากัน)
2. วัฏจักรของความรุนแรง: อัตราส่วนแย่÷ดี ของ λ, e, e×λ และ loss (นิยามเดียวกับ loss_decomposition.py)
   และคำตัดสิน
   `verdict()` เดิม สมมติฐานที่เขียนก่อนรัน (จากการอ่านโค้ด `fire_sale_capital!`): เพดานเงินของครัวเรือน
   (`fire_sale_wealth_cap`) จะจับมากขึ้นเมื่อล้มมากพร้อมกัน ราคาที่ได้จริง ÷ (1 − ι) ต่ำลงในช่วงแย่ และ λ แย่÷ดี > 1
   ตรวจด้วยอัตราส่วนแย่÷ดี ของ "ราคาขายจริง ÷ มูลค่าตามบัญชี" (ΣProceeds ÷ ΣBookValue; = 1 − ι = 0.5
      ถ้าเพดานไม่จับ)
3. **loss ตามวัฏจักรมากขึ้นจริง** ถ้า ขอบล่าง CI ของ loss แย่÷ดี (เปิด fire sale) > ขอบบน CI ของชุดปิดในคู่เดียวกัน
   (ตัดสินแยกรายคู่ A, B, C)
4. รายงานเสริม ไม่ใช้ตัดสิน: ล้ม/run, อัตราล้มต่อ firm-ไตรมาส, ว่างงานเฉลี่ย, GDP จริงเฉลี่ย
   (สัดส่วนเทียบชุดปิดคู่เดียวกัน),
   σ(GDP cycle), สินเชื่อ/GDP, เงินเฟ้อ y/y เฉลี่ย ความสมบูรณ์ของบัญชี (SFC) ตรวจจากการที่ทุก run จบโดยไม่มี
      EngineError
   (engine ตรวจ `check_all` ทุกไตรมาส) และตรวจเพิ่ม 3 seed × 1,200 ไตรมาสที่ ×1 ด้วย `--sfc-long`
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from baseline_recheck import scaled
from cycle_amplitude import shocked
from loss_decomposition import BOOTSTRAP, LABELS, SEEDS, analyse, quartile_sums, verdict
from side_effects import FROM

from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError, run_julia_many
from abm.observers.moments import hp_filter

SCALE = 10
SIGMA_GDP_US = 0.0101
OUT = Path("outputs/fire_sale_check")
FIRE_SALE = "configs/variants/calibrated_fire_sale.toml"
SHOCK_CANDIDATE = "configs/variants/calibrated_aggregate_shock_investment.toml"
# ฐานที่ไม่มี shock ร่วม: calibrated.toml เปิด shock ตั้งแต่ 2026-12-11 (ผู้ใช้สั่ง)
# คู่ A/C ของสคริปต์นี้ (และของ failure_profile.py, sigma_a_sweep.py) ต้องใช้ฐานที่ไม่มี shock
# เพื่อทำซ้ำตัวเลขใน docs/validation/out_of_sample.md ได้ (= calibrated.toml เดิม)
BASE = "configs/variants/calibrated_no_aggregate_shock.toml"


def build(cycle: str, fire_sale: bool) -> ModelConfig:
    """cycle ∈ {A, B, C}: A ไม่มี shock ร่วม, B shock ร่วม 2 ตัว, C คลื่นภาษี A = 0.02"""
    path = {"A": BASE, "B": SHOCK_CANDIDATE, "C": BASE}[cycle]
    config = load_config(Path(path))
    # ตั้งค่าทั้งสองฝั่งอย่างชัดเจน: calibrated.toml เปิด fire sale ตั้งแต่ 2026-12-10 (ผู้ใช้สั่ง)
    # ถ้าไม่บังคับ ชุด "ปิด" จะกลายเป็นชุดเปิดโดยเงียบ
    data = config.model_dump()
    data["firms"]["fire_sale"] = fire_sale
    config = ModelConfig.model_validate(data)
    if cycle == "C":
        return shocked(config, "government.income_tax_rate", 0.02)
    return scaled(config, SCALE)


def price_ratio(macros: list[pd.DataFrame]) -> dict:
    """อัตราส่วนแย่÷ดี ของราคาขายจริง ÷ มูลค่าตามบัญชี (ΣProceeds ÷ ΣBookValue) และค่าเฉลี่ย"""
    cols = ("fire_sale_proceeds", "fire_sale_book_value")
    sums = [quartile_sums(m, cols) for m in macros]
    worst = np.array([s[0] for s in sums])
    best = np.array([s[1] for s in sums])
    rng = np.random.default_rng(0)

    def ratio(w: np.ndarray, b: np.ndarray) -> float:
        return float((w[0] / w[1]) / (b[0] / b[1]))

    point = ratio(worst.sum(axis=0), best.sum(axis=0))
    draws = []
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(sums), len(sums))
        draws.append(ratio(worst[pick].sum(axis=0), best[pick].sum(axis=0)))
    total = np.array([[m.iloc[FROM:][c].sum() for c in cols] for m in macros])
    mean_price = (
        float(total[:, 0].sum() / total[:, 1].sum()) if total[:, 1].sum() > 0 else float("nan")
    )
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {"ratio": point, "ci": [float(low), float(high)], "mean_price_over_book": mean_price}


def extras(macros: list[pd.DataFrame], n_firms: int) -> dict:
    late = [m.iloc[FROM:] for m in macros]
    sigma = [hp_filter(np.log(m["gdp_real"].to_numpy()))[1].std(ddof=1) for m in late]
    return {
        "failure_rate": float(
            np.mean([m["firm_failures"].sum() / (n_firms * len(m)) for m in late])
        ),
        "unemployment": float(np.mean([m["unemployment_rate"].mean() for m in late])),
        "gdp_real": float(np.mean([m["gdp_real"].mean() for m in late])),
        "sigma_gdp_vs_us": float(np.median(sigma) / SIGMA_GDP_US),
        "loans_to_gdp": float(np.nanmean([m["loans_to_gdp"].mean() for m in late])),
        "inflation_yoy": float(np.nanmean([m["inflation_yoy"].mean() for m in late])),
    }


def run_pair(cycle: str, jobs: int) -> dict:
    out = {}
    for label, fire in (("off", False), ("on", True)):
        config = build(cycle, fire)
        runs = run_julia_many(config, SEEDS, jobs)
        macros = [r.result.macro for r in runs]
        n_firms = config.population.n_cfirms + config.population.n_kfirms
        r = analyse(macros)
        r["verdict"] = verdict(r)
        r["extras"] = extras(macros, n_firms)
        if fire:
            r["price"] = price_ratio(macros)
        out[label] = r
    return out


def load_lgd_range() -> tuple[float, float, float]:
    """(ต่ำสุด, สูงสุดของยูโรโซน 19 ประเทศ, ไทย) จากผล real_loss_severity.py (ข้อมูล World Bank ที่ดึงมา)"""
    path = Path("outputs/real_loss_severity/result.json")
    if not path.exists():
        raise SystemExit("ต้องรัน analysis/validation/real_loss_severity.py ก่อน (ต้องมีช่วง LGD จริง)")
    level = json.loads(path.read_text(encoding="utf-8"))["level"]
    euro = list(level["euro_area"].values())
    return min(euro), max(euro), float(level["thailand"])


EURO_LOW, EURO_HIGH, THAILAND = load_lgd_range()


def lgd_verdict(value: float) -> str:
    if value > EURO_HIGH:
        return "ยังสูงกว่าช่วงยูโรโซน"
    return "ต่ำกว่าช่วงยูโรโซน" if value < EURO_LOW else "อยู่ในช่วงยูโรโซน"


def show(cycle: str, pair: dict) -> None:
    off, on = pair["off"], pair["on"]
    print(f"\n######## คู่ {cycle}: ปิด fire sale เทียบ เปิด fire sale ########")
    for name, r in (("ปิด", off), ("เปิด", on)):
        x = r["extras"]
        print(
            f"[{name}] λ เฉลี่ย {r['loss_rate']:.1%} ({lgd_verdict(r['loss_rate'])}) | หนี้ต่อราย "
            f"{r['exposure_per_failure']:.0f} | ล้ม {r['failures_per_run']:.0f}/run "
            f"({x['failure_rate']:.2%}/firm-ไตรมาส) | ว่างงาน {x['unemployment']:.1%} | "
            f"σ(GDP)/สหรัฐฯ {x['sigma_gdp_vs_us']:.2f} | สินเชื่อ/GDP {x['loans_to_gdp']:.2f} | "
            f"เงินเฟ้อ y/y {x['inflation_yoy']:.1%}"
        )
        for key, label in LABELS:
            lo, hi = r["ci"][key]
            print(f"      {label:26s} แย่÷ดี = {r['ratio'][key]:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"      คำตัดสิน: {r['verdict']}")
    p = on["price"]
    print(
        f"[เปิด] ราคาขายจริง ÷ มูลค่าบัญชี เฉลี่ย {p['mean_price_over_book']:.3f} (เพดานไม่จับ = 0.5) | "
        f"แย่÷ดี {p['ratio']:.3f} [{p['ci'][0]:.3f}, {p['ci'][1]:.3f}]"
    )
    print(f"(ช่วง LGD ยูโรโซน {EURO_LOW:.1%}–{EURO_HIGH:.1%}, ไทย {THAILAND:.1%})")
    print(f"GDP จริงเฉลี่ย เปิด ÷ ปิด = {on['extras']['gdp_real'] / off['extras']['gdp_real']:.4f}")
    more = on["ci"]["loss"][0] > off["ci"]["loss"][1]
    print(
        f"loss แย่÷ดี: ปิด [{off['ci']['loss'][0]:.2f}, {off['ci']['loss'][1]:.2f}] เปิด "
        f"[{on['ci']['loss'][0]:.2f}, {on['ci']['loss'][1]:.2f}] → "
        f"{'ตามวัฏจักรมากขึ้นจริง' if more else 'ไม่ต่างตามเกณฑ์'}"
    )


def check_against_previous(results: dict) -> None:
    path = Path("outputs/loss_decomposition/result.json")
    if not path.exists():
        print("\n(ไม่มี outputs/loss_decomposition/result.json: ข้ามการตรวจซ้ำชุดปิด)")
        return
    previous = json.loads(path.read_text(encoding="utf-8"))
    keys = {
        "A": "A ฐานปัจจุบัน (ไม่มี shock ร่วม)",
        "B": "B shock ร่วม 2 ตัว (ผู้สมัคร)",
        "C": "C ฐานปัจจุบัน + คลื่นภาษี A = 0.02",
    }
    for cycle, key in keys.items():
        same = all(
            abs(results[cycle]["off"]["ratio"][k] - previous[key]["ratio"][k]) < 1e-9
            for k in ("n", "e", "lam", "loss")
        )
        print(f"ตรวจซ้ำชุดปิด {cycle} กับ loss_decomposition.py: {'ตรงทุกหลัก' if same else 'ไม่ตรง!'}")


def sfc_long(jobs: int) -> None:
    """3 seed × 1,200 ไตรมาสที่ ×1 (ขนาดเป้าหมาย): engine ตรวจ SFC ทุกไตรมาส ผิด = EngineError"""
    config = load_config(Path(FIRE_SALE))
    data = config.model_dump()
    data["simulation"]["periods"] = 1200
    data["interventions"] = []
    config = ModelConfig.model_validate(data)
    try:
        runs = run_julia_many(config, [1, 2, 3], jobs)
    except EngineError as error:
        print(f"SFC 1,200 ไตรมาส: พัง → {str(error).splitlines()[0]}")
        return
    print(f"SFC 1,200 ไตรมาส × {len(runs)} seed (×1, fire sale เปิด): ผ่านทุกไตรมาส")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--sfc-long", action="store_true")
    args = parser.parse_args()
    results = {}
    for cycle in ("A", "B", "C"):
        results[cycle] = run_pair(cycle, args.jobs)
        show(cycle, results[cycle])
    print()
    check_against_previous(results)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
    )
    if args.sfc_long:
        sfc_long(args.jobs)


if __name__ == "__main__":
    main()
