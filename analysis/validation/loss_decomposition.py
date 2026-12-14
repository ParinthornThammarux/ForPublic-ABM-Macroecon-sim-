"""แยก loss สินเชื่อของ bank จากการล้มของ firm เป็น 3 ช่อง ว่าช่องไหนตามวัฏจักร (Plan.md §10.3 ขั้น 1;
วัดอย่างเดียว)

    uv run python analysis/validation/loss_decomposition.py --jobs 10

ที่มา: ผลจาก real_failure_cycle.py (ข้อมูลจริงที่ไม่ใช่สหรัฐฯ) พบว่า **จำนวน** การล้มละลายของจริงตามวัฏจักรอ่อนมาก
(UK ก่อน COVID ล้มแย่÷ดี 1.14 [1.04, 1.24]) แต่ loss ของ bank ในข้อมูลสหรัฐฯ ที่เป็น held-out ตามวัฏจักรแรง
(corr(loss, GDP) = −0.68) ถ้าสองข้อนี้จริงทั้งคู่ วัฏจักรของ loss ต้องมาจาก "ความรุนแรงต่อรายที่ล้ม" ไม่ใช่จำนวน
(เป็นสมมติฐาน ยังไม่มีข้อมูลความรุนแรงที่ดึงจากต้นทาง: configs/targets มี [[gap]] LGD)
   ขั้นนี้วัดว่าในโมเดลช่องไหนขยับตาม GDP

**ไม่แก้โมเดลและไม่ใช้ผลปรับ parameter** (config ที่รันเป็น config เดิมที่มีอยู่แล้วทั้งหมด)

การแยก (เป็นอัตลักษณ์ที่คูณกันได้ loss พอดี ไม่ใช้ log จึงไม่ติดไตรมาสที่ loss = 0):
    loss = จำนวนล้ม n × (หนี้ค้างของ firm ที่ล้ม ÷ n) × (loss ÷ หนี้ค้างของ firm ที่ล้ม)
         =      n      ×     หนี้ต่อราย e         ×       สัดส่วนที่เก็บคืนไม่ได้ λ
ใช้ผลรวมของแต่ละกลุ่มไตรมาส (cycle GDP ต่ำสุด 25% / สูงสุด 25% ของไตรมาส 300–600 ต่อ seed แล้วรวมข้าม seed)
อัตราส่วนแย่÷ดี ของ 3 ช่องคูณกันได้อัตราส่วนของ loss (สคริปต์ตรวจอัตลักษณ์ทุกครั้ง)

**เกณฑ์ที่ตั้งก่อนรัน (ไม่ปรับหลังเห็นผล)**
1. config 3 ชุด ที่ ×10 (1,200 firm: noise ของจำนวน agent เล็กพอให้อ่านอัตราส่วนได้) seed 101–108:
   (A) `variants/calibrated_no_aggregate_shock.toml` ไม่มี shock ร่วม (= calibrated.toml เดิม)
   (B) `variants/calibrated_aggregate_shock_investment.toml` (ผู้สมัคร shock ร่วม 2 ตัว: เปิดเป็นฐานใน
      calibrated.toml ตั้งแต่ 2026-12-11)
   (C) ฐานปัจจุบัน + คลื่นภาษีรายได้ A = 0.02 ของ cycle_amplitude.py (σ(GDP) ≈ 0.95 เท่าสหรัฐฯ:
      ตรวจว่าอัตราส่วนจำนวนล้มซ้ำ
       1.34 [1.31, 1.38] ที่ cycle_amplitude.py รายงานไว้; ถ้าไม่ซ้ำให้รายงานว่าไม่ซ้ำ)
2. ตัวชี้วัด: อัตราส่วนแย่÷ดี ของ n, e, λ, loss พร้อม CI 95% bootstrap ข้าม seed 2000 ครั้ง
3. การอ่านผล (ตัดสินแยกรายชุด):
   - **ความรุนแรงเป็นช่องหลัก** ถ้า ln(ratio_e) + ln(ratio_λ) ≥ ln(ratio_n) และขอบล่าง CI ของ ratio_e ×
      ratio_λ > 1
   - **จำนวนเป็นช่องหลัก** ถ้า ln(ratio_n) > ln(ratio_e) + ln(ratio_λ) และขอบล่าง CI ของ ratio_n > 1
     และ CI ของ ratio_e × ratio_λ คลุม 1
   - **loss ไม่เป็นวัฏจักรทั้งสองช่อง** ถ้า CI ของ ratio_loss คลุม 1
   - นอกนั้น **ไม่ชี้ขาด**
   (D) **เพิ่มหลังเห็นผล A–C:** C บนฐานเดิมก่อนเปิดสินเชื่อครัวเรือน/PD/กลุ่มเจ้าของ
      (`variants/calibrated_no_hhcredit_pd.toml`) เพราะ C บนฐานปัจจุบันไม่ซ้ำผลเดิมของ cycle_amplitude.py
      (σ(GDP) 1.39 เท่าสหรัฐฯ และอัตราส่วนจำนวนล้ม 1.12 แทนที่จะเป็น 0.99 เท่าและ 1.34) D ใช้ตรวจว่า
      สคริปต์นี้ถูกต้อง (ซ้ำผลเดิมได้เมื่อฐานเดียวกัน) ไม่ใช่ชุดที่ใช้ตัดสิน
4. ข้อมูลจริงที่เทียบได้มีเฉพาะจำนวนล้ม (UK 1.14 [1.04, 1.24]) ไม่มีเป้าของ e และ λ จากข้อมูลที่ดึงจากต้นทาง
   จึงไม่ตัดสินว่า e, λ "ถูก/ผิด" ได้ รายงานเฉพาะว่ามันขยับตามวัฏจักรหรือไม่
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from baseline_recheck import scaled
from cycle_amplitude import shocked
from side_effects import FROM

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia_many
from abm.observers.moments import hp_filter

SCALE = 10
SEEDS = list(range(101, 109))
BOOTSTRAP = 2000
OUT = Path("outputs/loss_decomposition")
CONFIGS = {
    "A ฐานปัจจุบัน (ไม่มี shock ร่วม)": "configs/variants/calibrated_no_aggregate_shock.toml",
    "B shock ร่วม 2 ตัว (ผู้สมัคร)": "configs/variants/calibrated_aggregate_shock_investment.toml",
    "C ฐานปัจจุบัน + คลื่นภาษี A = 0.02": "configs/variants/calibrated_no_aggregate_shock.toml",
    "D (ตรวจซ้ำ) ฐานก่อนเปิด สินเชื่อครัวเรือน/PD/เจ้าของ + คลื่นภาษี": (
        "configs/variants/calibrated_no_hhcredit_pd.toml"
    ),
}


def build(name: str) -> ModelConfig:
    """ปิด fire sale ทุก config อย่างชัดเจน: สคริปต์นี้วัดฐานก่อน 2026-12-10 (calibrated.toml เปิด fire sale
    ตั้งแต่วันนั้นตามที่ผู้ใช้สั่ง) เพื่อให้ตัวเลขใน docs/validation/out_of_sample.md ทำซ้ำได้ตรงเดิม"""
    base = load_config(Path(CONFIGS[name]))
    data = base.model_dump()
    data["firms"]["fire_sale"] = False
    base = ModelConfig.model_validate(data)
    if name.startswith(("C", "D")):
        return shocked(base, "government.income_tax_rate", 0.02)
    return scaled(base, SCALE)


def quartile_sums(macro: pd.DataFrame, columns: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """ผลรวมของแต่ละตัวชี้วัดในไตรมาสที่ cycle GDP ต่ำสุด/สูงสุด 25% (ช่วงไตรมาส FROM..จบ)"""
    late = macro.iloc[FROM:]
    cycle = hp_filter(np.log(late["gdp_real"].to_numpy()))[1]
    n = cycle.size // 4
    order = np.argsort(cycle)
    values = np.array([late[c].to_numpy(dtype=float) for c in columns])
    return values[:, order[:n]].sum(axis=1), values[:, order[-n:]].sum(axis=1)


def factors(worst: np.ndarray, best: np.ndarray) -> dict[str, float]:
    """อัตราส่วนแย่÷ดี ของ n, e, λ, loss จากผลรวม (n, exposure, loss) ของสองกลุ่ม (ผลรวมข้าม seed ที่เลือก)"""
    (n_w, e_w, l_w), (n_b, e_b, l_b) = worst, best
    out = {
        "n": (n_w / n_b),
        "e": (e_w / n_w) / (e_b / n_b),
        "lam": (l_w / e_w) / (l_b / e_b),
        "loss": l_w / l_b,
    }
    return out


def analyse(macros: list) -> dict:
    columns = ("firm_failures", "firm_default_exposure", "firm_default_loss")
    sums = [quartile_sums(m, columns) for m in macros]
    worst = np.array([s[0] for s in sums])
    best = np.array([s[1] for s in sums])
    point = factors(worst.sum(axis=0), best.sum(axis=0))
    identity = point["n"] * point["e"] * point["lam"]
    assert abs(identity / point["loss"] - 1.0) < 1e-9, "อัตลักษณ์การแยก loss ไม่ตรง"
    rng = np.random.default_rng(0)
    draws: dict[str, list[float]] = {k: [] for k in (*point, "severity")}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(sums), len(sums))
        f = factors(worst[pick].sum(axis=0), best[pick].sum(axis=0))
        for key, value in f.items():
            draws[key].append(value)
        draws["severity"].append(f["e"] * f["lam"])
    ci = {k: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5])) for k, v in draws.items()}
    point["severity"] = point["e"] * point["lam"]
    total = np.array([m.iloc[FROM:][list(columns)].sum() for m in macros])
    cycle_sigma = [
        hp_filter(np.log(m.iloc[FROM:]["gdp_real"].to_numpy()))[1].std(ddof=1) for m in macros
    ]
    return {
        "ratio": point,
        "ci": ci,
        "failures_per_run": float(total[:, 0].mean()),
        "loss_rate": float(total[:, 2].sum() / total[:, 1].sum()),
        "exposure_per_failure": float(total[:, 1].sum() / total[:, 0].sum()),
        "sigma_gdp": float(np.median(cycle_sigma)),
    }


def verdict(r: dict) -> str:
    ratio, ci = r["ratio"], r["ci"]
    if ci["loss"][0] <= 1.0 <= ci["loss"][1]:
        return "loss ไม่เป็นวัฏจักรทั้งสองช่อง"
    count, severity = np.log(ratio["n"]), np.log(ratio["severity"])
    if severity >= count and ci["severity"][0] > 1.0:
        return "ความรุนแรงต่อรายเป็นช่องหลัก"
    if count > severity and ci["n"][0] > 1.0 and ci["severity"][0] <= 1.0 <= ci["severity"][1]:
        return "จำนวนล้มเป็นช่องหลัก"
    return "ไม่ชี้ขาด"


LABELS = (
    ("n", "จำนวนล้ม n"),
    ("e", "หนี้ต่อราย e"),
    ("lam", "สัดส่วนที่เก็บคืนไม่ได้ λ"),
    ("severity", "ความรุนแรงต่อราย e×λ"),
    ("loss", "loss รวม"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    results = {}
    for name in CONFIGS:
        runs = run_julia_many(build(name), SEEDS, args.jobs)
        r = analyse([run.result.macro for run in runs])
        r["verdict"] = verdict(r)
        results[name] = r
        ratio, ci = r["ratio"], r["ci"]
        print(
            f"\n== {name}  (σ(GDP cycle) {r['sigma_gdp']:.4f}; "
            f"ล้ม {r['failures_per_run']:.0f} ครั้ง/run)"
        )
        for key, label in LABELS:
            print(f"  {label:26s} แย่÷ดี = {ratio[key]:.2f} [{ci[key][0]:.2f}, {ci[key][1]:.2f}]")
        print(
            f"  λ เฉลี่ย {r['loss_rate']:.1%}; หนี้ต่อรายเฉลี่ย {r['exposure_per_failure']:.1f}; "
            f"คำตัดสิน: {r['verdict']}"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=1, ensure_ascii=False)
    (OUT / "result.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
