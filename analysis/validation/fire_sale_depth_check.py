"""วัดผลของความลึกของตลาดทุนมือสอง (ราคา fire sale ขึ้นกับปริมาณที่ขาย) ต่อวัฏจักรของ loss

    uv run python analysis/validation/fire_sale_depth_check.py --jobs 10

สมการและเกณฑ์ลงทะเบียนไว้ก่อนรันใน Plan.md §5.15.1 (ไม่ปรับหลังเห็นผล) สรุปย่อ:
  ฐาน = calibrated.toml (เปิด fire sale ι = 0.5) ตั้ง s₀ = 0.006, ι̅ = 0.95 กวาด κ ∈ {10, 25, 50, 100}
  เทียบ κ = 0 ที่ ×10 seed 101–108 ไตรมาส 300–600 สามคู่: A ไม่มี shock ร่วม, B shock ร่วม 2 ตัว,
  C คลื่นภาษี A = 0.02 ใช้ κ เดียวกันทุกคู่
G1 ระดับ: λ = ΣLoss ÷ ΣExposure ของทุกคู่อยู่ในช่วง LGD ยูโรโซน (outputs/real_loss_severity/result.json)
G2 วัฏจักร: loss แย่÷ดี มีขอบล่าง CI > ขอบบน CI ของ κ = 0 ในคู่เดียวกัน ต้องผ่านทั้งคู่ B และ C
   (A รายงานแต่ไม่ใช้ตัดสิน: σ(GDP) ราว 0.4 เท่าสหรัฐฯ)
G3 ไม่ใช่ผลจากการทำให้เปราะ: อัตราล้มต่อ firm-ไตรมาส ≤ 1.5 เท่าของ κ = 0, ว่างงานเฉลี่ยต่าง ≤ 1.0 จุด,
   ไม่มี run ที่ว่างงานเฉลี่ย > 30%, engine ไม่ error (ทุกคู่)
G4 (เฉพาะ κ ที่ผ่าน G1–G3): SFC 3 seed × 1,200 ไตรมาสที่ ×1 (`--sfc-long`) และ facts 25 seed ≥ 8/10
   (รันแยก: ใช้ `configs/variants/calibrated_fire_sale_depth.toml` ที่สร้างหลังเลือก κ)
กฎเลือก: κ น้อยที่สุดในตารางที่ผ่าน G1–G3 ไม่มีใครผ่าน = กลไกนี้เดี่ยวๆ ไม่พอ (ไม่ขยายตารางหลังเห็นผล)
ไม่เปิดใน calibrated.toml (ผู้ใช้ต้องสั่ง) ผล: outputs/fire_sale_depth/result.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from fire_sale_check import EURO_HIGH, EURO_LOW, build, extras, lgd_verdict, price_ratio
from loss_decomposition import LABELS, SEEDS, analyse, quartile_sums, verdict
from side_effects import FROM

from abm.config import ModelConfig
from abm.engine.run import EngineError, run_julia_many

OUT = Path("outputs/fire_sale_depth")
NORMAL = 0.006
HAIRCUT_MAX = 0.95
IMPACTS = (0.0, 10.0, 25.0, 50.0, 100.0)
PAIRS = ("A", "B", "C")
DECIDING = ("B", "C")
FAILURE_FACTOR_MAX = 1.5
UNEMPLOYMENT_GAP_MAX = 0.01
COLLAPSE = 0.30


def with_depth(config: ModelConfig, impact: float) -> ModelConfig:
    data = config.model_dump()
    data["firms"]["fire_sale_depth_impact"] = impact
    data["firms"]["fire_sale_depth_normal"] = NORMAL
    data["firms"]["fire_sale_haircut_max"] = HAIRCUT_MAX
    return ModelConfig.model_validate(data)


def haircut_by_cycle(macros: list) -> dict[str, float]:
    """ส่วนลดที่ใช้จริง (1 − ΣProceeds ÷ ΣBook) ช่วง GDP แย่ 25% และดี 25% (รวมข้าม seed)"""
    cols = ("fire_sale_proceeds", "fire_sale_book_value")
    sums = [quartile_sums(m, cols) for m in macros]
    worst = np.array([s[0] for s in sums]).sum(axis=0)
    best = np.array([s[1] for s in sums]).sum(axis=0)
    return {"bad": float(1 - worst[0] / worst[1]), "good": float(1 - best[0] / best[1])}


def measure(cycle: str, impact: float, jobs: int) -> dict:
    config = with_depth(build(cycle, True), impact)
    try:
        runs = run_julia_many(config, SEEDS, jobs)
    except EngineError as error:
        return {"error": str(error).splitlines()[0]}
    macros = [r.result.macro for r in runs]
    n_firms = config.population.n_cfirms + config.population.n_kfirms
    r = analyse(macros)
    r["verdict"] = verdict(r)
    r["extras"] = extras(macros, n_firms)
    r["price"] = price_ratio(macros)
    r["haircut"] = haircut_by_cycle(macros)
    r["max_run_unemployment"] = float(
        max(m.iloc[FROM:]["unemployment_rate"].mean() for m in macros)
    )
    return r


def gates(results: dict) -> dict[float, dict]:
    """ตัดสิน G1–G3 ของแต่ละ κ > 0 เทียบ κ = 0 (ค่าตามที่ลงทะเบียนใน Plan.md §5.15.1)"""
    out = {}
    for impact in IMPACTS[1:]:
        row = {"G1": True, "G2": True, "G3": True, "detail": []}
        for cycle in PAIRS:
            base, test = results[cycle][0.0], results[cycle][impact]
            if "error" in test:
                row["G3"] = False
                row["detail"].append(f"{cycle}: engine error {test['error']}")
                continue
            if not EURO_LOW <= test["loss_rate"] <= EURO_HIGH:
                row["G1"] = False
                row["detail"].append(f"{cycle}: λ {test['loss_rate']:.1%} นอกช่วงยูโรโซน")
            more = test["ci"]["loss"][0] > base["ci"]["loss"][1]
            if cycle in DECIDING and not more:
                row["G2"] = False
                row["detail"].append(
                    f"{cycle}: loss CI ล่าง {test['ci']['loss'][0]:.2f} ≤ ขอบบนของ κ=0 "
                    f"{base['ci']['loss'][1]:.2f}"
                )
            factor = test["extras"]["failure_rate"] / base["extras"]["failure_rate"]
            gap = abs(test["extras"]["unemployment"] - base["extras"]["unemployment"])
            if factor > FAILURE_FACTOR_MAX or gap > UNEMPLOYMENT_GAP_MAX:
                row["G3"] = False
                row["detail"].append(f"{cycle}: ล้ม ×{factor:.2f}, ว่างงานต่าง {gap:.1%}")
            if test["max_run_unemployment"] > COLLAPSE:
                row["G3"] = False
                row["detail"].append(f"{cycle}: มี run ล่ม")
        row["pass"] = row["G1"] and row["G2"] and row["G3"]
        out[impact] = row
    return out


def show(cycle: str, by_impact: dict) -> None:
    print(f"\n######## คู่ {cycle} ########")
    for impact, r in by_impact.items():
        if "error" in r:
            print(f"[κ = {impact:g}] engine error: {r['error']}")
            continue
        x, h = r["extras"], r["haircut"]
        print(
            f"[κ = {impact:g}] λ {r['loss_rate']:.1%} ({lgd_verdict(r['loss_rate'])}) | "
            f"ล้ม {r['failures_per_run']:.0f}/run ({x['failure_rate']:.2%}/firm-ไตรมาส) | "
            f"ว่างงาน {x['unemployment']:.1%} | σ(GDP)/สหรัฐฯ {x['sigma_gdp_vs_us']:.2f} | "
            f"ส่วนลดจริง แย่ {h['bad']:.3f} ดี {h['good']:.3f}"
        )
        for key, label in LABELS:
            lo, hi = r["ci"][key]
            print(f"      {label:26s} แย่÷ดี = {r['ratio'][key]:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"      คำตัดสินช่องหลัก: {r['verdict']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    results: dict = {cycle: {} for cycle in PAIRS}
    for cycle in PAIRS:
        for impact in IMPACTS:
            results[cycle][impact] = measure(cycle, impact, args.jobs)
        show(cycle, results[cycle])
    verdicts = gates(results)
    print("\n######## เกณฑ์ที่ลงทะเบียน (G1 ระดับ, G2 วัฏจักร B และ C, G3 ไม่เปราะ) ########")
    for impact, row in verdicts.items():
        status = "ผ่าน G1–G3" if row["pass"] else "ไม่ผ่าน"
        print(f"κ = {impact:g}: G1 {row['G1']} G2 {row['G2']} G3 {row['G3']} → {status}")
        for line in row["detail"]:
            print(f"    - {line}")
    chosen = next((impact for impact, row in verdicts.items() if row["pass"]), None)
    print(f"\nκ ที่เลือกตามกฎ (น้อยที่สุดที่ผ่าน G1–G3): {chosen if chosen is not None else 'ไม่มี'}")
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"results": results, "gates": verdicts, "chosen": chosen}
    (OUT / "result.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
