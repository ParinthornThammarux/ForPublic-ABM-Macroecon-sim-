"""ทดสอบสมมติฐาน: การล้มไม่เป็นวัฏจักรเพราะวัฏจักรรวมเชิงโครงสร้างอ่อน (งานข้อ 2, 2026-12-08)

    uv run python analysis/validation/cycle_amplitude.py --jobs 10

ที่มา: ที่ประชากร ×10 (noise ของ N = 120 หมดแล้ว) σ(GDP cycle) ของฐานปัจจุบันเหลือ 0.0044 เทียบสหรัฐฯ 0.0101
และการล้มยังไม่สัมพันธ์กับวัฏจักร (ล้มแย่÷ดี 0.99 / 1.04: docs/validation/out_of_sample.md) สมมติฐาน H:
**hazard ของการล้มไวต่ออุปสงค์รวมอยู่แล้ว แต่วัฏจักรเชิงโครงสร้างอ่อนเกินกว่าจะดันให้ล้มเพิ่ม**
ทางเลือก (H0): แม้วัฏจักรรวมแรงระดับข้อมูลจริง การล้มก็ยังไม่ตอบสนอง = ต้องแก้กฎการล้มเอง ไม่ใช่แค่ขยายวัฏจักร

วิธี: ใส่ shock ร่วมแบบคลื่นให้ทุก firm/ครัวเรือนเจอพร้อมกันบนฐานปัจจุบัน (σ_a = 0.2 คงเดิม) ผ่าน intervention
ชั่วคราวต่อเนื่อง (config เดิม: `[[interventions]]` start/end) คาบ 24 ไตรมาส ก้าวละ 2 ไตรมาส ไตรมาส 300–600
(ในย่านที่ HP λ = 1600 จับได้) shock 2 ชนิดเพื่อไม่ผูกข้อสรุปกับชนิดเดียว:
 (ก) อัตราภาษีรายได้ `government.income_tax_rate` ± A
 (ข) `households.propensity_to_consume_income` ± A
นี่คือการทดลองวินิจฉัย **ไม่ใช่กลไกใหม่ของโมเดล** shock เป็นการแทรกแซงภายนอกทดสอบความไวเท่านั้น

**เกณฑ์ที่ตั้งก่อนรัน**
1. ขนาด A: pilot seed 201–204 ที่ ×10 กริด (ก) {0.02, 0.04, 0.06} (ข) {0.005, 0.010, 0.020}
   เลือกค่าที่ σ(GDP cycle)/0.0101 อยู่ใน [0.8, 1.2] และใกล้ 1.0 ที่สุด
   ถ้าไม่มีค่าในกริดอยู่ในช่วงให้รายงานและใช้ค่าที่ใกล้ที่สุด
   (pilot ไม่นับเป็นผล)
2. ทดสอบหลัก seed 101–108 ที่ ×10: ฐานปัจจุบันไม่มี shock (เทียบ) + shock (ก) + shock (ข) ที่ A ที่เลือก
   วัด: ล้มแย่÷ดีของ cycle GDP จริง และ final sales จริง (CI 95% bootstrap ข้าม seed 2000 ครั้ง),
   ความไวของการล้ม (% ต่อ cycle GDP 1%) = Cov(ล้ม, cycle)/Var(cycle)/ล้มเฉลี่ย ต่อ seed แล้วเฉลี่ย
3. ตัดสิน (ตัวชี้วัดหลัก = cycle GDP): **H ได้รับการสนับสนุน** ถ้าอัตราส่วน ≥ 1.5 และขอบล่าง CI > 1.0;
   **H ถูกปฏิเสธ** ถ้าขอบบน CI < 1.5; นอกนั้น **ไม่ชี้ขาด** ตัดสินแยกรายชนิด shock
4. รายงานเสริม (ไม่ใช้ตัดสิน): ล้มต่อ firm-ไตรมาส, ว่างงาน, σ(final sales cycle), corr(ล้ม, GDP cycle) lag 0

ข้อจำกัดที่ตั้งใจ: คลื่นแบบกำหนดล่วงหน้าเป็นวัฏจักรบังคับจากภายนอก ต่างจากวัฏจักรที่เกิดเองในโมเดล ผลบอกความไวของ hazard
ต่ออุปสงค์รวมที่ผันผวน ไม่ได้บอกว่ากลไกใดควรสร้างวัฏจักรนั้น
"""

import argparse
import json
from pathlib import Path

import numpy as np
from baseline_recheck import scaled
from parameter_scan import SIGMA_GDP_US, final_sales
from side_effects import FROM, quartile_means, ratio_with_interval

from abm.config import ModelConfig, load_config
from abm.engine.run import EngineError, run_julia_many
from abm.observers.moments import hp_filter

SCALE = 10
PERIOD = 24
STEP = 2
PILOT_SEEDS = [201, 202, 203, 204]
MAIN_SEEDS = list(range(101, 109))
SHOCKS = {
    "ภาษีรายได้": ("government.income_tax_rate", (0.02, 0.04, 0.06)),
    "MPC ของครัวเรือน": ("households.propensity_to_consume_income", (0.005, 0.010, 0.020)),
}
TARGET_BAND = (0.8, 1.2)
SUPPORT_RATIO, REJECT_RATIO = 1.5, 1.5


def shocked(base: ModelConfig, parameter: str, amplitude: float) -> ModelConfig:
    """ฐานที่ขยาย ×10 พร้อมคลื่นของ `parameter` รอบค่าเดิม (ค่าเดิมกึ่งกลาง ไม่เปลี่ยนค่าเฉลี่ย)"""
    config = scaled(base, SCALE)
    section, name = parameter.split(".")
    centre = getattr(getattr(config, section), name)
    data = config.model_dump()
    if amplitude > 0:
        total = data["simulation"]["periods"]
        data["interventions"] = [
            {
                "parameter": parameter,
                "start": start,
                "end": min(start + STEP, total),
                "value": float(
                    centre + amplitude * np.sin(2 * np.pi * (start + STEP / 2 - FROM) / PERIOD)
                ),
            }
            for start in range(FROM, total, STEP)
        ]
    return ModelConfig.model_validate(data)


def measure(config: ModelConfig, seeds: list[int], jobs: int) -> dict:
    try:
        runs = run_julia_many(config, seeds, jobs)
    except (EngineError, ValueError) as error:
        return {"ok": False, "error": str(error).splitlines()[0][:70]}
    macros = [r.result.macro for r in runs]
    n_firms = config.population.n_cfirms + config.population.n_kfirms
    late = [m.iloc[FROM:] for m in macros]
    failures = np.array([m.firm_failures.to_numpy() for m in late], dtype=float)
    gdp = np.array([hp_filter(np.log(m.gdp_real.to_numpy()))[1] for m in late])
    final = np.array([hp_filter(np.log(final_sales(m)[FROM:]))[1] for m in macros])
    slopes = [
        100.0 * np.cov(f, c)[0, 1] / np.var(c, ddof=1) / f.mean() * 0.01
        for f, c in zip(failures, gdp, strict=True)
        if f.mean() > 0
    ]
    corr0 = [np.corrcoef(f, c)[0, 1] for f, c in zip(failures, gdp, strict=True) if f.std() > 0]
    return {
        "ok": True,
        "sigma_gdp": float(np.median(gdp.std(axis=1, ddof=1)) / SIGMA_GDP_US),
        "sigma_final": float(np.median(final.std(axis=1, ddof=1)) / SIGMA_GDP_US),
        "ratio_gdp": ratio_with_interval(*quartile_means(failures, gdp)),
        "ratio_final": ratio_with_interval(*quartile_means(failures, final)),
        "sensitivity": float(np.mean(slopes)),
        "corr0": float(np.mean(corr0)),
        "failure_rate": float(failures.mean() / n_firms),
        "unemployment": float(np.mean([m.unemployment_rate.mean() for m in late])),
    }


def verdict(ratio: tuple[float, float, float]) -> str:
    point, low, high = ratio
    if point >= SUPPORT_RATIO and low > 1.0:
        return "H ได้รับการสนับสนุน"
    if high < REJECT_RATIO:
        return "H ถูกปฏิเสธ"
    return "ไม่ชี้ขาด"


def row(label: str, r: dict) -> str:
    if not r["ok"]:
        return f"{label} | ไม่จบ: {r['error']}"
    g, f = r["ratio_gdp"], r["ratio_final"]
    return (
        f"{label} | σ(GDP)/สหรัฐฯ {r['sigma_gdp']:.2f} | "
        f"σ(final sales)/สหรัฐฯ {r['sigma_final']:.2f} | "
        f"ล้มแย่÷ดี GDP {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}] | "
        f"final sales {f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}] | "
        f"ความไว {r['sensitivity']:+.1f}% ต่อ cycle +1% | corr {r['corr0']:+.2f} | "
        f"ล้ม {r['failure_rate']:.2%} | ว่างงาน {r['unemployment']:.1%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("outputs/side_effects"))
    parser.add_argument("--reuse-chosen", action="store_true", help="ข้าม pilot ใช้ขนาด A จากรันก่อน")
    args = parser.parse_args()
    base = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    chosen_file = args.out / "cycle_amplitude_chosen.json"
    chosen: dict[str, float] = {}
    if args.reuse_chosen:
        chosen = json.loads(chosen_file.read_text())
        print(f"== ใช้ขนาด A จากรันก่อน (pilot ไม่รันซ้ำ): {chosen}")
    else:
        print(
            f"== pilot: เลือกขนาด A (seed {PILOT_SEEDS[0]}–{PILOT_SEEDS[-1]}, ×{SCALE}; ไม่นับเป็นผล)"
        )
    for name, (parameter, grid) in SHOCKS.items() if not args.reuse_chosen else ():
        best: tuple[float, float] | None = None
        for amplitude in grid:
            r = measure(shocked(base, parameter, amplitude), PILOT_SEEDS, args.jobs)
            if not r["ok"]:
                print(f"{name} A={amplitude} | ไม่จบ: {r['error']}", flush=True)
                continue
            print(f"{name} A={amplitude} | σ(GDP)/สหรัฐฯ {r['sigma_gdp']:.2f}", flush=True)
            distance = abs(r["sigma_gdp"] - 1.0)
            if best is None or distance < best[0]:
                best = (distance, amplitude)
        if best is not None:
            chosen[name] = best[1]
            inside = best[0] <= 1.0 - TARGET_BAND[0]
            note = "อยู่ในช่วงเป้า" if inside else "**นอกช่วงเป้า** ใช้ค่าที่ใกล้ที่สุดตามเกณฑ์"
            print(f"  → เลือก A = {best[1]} (ห่างจาก 1.0 อยู่ {best[0]:.2f}; {note})")
    chosen_file.write_text(json.dumps(chosen, ensure_ascii=False))

    print(f"\n== ทดสอบหลัก seed {MAIN_SEEDS[0]}–{MAIN_SEEDS[-1]} ×{SCALE} (เกณฑ์ข้อ 2–3)")
    reference = measure(shocked(base, "government.income_tax_rate", 0.0), MAIN_SEEDS, args.jobs)
    print(row("ไม่มี shock (เทียบ)", reference), flush=True)
    for name, amplitude in chosen.items():
        parameter = SHOCKS[name][0]
        r = measure(shocked(base, parameter, amplitude), MAIN_SEEDS, args.jobs)
        print(row(f"shock {name} A={amplitude}", r), flush=True)
        if r["ok"]:
            print(f"  → {verdict(r['ratio_gdp'])} (ตัวชี้วัดหลัก: cycle GDP)", flush=True)


if __name__ == "__main__":
    main()
