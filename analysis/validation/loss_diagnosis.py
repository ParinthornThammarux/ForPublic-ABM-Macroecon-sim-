"""วินิจฉัยว่าทำไมความสูญเสียสินเชื่อของโมเดลไม่เป็นวัฏจักร และทดสอบชั้น 0 ของ Plan.md §10.3

    uv run python analysis/validation/loss_diagnosis.py --config configs/calibrated.toml --seeds 24

ส่วน 1 (การวินิจฉัย): จำนวนเหตุการณ์ล้ม, ความกระจุกของ loss, สัดส่วน illiquid/K-firm
และอัตราล้มในไตรมาสที่ GDP แย่สุด/ดีสุด 25%
ส่วน 2 (ชั้น 0: ไม่แตะ engine): `chargeoff_rate` (CO_t = (1/W) Σ_{k<W} loss_{t−k})
คือรับรู้ loss ที่เกิดตอน firm ล้มทยอยเป็นงวดเท่ากัน W ไตรมาส
แล้วเทียบ moment ชุดตรวจ (`abm.observers.validation_moments`) กับข้อมูลจริง
**ส่วน 2 เป็นการสำรวจ ไม่ใช่การเลือก W:** รายงานทุก W ที่ขอ ไม่ใช้ผลไปปรับ W (ดู Plan.md §10.3)
"""

import argparse
import tomllib
from pathlib import Path

import numpy as np

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble
from abm.observers.moments import hp_filter
from abm.observers.validation_moments import MOMENT_NAMES, chargeoff_rate, credit_loss_moments

WINDOW = 140
WINDOW_STARTS = (300, 440)


def diagnose(ensemble: object) -> None:
    sl = slice(300, 600)
    fail = ensemble.metric("firm_failures")[:, sl]
    illiquid = ensemble.metric("firm_failures_illiquid")[:, sl]
    consumption = ensemble.metric("firm_failures_consumption")[:, sl]
    loss = ensemble.metric("firm_default_loss")[:, sl]
    exposure = ensemble.metric("firm_default_exposure")[:, sl]
    gdp = np.log(ensemble.metric("gdp_real")[:, sl])
    total = max(fail.sum(), 1)
    print("== ส่วน 1: การวินิจฉัย (ไตรมาส 300–600)")
    print(f"firm ล้ม {fail.sum(1).mean():.1f} ครั้ง/run; ไตรมาสที่มีการล้ม {(fail > 0).mean():.1%}")
    print(
        f"ล้มแบบ illiquid {illiquid.sum() / total:.0%}; เป็น C-firm {consumption.sum() / total:.0%}"
    )
    print(f"loss / exposure ตอนผิดนัด {loss.sum() / max(exposure.sum(), 1e-9):.1%}")
    bad = good = n_bad = n_good = 0
    top = []
    for i in range(gdp.shape[0]):
        cycle = hp_filter(gdp[i])[1]
        low, high = np.percentile(cycle, [25, 75])
        bad += fail[i][cycle <= low].sum()
        n_bad += (cycle <= low).sum()
        good += fail[i][cycle >= high].sum()
        n_good += (cycle >= high).sum()
        ranked = np.sort(loss[i])[::-1]
        top.append(ranked[:15].sum() / max(ranked.sum(), 1e-12))
    print(
        f"ล้ม/ไตรมาส: GDP แย่สุด 25% = {bad / n_bad:.3f}, ดีสุด 25% = {good / n_good:.3f} "
        f"({(bad / n_bad) / max(good / n_good, 1e-9):.1f} เท่า)"
    )
    print(f"สัดส่วน loss ใน 15 ไตรมาสที่ใหญ่สุด: {np.mean(top):.1%}")


def sensitivity(ensemble: object, real: list[dict], quarters_list: list[int]) -> None:
    print("\n== ส่วน 2: ชั้น 0 รับรู้ loss ทยอย W ไตรมาส (สำรวจ ไม่ใช่การเลือก W)")
    print(
        "| moment | จริง [CI] | "
        + " | ".join(f"W={w} มัธยฐาน [p5,p95]" for w in quarters_list)
        + " |"
    )
    print("|---|---|" + "---|" * len(quarters_list))
    cells: dict[int, dict[str, np.ndarray]] = {}
    for w in quarters_list:
        samples: dict[str, list[float]] = {name: [] for name in MOMENT_NAMES}
        loss_all = ensemble.metric("firm_default_loss")
        exposure_all = ensemble.metric("firm_default_exposure")
        loans_all = ensemble.metric("loans")
        gdp_all = ensemble.metric("gdp_real")
        for i in range(loss_all.shape[0]):
            rate = chargeoff_rate(loss_all[i], loans_all[i], exposure_all[i], w)
            for start in WINDOW_STARTS:
                sl = slice(start, start + WINDOW)
                moments = credit_loss_moments(
                    np.log(gdp_all[i][sl]), np.log(loans_all[i][sl]), rate[sl]
                )
                for name, value in moments.items():
                    samples[name].append(value)
        cells[w] = {k: np.array(v) for k, v in samples.items()}
    passed = dict.fromkeys(quarters_list, 0)
    for moment in real:
        interval = f"[{moment['ci_lo']:.2f}, {moment['ci_hi']:.2f}]"
        row = f"| {moment['name']} | {moment['value']:.2f} {interval} |"
        for w in quarters_list:
            values = cells[w][moment["name"]]
            finite = values[np.isfinite(values)]
            lo, med, hi = np.percentile(finite, [5, 50, 95]) if len(finite) else (np.nan,) * 3
            ok = len(finite) / len(values) >= 0.9 and lo <= moment["value"] <= hi
            passed[w] += int(ok)
            row += f" {med:.2f} [{lo:.2f}, {hi:.2f}] {'✓' if ok else '✗'} |"
        print(row)
    print("ผ่าน: " + ", ".join(f"W={w}: {passed[w]}/{len(real)}" for w in quarters_list))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--real", type=Path, default=Path("configs/validation/united_states.toml"))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--quarters", type=int, nargs="+", default=[1, 4, 8, 12])
    args = parser.parse_args()
    base = load_config(args.config)
    population = {k: v * args.scale for k, v in base.population.model_dump().items()}
    config = ModelConfig.model_validate(
        {
            **base.model_dump(),
            "interventions": [],
            "population": population,
            "simulation": {**base.simulation.model_dump(), "periods": 600},
        }
    )
    ensemble = run_ensemble(config, range(1, args.seeds + 1), n_jobs=args.jobs)
    print(f"config: {args.config}  seeds: {args.seeds}  scale: x{args.scale}")
    diagnose(ensemble)
    sensitivity(ensemble, tomllib.loads(args.real.read_text())["moment"], args.quarters)


if __name__ == "__main__":
    main()
