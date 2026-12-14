"""ค้นหา parameter ของสินเชื่อครัวเรือนให้วัฏจักรรวมใกล้จริง บน **ชุดพัฒนา** (สหรัฐฯ 1985–2019)

    uv run python analysis/validation/calibrate_household_credit.py --candidates 40 --jobs 8

ทางเลือก B ของ Plan.md §10.3 (ผู้ใช้เลือก 2026-12-06) กฎ **ตั้งก่อนรัน ห้ามปรับหลังเห็นผล**:
- ปล่อย 4 ตัว: ℓ (target_debt_to_income) [0.5, 6], κ_h (adjustment_speed) [0.02, 0.3],
  θ (max_service_to_income) [0.05, 0.35], ψ (spending_share) [0.2, 1.0] ตรึงที่เหลือ
  (spread, loan_term, default_after) และเปิด `household_credit.enabled`
- เป้า (ข้อมูลจริงดึงจาก FRED ทุกตัว ไม่ใส่ตัวเลขมือ): σ cycle ของ GDP/บริโภค/ลงทุน/ว่างงาน,
  ส่วนของ Var(GDP) ที่มาจากบริโภค, หนี้ครัวเรือน/GDP (CMDEBT ÷ GDP ค่าเฉลี่ย 1985–2019: รวมสินเชื่อ
  ที่อยู่อาศัย ซึ่งโมเดลไม่มี จึงเป็นเป้าที่หลวม)
- loss = Σ (ln โมเดล/จริง)² ของ σ ทั้ง 4 และหนี้/GDP + (ส่วนบริโภคโมเดล − จริง)²
- ตัดทิ้ง (penalty 100): ว่างงานเฉลี่ยนอก [3.5%, 8%], เศรษฐกิจล่ม/SFC พัง
- ค้นด้วย Latin hypercube บน seed 1–8; ผู้ชนะ 3 อันดับแรกยืนยันบน seed 101–124 (ไม่ซ้ำ)
- **สำเร็จบนชุดพัฒนา** เมื่อบน seed ยืนยัน: σ ทั้ง 4 ของโมเดล/จริง อยู่ใน [0.7, 1.4], ส่วนบริโภค ≥ 30%,
  หนี้/GDP โมเดล/จริง ใน [0.6, 1.5] ถ้าไม่มีใครสำเร็จ ทาง B ล้มเหลว (ไม่ต้องใช้ชุดตรวจใหม่)
- ผ่านชุดพัฒนาแล้วยังต้องผ่านชุดตรวจใหม่ (Plan.md §10.3 เกณฑ์ถอดป้าย) และ facts 10/10
ไม่แก้โค้ดโมเดล ผลบันทึกที่ outputs/hhcredit_search.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from credit_volatility import WINDOW, WINDOW_STARTS
from cycle_sources import band_shares, level_cycle, model_windows
from fetch_validation_moments import END, START, fred, quarter_start
from real_cycle_volatility import real_series, sigma

from abm.config import ModelConfig, load_config
from abm.experiments.runner import run_ensemble

RANGES = {
    "target_debt_to_income": (0.5, 6.0),
    "adjustment_speed": (0.02, 0.3),
    "max_service_to_income": (0.05, 0.35),
    "spending_share": (0.2, 1.0),
}
U_BAND = (0.035, 0.08)
SUCCESS_SIGMA = (0.7, 1.4)
SUCCESS_CONS_SHARE = 0.30
SUCCESS_DEBT = (0.6, 1.5)
PENALTY = 100.0
OUT = Path("outputs/hhcredit_search.csv")


def real_targets() -> dict[str, float]:
    real = real_series()
    gdp_c, cons_c = (level_cycle(real[k]) for k in ("gdp", "consumption"))
    debt = {quarter_start(d): v for d, v in fred("CMDEBT")}
    gdp = {quarter_start(d): v for d, v in fred("GDP")}
    keys = sorted(k for k in debt if START <= k <= END and k in gdp)
    return {
        "sigma_gdp": sigma(real["gdp"], log=True),
        "sigma_cons": sigma(real["consumption"], log=True),
        "sigma_inv": sigma(real["investment"], log=True),
        "sigma_u": sigma(real["unemployment"], log=False),
        "cons_share": float(np.cov(gdp_c, cons_c)[0, 1] / np.var(gdp_c, ddof=1)),
        "debt_gdp": float(np.mean([debt[k] / 1000.0 / gdp[k] for k in keys])),  # CMDEBT เป็นล้าน
    }


def model_stats(ensemble: object) -> dict[str, float]:
    def med(name: str, *, log: bool) -> float:
        return float(np.nanmedian([sigma(w, log=log) for w in windows(ensemble, name, log=log)]))

    cons = []
    for g, c in zip(ensemble.metric("gdp_real"), ensemble.metric("consumption_real"), strict=True):
        for start in WINDOW_STARTS:
            sl = slice(start, start + WINDOW)
            yw, cw = level_cycle(g[sl]), level_cycle(c[sl])
            cons.append(np.cov(yw, cw)[0, 1] / np.var(yw, ddof=1))
    return {
        "sigma_gdp": med("gdp_real", log=True),
        "sigma_cons": med("consumption_real", log=True),
        "sigma_inv": med("investment_real", log=True),
        "sigma_u": med("unemployment_rate", log=False),
        "cons_share": float(np.median(cons)),
        "debt_gdp": float(np.nanmedian(ensemble.metric("household_loans_to_gdp")[:, 300:])),
        "mean_u": float(np.nanmean(ensemble.metric("unemployment_rate")[:, 300:])),
        "low_band_gdp": float(
            np.mean([band_shares(c)[2] for c in model_windows(ensemble, "gdp_real", log=True)])
        ),
    }


def windows(ensemble: object, name: str, *, log: bool) -> list[np.ndarray]:
    out = []
    for row in ensemble.metric(name):
        for start in WINDOW_STARTS:
            w = row[start : start + WINDOW]
            if not log or np.all(w > 0):
                out.append(w)
    return out


def loss(stats: dict[str, float], real: dict[str, float]) -> float:
    if not U_BAND[0] <= stats["mean_u"] <= U_BAND[1]:
        return PENALTY
    keys = ("sigma_gdp", "sigma_cons", "sigma_inv", "sigma_u", "debt_gdp")
    total = sum(np.log(max(stats[k], 1e-9) / real[k]) ** 2 for k in keys)
    return float(total + (stats["cons_share"] - real["cons_share"]) ** 2)


def succeeded(stats: dict[str, float], real: dict[str, float]) -> bool:
    ratios_ok = all(
        SUCCESS_SIGMA[0] <= stats[k] / real[k] <= SUCCESS_SIGMA[1]
        for k in ("sigma_gdp", "sigma_cons", "sigma_inv", "sigma_u")
    )
    debt = stats["debt_gdp"] / real["debt_gdp"]
    return (
        ratios_ok
        and stats["cons_share"] >= SUCCESS_CONS_SHARE
        and SUCCESS_DEBT[0] <= debt <= SUCCESS_DEBT[1]
        and U_BAND[0] <= stats["mean_u"] <= U_BAND[1]
    )


def latin_hypercube(n: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    cols = {}
    for name, (lo, hi) in RANGES.items():
        u = (rng.permutation(n) + rng.random(n)) / n
        cols[name] = lo + u * (hi - lo)
    return [{k: float(v[i]) for k, v in cols.items()} for i in range(n)]


def evaluate(base: object, params: dict[str, float], seeds: range, jobs: int) -> dict | None:
    try:
        data = base.model_dump()
        data["household_credit"] = {**data["household_credit"], "enabled": True, **params}
        data["interventions"] = []
        data["simulation"] = {**data["simulation"], "periods": 600}
        return model_stats(run_ensemble(ModelConfig.model_validate(data), seeds, n_jobs=jobs))
    except Exception as error:  # noqa: BLE001  เศรษฐกิจล่ม/SFC พัง: รายงานตามจริง
        print(f"  รันไม่ได้: {str(error)[:80]}", flush=True)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--candidates", type=int, default=40)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--sample-seed", type=int, default=20261206)
    args = parser.parse_args()
    base = load_config(args.config)
    real = real_targets()
    print("เป้าจริง:", {k: round(v, 4) for k, v in real.items()}, flush=True)
    rows = []
    for i, params in enumerate(latin_hypercube(args.candidates, args.sample_seed)):
        stats = evaluate(base, params, range(1, 9), args.jobs)
        value = PENALTY if stats is None else loss(stats, real)
        rows.append({**params, **(stats or {}), "loss": value})
        print(f"[{i + 1}/{args.candidates}] loss {value:.3f} {params}", flush=True)
    table = pd.DataFrame(rows).sort_values("loss")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print("\n== ยืนยันผู้ชนะ 3 อันดับบน seed 101–124")
    for _, row in table.head(3).iterrows():
        params = {k: float(row[k]) for k in RANGES}
        stats = evaluate(base, params, range(101, 125), args.jobs)
        if stats is None:
            print(params, "รันไม่ได้")
            continue
        print(params)
        print(
            "  ",
            {k: round(stats[k] / real[k], 2) if k in real else round(stats[k], 3) for k in stats},
            "สำเร็จ" if succeeded(stats, real) else "ไม่สำเร็จ",
            flush=True,
        )


if __name__ == "__main__":
    main()
