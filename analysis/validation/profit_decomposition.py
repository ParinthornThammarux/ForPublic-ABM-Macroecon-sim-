"""แยกกำไรรวมของ firm เป็นส่วนประกอบแล้วดูว่าส่วนไหนสวนวัฏจักร (งานข้อ 2: กำไรรวม ÷ GDP เป็น countercyclical)

    uv run python analysis/validation/profit_decomposition.py --seeds 24 --jobs 6

ที่มา: baseline_recheck.py พบ corr(cycle กำไรรวม ÷ GDP, cycle GDP) = −0.36 ในโมเดล เทียบสหรัฐฯ +0.27
สมการกำไรของ firm (Julia: steps/goods_market.jl, interest_and_repayment.jl):

    π = Revenue − COGS − Depreciation + DepositInterest − LoanInterest

ค่าจ้างไม่ถูกหักเป็นค่าใช้จ่ายตรงๆ แต่เข้า inventory แล้วออกทาง COGS = ต้นทุนเฉลี่ยของ inventory × หน่วยที่ขาย
การวัดนี้ **ไม่แก้โมเดล** ใช้ panel จาก `firm_panel.jl` (digest ตรงกับ run ปกติ) และหน้าต่าง 140 ไตรมาส
เท่ากับ baseline_recheck.py (ไตรมาส 300–440 และ 440–580)

ตาราง 1: ส่วนประกอบ ÷ GDP ตัวเงิน: corr กับ cycle ของ log GDP จริง และ β = Cov/Var(y) (การเปลี่ยนของสัดส่วน
  เมื่อ GDP จริงสูงกว่าแนวโน้ม 1 หน่วย log) ผลรวมของ β ตามเครื่องหมายในสมการ = β ของกำไร
ตาราง 2: gross margin = 1 − COGS/Revenue แยกเป็นราคาเฉลี่ย ต้นทุนเฉลี่ยต่อหน่วย ค่าจ้าง และ cpi
ตาราง 3: ภาคตัดขวาง: สัดส่วน C-firm ที่ขาดทุน และ margin รายตัว
"""

import argparse
from pathlib import Path

import numpy as np
from firm_fragility import FROM, collect_panels, load_panels

from abm.observers.moments import hp_filter

WINDOW = 140
STARTS = (0, 140)  # ตำแหน่งในไตรมาสที่เก็บ (FROM = 300): 300–440 และ 440–580


def cycle(x: np.ndarray) -> np.ndarray:
    return hp_filter(x)[1]


def summarize(values: list[tuple[float, float]]) -> str:
    corr = np.array([v[0] for v in values])
    beta = np.array([v[1] for v in values])
    lo, hi = np.percentile(corr, [5, 95])
    return f"corr {np.median(corr):+.2f} [{lo:+.2f}, {hi:+.2f}]  β {np.median(beta):+.3f}"


def relation(x_cycle: np.ndarray, y_cycle: np.ndarray) -> tuple[float, float]:
    covariance = np.cov(x_cycle, y_cycle)[0, 1]
    return float(np.corrcoef(x_cycle, y_cycle)[0, 1]), float(covariance / np.var(y_cycle, ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--dir", type=Path, default=Path("outputs/firm_panel"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    directory = args.dir / args.config.stem
    collect_panels(args.seeds, args.jobs, directory, args.config, args.reuse)
    panel = load_panels(args.seeds, directory)
    is_k = panel["is_capital_firm"].astype(bool)  # (seed, firm)
    kinds = {"ทั้งหมด": np.ones_like(is_k), "C-firm": ~is_k, "K-firm": is_k}

    def total(name: str, mask: np.ndarray, seed: int) -> np.ndarray:
        return panel[name][seed][:, mask[seed]].sum(1)

    components = (
        ("กำไรรวม π", "profit", +1),
        ("รายได้ Revenue", "revenue", +1),
        ("ต้นทุนขาย COGS", "cogs", -1),
        ("ค่าเสื่อม", "depreciation", -1),
        ("ดอกเบี้ยเงินฝากที่ได้", "deposit_interest_received", +1),
        ("ดอกเบี้ยเงินกู้ที่จ่าย", "loan_interest_paid", -1),
    )
    n_seeds = args.seeds
    print(f"config: {args.config}  seeds: {n_seeds}  หน้าต่าง {WINDOW} ไตรมาส × {len(STARTS)}")
    for label, mask in kinds.items():
        print(f"\n== 1. ส่วนประกอบ ÷ GDP ตัวเงิน vs cycle log GDP จริง: firm {label}")
        results: dict[str, list[tuple[float, float]]] = {name: [] for name, _, _ in components}
        for seed in range(n_seeds):
            gdp_nominal = panel["gdp_nominal"][seed][FROM:]
            log_gdp = np.log(panel["gdp_real"][seed][FROM:])
            for start in STARTS:
                window = slice(start, start + WINDOW)
                y = cycle(log_gdp[window])
                for name, variable, _ in components:
                    share = total(variable, mask, seed) / gdp_nominal
                    results[name].append(relation(cycle(share[window]), y))
        for name, _, sign in components:
            print(f"{'+' if sign > 0 else '−'} {name}: {summarize(results[name])}")

    print("\n== 2. gross margin และราคา/ต้นทุน (ทุก firm): corr กับ cycle log GDP จริง")
    series_results: dict[str, list[tuple[float, float]]] = {}
    for seed in range(n_seeds):
        log_gdp = np.log(panel["gdp_real"][seed][FROM:])
        revenue = panel["revenue"][seed].sum(1)
        cogs = panel["cogs"][seed].sum(1)
        units = panel["units_sold"][seed].sum(1)
        price = revenue / units
        cost = cogs / units
        derived = {
            "gross margin 1 − COGS/Revenue": 1 - cogs / revenue,
            "log ราคาเฉลี่ยที่ขาย": np.log(price),
            "log ต้นทุนเฉลี่ยต่อหน่วย (COGS/หน่วย)": np.log(cost),
            "log ราคา ÷ ต้นทุน": np.log(price / cost),
            "log ค่าจ้างอ้างอิง (wage_mean)": np.log(panel["wage_mean"][seed][FROM:]),
            "log cpi": np.log(panel["cpi"][seed][FROM:]),
            "log หน่วยที่ขายรวม": np.log(units),
            "markup_realized (macro)": panel["markup_realized"][seed][FROM:],
            "markup เฉลี่ยที่ตั้ง (markup_mean)": panel["markup_mean"][seed][FROM:],
        }
        for start in STARTS:
            window = slice(start, start + WINDOW)
            y = cycle(log_gdp[window])
            for name, series in derived.items():
                series_results.setdefault(name, []).append(relation(cycle(series[window]), y))
    for name, values in series_results.items():
        print(f"{name}: {summarize(values)}")

    print("\n== 3. ภาคตัดขวางของ C-firm (เฉพาะ firm ที่มีรายได้ > 0): corr กับ cycle log GDP จริง")
    cross: dict[str, list[tuple[float, float]]] = {}
    for seed in range(n_seeds):
        log_gdp = np.log(panel["gdp_real"][seed][FROM:])
        c = ~is_k[seed]
        profit = panel["profit"][seed][:, c]
        revenue = panel["revenue"][seed][:, c]
        cogs = panel["cogs"][seed][:, c]
        active = revenue > 0
        margin = np.where(active, (revenue - cogs) / np.where(active, revenue, 1.0), np.nan)
        derived = {
            "สัดส่วน C-firm ที่ขาดทุน (π < 0)": ((profit < 0) & active).sum(1) / active.sum(1),
            "gross margin เฉลี่ยรายตัว (ไม่ถ่วงน้ำหนัก)": np.nanmean(margin, axis=1),
            "gross margin รายตัว ส่วนเบี่ยงเบนมาตรฐาน": np.nanstd(margin, axis=1),
            "สัดส่วน C-firm ที่ขายไม่ได้เลย": (~active).mean(1),
        }
        for start in STARTS:
            window = slice(start, start + WINDOW)
            y = cycle(log_gdp[window])
            for name, series in derived.items():
                cross.setdefault(name, []).append(relation(cycle(series[window]), y))
    for name, values in cross.items():
        print(f"{name}: {summarize(values)}")


if __name__ == "__main__":
    main()
