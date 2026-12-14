"""Plan.md §10.8: ทำไม C-firm กู้มาจ่ายค่าจ้าง และทำไมผูกกับอุปสงค์ (วิเคราะห์อย่างเดียว ไม่แก้โมเดล)

    uv run python analysis/validation/wage_credit_diagnosis.py --jobs 10
    uv run python analysis/validation/wage_credit_diagnosis.py --analyse-only

panel ราย firm (`firm_panel.jl` + กระแสเงินราย firm จาก `l.flows`) ฐาน `calibrated.toml`
×1 seed 101–124 ไตรมาส 300–600 ที่ `public_employment_share` ∈ {0.14, 0.15, 0.16}
นับ C-firm ที่ไม่ล้มในไตรมาสนั้น (และไม่ล้มไตรมาสก่อน
สำหรับตัวแปรที่ใช้ค่าไตรมาสก่อน) วิธีวัดตั้งก่อนดูผลใน Plan.md §10.8:

- Q1 S_div = Σ min(B, Div) / Σ B (กู้แล้วจ่ายปันผลในไตรมาสเดียวกัน)
- Q2 S_roll = Σ min(B, P) / Σ B (กู้มาคืนเงินต้นเก่า)
- Q3 S_loss = ส่วนของ Σ B ที่ไปยัง firm ที่ไตรมาสก่อน รายรับ − ค่าจ้าง < 0
- Q4 Δ ของแต่ละส่วน (÷ GDP nominal) ระหว่าง share 0.14 กับ 0.16 เทียบ Δ Σ B / GDP

ผล: outputs/wage_credit_diagnosis/result.json
"""

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from abm.config import ModelConfig, load_config
from abm.engine.bundle import read_bundle
from abm.engine.export import write_job

ROOT = Path(__file__).resolve().parents[2]
JULIA_PROJECT = ROOT / "src/julia/ABMEngine"
JULIA_SCRIPT = ROOT / "analysis/validation/firm_panel.jl"
OUT = ROOT / "outputs" / "wage_credit_diagnosis"
BASE = ROOT / "configs" / "calibrated.toml"
FROM, PERIODS = 300, 600
SEEDS = list(range(101, 125))
SHARES = (0.14, 0.15, 0.16)
BOOTSTRAP = 2000


def collect(jobs: int) -> None:
    base = load_config(BASE).model_dump()
    pending = []
    for share in SHARES:
        directory = OUT / f"panel_{share}"
        directory.mkdir(parents=True, exist_ok=True)
        data = {**base, "interventions": []}
        data["government"] = {**data["government"], "public_employment_share": share}
        config = ModelConfig.model_validate(data)
        for seed in SEEDS:
            out = directory / f"seed{seed}.bundle"
            if out.exists():
                continue
            job = directory / f"seed{seed}.job"
            write_job(job, config, seed)
            pending.append((job, out))
    chunks = [pending[i::jobs] for i in range(jobs) if pending[i::jobs]]
    command = ["julia", f"--project={JULIA_PROJECT}", str(JULIA_SCRIPT), str(FROM), str(PERIODS)]
    processes = [
        subprocess.Popen(
            command + [str(p) for pair in chunk for p in pair], stdout=subprocess.DEVNULL
        )
        for chunk in chunks
    ]
    if any(p.wait() != 0 for p in processes):
        raise RuntimeError("Julia เก็บ panel ไม่สำเร็จ")


def flow(meta: dict, a: dict, name: str) -> np.ndarray:
    return a[f"flow_{meta['flow_names'].index(name) + 1}"]


def seed_sums(share: float, seed: int) -> dict[str, float]:
    """ผลรวมทั้ง panel ของ seed นี้ (ตัวเศษ) และผลรวมของ GDP nominal (ตัวหาร): ใช้ทำ ratio of sums"""
    meta, a = read_bundle(OUT / f"panel_{share}" / f"seed{seed}.bundle")
    consumption = ~a["is_capital_firm"].astype(bool)
    failing = a["failing"].astype(bool)
    ok = ~failing
    ok[1:] &= ~failing[:-1]  # index เดิมไม่ได้ถูกแทนที่ระหว่างไตรมาสก่อนกับไตรมาสนี้
    ok[0] = False
    ok &= consumption[None, :]
    borrowed = a["credit_granted"]
    dividends = a["dividends"]
    principal = a["principal_paid"]
    wages = -flow(meta, a, "WAGES")
    revenue = a["revenue"]
    margin_prev = np.zeros_like(revenue)
    margin_prev[1:] = (revenue - wages)[:-1]
    gdp = a["gdp_nominal"][FROM:PERIODS]
    weight = np.where(ok, 1.0, 0.0)
    return {
        "gdp": float(gdp.sum()),
        "B": float((borrowed * weight).sum()),
        "B_div": float((np.minimum(borrowed, dividends) * weight).sum()),
        "B_roll": float((np.minimum(borrowed, principal) * weight).sum()),
        "B_loss": float((borrowed * weight * (margin_prev < 0)).sum()),
        "Div": float((dividends * weight).sum()),
        "P": float((principal * weight).sum()),
        "W": float((wages * weight).sum()),
        "margin": float(((revenue - wages) * weight).sum()),
        "interest": float((-flow(meta, a, "LOAN_INTEREST") * weight).sum()),
        "investment": float((-flow(meta, a, "INVESTMENT") * weight).sum()),
        "tax": float((-flow(meta, a, "PROFIT_TAX") * weight).sum()),
        "loss_firm_share": float(((margin_prev < 0) & ok).sum() / ok.sum()),
        "borrower_share": float(((borrowed > 0) & ok).sum() / ok.sum()),
    }


def ratios(rows: list[dict[str, float]]) -> dict[str, float]:
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    out = {
        "S_div": total["B_div"] / total["B"],
        "S_roll": total["B_roll"] / total["B"],
        "S_loss": total["B_loss"] / total["B"],
        "loss_firm_share": float(np.mean([r["loss_firm_share"] for r in rows])),
        "borrower_share": float(np.mean([r["borrower_share"] for r in rows])),
    }
    for k in (
        "B",
        "B_div",
        "B_roll",
        "B_loss",
        "Div",
        "P",
        "W",
        "margin",
        "interest",
        "investment",
        "tax",
    ):
        out[f"{k}/gdp"] = total[k] / total["gdp"]
    return out


def analyse() -> dict[str, object]:
    data = {share: [seed_sums(share, seed) for seed in SEEDS] for share in SHARES}
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(SEEDS), len(SEEDS)) for _ in range(BOOTSTRAP)]

    def with_ci(fn: Callable[[np.ndarray], float]) -> dict[str, list[float] | float]:
        point = fn(np.arange(len(SEEDS)))
        boot = np.array([fn(d) for d in draws])
        return {
            "point": point,
            "ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        }

    result: dict[str, object] = {"by_share": {str(s): ratios(rows) for s, rows in data.items()}}
    lo, hi = SHARES[0], SHARES[-1]
    for key in ("S_div", "S_roll", "S_loss"):
        result[key] = with_ci(lambda idx, key=key: ratios([data[0.15][i] for i in idx])[key])

    def delta(idx: np.ndarray, part: str) -> float:
        a = ratios([data[lo][i] for i in idx])
        b = ratios([data[hi][i] for i in idx])
        return float((b[f"{part}/gdp"] - a[f"{part}/gdp"]) / (b["B/gdp"] - a["B/gdp"]))

    result["Q4_share_of_delta_B"] = {
        part: with_ci(lambda idx, part=part: delta(idx, part))
        for part in ("B_div", "B_roll", "B_loss")
    }
    result["Q4_delta_per_gdp"] = {
        k: result["by_share"][str(hi)][f"{k}/gdp"] - result["by_share"][str(lo)][f"{k}/gdp"]
        for k in ("B", "Div", "P", "W", "margin", "interest", "investment", "tax")
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        collect(args.jobs)
    result = analyse()
    (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
