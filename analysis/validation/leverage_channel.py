"""ขั้น 0-L ของ Plan.md §10.5: สินเชื่อ firm/GDP ขึ้นผ่าน leverage หรือฐานสินทรัพย์ (L1) และกฎปล่อยกู้ที่ดูงบดุล
แยกสินเชื่อออกจากการล้มได้ไหม (L2)

    uv run python analysis/validation/leverage_channel.py --jobs 10
    uv run python analysis/validation/leverage_channel.py --analyse-only

ที่มา: ขั้น 0 (failure_channels.py) ไม่มีสมมติฐาน H1–H3 ผ่าน แต่พบว่า leverage ของผู้ได้สินเชื่อขึ้นทั้งระบบ
(มัธยฐาน 0.37 → 0.53) และส่วนเพิ่มของการล้ม 79% เป็น insolvency **ไม่แก้โมเดล** เกณฑ์ตั้งก่อนรันใน
Plan.md §10.5 "ขั้น 0-L" (ห้ามปรับหลังเห็นผล) แยก log(L/Y) = log(L/A) + log(A/Y): L = หนี้ firm,
A = เงินฝาก + มูลค่าทุนของ firm (ไม่นับ inventory: 3–4% ของสินทรัพย์), Y = GDP nominal รายปี
ค่าเฉลี่ยหลัง burn-in

- L1 จุดของ hhcredit_r4/r5 ที่นิ่งพอและว่างงาน 6–10% รันใหม่ seed 101–102: (ก) ส่วนของ leverage ใน
  Var(log L/Y) ≥ 0.5 (ข) OLS อัตราล้มบน z(log L/A), z(log A/Y): leverage > 0 CI ไม่คร่อม 0 และ
  A/Y คร่อม 0 หรือลบ
- L2 calibrated.toml + credit_rationing = "leverage" ที่ max_firm_leverage 0.5–0.9 seed 101–108:
  ผ่านเมื่อมีค่าที่สินเชื่อ firm/GDP ≥ 0.20, ล้ม ≤ 0.009 ต่อ firm-ไตรมาส และว่างงาน 6–10%
ผล: outputs/leverage_channel/
"""

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from abm.config import ModelConfig, load_config
from abm.engine.run import run_julia_many
from abm.experiments.calibration import load_calibration_spec
from abm.experiments.sensitivity import build_config, evaluate_design

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "leverage_channel"
ROUNDS = {
    "r4": (ROOT / "configs/calibration/hhcredit_r4.toml", ROOT / "outputs/calibration-hhcredit-r4"),
    "r5": (ROOT / "configs/calibration/hhcredit_r5.toml", ROOT / "outputs/calibration-hhcredit-r5"),
}
L1_SEEDS = [101, 102]
L2_SEEDS = list(range(101, 109))
CAPS = [0.5, 0.6, 0.7, 0.8, 0.9]
STATS = ("loans", "assets", "gdp", "failure_rate", "unemployment", "loans_to_gdp")
BOOTSTRAP = 2000


def window_stats(config: ModelConfig, macro: pd.DataFrame, n_firms: int) -> np.ndarray:
    late = macro.iloc[config.simulation.burn_in :]
    loans = float(late["loans"].mean())
    loans_to_gdp = float(late["loans_to_gdp"].mean())
    gdp = float((late["loans"] / late["loans_to_gdp"]).mean())  # GDP nominal รายปีที่ใช้ใน loans_to_gdp
    assets = float((late["firm_deposits"] + late["capital_value"]).mean())
    failure = float(late["firm_failures"].sum() / (len(late) * n_firms))
    return np.array(
        [loans, assets, gdp, failure, float(late["unemployment_rate"].mean()), loans_to_gdp]
    )


@dataclass(frozen=True)
class PointEvaluator:
    """BatchEvaluator ของ evaluate_design: config ของจุด calibrate → สถิติของ STATS"""

    base: ModelConfig
    overrides: dict

    def config_for(self, values: dict[str, float]) -> ModelConfig:
        return build_config(self.base, self.overrides, values)

    def invalid(self) -> np.ndarray:
        return np.full(len(STATS), np.nan)

    def failed(self, kind: str, message: str, seed: int) -> np.ndarray:
        warnings.warn(f"run พัง ({kind}) seed {seed}: {message.splitlines()[0]}", stacklevel=2)
        return self.invalid()

    def summarize(self, config, seed, macro, units_sold, is_capital_firm) -> np.ndarray:  # noqa: ANN001
        return window_stats(config, macro, units_sold.size)


def selected_points(points: pd.DataFrame) -> pd.DataFrame:
    keep = (
        points["loss"].notna()
        & (points["failure_drift"].abs() <= 0.15)
        & (points["bank_capital_drift"].abs() <= 0.04)
        & points["unemployment_mean"].between(0.06, 0.10)
    )
    return points[keep]


def collect_l1(jobs: int) -> pd.DataFrame:
    frames = []
    for name, (spec_path, folder) in ROUNDS.items():
        spec = load_calibration_spec(spec_path)
        names = [p.name for p in spec.parameters]
        chosen = selected_points(pd.read_csv(folder / "points.csv"))
        evaluator = PointEvaluator(load_config(spec.base), spec.overrides)
        result = evaluate_design(evaluator, names, chosen[names].to_numpy(), L1_SEEDS, jobs)
        frame = pd.DataFrame(result, columns=STATS)
        frame.insert(0, "point", chosen.index.to_numpy())
        frame.insert(0, "round", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def analyse_l1(table: pd.DataFrame) -> dict[str, object]:
    t = table.dropna()
    log_ly = np.log(t["loans"] / t["gdp"]).to_numpy()
    log_la = np.log(t["loans"] / t["assets"]).to_numpy()
    log_ay = np.log(t["assets"] / t["gdp"]).to_numpy()
    fail = t["failure_rate"].to_numpy()

    def compute(idx: np.ndarray) -> tuple[float, float, float]:
        ly, la, ay, f = log_ly[idx], log_la[idx], log_ay[idx], fail[idx]
        share = float(np.cov(ly, la)[0, 1] / np.var(ly, ddof=1))
        x = np.column_stack(
            [np.ones(idx.size), (la - la.mean()) / la.std(), (ay - ay.mean()) / ay.std()]
        )
        beta = np.linalg.lstsq(x, f, rcond=None)[0]
        return share, float(beta[1]), float(beta[2])

    point = compute(np.arange(len(t)))
    rng = np.random.default_rng(0)
    draws = np.array([compute(rng.integers(0, len(t), len(t))) for _ in range(BOOTSTRAP)])
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    keys = ("leverage_share", "beta_leverage", "beta_assets")
    out: dict[str, object] = {
        "n_points": int(len(t)),
        **{k: point[j] for j, k in enumerate(keys)},
        **{f"{k}_ci": [float(ci[0, j]), float(ci[1, j])] for j, k in enumerate(keys)},
        "corr_log_ly_log_la": float(np.corrcoef(log_ly, log_la)[0, 1]),
        "corr_log_ly_log_ay": float(np.corrcoef(log_ly, log_ay)[0, 1]),
        "sd_log_la": float(log_la.std()),
        "sd_log_ay": float(log_ay.std()),
    }
    leverage_ok = out["leverage_share"] >= 0.5
    beta_ok = ci[0, 1] > 0 and (ci[0, 2] <= 0)
    out["L1"] = bool(leverage_ok and beta_ok)
    return out


def collect_l2(jobs: int) -> pd.DataFrame:
    base = load_config(ROOT / "configs" / "calibrated.toml")
    rows = []
    variants = [("pd", None)] + [("leverage", cap) for cap in CAPS]
    for rule, cap in variants:
        data = base.model_dump()
        data["banks"] = {**data["banks"], "credit_rationing": rule}
        if cap is not None:
            data["banks"]["max_firm_leverage"] = cap
        config = ModelConfig.model_validate(data)
        runs = run_julia_many(config, L2_SEEDS, jobs)
        stats = np.mean(
            [window_stats(config, r.result.macro, r.units_sold.size) for r in runs], axis=0
        )
        rows.append({"rule": rule, "cap": cap, **dict(zip(STATS, stats, strict=True))})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table["leverage_LA"] = table["loans"] / table["assets"]
    table["assets_to_gdp"] = table["assets"] / table["gdp"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    l1_file, l2_file = OUT / "l1_points.csv", OUT / "l2_rules.csv"
    if not args.analyse_only:
        if not l1_file.exists():
            collect_l1(args.jobs).to_csv(l1_file, index=False)
        if not l2_file.exists():
            collect_l2(args.jobs).to_csv(l2_file, index=False)
    l1 = analyse_l1(pd.read_csv(l1_file))
    l2 = pd.read_csv(l2_file)
    passing = l2[
        (l2["rule"] == "leverage")
        & (l2["loans_to_gdp"] >= 0.20)
        & (l2["failure_rate"] <= 0.009)
        & l2["unemployment"].between(0.06, 0.10)
    ]
    verdict = {"L1": l1["L1"], "L2": bool(len(passing) > 0)}
    print(json.dumps(l1, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 200)
    print(l2.round(4).to_string(index=False))
    print("ผลตามเกณฑ์ (Plan.md §10.5 ขั้น 0-L):", verdict)
    (OUT / "result.json").write_text(
        json.dumps({"L1": l1, "verdict": verdict}, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
