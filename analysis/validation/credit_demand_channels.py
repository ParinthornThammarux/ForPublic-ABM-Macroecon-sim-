"""ขั้น 0 ของ Plan.md §10.6: สินเชื่อ firm ผูกกับขนาดภาครัฐผ่านเงินกู้ส่วนค่าจ้างจริงไหม และขนาดผลของ rate_hike
ที่ต่างกันตาม `government.public_employment_share` มาจากช่องทางหนี้ของ firm ไหม

    uv run python analysis/validation/credit_demand_channels.py --jobs 10
    uv run python analysis/validation/credit_demand_channels.py --analyse-only    # ใช้ผลที่เก็บแล้ว

**ไม่แก้โมเดล** เกณฑ์และวิธีวัดตั้งก่อนรันใน Plan.md §10.6 (ห้ามปรับหลังเห็นผล):

- (0-ก) ฐาน `calibrated.toml` ×1 seed 101–124 ที่ public_employment_share ∈ {0.14, 0.15, 0.16}:
  panel ก่อน step 13 (`firm_panel.jl`, digest ตรง `run_model!`) หนี้ C-firm/GDP nominal เฉลี่ยไตรมาส
  300–600 แยกหนี้ลงทุนด้วยอายุ η_I ส่วนค่าจ้างของ Δหนี้ระหว่าง 0.14 กับ 0.16
  = (Δรวม − Δลงทุน) ÷ Δรวม **ผ่านเมื่อ ≥ 0.70**
- (0-ข) rate_hike (`scenarios/rate_hike.toml`) เทียบ baseline จับคู่ seed 1–20 horizon 40 ไตรมาส
  ผลต่อ GDP จริง Q12–39 เป็น % (ค่าเฉลี่ยช่วงของ scenario ÷ baseline − 1 ต่อ seed)
  D_X = Δ_X(0.125) − Δ_X(0.15) ส่วนที่ช่องทางหนี้อธิบาย = 1 − D_{β=0} ÷ D_all **ผ่านเมื่อ ≥ 0.5**
  (β = `firms.investment_leverage_interest_weight`: §5.12.1)
  รายงานเสริม: β = 0 + premium ของสินเชื่อปิด, χ = 0, ι = 0 และ public_employment_share = 0.20

CI 95% จาก bootstrap ข้าม seed (2,000 รอบ) ผล: outputs/credit_demand_channels/result.json
"""

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from abm.config import ModelConfig, load_config
from abm.engine.bundle import read_bundle
from abm.engine.export import write_job
from abm.engine.pool import get_pool

ROOT = Path(__file__).resolve().parents[2]
JULIA_PROJECT = ROOT / "src/julia/ABMEngine"
JULIA_SCRIPT = Path(__file__).with_name("firm_panel.jl")
OUT = ROOT / "outputs" / "credit_demand_channels"
BASE = ROOT / "configs" / "calibrated.toml"
SCENARIO = ROOT / "configs" / "scenarios" / "rate_hike.toml"
FROM, PERIODS = 300, 600
PANEL_SEEDS = list(range(101, 125))
PANEL_SHARES = (0.14, 0.15, 0.16)
POLICY_SEEDS = list(range(1, 21))
POLICY_SHARES = (0.125, 0.15, 0.20)
HORIZON = 40
WINDOW = (12, 40)
WAGE_THRESHOLD = 0.70
DEBT_THRESHOLD = 0.5
BOOTSTRAP = 2000
CHANNEL_SETS: dict[str, dict[str, dict[str, float]]] = {
    "all": {},
    "beta0": {"firms": {"investment_leverage_interest_weight": 0.0}},
    "beta0_premium0": {
        "firms": {"investment_leverage_interest_weight": 0.0},
        "banks": {"leverage_premium_annual": 0.0, "capital_shortfall_premium_annual": 0.0},
    },
    "no_cost": {"firms": {"cost_channel_share": 0.0}},
    "no_saving": {"households": {"saving_interest_sensitivity": 0.0}},
}


def with_overrides(config: ModelConfig, overrides: dict[str, dict[str, Any]]) -> ModelConfig:
    data = config.model_dump()
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    return ModelConfig.model_validate(data)


def share_config(config: ModelConfig, share: float) -> ModelConfig:
    return with_overrides(config, {"government": {"public_employment_share": share}})


# ---- (0-ก) panel ----


def collect_panels(jobs: int) -> None:
    base = load_config(BASE)
    base = ModelConfig.model_validate({**base.model_dump(), "interventions": []})
    pending = []
    for share in PANEL_SHARES:
        directory = OUT / f"panel_{share}"
        directory.mkdir(parents=True, exist_ok=True)
        config = share_config(base, share)
        for seed in PANEL_SEEDS:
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


def panel_debt(share: float) -> dict[str, np.ndarray]:
    """ต่อ seed: หนี้ C-firm ÷ GDP nominal รวม และส่วนลงทุน (เฉลี่ยไตรมาส 300–600)"""
    total, invest, deposit_ratio = [], [], []
    for seed in PANEL_SEEDS:
        _, a = read_bundle(OUT / f"panel_{share}" / f"seed{seed}.bundle")
        consumption = ~a["is_capital_firm"].astype(bool)
        gdp = a["gdp_nominal"][FROM:PERIODS]
        loans = a["loans"][:, consumption].sum(axis=1)
        loans_i = a["loans_investment"][:, consumption].sum(axis=1)
        total.append(np.mean(loans / gdp))
        invest.append(np.mean(loans_i / gdp))
        wage_bill = (a["n_workers"] * a["wage_offer"])[:, consumption].sum(axis=1)
        deposits = a["deposit"][:, consumption].sum(axis=1)
        deposit_ratio.append(np.mean(deposits / np.maximum(wage_bill, 1e-300)))
    return {
        "total": np.array(total),
        "investment": np.array(invest),
        "deposit_to_wage_bill": np.array(deposit_ratio),
    }


def check_verified() -> None:
    """firm_panel.jl ตรวจ digest ที่ run แรกของแต่ละ process (ไม่ตรง = Julia error และ process ล้ม)
    run แรกของ process อาจไม่ใช่ seed แรกของทุก share จึงตรวจว่ามีอย่างน้อยหนึ่ง bundle ที่ผ่าน"""
    for share in PANEL_SHARES:
        for seed in PANEL_SEEDS:
            if read_bundle(OUT / f"panel_{share}" / f"seed{seed}.bundle")[0].get("verified"):
                return
    raise RuntimeError("ไม่มี panel ใดผ่านการตรวจ digest")


def wage_share(lo: dict[str, np.ndarray], hi: dict[str, np.ndarray], index: np.ndarray) -> float:
    d_total = lo["total"][index].mean() - hi["total"][index].mean()
    d_invest = lo["investment"][index].mean() - hi["investment"][index].mean()
    return float((d_total - d_invest) / d_total) if d_total != 0 else float("nan")


# ---- (0-ข) ผลของ rate_hike ----


def run_policy(jobs: int) -> dict[str, dict[str, list[float]]]:
    """(ชุดช่องทาง → share → ผลต่อ GDP Q12–39 เป็น % ต่อ seed)"""
    scenario = load_config(SCENARIO)
    t0 = min(item.start for item in scenario.interventions)
    tasks, configs = [], []
    for name, overrides in CHANNEL_SETS.items():
        for share in POLICY_SHARES:
            data = share_config(with_overrides(scenario, overrides), share).model_dump()
            data["simulation"] = {**data["simulation"], "periods": t0 + HORIZON}
            with_policy = ModelConfig.model_validate(data)
            without_policy = ModelConfig.model_validate({**data, "interventions": []})
            for seed in POLICY_SEEDS:
                tasks.append((name, share))
                configs += [(without_policy, seed), (with_policy, seed)]
    outcomes = get_pool(jobs).run(configs)
    macros = [o.unwrap().result.macro for o in outcomes]
    lo, hi = t0 + WINDOW[0], t0 + WINDOW[1]
    result: dict[str, dict[str, list[float]]] = {
        n: {str(s): [] for s in POLICY_SHARES} for n in CHANNEL_SETS
    }
    for (name, share), base, scen in zip(tasks, macros[0::2], macros[1::2], strict=True):
        b = base["gdp_real"].iloc[lo:hi].mean()
        s = scen["gdp_real"].iloc[lo:hi].mean()
        result[name][str(share)].append(100.0 * (s / b - 1.0))
    return result


def explained(policy: dict[str, dict[str, list[float]]], name: str, index: np.ndarray) -> float:
    def gap(x: str) -> float:
        low = np.asarray(policy[x]["0.125"])[index].mean()
        base = np.asarray(policy[x]["0.15"])[index].mean()
        return float(low - base)

    d_all = gap("all")
    return 1.0 - gap(name) / d_all if d_all != 0 else float("nan")


def bootstrap(
    fn: Callable[[np.ndarray], float], n_seeds: int, rng: np.random.Generator
) -> list[float]:
    draws = [fn(rng.integers(0, n_seeds, n_seeds)) for _ in range(BOOTSTRAP)]
    return [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    policy_file = OUT / "policy.json"
    if not args.analyse_only:
        collect_panels(args.jobs)
        policy_file.write_text(json.dumps(run_policy(args.jobs)))
    policy = json.loads(policy_file.read_text())
    check_verified()
    panels = {share: panel_debt(share) for share in PANEL_SHARES}
    rng = np.random.default_rng(0)
    every_panel = np.arange(len(PANEL_SEEDS))
    every_policy = np.arange(len(POLICY_SEEDS))

    out: dict[str, Any] = {"panel": {}, "policy": {}}
    for share, p in panels.items():
        out["panel"][str(share)] = {
            "firm_loans_to_gdp": float(p["total"].mean()),
            "investment_loans_to_gdp": float(p["investment"].mean()),
            "deposit_to_wage_bill": float(p["deposit_to_wage_bill"].mean()),
        }
    lo, hi = panels[0.14], panels[0.16]
    out["wage_share"] = wage_share(lo, hi, every_panel)
    out["wage_share_ci"] = bootstrap(lambda i: wage_share(lo, hi, i), len(PANEL_SEEDS), rng)
    for name, by_share in policy.items():
        out["policy"][name] = {s: float(np.mean(v)) for s, v in by_share.items()}
    for name in CHANNEL_SETS:
        if name == "all":
            continue
        out[f"explained_{name}"] = explained(policy, name, every_policy)
        out[f"explained_{name}_ci"] = bootstrap(
            lambda i, n=name: explained(policy, n, i), len(POLICY_SEEDS), rng
        )
    out["pass_0a"] = bool(out["wage_share"] >= WAGE_THRESHOLD)
    out["pass_0b"] = bool(out["explained_beta0"] >= DEBT_THRESHOLD)
    (OUT / "result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
