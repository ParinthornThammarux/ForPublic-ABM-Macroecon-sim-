"""ขั้น 0 ของ Plan.md §10.5: สินเชื่อ firm ที่มากขึ้นทำให้ firm ล้มมากขึ้นผ่านช่องทางไหน (H1/H2/H3)

    uv run python analysis/validation/failure_channels.py --jobs 6
    uv run python analysis/validation/failure_channels.py --analyse-only     # ใช้ panel ที่เก็บไว้แล้ว

ที่มา: calibrate ใหม่ 2026-12-11 พบว่าสินเชื่อ firm/GDP กับอัตราล้มแยกกันไม่ได้ด้วย parameter
(corr 0.76 ใน 147 จุดที่นิ่งของ hhcredit_r5: docs/calibration/recalibration_2026-12-11.md)
สคริปต์นี้ **ไม่แก้โมเดล** เก็บ panel ราย firm ก่อน step 13 ด้วย `firm_panel.jl` (digest ตรงกับ
`run_model!`) ของสองฐาน A = `variants/calibrated_pre_recalibration.toml` (ก่อน calibrate ใหม่) และ
B = `calibrated.toml` (จุด 71) ×1 seed 101–124 ไตรมาส 300–600 แล้วตอบตามเกณฑ์ที่ตั้งก่อนรันใน
Plan.md §10.5 (ห้ามปรับหลังเห็นผล) นับเฉพาะ C-firm อายุ ≥ 8 ไตรมาส การล้มที่ T = ธง failing ก่อน
step 13 ของ T

- Q0 อัตราล้มและส่วนของชนิด (illiquid อย่างเดียว / insolvent อย่างเดียว / ทั้งสอง) และส่วนเพิ่ม A → B
- H1 ผู้แพ้ที่ยังคืนหนี้ได้: มี τ ∈ [T−16, T−2] ที่กำไร < 0 ทุกไตรมาส τ−3…τ และ
  เงินฝาก + (1 − ι) ทุน ≥ หนี้ ผ่านเมื่อ (ก) อธิบาย ≥ 50% ของส่วนเพิ่ม และ (ข) firm ที่เข้าสถานะนี้
  ใน B ล้มภายใน 16 ไตรมาส ≥ 50%
- H2 illiquid อย่างเดียวที่ถูกปันส่วนสินเชื่อ (ได้ < 50% ของที่ขอ, ขอ > 0) ที่ T หรือ T−1:
  ผ่านเมื่ออธิบาย ≥ 50% ของส่วนเพิ่ม
- H3 หนี้ C-firm ที่เพิ่ม A → B (ต่อ GDP) เป็นส่วนค่าจ้าง ≥ 50% และหนี้ที่ T−4 ของ firm ที่ล้มใน B
  เป็นส่วนค่าจ้าง ≥ 50%
รายงานเสริม: ทับซ้อน H1 ∩ H2, loss โดยประมาณต่อชนิด, zombie lending
CI 95% จาก bootstrap ข้าม seed (2,000 รอบ)
`--post-hoc` (เพิ่มหลังเห็นผล ไม่ใช่เกณฑ์ที่ลงทะเบียน): อัตราพื้นฐานของ zombie lending (firm ที่รอดได้สินเชื่อ
ใน 4 ไตรมาสก่อนหน้ากี่ %) และ leverage ของผู้ได้สินเชื่อ
ผล: outputs/failure_channels/result.json
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from abm.config import load_config
from abm.engine.bundle import read_bundle
from abm.engine.export import write_job

ROOT = Path(__file__).resolve().parents[2]
JULIA_PROJECT = ROOT / "src/julia/ABMEngine"
JULIA_SCRIPT = Path(__file__).with_name("firm_panel.jl")
OUT = ROOT / "outputs" / "failure_channels"
FROM, PERIODS = 300, 600
SEEDS = list(range(101, 125))
BASES = {
    "A": ROOT / "configs" / "variants" / "calibrated_pre_recalibration.toml",
    "B": ROOT / "configs" / "calibrated.toml",
}
MIN_AGE = 8
LOSER_RUN = 4  # ไตรมาสติดต่อกันที่กำไร < 0
LOOKBACK = (16, 2)  # τ ∈ [T−16, T−2]
HORIZON = 16  # ความแม่นของ H1: ล้มภายใน 16 ไตรมาสหลังเข้าสถานะ
RATIONED = 0.5
THRESHOLD = 0.5
BOOTSTRAP = 2000


def collect(name: str, jobs: int) -> None:
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(BASES[name])
    pending = []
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
        raise RuntimeError(f"Julia เก็บ panel ของฐาน {name} ไม่สำเร็จ")


def load(name: str) -> dict[str, np.ndarray]:
    per_seed = []
    for k, seed in enumerate(SEEDS):
        header, arrays = read_bundle(OUT / name / f"seed{seed}.bundle")
        if k == 0 and not header.get("verified"):
            raise RuntimeError("panel แรกไม่ได้ผ่านการตรวจ digest")
        per_seed.append(arrays)
    return {key: np.stack([a[key] for a in per_seed]) for key in per_seed[0]}


def firm_age(failing: np.ndarray) -> np.ndarray:
    """อายุ ณ ไตรมาส t (firm ใหม่เข้าแทนหลังล้ม = 1; ก่อนไตรมาสแรกที่เก็บไม่รู้อายุ = 999)"""
    age = np.full(failing.shape, 999.0)
    for t in range(1, failing.shape[1]):
        age[:, t] = np.where(failing[:, t - 1] > 0, 1.0, age[:, t - 1] + 1.0)
    return age


def per_seed_measures(panel: dict[str, np.ndarray], haircut: float) -> dict[str, np.ndarray]:
    """นับต่อ seed (array ยาวเท่าจำนวน seed) เพื่อ bootstrap ข้าม seed"""
    n_seeds, n_t, n_f = panel["failing"].shape
    consumption = ~panel["is_capital_firm"].astype(bool)  # (seed, firm)
    failing = panel["failing"] > 0
    illiquid = panel["illiquid"] > 0
    insolvent = panel["insolvent"] > 0
    age = firm_age(panel["failing"])
    eligible = (age >= MIN_AGE) & consumption[:, None, :]
    event = failing & eligible

    losing = panel["profit"] < 0
    run = np.zeros_like(losing)
    for t in range(LOSER_RUN - 1, n_t):
        run[:, t] = np.all(losing[:, t - LOSER_RUN + 1 : t + 1], axis=1)
    repayable = panel["deposit"] + (1.0 - haircut) * panel["capital_value"] >= panel["loans"]
    loser = run & repayable  # ผู้แพ้ที่ยังคืนหนี้ได้ (ไตรมาสแรกที่มี run ครบ = LOSER_RUN − 1)

    demand, granted = panel["credit_demand"], panel["credit_granted"]
    rationed = (demand > 0) & (granted < RATIONED * demand)

    h1 = np.zeros_like(event)
    h2 = np.zeros_like(event)
    zombie = np.zeros_like(event)
    wage_share_num = np.zeros(n_seeds)
    wage_share_den = np.zeros(n_seeds)
    loss = np.maximum(
        0.0, panel["loans"] - panel["deposit"] - (1.0 - haircut) * panel["capital_value"]
    )
    for s, t, i in zip(*np.nonzero(event), strict=True):
        life_start = t - int(min(age[s, t, i], 10_000)) + 1  # ไตรมาสแรกของชีวิต firm นี้ (≤ t)
        lo = max(t - LOOKBACK[0], life_start, 0)
        hi = t - LOOKBACK[1]
        h1[s, t, i] = hi >= lo and bool(loser[s, lo : hi + 1, i].any())
        prev_ok = t - 1 >= life_start and t >= 1
        was_rationed = rationed[s, t, i] or (prev_ok and rationed[s, t - 1, i])
        h2[s, t, i] = illiquid[s, t, i] and not insolvent[s, t, i] and was_rationed
        z_lo = max(t - 4, life_start, 0)
        zombie[s, t, i] = bool((granted[s, z_lo:t, i] > 0).any()) if z_lo < t else False
        back = t - 4
        if back >= life_start and back >= 0 and panel["loans"][s, back, i] > 0:
            wage_share_num[s] += panel["loans"][s, back, i] - panel["loans_investment"][s, back, i]
            wage_share_den[s] += panel["loans"][s, back, i]

    # ความแม่นของ H1 ใน B: firm ที่เข้าสถานะ (ไตรมาสแรกของช่วง) ล้มภายใน HORIZON ไตรมาสไหม (ตัดที่ไม่มีอนาคตพอ)
    entries = np.zeros(n_seeds)
    entries_failed = np.zeros(n_seeds)
    for s, t, i in zip(*np.nonzero(loser & eligible), strict=True):
        if t + HORIZON >= n_t:
            continue
        if t >= 1 and loser[s, t - 1, i] and age[s, t, i] > 1:
            continue  # ยังอยู่ในช่วงเดิม ไม่ใช่การเข้า
        entries[s] += 1
        entries_failed[s] += float(failing[s, t + 1 : t + HORIZON + 1, i].any())

    def count(mask: np.ndarray) -> np.ndarray:
        return mask.sum(axis=(1, 2)).astype(float)

    gdp = panel["gdp_nominal"][:, FROM:PERIODS]  # อนุกรมรวมทุกไตรมาส → ช่วงที่เก็บ panel
    c_mask = consumption[:, None, :]
    loans_c = np.where(c_mask, panel["loans"], 0.0).sum(axis=2)
    invest_c = np.where(c_mask, panel["loans_investment"], 0.0).sum(axis=2)
    return {
        "exposure": count(eligible),
        "events": count(event),
        "illiquid_only": count(event & illiquid & ~insolvent),
        "insolvent_only": count(event & insolvent & ~illiquid),
        "both": count(event & illiquid & insolvent),
        "h1": count(h1),
        "h2": count(h2),
        "h1_and_h2": count(h1 & h2),
        "zombie": count(zombie),
        "loss_total": np.where(event, loss, 0.0).sum(axis=(1, 2)),
        "loss_h1": np.where(h1, loss, 0.0).sum(axis=(1, 2)),
        "loss_h2": np.where(h2, loss, 0.0).sum(axis=(1, 2)),
        "entries": entries,
        "entries_failed": entries_failed,
        "loans_to_gdp": (loans_c / gdp).mean(axis=1),
        "wage_loans_to_gdp": ((loans_c - invest_c) / gdp).mean(axis=1),
        "failed_wage_num": wage_share_num,
        "failed_wage_den": wage_share_den,
    }


def statistics(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, float]:
    """ค่าที่ใช้ตัดสินจากผลรวมข้าม seed (ใช้ซ้ำใน bootstrap)"""

    def rate(m: dict[str, np.ndarray], key: str) -> float:
        return m[key].sum() / m["exposure"].sum()

    delta = rate(b, "events") - rate(a, "events")
    out = {
        "rate_A": rate(a, "events"),
        "rate_B": rate(b, "events"),
        "h1_entry_precision_B": b["entries_failed"].sum() / max(b["entries"].sum(), 1.0),
        "loans_to_gdp_A": a["loans_to_gdp"].mean(),
        "loans_to_gdp_B": b["loans_to_gdp"].mean(),
        "wage_loans_to_gdp_A": a["wage_loans_to_gdp"].mean(),
        "wage_loans_to_gdp_B": b["wage_loans_to_gdp"].mean(),
        "failed_wage_share_B": b["failed_wage_num"].sum() / max(b["failed_wage_den"].sum(), 1e-300),
    }
    for key in ("illiquid_only", "insolvent_only", "both", "h1", "h2", "h1_and_h2", "zombie"):
        out[f"share_{key}_A"] = a[key].sum() / max(a["events"].sum(), 1.0)
        out[f"share_{key}_B"] = b[key].sum() / max(b["events"].sum(), 1.0)
        out[f"increment_{key}"] = (rate(b, key) - rate(a, key)) / delta if delta != 0 else np.nan
    for key in ("h1", "h2"):
        out[f"loss_share_{key}_B"] = b[f"loss_{key}"].sum() / max(b["loss_total"].sum(), 1e-300)
    d_total = out["loans_to_gdp_B"] - out["loans_to_gdp_A"]
    d_wage = out["wage_loans_to_gdp_B"] - out["wage_loans_to_gdp_A"]
    out["increment_wage_loans"] = d_wage / d_total if d_total != 0 else np.nan
    return out


def bootstrap(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, list[float]]:
    rng = np.random.default_rng(0)
    n = len(SEEDS)
    draws: dict[str, list[float]] = {}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, n, n)
        stats = statistics({k: v[pick] for k, v in a.items()}, {k: v[pick] for k, v in b.items()})
        for key, value in stats.items():
            draws.setdefault(key, []).append(value)
    return {
        k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
        for k, v in draws.items()
    }


def post_hoc(name: str) -> None:
    """ตรวจหลังเห็นผล: zombie lending เทียบอัตราพื้นฐาน และ leverage ของผู้ได้สินเชื่อ"""
    panel = load(name)
    consumption = ~panel["is_capital_firm"].astype(bool)[:, None, :]
    age = firm_age(panel["failing"])
    eligible = (age >= MIN_AGE) & consumption
    granted = panel["credit_granted"] > 0
    recent = np.zeros_like(granted)
    for t in range(4, granted.shape[1]):
        recent[:, t] = granted[:, t - 4 : t].any(axis=1)
    fail = (panel["failing"] > 0) & eligible & (age >= 12)
    survive = eligible & ~(panel["failing"] > 0) & (age >= 12)
    assets = panel["deposit"] + panel["inventory_value"] + panel["capital_value"]
    leverage = np.where(assets > 0, panel["loans"] / np.where(assets > 0, assets, 1.0), np.nan)
    borrower = eligible & granted
    value = np.where(borrower, panel["credit_granted"], 0.0)
    risky = np.where(borrower & (leverage > 0.8), panel["credit_granted"], 0.0)
    print(
        f"{name}: ได้สินเชื่อใน 4 ไตรมาสก่อน: รอด {recent[survive].mean():.3f}"
        f" ล้ม {recent[fail].mean():.3f}"
        f" | leverage มัธยฐานของผู้ได้สินเชื่อ {np.nanmedian(leverage[borrower]):.3f}"
        f" | ส่วนของวงเงินที่ไปยัง leverage > 0.8: {risky.sum() / value.sum():.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--post-hoc", action="store_true", help="ตรวจหลังเห็นผล (ใช้ panel ที่เก็บแล้ว)")
    args = parser.parse_args()
    if args.post_hoc:
        for name in BASES:
            post_hoc(name)
        return
    if not args.analyse_only:
        for name in BASES:
            collect(name, args.jobs)
    measures = {
        name: per_seed_measures(load(name), load_config(path).firms.fire_sale_haircut)
        for name, path in BASES.items()
    }
    point = statistics(measures["A"], measures["B"])
    ci = bootstrap(measures["A"], measures["B"])
    verdict = {
        "H1": bool(
            point["increment_h1"] >= THRESHOLD and point["h1_entry_precision_B"] >= THRESHOLD
        ),
        "H2": bool(point["increment_h2"] >= THRESHOLD),
        "H3": bool(
            point["increment_wage_loans"] >= THRESHOLD and point["failed_wage_share_B"] >= THRESHOLD
        ),
    }
    for key, value in point.items():
        low, high = ci[key]
        print(f"{key:28s} {value:10.4f}  [{low:.4f}, {high:.4f}]")
    print("ผลตามเกณฑ์ (Plan.md §10.5):", verdict)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps({"point": point, "ci95": ci, "verdict": verdict}, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
