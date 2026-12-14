"""σ_a (productivity dispersion) หลายค่า: การล้มตามวัฏจักรขึ้นเท่าไร แลกกับอะไร (Plan.md §10.3)

    uv run python -u analysis/validation/sigma_a_sweep.py --jobs 8
    uv run python -u analysis/validation/sigma_a_sweep.py --analyse-only

ที่มา: docs/validation/out_of_sample.md ("ต้นเหตุหลักที่วัดได้: productivity dispersion σ_a = 0.2",
2026-12-08) เคยวัด σ_a ∈ {0, 0.05, 0.10, 0.15, 0.2} แล้วที่ ×1 (24 seed, ไม่มี shock ร่วม, ฐานก่อนเปิด
fire sale) แต่ที่ ×1 วัฏจักร GDP ส่วนใหญ่เป็น noise ของจำนวน agent (σ ∝ 1/√N: Plan.md §10.3) การล้มกับ
"GDP ที่เป็น noise" จึงบอกโครงสร้างไม่ได้ สคริปต์นี้วัดซ้ำบนฐานปัจจุบัน (fire sale เปิด) ที่ ×10 ในสามคู่ที่
failure_profile.py ใช้: A ไม่มี shock ร่วม (ฐานจริง), B shock ร่วม 2 ตัว
(`calibrated_aggregate_shock_investment.toml`), C คลื่นภาษี A = 0.02
(B และ C มี cycle ที่มาจาก shock ร่วมจริง)
seed 101–108 ไตรมาส 300–599 (เหมือน failure_profile.py: ที่ σ_a = 0.2 ต้องได้ผลตรงของเดิม ตรวจด้วย
gdp_real ของ seed 101) และ facts 10 ข้อที่ ×1 (seed 1–25) ต่อค่า σ_a เปลี่ยนเฉพาะ
`firms.productivity_dispersion`
ไม่แก้ `calibrated.toml` ไม่ calibrate ส่วนอื่น (shock ของ B/C ถูก calibrate ไว้ที่ σ_a = 0.2: ที่ σ_a อื่น
แอมพลิจูดเปลี่ยนตาม รายงานเป็น σ(GDP)/สหรัฐฯ แต่ไม่ใช้ตัดสิน)

**คำถามและกฎตัดสินที่ลงทะเบียนก่อนรัน (ไม่ปรับหลังเห็นผล)** ช่วง "แย่/ดี" = ไตรมาสที่ cycle GDP
(HP λ = 1600 ของ log GDP จริง) ต่ำสุด/สูงสุด 25% ของแต่ละ seed; ทุกอัตราส่วนเป็นแย่÷ดี ผลรวมข้าม seed;
CI 95% = bootstrap ข้าม seed 2000 ครั้ง (ชุด index เดียวกันทุกค่า σ_a จึงจับคู่ seed ได้)
Q1 ทิศทาง: จำนวนล้มแย่÷ดี ที่ σ_a = 0 เทียบ σ_a = 0.2 (ผลต่างของ log อัตราส่วน, CI จับคู่) ที่คู่ B และ C
   "σ_a ต่ำกว่าล้มตามวัฏจักรมากกว่า" ถ้า CI ล่างของผลต่าง > 0 ทั้ง B และ C; "ไม่ต่าง" ถ้า CI คร่อม 0
   ทั้งสอง; มิฉะนั้น "ไม่ชี้ขาด"
Q2 ระดับ: อัตราล้มต่อ firm-ไตรมาส (คู่ A = ฐานจริง) เทียบพื้นภายใน 0.10% (parameter_scan.py เกณฑ์ข้อ 3
   ไม่ได้มาจากข้อมูล) ข้อมูลจริง UK 0.3–1.2%/ปี (= 0.075–0.30%/ไตรมาส) รายงานเทียบเท่านั้น
   (ตัวส่วนต่าง: Plan.md §10.3)
Q3 loss: loss rate ของสินเชื่อ firm (Σ firm_default_loss ÷ Σ loans) แย่÷ดี และ λ (loss ÷ exposure)
   แย่÷ดี ที่ B, C
Q4 ผลข้างเคียง: facts ที่ ×1 (ผ่านจากค่าเฉลี่ย 25 seed) และอัตราว่างงานเฉลี่ย ผ่านถ้า facts ≥ 8/10
   (เท่าฐานปัจจุบันที่ σ_a = 0.2) และว่างงาน 3.5–8% (เกณฑ์ข้อ 2 ของ parameter_scan.py) และทุก run จบโดย
   SFC ผ่าน
**จุด σ_a "ผ่านทั้งหมด"** = Q4 ผ่าน + ที่ A อัตราล้ม ≥ 0.10% + ที่ B และ C ขอบล่าง CI ของจำนวนล้มแย่÷ดี > 1
และของ loss rate แย่÷ดี > 1 รายงานทุกจุดไม่ว่าผ่านหรือไม่ ไม่เลือก σ_a ให้ ไม่แก้ `calibrated.toml`
รายงานเสริม (ไม่ใช้ตัดสิน): LeadIndex (failure_lag_profile.py) ที่ B, C; σ(GDP)/สหรัฐฯ (0.0101); คู่ A ที่
ไม่มี cycle จาก shock ร่วม (อัตราส่วนที่นั่นคือ noise ร่วมของ agent ไม่ใช่โครงสร้าง จึงไม่ใช้ตัดสิน)
**ส่วนที่เพิ่มหลังเห็นผล (ไม่ใช่เกณฑ์ที่ลงทะเบียนก่อนรัน):** ความไว
β = Cov(cycle log(ล้ม + 0.5), cycle log GDP) ÷ Var(cycle log GDP) เฉลี่ยข้าม seed พร้อม t-CI
เพราะแอมพลิจูดของ GDP ที่คู่ C เปลี่ยนตาม σ_a (σ(GDP)/สหรัฐฯ 1.04 → 1.44) อัตราส่วนแย่÷ดีจึงปนผลของ
ขนาด cycle β ตัดผลนี้ออก (UK ก่อน COVID −4.6 [−6.1, −3.1])
ผล: outputs/sigma_a/result.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fire_sale_check import build
from loss_decomposition import BOOTSTRAP, SEEDS
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
from failure_lag_profile import lead_index_of  # noqa: E402
from stylized_facts import run_facts  # noqa: E402

from abm.config import ModelConfig, load_config  # noqa: E402
from abm.engine.run import EngineError, run_julia_many  # noqa: E402
from abm.observers.moments import hp_filter  # noqa: E402
from abm.observers.stylized import evaluate  # noqa: E402

# facts ที่ ×1 ของสคริปต์นี้วัดบนฐานที่ไม่มี shock (calibrated.toml เปิด shock ตั้งแต่ 2026-12-11)
NO_SHOCK_BASE = "configs/variants/calibrated_no_aggregate_shock.toml"
OUT = Path("outputs/sigma_a")
STORED = Path("outputs/failure_profile")
SIGMAS = (0.0, 0.05, 0.10, 0.15, 0.20)
DESIGNS = ("A", "B", "C")
FROM = 300
FACTS_SEEDS = list(range(1, 26))
FACTS_MIN, U_RANGE, FLOOR = 8, (0.035, 0.08), 0.0010
SIGMA_GDP_US = 0.0101
KEEP = (
    "firm_failures",
    "gdp_real",
    "firm_default_loss",
    "firm_default_exposure",
    "loans",
    "unemployment_rate",
)
SUMS = ("firm_failures", "firm_default_loss", "firm_default_exposure", "loans")


def with_sigma(config: ModelConfig, sigma: float) -> ModelConfig:
    data = config.model_dump()
    data["firms"]["productivity_dispersion"] = sigma
    return ModelConfig.model_validate(data)


def tag(sigma: float) -> str:
    return f"{sigma:.2f}"


def cell_dir(cycle: str, sigma: float) -> Path:
    return OUT / f"{cycle}_{tag(sigma)}"


def collect(jobs: int, force: bool) -> None:
    for cycle in DESIGNS:
        for sigma in SIGMAS:
            directory = cell_dir(cycle, sigma)
            paths = {s: directory / f"macro_{s}.csv" for s in SEEDS}
            if all(p.exists() for p in paths.values()) and not force:
                continue
            directory.mkdir(parents=True, exist_ok=True)
            config = with_sigma(build(cycle, True), sigma)
            print(f"[{cycle} σ_a={tag(sigma)}] รัน {len(SEEDS)} seed ×10 ...", flush=True)
            try:
                runs = run_julia_many(config, SEEDS, jobs)
            except EngineError as error:
                (directory / "error.txt").write_text(str(error))
                print(f"  พัง: {str(error).splitlines()[0]}", flush=True)
                continue
            for seed, run in zip(SEEDS, runs, strict=True):
                run.result.macro.iloc[FROM:][list(KEEP)].to_csv(paths[seed], index_label="t0")
            print("  เสร็จ (SFC ผ่านทุกไตรมาส)", flush=True)


def collect_facts(jobs: int, force: bool) -> None:
    path = OUT / "facts.json"
    done = json.loads(path.read_text()) if path.exists() and not force else {}
    for sigma in SIGMAS:
        if tag(sigma) in done:
            continue
        config = with_sigma(load_config(Path(NO_SHOCK_BASE)), sigma)
        print(f"[facts σ_a={tag(sigma)}] {len(FACTS_SEEDS)} seed ×1 ...", flush=True)
        try:
            per_seed = run_facts(config, FACTS_SEEDS, jobs)
        except EngineError as error:
            done[tag(sigma)] = {"error": str(error).splitlines()[0]}
            continue
        table = evaluate(per_seed)
        done[tag(sigma)] = {
            "passes": int(table["ผ่าน"].sum()),
            "failed": [f"{int(r['#'])} {r['fact']}" for _, r in table.iterrows() if not r["ผ่าน"]],
            "unemployment_mean": float(per_seed["unemployment_mean"].mean()),
            "failure_rate": float(per_seed["firm_failure_rate"].mean()),
        }
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(done, ensure_ascii=False, indent=1))
        print(f"  facts {done[tag(sigma)]['passes']}/10", flush=True)


def load_cell(cycle: str, sigma: float) -> list[pd.DataFrame] | None:
    paths = [cell_dir(cycle, sigma) / f"macro_{s}.csv" for s in SEEDS]
    if not all(p.exists() for p in paths):
        return None
    return [pd.read_csv(p) for p in paths]


def quartile_pair(macro: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cycle = hp_filter(np.log(macro["gdp_real"].to_numpy()))[1]
    n = cycle.size // 4
    order = np.argsort(cycle)
    values = np.array([macro[c].to_numpy(dtype=float) for c in SUMS])
    return values[:, order[:n]].sum(axis=1), values[:, order[-n:]].sum(axis=1)


def factors(w: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """w, b = ผลรวม (ล้ม, loss, exposure, loans) ของช่วงแย่/ดี"""
    return {
        "count": float(w[0] / b[0]),
        "loss_rate": float((w[1] / w[3]) / (b[1] / b[3])),
        "lam": float((w[1] / w[2]) / (b[1] / b[2])),
    }


def analyse_cell(cycle: str, sigma: float, n_firms: int) -> dict | None:
    macros = load_cell(cycle, sigma)
    if macros is None:
        return None
    pairs = [quartile_pair(m) for m in macros]
    worst = np.array([p[0] for p in pairs])
    best = np.array([p[1] for p in pairs])
    point = factors(worst.sum(axis=0), best.sum(axis=0))
    rng = np.random.default_rng(0)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(macros), len(macros))
        for key, value in factors(worst[pick].sum(axis=0), best[pick].sum(axis=0)).items():
            draws[key].append(value)
    lead = []
    for m in macros:
        cf = hp_filter(np.log(m["firm_failures"].to_numpy() + 0.5))[1]
        cg = hp_filter(np.log(m["gdp_real"].to_numpy()))[1]
        lead.append(lead_index_of(cf, cg)["lead_index"])
    sigma_gdp = [hp_filter(np.log(m["gdp_real"].to_numpy()))[1].std(ddof=1) for m in macros]
    return {
        "ratio": point,
        "ci": {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in draws.items()},
        "draws": {k: np.array(v) for k, v in draws.items()},
        "failure_rate": float(
            np.mean([m["firm_failures"].sum() / (len(m) * n_firms) for m in macros])
        ),
        "unemployment": float(np.mean([m["unemployment_rate"].mean() for m in macros])),
        "sigma_gdp": float(np.median(sigma_gdp)),
        "lead_index": float(np.mean(lead)),
        "lead_index_ci_t": [
            float(
                np.mean(lead)
                + s * stats.t.ppf(0.975, len(lead) - 1) * np.std(lead, ddof=1) / np.sqrt(len(lead))
            )
            for s in (-1, 1)
        ],
    }


def post_hoc_beta() -> dict:
    """β ต่อ seed แล้วเฉลี่ย (เพิ่มหลังเห็นผล: ดู docstring)"""
    out: dict = {}
    for cycle in DESIGNS:
        for sigma in SIGMAS:
            macros = load_cell(cycle, sigma)
            if macros is None:
                continue
            betas = []
            for m in macros:
                cf = hp_filter(np.log(m["firm_failures"].to_numpy() + 0.5))[1]
                cg = hp_filter(np.log(m["gdp_real"].to_numpy()))[1]
                betas.append(np.cov(cf, cg)[0, 1] / np.var(cg, ddof=1))
            b = np.array(betas)
            half = stats.t.ppf(0.975, b.size - 1) * b.std(ddof=1) / np.sqrt(b.size)
            out[f"{cycle}_{tag(sigma)}"] = [
                float(b.mean()),
                float(b.mean() - half),
                float(b.mean() + half),
            ]
    return out


def verify() -> None:
    for cycle in DESIGNS:
        new = OUT / f"{cycle}_{tag(0.20)}" / f"macro_{SEEDS[0]}.csv"
        old = STORED / cycle / f"macro_{SEEDS[0]}.csv"
        if not (new.exists() and old.exists()):
            continue
        diff = np.abs(pd.read_csv(new)["gdp_real"] - pd.read_csv(old)["gdp_real"]).max()
        print(f"ตรวจ {cycle} σ_a = 0.20 seed {SEEDS[0]}: gdp_real ต่างจาก failure_profile {diff}")


def paired_gap(a: dict, b: dict, key: str) -> tuple[float, list[float]]:
    """ผลต่างของ log อัตราส่วน (a − b) จับคู่ด้วย index เดียวกัน"""
    d = np.log(a["draws"][key]) - np.log(b["draws"][key])
    point = float(np.log(a["ratio"][key]) - np.log(b["ratio"][key]))
    return point, [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]


def passes_all(cells: dict, facts: dict, sigma: float) -> tuple[bool, dict[str, bool]]:
    t = tag(sigma)
    f = facts.get(t, {})
    parts = {
        "facts": f.get("passes", 0) >= FACTS_MIN,
        "ว่างงาน": U_RANGE[0] <= f.get("unemployment_mean", -1) <= U_RANGE[1],
        "SFC (ทุกเซลล์จบ)": all(cells[(c, t)] is not None for c in DESIGNS),
    }
    if parts["SFC (ทุกเซลล์จบ)"]:
        parts["ล้มที่ A ≥ 0.10%"] = cells[("A", t)]["failure_rate"] >= FLOOR
        for c in ("B", "C"):
            cell = cells[(c, t)]
            parts[f"{c}: ล้มแย่÷ดี CI ล่าง > 1"] = cell["ci"]["count"][0] > 1.0
            parts[f"{c}: loss rate แย่÷ดี CI ล่าง > 1"] = cell["ci"]["loss_rate"][0] > 1.0
    return all(parts.values()), parts


def fmt(cell: dict, key: str) -> str:
    lo, hi = cell["ci"][key]
    return f"{cell['ratio'][key]:.2f} [{lo:.2f}, {hi:.2f}]"


def analyse() -> dict:
    n_firms = 1200
    cells = {(c, tag(s)): analyse_cell(c, s, n_firms) for c in DESIGNS for s in SIGMAS}
    facts_path = OUT / "facts.json"
    facts = json.loads(facts_path.read_text()) if facts_path.exists() else {}
    verify()
    print("\n== facts ×1 (25 seed) ==")
    for s in SIGMAS:
        f = facts.get(tag(s), {})
        print(
            f"σ_a={tag(s)}: facts {f.get('passes', '?')}/10  "
            f"ว่างงาน {100 * f.get('unemployment_mean', float('nan')):.1f}%  "
            f"ล้ม {100 * f.get('failure_rate', float('nan')):.2f}%/firm-ไตรมาส  "
            f"ตก: {f.get('failed', '?')}"
        )
    for c in DESIGNS:
        print(f"\n== คู่ {c} ×10 ({len(SEEDS)} seed) ==")
        print(
            "σ_a    ล้ม/firm-ไตรมาส  ว่างงาน  σ(GDP)/US  ล้มแย่÷ดี [CI]        "
            "loss rate แย่÷ดี [CI]  λ แย่÷ดี [CI]         LeadIndex"
        )
        for s in SIGMAS:
            cell = cells[(c, tag(s))]
            if cell is None:
                print(f"{tag(s)}   ไม่มีผล (ดู error.txt)")
                continue
            print(
                f"{tag(s)}   {100 * cell['failure_rate']:.2f}%            "
                f"{100 * cell['unemployment']:.1f}%   "
                f"{cell['sigma_gdp'] / SIGMA_GDP_US:.2f}       {fmt(cell, 'count'):20s}  "
                f"{fmt(cell, 'loss_rate'):20s}  {fmt(cell, 'lam'):20s}  {cell['lead_index']:+.2f}"
            )
    result: dict = {"facts": facts, "q1": {}, "candidates": {}}
    print("\n== Q1: จำนวนล้มแย่÷ดี ที่ σ_a = 0 เทียบ 0.20 (ผลต่างของ log อัตราส่วน, CI จับคู่) ==")
    verdicts = []
    for c in ("B", "C"):
        a, b = cells[(c, tag(0.0))], cells[(c, tag(0.20))]
        if a is None or b is None:
            continue
        point, ci = paired_gap(a, b, "count")
        verdicts.append("สูงกว่า" if ci[0] > 0 else ("ไม่ต่าง" if ci[0] <= 0 <= ci[1] else "ต่ำกว่า"))
        result["q1"][c] = {"diff_log": point, "ci": ci, "ratio_ratio": float(np.exp(point))}
        print(
            f"{c}: Δlog = {point:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  (เท่ากับ ×{np.exp(point):.2f})"
        )
    if all(v == "สูงกว่า" for v in verdicts) and len(verdicts) == 2:
        q1 = "σ_a ต่ำกว่าล้มตามวัฏจักรมากกว่า"
    elif all(v == "ไม่ต่าง" for v in verdicts) and len(verdicts) == 2:
        q1 = "ไม่ต่าง"
    else:
        q1 = "ไม่ชี้ขาด"
    result["q1_verdict"] = q1
    print("Q1 ตัดสิน:", q1, verdicts)
    print("\n== จุดที่ผ่านทั้งหมด (Q4 + ล้ม ≥ 0.10% ที่ A + CI ล่าง > 1 ที่ B, C ทั้งจำนวนล้มและ loss rate) ==")
    for s in SIGMAS:
        ok, parts = passes_all(cells, facts, s)
        result["candidates"][tag(s)] = {"pass": ok, "parts": parts}
        failed = [k for k, v in parts.items() if not v]
        print(f"σ_a={tag(s)}: {'ผ่าน' if ok else 'ไม่ผ่าน'}" + (f"  (ตก: {failed})" if failed else ""))
    result["cells"] = {
        f"{c}_{t}": {k: v for k, v in cell.items() if k != "draws"}
        for (c, t), cell in cells.items()
        if cell is not None
    }
    result["beta_post_hoc"] = post_hoc_beta()
    print("\n== β ของจำนวนล้มต่อ cycle GDP (เพิ่มหลังเห็นผล; UK ก่อน COVID −4.6 [−6.1, −3.1]) ==")
    for c in DESIGNS:
        row = "  ".join(
            f"σ_a={tag(s)}: {result['beta_post_hoc'][f'{c}_{tag(s)}'][0]:+.1f} "
            f"[{result['beta_post_hoc'][f'{c}_{tag(s)}'][1]:+.1f}, "
            f"{result['beta_post_hoc'][f'{c}_{tag(s)}'][2]:+.1f}]"
            for s in SIGMAS
            if f"{c}_{tag(s)}" in result["beta_post_hoc"]
        )
        print(f"คู่ {c}: {row}")
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        collect_facts(args.jobs, args.force)
        collect(args.jobs, args.force)
    analyse()


if __name__ == "__main__":
    main()
