"""วินิจฉัยว่า firm ล้มเพราะอะไร และสถานะการเงินของ firm ขยับตามวัฏจักรหรือไม่ (งานข้อ 2 ขั้น 1b)

    uv run python analysis/validation/firm_fragility.py --seeds 24 --jobs 6
    uv run python analysis/validation/firm_fragility.py --seeds 24 --reuse   # ใช้ panel ที่เก็บไว้แล้ว

ที่มา: ฐานปัจจุบันมี firm ล้ม ≈ 1.2% ต่อ firm-ไตรมาสแต่ไม่สัมพันธ์กับ GDP เลย (baseline_recheck.py)
ข้อสงสัย (ยังไม่ทดสอบ): ใครล้มถูกกำหนดด้วย noise รายตัวมากกว่าสถานะการเงินที่ตอบสนองต่ออุปสงค์รวม
สคริปต์นี้ **ไม่แก้โมเดล** เก็บ panel ราย firm ก่อน step 13 ด้วย `firm_panel.jl` (digest ตรงกับ run ปกติ)
แล้วตอบ 4 คำถามตามลำดับ ผลเป็นการสำรวจ ไม่ใช่การเลือก parameter

1. firm ล้มแบบไหน (illiquid / insolvent) และ firm อายุน้อยล้มมากกว่าไหม
2. firm ที่ล้มต่างจากที่ไม่ล้มที่ตัวแปรไหน (ก่อนล้ม 1 ไตรมาส: ผลต่างมาตรฐาน)
3. ตัวแปรเหล่านั้นทำนายการล้มได้แค่ไหน (logit รวม: AUC, McFadden R²)
4. ตัวแปรเหล่านั้นขยับตามวัฏจักรของ GDP ไหม และความน่าจะเป็นล้มรวมที่ทำนายได้ขยับตามวัฏจักรไหม
   (ถ้าไม่ขยับ = firm เปราะบางตามสถานะรวมไม่ได้ ล้มจึงไม่สัมพันธ์กับ GDP)
"""

import argparse
import subprocess
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from abm.config import load_config
from abm.engine.bundle import read_bundle
from abm.engine.export import write_job
from abm.observers.moments import hp_filter

ROOT = Path(__file__).resolve().parents[2]
JULIA_PROJECT = ROOT / "src/julia/ABMEngine"
JULIA_SCRIPT = Path(__file__).with_name("firm_panel.jl")
FROM, PERIODS = 300, 600
MIN_AGE = 8  # ตัด firm ที่เพิ่งเข้าแทน (state ยังอยู่ช่วงปรับตัว)
FEATURES = (
    ("cash_cover", "เงินฝาก ÷ ค่าจ้างรวม"),
    ("leverage", "หนี้ ÷ สินทรัพย์"),
    ("profit_margin", "กำไร ÷ ค่าจ้างรวม"),
    ("sales_gap", "ยอดขาย ÷ ยอดขายที่คาด − 1"),
    ("relative_price", "ราคา ÷ ราคาเฉลี่ยของชนิดเดียวกัน"),
    ("log_size", "log จำนวนพนักงาน"),
)


def collect_panels(seeds: int, jobs: int, directory: Path, config_path: Path, reuse: bool) -> None:
    """เขียน job ทุก seed แล้วให้ Julia เก็บ panel (แบ่ง seed ให้ process ละกลุ่มขนานกัน)"""
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    pending = []
    for seed in range(1, seeds + 1):
        out = directory / f"seed{seed}.bundle"
        if reuse and out.exists():
            continue
        job = directory / f"seed{seed}.job"
        write_job(job, config, seed)
        pending.append((job, out))
    chunks = [pending[i::jobs] for i in range(jobs) if pending[i::jobs]]
    processes = []
    for chunk in chunks:
        files = [str(path) for pair in chunk for path in pair]
        command = [
            "julia",
            f"--project={JULIA_PROJECT}",
            str(JULIA_SCRIPT),
            str(FROM),
            str(PERIODS),
        ]
        processes.append(subprocess.Popen(command + files, stdout=subprocess.DEVNULL))
    failed = [p.args for p in processes if p.wait() != 0]
    if failed:
        raise RuntimeError(f"Julia เก็บ panel ไม่สำเร็จ {len(failed)} กลุ่ม")


def load_panels(seeds: int, directory: Path) -> dict[str, np.ndarray]:
    """รวมทุก seed เป็น array (seed, ไตรมาส, firm) ตามชื่อตัวแปร และอนุกรมรวม (seed, ไตรมาส)"""
    per_seed = []
    for seed in range(1, seeds + 1):
        header, arrays = read_bundle(directory / f"seed{seed}.bundle")
        if not header.get("verified") and seed == 1:
            raise RuntimeError("panel แรกไม่ได้ผ่านการตรวจ digest")
        per_seed.append(arrays)
    return {name: np.stack([a[name] for a in per_seed]) for name in per_seed[0]}


def derive(panel: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """ตัวแปรอธิบายของ firm ณ ก่อน step 13 ของแต่ละไตรมาส (NaN = ไม่มีพนักงาน ใช้ตัวหารไม่ได้)"""
    wage_bill = panel["wage_offer"] * panel["n_workers"]
    has_workers = wage_bill > 0
    bill = np.where(has_workers, wage_bill, np.nan)
    assets = panel["deposit"] + panel["inventory_value"] + panel["capital_value"]
    kind = panel["is_capital_firm"][:, None, :].astype(bool)
    kind_mean = {
        True: np.nanmean(np.where(kind, panel["price"], np.nan), axis=2, keepdims=True),
        False: np.nanmean(np.where(~kind, panel["price"], np.nan), axis=2, keepdims=True),
    }
    reference = np.where(kind, kind_mean[True], kind_mean[False])
    expected = np.where(panel["sales_expected"] > 0, panel["sales_expected"], np.nan)
    return {
        "cash_cover": np.arcsinh(panel["deposit"] / bill),
        "leverage": np.where(assets > 0, panel["loans"] / np.where(assets > 0, assets, 1), np.nan),
        "profit_margin": panel["profit"] / bill,
        "sales_gap": panel["sales"] / expected - 1.0,
        "relative_price": panel["price"] / reference,
        "log_size": np.log(np.maximum(panel["n_workers"], 1)),
    }


def firm_age(failing: np.ndarray) -> np.ndarray:
    """อายุของ firm ณ ไตรมาส t (firm ใหม่เข้าแทนหลังล้ม = 1; ก่อนไตรมาสแรกที่เก็บไม่รู้อายุ = 999)"""
    age = np.full(failing.shape, 999.0)
    for t in range(1, failing.shape[1]):
        age[:, t] = np.where(failing[:, t - 1] > 0, 1.0, age[:, t - 1] + 1.0)
    return age


def logit_fit(x: np.ndarray, y: np.ndarray, iterations: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """logit ด้วย Newton–Raphson (ridge เล็กน้อยกันเมทริกซ์เอกพันธ์) คืน (สัมประสิทธิ์, ค่าคลาดเคลื่อนมาตรฐาน)"""
    design = np.column_stack([np.ones(len(y)), x])
    beta = np.zeros(design.shape[1])
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-design @ beta))
        gradient = design.T @ (y - p) - 1e-6 * beta
        hessian = (design * (p * (1 - p))[:, None]).T @ design + 1e-6 * np.eye(len(beta))
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1.0 / (1.0 + np.exp(-design @ beta))
    hessian = (design * (p * (1 - p))[:, None]).T @ design + 1e-6 * np.eye(len(beta))
    return beta, np.sqrt(np.diag(np.linalg.inv(hessian)))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    ranks = rankdata(score)
    positives = y > 0
    n_pos, n_neg = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibrated.toml"))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--dir", type=Path, default=Path("outputs/firm_panel"))
    parser.add_argument("--reuse", action="store_true", help="ข้าม seed ที่มี panel อยู่แล้ว")
    args = parser.parse_args()
    directory = args.dir / args.config.stem
    collect_panels(args.seeds, args.jobs, directory, args.config, args.reuse)
    panel = load_panels(args.seeds, directory)
    failing = panel["failing"]
    is_k = panel["is_capital_firm"][:, None, :].astype(bool) & np.ones(failing.shape, dtype=bool)
    age = firm_age(failing)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        features = derive(panel)
    print(f"config: {args.config}  seeds: {args.seeds}  ไตรมาส {FROM + 1}–{PERIODS}")

    # 1. ชนิดของการล้ม และอายุ
    n_fail = failing.sum()
    only_illiquid = ((panel["illiquid"] > 0) & (panel["insolvent"] == 0)).sum()
    only_insolvent = ((panel["illiquid"] == 0) & (panel["insolvent"] > 0)).sum()
    both = ((panel["illiquid"] > 0) & (panel["insolvent"] > 0)).sum()
    print("\n== 1. ชนิดของการล้ม")
    print(
        f"ล้ม {n_fail:.0f} ครั้ง: illiquid อย่างเดียว {only_illiquid / n_fail:.0%}, "
        f"insolvent อย่างเดียว {only_insolvent / n_fail:.0%}, ทั้งสอง {both / n_fail:.0%}"
    )
    print(
        f"C-firm {failing[~is_k].sum() / n_fail:.0%} (อัตราล้ม C-firm "
        f"{failing[~is_k].mean():.2%}, K-firm {failing[is_k].mean():.2%} ต่อ firm-ไตรมาส)"
    )
    print("อัตราล้มต่อ firm-ไตรมาสตามอายุ (ไตรมาสนับจากเข้าแทน):")
    for lo, hi in ((1, 4), (4, 8), (8, 16), (16, 32), (32, 999)):
        mask = (age >= lo) & (age < hi) & ~is_k
        print(
            f"  อายุ {lo}–{hi - 1 if hi < 999 else '+'}: {failing[mask].mean():.2%} "
            f"(n = {mask.sum()})"
        )

    # 2–3. ตัวแปรที่แยก firm ล้ม/ไม่ล้ม (state ก่อนล้ม 1 ไตรมาส), C-firm อายุ ≥ MIN_AGE
    eligible = (age[:, 1:] >= MIN_AGE) & ~is_k[:, 1:]
    outcome = failing[:, 1:]
    lagged = {name: value[:, :-1] for name, value in features.items()}
    complete = eligible & np.all([np.isfinite(v) for v in lagged.values()], axis=0)
    y = outcome[complete]
    print(
        f"\n== 2. firm ที่ล้มที่ t เทียบ firm ที่ไม่ล้ม (state ที่ t−1; C-firm อายุ ≥ {MIN_AGE}; "
        f"n = {complete.sum()}, ล้ม {int(y.sum())})"
    )
    print("ตัวแปร | มัธยฐาน ล้ม | มัธยฐาน ไม่ล้ม | ผลต่างมาตรฐาน (ล้ม − ไม่ล้ม)")
    columns = []
    for name, label in FEATURES:
        v = lagged[name][complete]
        columns.append(v)
        pooled = np.sqrt((v[y > 0].var() + v[y == 0].var()) / 2)
        diff = (v[y > 0].mean() - v[y == 0].mean()) / pooled
        print(f"{label} | {np.median(v[y > 0]):+.3f} | {np.median(v[y == 0]):+.3f} | {diff:+.2f}")

    x_raw = np.column_stack(columns)
    mean, std = x_raw.mean(0), x_raw.std(0)
    x = (x_raw - mean) / std
    beta, se = logit_fit(x, y)
    p_hat = 1.0 / (1.0 + np.exp(-(np.column_stack([np.ones(len(y)), x]) @ beta)))
    null = y.mean()
    ll = np.sum(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat))
    ll_null = np.sum(y * np.log(null) + (1 - y) * np.log(1 - null))
    print(
        f"\n== 3. logit ของการล้ม (ตัวแปรมาตรฐาน; AUC {auc(p_hat, y):.3f}, "
        f"McFadden R² {1 - ll / ll_null:.3f})"
    )
    for (_, label), b, s in zip(FEATURES, beta[1:], se[1:], strict=True):
        print(f"{label}: {b:+.3f} ± {1.96 * s:.3f}")

    # 2b. event study: firm ที่ล้มเริ่มทรุดตั้งแต่เมื่อไร (เทียบ firm ที่ไม่ล้มอายุ ≥ 20 ไตรมาส)
    horizons = (1, 2, 4, 8, 12, 16)
    old = (age >= 20) & ~is_k
    event_mask = old & (failing > 0)
    event_mask[:, : max(horizons)] = False
    s_idx, t_idx, i_idx = np.nonzero(event_mask)
    survivor_mask = old & (failing == 0)
    survivor_mask[:, : max(horizons)] = False
    print(
        f"\n== 2b. ย้อนก่อนล้ม k ไตรมาส (C-firm อายุ ≥ 20; ล้ม {len(s_idx)} เหตุการณ์) มัธยฐาน: ล้ม / ไม่ล้ม"
    )
    print("k | พนักงาน | กำไร ÷ ค่าจ้างรวม | หนี้ ÷ สินทรัพย์ | เงินฝาก ÷ ค่าจ้างรวม (asinh)")
    for k in horizons:
        row = []
        for source in (
            panel["n_workers"],
            features["profit_margin"],
            features["leverage"],
            features["cash_cover"],
        ):
            before = source[s_idx, t_idx - k, i_idx]
            shifted = np.roll(source, k, axis=1)  # ค่าที่ t − k ของทุก firm ไว้เทียบ survivor
            others = shifted[survivor_mask]
            row.append(f"{np.nanmedian(before):+.2f} / {np.nanmedian(others):+.2f}")
        print(f"t−{k} | " + " | ".join(row))

    # 4. สถานะรวมและความน่าจะเป็นล้มรวมที่ทำนาย ขยับตามวัฏจักรไหม
    prob = np.full(outcome.shape, np.nan)
    z = np.stack(
        [(lagged[n] - m) / s for (n, _), m, s in zip(FEATURES, mean, std, strict=True)], -1
    )
    ok = complete
    prob[ok] = 1.0 / (1.0 + np.exp(-(beta[0] + z[ok] @ beta[1:])))
    cycle = np.array([hp_filter(np.log(g))[1] for g in panel["gdp_real"]])[:, FROM + 1 :]
    n_seeds, n_q = cycle.shape

    def per_quarter(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.array(
            [[np.nanmean(value[s, t][mask[s, t]]) for t in range(n_q)] for s in range(n_seeds)]
        )

    def corr_with_cycle(series: np.ndarray) -> tuple[float, float]:
        values = [np.corrcoef(series[s], cycle[s])[0, 1] for s in range(n_seeds)]
        return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(n_seeds))

    print(
        "\n== 4. สถานะรวมของ C-firm ขยับตามวัฏจักร GDP ไหม "
        "(corr ของค่าเฉลี่ยข้าม firm รายไตรมาส กับ cycle GDP ที่ t: เฉลี่ยข้าม seed ± s.e.)"
    )
    for name, label in FEATURES[:-1]:
        mean_series = per_quarter(lagged[name], eligible & np.isfinite(lagged[name]))
        r, e = corr_with_cycle(mean_series)
        print(f"{label}: {r:+.2f} ± {e:.2f}")
    share_series = np.nanmean(np.where(eligible, outcome, np.nan), axis=2)
    pred_series = np.nanmean(np.where(eligible, prob, np.nan), axis=2)
    r_act, e_act = corr_with_cycle(share_series)
    r_pred, e_pred = corr_with_cycle(pred_series)
    print(f"อัตราล้มจริงรายไตรมาส: {r_act:+.2f} ± {e_act:.2f}")
    print(f"อัตราล้มที่ทำนายจาก state (logit): {r_pred:+.2f} ± {e_pred:.2f}")
    # ความแปรปรวนของจำนวนล้มต่อไตรมาส: จากความน่าจะเป็นที่ทำนาย (cyclical) เทียบกับ noise ทวินามรายตัว
    count = np.where(eligible, outcome, 0).sum(2)
    expected = np.nansum(np.where(eligible, prob, 0.0), axis=2)
    binomial_var = np.nansum(np.where(eligible, prob * (1 - prob), 0.0), axis=2)
    print(f"\nจำนวนล้มต่อไตรมาส: ค่าเฉลี่ย {count.mean():.2f}, ความแปรปรวนจริง {count.var():.2f}")
    print(
        f"  ส่วนที่มาจากการขยับของ Σp (state รวม): {expected.var():.2f}; "
        f"noise ทวินามรายตัว Σp(1−p): {binomial_var.mean():.2f}"
    )
    print(
        f"  corr(จำนวนล้มจริง, Σp) ภายใน seed = "
        f"{np.mean([np.corrcoef(count[s], expected[s])[0, 1] for s in range(n_seeds)]):+.2f}"
    )
    for label, series in (("GDP cycle", cycle),):
        order = np.argsort(series, axis=1)
        low = np.take_along_axis(count, order[:, : n_q // 4], axis=1).mean()
        high = np.take_along_axis(count, order[:, -(n_q // 4) :], axis=1).mean()
        print(f"  จำนวนล้มเมื่อ {label} ต่ำสุด 25%: {low:.2f}; สูงสุด 25%: {high:.2f}")


if __name__ == "__main__":
    main()
