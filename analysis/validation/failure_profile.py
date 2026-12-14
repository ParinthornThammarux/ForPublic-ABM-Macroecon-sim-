"""firm ที่ล้มช่วงแย่ต่างจากช่วงดีอย่างไร (ต้นเหตุที่หนี้ต่อรายแย่÷ดี < 1: Plan.md §5.15.1 ท้ายหัวข้อ)

    uv run python analysis/validation/failure_profile.py --jobs 8
    uv run python analysis/validation/failure_profile.py --analyse-only      # ใช้ไฟล์ที่ถ่ายไว้แล้ว

ที่มา: loss = n × e × λ (loss_decomposition.py) ที่ ×10 จำนวนล้มช่วงแย่÷ดี = 1.2–1.3 (ใกล้ UK 1.14)
แต่หนี้ต่อราย e แย่÷ดี = 0.86–0.87 หักล้างจน loss ไม่ตามวัฏจักร (ทดสอบแก้ที่ราคาขายทุนแล้วไม่ได้ผล)
สคริปต์นี้ถ่ายสถานะของ firm ที่ล้มก่อน step 13 ด้วย `failure_profile.jl` (ไม่แก้ engine; ผลของ run เท่าเดิมทุกบิต)
แล้วแยกว่า e ที่ต่ำลงมาจากอะไร ไม่แก้โมเดลและไม่ calibrate ใช้ฐาน calibrated.toml (เปิด fire sale, κ = 0)
×10 seed 101–108 ไตรมาส 300–600 สามคู่ A (ไม่มี shock ร่วม), B (shock ร่วม 2 ตัว), C (คลื่นภาษี A = 0.02)
ช่วง "แย่/ดี" = ไตรมาสที่ cycle GDP (HP λ = 1600 ของ log GDP จริง) ต่ำสุด/สูงสุด 25% ของแต่ละ seed

**คำถามและกฎตัดสินที่ลงทะเบียนก่อนรัน (ไม่ปรับหลังเห็นผล)** ทุกอัตราส่วนเป็นแย่÷ดี พร้อม CI 95% (bootstrap ข้าม seed)
Q1 ส่วนขยาย/ส่วนเข้ม: e = p × d โดย p = สัดส่วนของ firm ที่ล้มที่มีหนี้ > 0, d = หนี้เฉลี่ยของรายที่มีหนี้
   ถ้า log(p แย่÷ดี) ≥ 60% ของ log(e แย่÷ดี) และ CI ไม่คร่อม 1 → "ส่วนขยาย" (firm ไม่มีหนี้ล้มมากขึ้นช่วงแย่);
   ถ้า log(d แย่÷ดี) เป็นส่วนใหญ่ในลักษณะเดียวกัน → "ส่วนเข้ม" (รายที่มีหนี้เป็นหนี้น้อยลง); มิฉะนั้น "ผสม"
Q2 สาเหตุของการล้ม: แต่ละ firm ที่ล้มมีธง illiquid (จ่ายดอกเบี้ย/ภาษีไม่ครบ) และ/หรือ insolvent (NW < 0)
   แยก e แย่÷ดี = (ผลของสัดส่วนสาเหตุ) × (ผลภายในสาเหตุเดียวกัน) ด้วยน้ำหนักสัดส่วนสาเหตุของช่วงดีเป็นฐาน
   ตัดสิน "สัดส่วนสาเหตุ" หรือ "ภายในสาเหตุ" ด้วยกฎ 60% เดียวกับ Q1
Q3 ความเสี่ยงต่อราย: P(ล้ม | C-firm มีหนี้) และ P(ล้ม | C-firm ไม่มีหนี้) ต่อ firm-ไตรมาส แย่÷ดี
   ถ้าอัตราส่วนของกลุ่มไม่มีหนี้ > กลุ่มมีหนี้ และ CI ล่างของกลุ่มไม่มีหนี้ > 1 → ส่วนที่ล้มเพิ่มช่วงแย่มาจากกลุ่มไม่มีหนี้
รายงานเสริม (ไม่ใช้ตัดสิน): หนี้ของรายที่ล้ม ÷ หนี้เฉลี่ยของ C-firm ในไตรมาสนั้น, leverage, อายุ, PD, utilization
ตรวจความถูกต้อง: `--verify` เทียบ GDP/จำนวนล้มของ seed 101 กับ run ปกติ (ต้องตรงทุกบิต)
ผล: outputs/failure_profile/result.json

**ส่วนที่เพิ่มหลังเห็นผล Q1–Q3 (ไม่ใช่เกณฑ์ที่ลงทะเบียนก่อนรัน)** `--loss-rate`: Q1–Q3 พบว่าหนี้ของรายที่ล้ม ÷ หนี้เฉลี่ยของ
C-firm ในไตรมาสนั้น ≈ 0.96–0.98 (ไม่ต่างจากปกติ) และหนี้เฉลี่ยต่อ C-firm แย่÷ดี = 0.90–0.91 (สินเชื่อตามวัฏจักร)
จึงสงสัยว่า e แย่÷ดี < 1 เป็นผลของการวัด loss เป็นระดับ (ตัวเงิน) ขณะที่ข้อมูลจริง (NPL) วัดเป็นสัดส่วนต่อสินเชื่อรวม
ส่วนนี้วัด loss rate = loss ÷ สินเชื่อรวมของ firm (ตัวเปรียบเทียบตรงกับ NPL ÷ สินเชื่อ) และความไว β
(นิยามเดียวกับ real_failure_cycle.py: Cov(cycle log ตัวแปร, cycle log GDP) ÷ Var(cycle log GDP))
ของจำนวนล้ม, loss rate และ loss ระดับ เทียบกัน โดยตัดสินด้วย "ขอบล่าง CI ของ loss rate แย่÷ดี > 1" ทั้งคู่ B และ C
**ชั้นที่สอง (เพิ่มหลังเห็นผลชั้นแรก):** ตารางเดิมใน Plan.md ใช้ loan_loss_rate ของ bank ทั้งก้อน (รวมสินเชื่อครัวเรือน)
จึงวัด loss rate ของสินเชื่อครัวเรือนและรวม แยกจาก firm ด้วย (เกณฑ์เดียวกัน: ขอบล่าง CI > 1 ทั้งคู่ B และ C)
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fire_sale_check import build
from loss_decomposition import BOOTSTRAP, SEEDS

from abm.engine.export import write_job
from abm.engine.run import engine_project, find_julia, run_julia, run_julia_many
from abm.observers.moments import hp_filter

OUT = Path("outputs/failure_profile")
FROM = 300
SCRIPT = Path(__file__).with_name("failure_profile.jl")
PAIRS = ("A", "B", "C")
CAUSES = ("illiquid_only", "insolvent_only", "both")
SHARE_RULE = 0.6


def run_seed(cycle: str, seed: int, force: bool) -> None:
    directory = OUT / cycle
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / f"periods_{seed}.csv").exists() and not force:
        return
    job = directory / f"seed{seed}.job"
    write_job(job, build(cycle, True), seed)
    command = [find_julia(), f"--project={engine_project()}", str(SCRIPT), str(job), str(directory)]
    subprocess.run([*command, str(FROM)], check=True, capture_output=True, text=True)


def collect(jobs: int, force: bool) -> None:
    tasks = [(cycle, seed) for cycle in PAIRS for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in [pool.submit(run_seed, c, s, force) for c, s in tasks]:
            future.result()


def verify() -> None:
    for cycle in ("B", "C"):
        macro = run_julia(build(cycle, True), SEEDS[0]).macro.iloc[FROM:]
        periods = pd.read_csv(OUT / cycle / f"periods_{SEEDS[0]}.csv")
        gdp = np.abs(periods["gdp_real"].to_numpy() - macro["gdp_real"].to_numpy()).max()
        failures = periods["fail_c"] + periods["fail_k"]
        same = bool((failures.to_numpy() == macro["firm_failures"].to_numpy()).all())
        print(f"ตรวจ {cycle} seed {SEEDS[0]}: GDP ต่างสูงสุด {gdp} | จำนวนล้มรายไตรมาสตรง {same}")


def quarter_labels(periods: pd.DataFrame) -> pd.Series:
    """'bad' / 'good' / 'mid' ของแต่ละไตรมาส (วิธีเดียวกับ loss_decomposition.quartile_sums)"""
    cycle = hp_filter(np.log(periods["gdp_real"].to_numpy()))[1]
    n = cycle.size // 4
    order = np.argsort(cycle)
    label = np.full(cycle.size, "mid", dtype=object)
    label[order[:n]] = "bad"
    label[order[-n:]] = "good"
    return pd.Series(label, index=periods["t"].to_numpy())


def seed_sums(failures: pd.DataFrame, periods: pd.DataFrame, label: str) -> dict[str, float]:
    """ผลรวมของตัวแปรต่อ seed ในกลุ่มไตรมาส `label`: ทุกสถิติที่ใช้เป็นอัตราส่วนของผลรวมเหล่านี้"""
    marks = quarter_labels(periods)
    quarters = marks.index[marks == label]
    fl = failures[failures["t"].isin(quarters)]
    pe = periods[periods["t"].isin(quarters)]
    mean_debt = (pe["debt_c"] / pe["n_c"]).set_axis(pe["t"].to_numpy())
    fl_c = fl[fl["capital_firm"] == 0]
    indebted = fl["loans"] > 0
    assets = fl["deposit"].abs() + fl["inventory"] + fl["capital"]
    leverage = (fl["loans"] / assets.where(assets > 0)).fillna(0.0)
    relative = fl_c["loans"].to_numpy() / mean_debt.loc[fl_c["t"]].to_numpy()
    out = {
        "n": float(len(fl)),
        "loans": float(fl["loans"].sum()),
        "n_indebted": float(indebted.sum()),
        "loans_indebted": float(fl.loc[indebted, "loans"].sum()),
        "n_c": float(len(fl_c)),
        "loans_c": float(fl_c["loans"].sum()),
        "relative_debt": float(relative.sum()),
        "leverage": float(leverage.sum()),
        "age": float(fl["age"].sum()),
        "pd": float(fl["default_probability"].sum()),
        "utilization": float(fl["utilization"].sum()),
        "n_c_firms_debt": float(pe["n_c_debt"].sum()),
        "n_c_firms_nodebt": float((pe["n_c"] - pe["n_c_debt"]).sum()),
        "fail_c_debt": float(pe["fail_c_debt"].sum()),
        "fail_c_nodebt": float((pe["fail_c"] - pe["fail_c_debt"]).sum()),
    }
    both = fl["illiquid"].astype(bool) & fl["insolvent"].astype(bool)
    masks = {
        "illiquid_only": fl["illiquid"].astype(bool) & ~fl["insolvent"].astype(bool),
        "insolvent_only": fl["insolvent"].astype(bool) & ~fl["illiquid"].astype(bool),
        "both": both,
    }
    for cause, mask in masks.items():
        out[f"n_{cause}"] = float(mask.sum())
        out[f"loans_{cause}"] = float(fl.loc[mask, "loans"].sum())
    return out


def ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def stats(bad: dict[str, float], good: dict[str, float]) -> dict[str, float]:
    """สถิติแย่÷ดี จากผลรวมของสองกลุ่ม (ผลรวมข้าม seed ที่เลือก)"""
    e_bad, e_good = ratio(bad["loans"], bad["n"]), ratio(good["loans"], good["n"])
    p_bad, p_good = ratio(bad["n_indebted"], bad["n"]), ratio(good["n_indebted"], good["n"])
    d_bad = ratio(bad["loans_indebted"], bad["n_indebted"])
    d_good = ratio(good["loans_indebted"], good["n_indebted"])
    weight_bad = {c: ratio(bad[f"n_{c}"], bad["n"]) for c in CAUSES}
    weight_good = {c: ratio(good[f"n_{c}"], good["n"]) for c in CAUSES}
    e_cause_bad = {c: ratio(bad[f"loans_{c}"], bad[f"n_{c}"]) for c in CAUSES}
    e_cause_good = {c: ratio(good[f"loans_{c}"], good[f"n_{c}"]) for c in CAUSES}
    present = [c for c in CAUSES if bad[f"n_{c}"] > 0 and good[f"n_{c}"] > 0]
    mix = sum(weight_bad[c] * e_cause_bad[c] for c in present) / sum(
        weight_good[c] * e_cause_bad[c] for c in present
    )
    within = sum(weight_good[c] * e_cause_bad[c] for c in present) / sum(
        weight_good[c] * e_cause_good[c] for c in present
    )
    haz = {
        "debt": ratio(
            ratio(bad["fail_c_debt"], bad["n_c_firms_debt"]),
            ratio(good["fail_c_debt"], good["n_c_firms_debt"]),
        ),
        "nodebt": ratio(
            ratio(bad["fail_c_nodebt"], bad["n_c_firms_nodebt"]),
            ratio(good["fail_c_nodebt"], good["n_c_firms_nodebt"]),
        ),
    }
    out = {
        "n": ratio(bad["n"], good["n"]),
        "e": ratio(e_bad, e_good),
        "p": ratio(p_bad, p_good),
        "d": ratio(d_bad, d_good),
        "mix": mix,
        "within": within,
        "hazard_debt": haz["debt"],
        "hazard_nodebt": haz["nodebt"],
        "relative_debt": ratio(
            ratio(bad["relative_debt"], bad["n_c"]), ratio(good["relative_debt"], good["n_c"])
        ),
        "leverage": ratio(ratio(bad["leverage"], bad["n"]), ratio(good["leverage"], good["n"])),
        "age": ratio(ratio(bad["age"], bad["n"]), ratio(good["age"], good["n"])),
        "pd": ratio(ratio(bad["pd"], bad["n"]), ratio(good["pd"], good["n"])),
        "utilization": ratio(
            ratio(bad["utilization"], bad["n"]), ratio(good["utilization"], good["n"])
        ),
        "e_c_only": ratio(ratio(bad["loans_c"], bad["n_c"]), ratio(good["loans_c"], good["n_c"])),
    }
    for c in CAUSES:
        out[f"share_bad_{c}"] = weight_bad[c]
        out[f"share_good_{c}"] = weight_good[c]
        out[f"n_{c}"] = ratio(bad[f"n_{c}"], good[f"n_{c}"])
        out[f"e_{c}"] = ratio(e_cause_bad[c], e_cause_good[c])
    return out


def load(cycle: str) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    data = []
    for seed in SEEDS:
        failures = pd.read_csv(OUT / cycle / f"failures_{seed}.csv")
        periods = pd.read_csv(OUT / cycle / f"periods_{seed}.csv")
        data.append((failures, periods))
    return data


def analyse(cycle: str) -> dict:
    data = load(cycle)
    bad = [seed_sums(f, p, "bad") for f, p in data]
    good = [seed_sums(f, p, "good") for f, p in data]

    def total(rows: list[dict[str, float]], pick: np.ndarray) -> dict[str, float]:
        return {k: float(sum(rows[i][k] for i in pick)) for k in rows[0]}

    everyone = np.arange(len(data))
    point = stats(total(bad, everyone), total(good, everyone))
    rng = np.random.default_rng(0)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(data), len(data))
        sample = stats(total(bad, pick), total(good, pick))
        for key, value in sample.items():
            draws[key].append(value)
    ci = {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in draws.items()}
    return {"point": point, "ci": ci, "bad": total(bad, everyone), "good": total(good, everyone)}


def decide(result: dict, first: str, second: str, names: tuple[str, str]) -> str:
    """กฎ 60% ของ Q1/Q2: ส่วนที่เป็นส่วนใหญ่ของ log(e แย่÷ดี) และ CI ไม่คร่อม 1"""
    point, ci = result["point"], result["ci"]
    total = np.log(point["e"])
    if total >= 0:
        return "e แย่÷ดี ≥ 1: ไม่มีอะไรต้องอธิบาย"
    for key, name in ((first, names[0]), (second, names[1])):
        share = np.log(point[key]) / total
        if share >= SHARE_RULE and not (ci[key][0] <= 1.0 <= ci[key][1]):
            return f"{name} ({share:.0%} ของ log e)"
    return "ผสม"


def show(cycle: str, result: dict) -> None:
    p, ci = result["point"], result["ci"]

    def line(label: str, key: str) -> None:
        print(f"  {label:44s} แย่÷ดี = {p[key]:.2f} [{ci[key][0]:.2f}, {ci[key][1]:.2f}]")

    print(f"\n######## คู่ {cycle} ########")
    line("จำนวนล้ม n", "n")
    line("หนี้ต่อราย e (ทุกชนิด)", "e")
    line("  e เฉพาะ C-firm", "e_c_only")
    line("  p = สัดส่วนที่ล้มและมีหนี้", "p")
    line("  d = หนี้เฉลี่ยของรายที่มีหนี้", "d")
    print(f"  Q1 ส่วนขยาย/ส่วนเข้ม: {decide(result, 'p', 'd', ('ส่วนขยาย', 'ส่วนเข้ม'))}")
    line("  ผลของสัดส่วนสาเหตุ (mix)", "mix")
    line("  ผลภายในสาเหตุเดียวกัน (within)", "within")
    verdict_q2 = decide(result, "mix", "within", ("สัดส่วนสาเหตุ", "ภายในสาเหตุ"))
    print(f"  Q2 สัดส่วนสาเหตุ/ภายในสาเหตุ: {verdict_q2}")
    for c in CAUSES:
        print(
            f"    {c:15s} สัดส่วนของที่ล้ม แย่ {p[f'share_bad_{c}']:.2f} ดี {p[f'share_good_{c}']:.2f}"
            f" | จำนวนแย่÷ดี {p[f'n_{c}']:.2f} | e แย่÷ดี {p[f'e_{c}']:.2f}"
        )
    line("Q3 P(ล้ม | C-firm มีหนี้)", "hazard_debt")
    line("Q3 P(ล้ม | C-firm ไม่มีหนี้)", "hazard_nodebt")
    nodebt = ci["hazard_nodebt"][0] > 1.0 and p["hazard_nodebt"] > p["hazard_debt"]
    print(f"  Q3 ส่วนที่ล้มเพิ่มช่วงแย่มาจากกลุ่มไม่มีหนี้: {nodebt}")
    print("  รายงานเสริม:")
    line("หนี้ของรายที่ล้ม ÷ หนี้เฉลี่ย C-firm", "relative_debt")
    line("leverage = หนี้ ÷ สินทรัพย์", "leverage")
    line("อายุ", "age")
    line("PD ที่ bank ประเมิน", "pd")
    line("capacity utilization", "utilization")


LOSS_COLUMNS = (
    "firm_default_loss",
    "firm_default_exposure",
    "firm_failures",
    "gdp_real",
    "household_default_loss",
    "household_loans",
    "loans",
    "loan_loss_rate",
)


def collect_macros(jobs: int, force: bool) -> None:
    """macro ของ run เดิม (ผลเท่ากับที่ failure_profile.jl ถ่าย: ตรวจแล้วตรงทุกบิต) เก็บเฉพาะคอลัมน์ที่ใช้"""
    for cycle in PAIRS:
        paths = {seed: OUT / cycle / f"macro_{seed}.csv" for seed in SEEDS}
        todo = [seed for seed in SEEDS if force or not paths[seed].exists()]
        if not todo:
            continue
        runs = run_julia_many(build(cycle, True), todo, jobs)
        for seed, run in zip(todo, runs, strict=True):
            run.result.macro.iloc[FROM:][list(LOSS_COLUMNS)].to_csv(paths[seed], index_label="t0")


def loss_seed_sums(cycle: str, seed: int, label: str) -> dict[str, float]:
    macro = pd.read_csv(OUT / cycle / f"macro_{seed}.csv")
    periods = pd.read_csv(OUT / cycle / f"periods_{seed}.csv")
    keep = (quarter_labels(periods) == label).to_numpy()
    loans = (periods["debt_c"] + periods["debt_k"]).to_numpy()
    firms = (periods["n_c"] + periods["n_k"]).to_numpy()
    return {
        "loss": float(macro["firm_default_loss"].to_numpy()[keep].sum()),
        "exposure": float(macro["firm_default_exposure"].to_numpy()[keep].sum()),
        "fail": float(macro["firm_failures"].to_numpy()[keep].sum()),
        "loans": float(loans[keep].sum()),
        "firms": float(firms[keep].sum()),
    }


def loss_stats(bad: dict[str, float], good: dict[str, float]) -> dict[str, float]:
    def rate(d: dict[str, float], num: str, den: str) -> float:
        return ratio(d[num], d[den])

    out = {
        "loss_level": ratio(bad["loss"], good["loss"]),
        "loss_rate": ratio(rate(bad, "loss", "loans"), rate(good, "loss", "loans")),
        "exposure_rate": ratio(rate(bad, "exposure", "loans"), rate(good, "exposure", "loans")),
        "failure_rate": ratio(rate(bad, "fail", "firms"), rate(good, "fail", "firms")),
        "lambda": ratio(rate(bad, "loss", "exposure"), rate(good, "loss", "exposure")),
        "mean_loss_rate": ratio(good["loss"] + bad["loss"], good["loans"] + bad["loans"]),
    }
    return out


def elasticities(cycle: str, seed: int) -> dict[str, float]:
    """β = Cov(cycle log x, cycle log GDP) ÷ Var(cycle log GDP) ของจำนวนล้ม, loss rate, loss ระดับ"""
    macro = pd.read_csv(OUT / cycle / f"macro_{seed}.csv")
    periods = pd.read_csv(OUT / cycle / f"periods_{seed}.csv")
    loans = (periods["debt_c"] + periods["debt_k"]).to_numpy()
    cg = hp_filter(np.log(macro["gdp_real"].to_numpy()))[1]
    series = {
        "failures": macro["firm_failures"].to_numpy(dtype=float),
        "loss_rate": macro["firm_default_loss"].to_numpy() / loans,
        "loss_level": macro["firm_default_loss"].to_numpy(),
    }
    out = {}
    for name, values in series.items():
        if (values <= 0).any():
            out[name] = float("nan")
            continue
        cf = hp_filter(np.log(values))[1]
        out[name] = float(np.cov(cf, cg)[0, 1] / np.var(cg, ddof=1))
    return out


def bank_loss_sums(cycle: str, seed: int, label: str) -> dict[str, float]:
    """ผลรวมในกลุ่มไตรมาสของ loss ทั้ง bank แยก firm/ครัวเรือน และสินเชื่อ (สต็อกปลายไตรมาสของ engine)"""
    macro = pd.read_csv(OUT / cycle / f"macro_{seed}.csv")
    periods = pd.read_csv(OUT / cycle / f"periods_{seed}.csv")
    keep = (quarter_labels(periods) == label).to_numpy()
    out = {"n": float(keep.sum())}
    for name in (
        "firm_default_loss",
        "household_default_loss",
        "loans",
        "household_loans",
        "loan_loss_rate",
    ):
        out[name] = float(macro[name].to_numpy()[keep].sum())
    return out


def bank_loss_stats(bad: dict[str, float], good: dict[str, float]) -> dict[str, float]:
    def total_rate(d: dict[str, float]) -> float:
        return (d["firm_default_loss"] + d["household_default_loss"]) / (
            d["loans"] + d["household_loans"]
        )

    return {
        "engine_loan_loss_rate": ratio(
            ratio(bad["loan_loss_rate"], bad["n"]), ratio(good["loan_loss_rate"], good["n"])
        ),
        "total_loss_rate": ratio(total_rate(bad), total_rate(good)),
        "firm_loss_rate": ratio(
            ratio(bad["firm_default_loss"], bad["loans"]),
            ratio(good["firm_default_loss"], good["loans"]),
        ),
        "household_loss_rate": ratio(
            ratio(bad["household_default_loss"], bad["household_loans"]),
            ratio(good["household_default_loss"], good["household_loans"]),
        ),
        "household_share_bad": ratio(
            bad["household_default_loss"], bad["firm_default_loss"] + bad["household_default_loss"]
        ),
        "household_share_good": ratio(
            good["household_default_loss"],
            good["firm_default_loss"] + good["household_default_loss"],
        ),
    }


def analyse_bank_loss(cycle: str) -> dict:
    bad = [bank_loss_sums(cycle, s, "bad") for s in SEEDS]
    good = [bank_loss_sums(cycle, s, "good") for s in SEEDS]

    def total(rows: list[dict[str, float]], pick: np.ndarray) -> dict[str, float]:
        return {k: float(sum(rows[i][k] for i in pick)) for k in rows[0]}

    everyone = np.arange(len(SEEDS))
    point = bank_loss_stats(total(bad, everyone), total(good, everyone))
    rng = np.random.default_rng(0)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(SEEDS), len(SEEDS))
        for key, value in bank_loss_stats(total(bad, pick), total(good, pick)).items():
            draws[key].append(value)
    ci = {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in draws.items()}
    return {"point": point, "ci": ci}


def show_bank_loss(cycle: str, result: dict) -> None:
    p, ci = result["point"], result["ci"]
    print(f"\n######## loss ทั้ง bank คู่ {cycle} ########")
    for key, label in (
        ("firm_loss_rate", "loss rate สินเชื่อ firm (loss ÷ สินเชื่อ firm)"),
        ("household_loss_rate", "loss rate สินเชื่อครัวเรือน"),
        ("total_loss_rate", "loss rate รวม (firm + ครัวเรือน)"),
        ("engine_loan_loss_rate", "loan_loss_rate ของ engine (เฉลี่ยรายไตรมาส)"),
    ):
        print(f"  {label:46s} แย่÷ดี = {p[key]:.2f} [{ci[key][0]:.2f}, {ci[key][1]:.2f}]")
    print(
        f"  สัดส่วนของ loss ที่มาจากครัวเรือน: ช่วงแย่ {p['household_share_bad']:.0%} "
        f"ช่วงดี {p['household_share_good']:.0%}"
    )


def analyse_loss_rate(cycle: str) -> dict:
    bad = [loss_seed_sums(cycle, s, "bad") for s in SEEDS]
    good = [loss_seed_sums(cycle, s, "good") for s in SEEDS]

    def total(rows: list[dict[str, float]], pick: np.ndarray) -> dict[str, float]:
        return {k: float(sum(rows[i][k] for i in pick)) for k in rows[0]}

    everyone = np.arange(len(SEEDS))
    point = loss_stats(total(bad, everyone), total(good, everyone))
    rng = np.random.default_rng(0)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(SEEDS), len(SEEDS))
        for key, value in loss_stats(total(bad, pick), total(good, pick)).items():
            draws[key].append(value)
    ci = {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in draws.items()}
    betas = pd.DataFrame([elasticities(cycle, s) for s in SEEDS])
    beta = {}
    for name in betas.columns:
        values = betas[name].dropna().to_numpy()
        boot = (
            [rng.choice(values, values.size).mean() for _ in range(BOOTSTRAP)]
            if values.size
            else []
        )
        beta[name] = {
            "mean": float(values.mean()) if values.size else float("nan"),
            "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])]
            if boot
            else [float("nan")] * 2,
            "n_seeds": int(values.size),
        }
    return {"point": point, "ci": ci, "beta": beta}


def show_loss_rate(cycle: str, result: dict) -> None:
    p, ci = result["point"], result["ci"]
    print(f"\n######## loss rate คู่ {cycle} (loss ÷ สินเชื่อรวมของ firm) ########")
    for key, label in (
        ("failure_rate", "อัตราล้ม (จำนวนล้ม ÷ จำนวน firm)"),
        ("exposure_rate", "สัดส่วนหนี้ของรายที่ล้ม ÷ สินเชื่อรวม"),
        ("lambda", "สัดส่วนที่เก็บคืนไม่ได้ λ"),
        ("loss_rate", "loss rate = loss ÷ สินเชื่อรวม"),
        ("loss_level", "loss ระดับ (วิธีเดิมของ loss_decomposition)"),
    ):
        print(f"  {label:46s} แย่÷ดี = {p[key]:.2f} [{ci[key][0]:.2f}, {ci[key][1]:.2f}]")
    print(f"  loss rate เฉลี่ย {p['mean_loss_rate']:.3%} ต่อไตรมาส")
    for key, label in (
        ("failures", "จำนวนล้ม"),
        ("loss_rate", "loss rate"),
        ("loss_level", "loss ระดับ"),
    ):
        b = result["beta"][key]
        print(
            f"  β ของ{label:12s} ต่อ cycle GDP +1% = {b['mean']:+.2f} "
            f"[{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}] ({b['n_seeds']} seed)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--loss-rate", action="store_true")
    args = parser.parse_args()
    if not args.analyse_only:
        collect(args.jobs, args.force)
    if args.verify:
        verify()
    results = {}
    for cycle in PAIRS:
        results[cycle] = analyse(cycle)
        show(cycle, results[cycle])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
    )
    if args.loss_rate:
        collect_macros(args.jobs, args.force)
        rates = {}
        for cycle in PAIRS:
            rates[cycle] = analyse_loss_rate(cycle)
            show_loss_rate(cycle, rates[cycle])
        (OUT / "result_loss_rate.json").write_text(
            json.dumps(rates, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
        )
        banks = {}
        for cycle in PAIRS:
            banks[cycle] = analyse_bank_loss(cycle)
            show_bank_loss(cycle, banks[cycle])
        (OUT / "result_bank_loss.json").write_text(
            json.dumps(banks, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
