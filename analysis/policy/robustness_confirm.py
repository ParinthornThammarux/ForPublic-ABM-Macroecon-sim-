"""ยืนยัน variant ที่กลับทิศในรัน robustness เดิมด้วย seed ชุดใหม่ที่มากขึ้น (Plan.md §7.7)

    uv run python analysis/policy/robustness_confirm.py make configs/robustness/policy.toml \
        outputs/robustness-policy configs/robustness/confirm.toml --seeds 100 --seed-start 101
    uv run abm robustness configs/robustness/confirm.toml -o outputs/robustness-confirm
    uv run python analysis/policy/robustness_confirm.py report \
        outputs/robustness-policy outputs/robustness-confirm

`make` สร้าง spec ที่รันเฉพาะ variant ที่กลับทิศอย่างมีนัยสำคัญใน metric ที่ไม่ใช่ "เชื่อถือไม่ได้" (+ กรณีฐาน) ด้วย seed
ชุดใหม่ (ไม่ใช้ seed เดิมซ้ำ: variant ถูกเลือกเพราะกลับทิศใน seed ชุดนั้น จึงมีแนวโน้มเกินจริง/regression to the mean)
`report` เทียบผลเดิมกับผลยืนยัน
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from abm.experiments.robustness import confirm_reversals, summarize
from abm.reporting.reliability import Level, metric_reliability


def flagged_variants(summary: pd.DataFrame) -> dict[str, list[str]]:
    """variant ต่อ scenario ที่กลับทิศอย่างมีนัยสำคัญใน metric ที่ไม่ใช่ 'เชื่อถือไม่ได้'"""
    result: dict[str, list[str]] = {}
    flagged = summary[summary["reversed"] > 0]
    for scenario, group in flagged.groupby("scenario"):
        names: set[str] = set()
        for _, row in group.iterrows():
            if metric_reliability(str(row["metric"])).level is not Level.UNRELIABLE:
                names |= set(str(row["reversed_by"]).split(", "))
        if names:
            result[str(scenario)] = sorted(names)
    return result


def make_spec(source: Path, summary: pd.DataFrame, seeds: int, seed_start: int) -> str:
    text = source.read_text()
    text = re.sub(r"^n_seeds = .*$", f"n_seeds = {seeds}", text, flags=re.M)
    text = re.sub(r"^seed_start = .*$", f"seed_start = {seed_start}", text, flags=re.M)
    text = re.sub(r"^name = .*$", 'name = "confirm"', text, count=1, flags=re.M)
    lines = ["[select]"]
    for scenario, names in flagged_variants(summary).items():
        lines.append(f"{scenario} = [" + ", ".join(f'"{n}"' for n in names) + "]")
    head, sep, tail = text.partition("[[variants]]")
    return head.rstrip() + "\n\n" + "\n".join(lines) + "\n\n" + sep + tail


def render(confirmation: pd.DataFrame, n_old: int, n_new: int) -> str:
    out = [
        f"# ยืนยัน variant ที่กลับทิศ ({n_old} seed เดิม → {n_new} seed ใหม่)",
        "",
        "| scenario | variant | metric | ช่วง | ฐานเดิม | variant เดิม | ฐานใหม่ "
        "| variant ใหม่ [CI] | สถานะใหม่ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in confirmation.iterrows():
        if r["new_status"] == "not_rerun":
            out.append(
                f"| {r['scenario']} | {r['variant']} | {r['metric']} | {r['window']} | "
                f"{r['old_base']:+.4f} | {r['old_mean']:+.4f} | - | - | ไม่ได้รันซ้ำ |"
            )
            continue
        out.append(
            f"| {r['scenario']} | {r['variant']} | {r['metric']} | {r['window']} | "
            f"{r['old_base']:+.4f} | {r['old_mean']:+.4f} | {r['new_base']:+.4f} | "
            f"{r['new_mean']:+.4f} [{r['new_lower']:+.4f}, {r['new_upper']:+.4f}] | "
            f"{r['new_status']} |"
        )
    counts = confirmation["new_status"].value_counts().to_dict()
    out += ["", "สรุปสถานะใหม่: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make", help="สร้าง spec ยืนยัน")
    make.add_argument("spec", type=Path)
    make.add_argument("original", type=Path, help="โฟลเดอร์ผลของรันเดิม (ต้องมี variants.csv)")
    make.add_argument("output", type=Path)
    make.add_argument("--seeds", type=int, default=100)
    make.add_argument("--seed-start", type=int, default=101)
    rep = sub.add_parser("report", help="เทียบผลเดิมกับผลยืนยัน")
    rep.add_argument("original", type=Path)
    rep.add_argument("confirmation", type=Path)
    rep.add_argument("--old-seeds", type=int, default=20)
    rep.add_argument("--new-seeds", type=int, default=100)
    args = parser.parse_args()

    if args.command == "make":
        original = pd.read_csv(args.original / "variants.csv")
        # สร้าง summary ใหม่จากตารางเดิม ใช้ค่า min_confirmed_share ใดก็ได้ (ไม่กระทบจำนวน reversed)
        summary = summarize(original, 0.75)
        args.output.write_text(make_spec(args.spec, summary, args.seeds, args.seed_start))
        print(f"เขียน {args.output}")
        for scenario, names in flagged_variants(summary).items():
            print(f"  {scenario}: {len(names)} variant")
    else:
        original = pd.read_csv(args.original / "variants.csv")
        confirmation = pd.read_csv(args.confirmation / "variants.csv")
        table = confirm_reversals(original, confirmation)
        text = render(table, args.old_seeds, args.new_seeds)
        (args.confirmation / "confirm_reversals.md").write_text(text)
        table.to_csv(args.confirmation / "confirm_reversals.csv", index=False)
        print(text)


if __name__ == "__main__":
    main()
