"""พล็อตผลของ 1 run

    uv run python analysis/tools/plot_run.py outputs/baseline-seed42 [--out fig.png]

อ่าน macro.parquet และ meta.json จากโฟลเดอร์ผลลัพธ์ของ `abm run` ตัดช่วง burn-in ออกจากสถิติสรุป
แต่แสดงทั้ง series (เส้นประแนวตั้งคือจุดสิ้นสุด burn-in) เพื่อเห็น transient
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from abm.observers.recorder import read_run  # noqa: E402

# ป้ายกำกับในภาพเป็นภาษาอังกฤษ: ฟอนต์ matplotlib เริ่มต้นไม่มีอักษรไทย
PANELS = [
    ("Unemployment and vacancy rate", ["unemployment_rate", "vacancy_rate"]),
    ("inflation (y/y)", ["inflation_yoy"]),
    ("Real GDP", ["gdp_real"]),
    ("Mean markup", ["markup_mean"]),
    ("Real wage", ["real_wage"]),
    ("Inventory / sales", ["inventory_to_sales"]),
    ("Government deficit / GDP (quarterly)", ["government_deficit_to_gdp"]),
    ("Public debt / annual GDP", ["government_debt_to_gdp"]),
    ("Gini (wealth, income)", ["wealth_gini", "income_gini"]),
]


def plot(directory: Path, out: Path) -> Path:
    result = read_run(directory)
    macro, burn_in = result.macro, result.meta["config"]["simulation"]["burn_in"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), sharex=True)
    for ax, (title, columns) in zip(axes.flat, PANELS, strict=True):
        for column in columns:
            ax.plot(macro.index, macro[column], label=column, linewidth=1.0)
        ax.axvline(burn_in, color="grey", linestyle="--", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if len(columns) > 1:
            ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("quarter")
    fig.suptitle(f"seed {result.meta['seed']}  config {result.meta['config_hash']}")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="โฟลเดอร์ผลลัพธ์ของ abm run")
    parser.add_argument(
        "--out", type=Path, default=None, help="ไฟล์ภาพ (ค่าเริ่มต้น <directory>/run.png)"
    )
    args = parser.parse_args()
    print(plot(args.directory, args.out or args.directory / "run.png"))


if __name__ == "__main__":
    main()
