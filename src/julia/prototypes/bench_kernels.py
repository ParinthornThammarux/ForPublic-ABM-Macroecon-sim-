"""เทียบ numba kernel กับ Julia: ความถูกต้อง (ตรงกันทุกตัวเลข) และเวลา

uv run python src/julia/prototypes/export_inputs.py
julia -O3 src/julia/prototypes/bench_kernels.jl
uv run python src/julia/prototypes/bench_kernels.py
"""

from pathlib import Path
from time import perf_counter_ns

import numpy as np
from abm.markets.matching import match_credit, match_goods, match_labor

DATA = Path(__file__).parent / "data"
manifest = {}
for line in (DATA / "manifest.txt").read_text().splitlines():
    name, dtype, *dims = line.split()
    manifest[name] = np.fromfile(DATA / f"{name}.bin", dtype=dtype).reshape(tuple(map(int, dims)))
d = manifest


def best(f, reps=2000):
    f()
    times = []
    for _ in range(reps):
        t = perf_counter_ns()
        f()
        times.append((perf_counter_ns() - t) / 1e3)
    return min(times)


def labor():
    return match_labor(
        d["lab_searchers"],
        d["lab_sampled"],
        d["lab_reservation"],
        d["lab_offer"],
        d["lab_vacancies"],
    )


def goods():
    return match_goods(
        d["gd_buyers"],
        d["gd_budget"],
        d["gd_supplier"],
        d["gd_candidates"],
        d["gd_switch"],
        d["gd_price"],
        d["gd_stock"],
        0.5,
    )


def credit():
    return match_credit(
        d["cr_borrowers"],
        d["cr_need"],
        d["cr_candidates"],
        d["cr_quote"],
        d["cr_service"],
        d["cr_leverage"],
        d["cr_capacity"],
        d["cr_share"],
    )


def load(name, dtype):
    return np.fromfile(DATA / f"julia_{name}.bin", dtype=dtype)


hired = labor()
b, s, q, sup = goods()
f, bk, amt, rate = credit()
checks = {
    "labor": np.array_equal(hired, load("labor", np.int64)),
    "goods": all(
        [
            np.array_equal(b, load("goods_buyer", np.int64)),
            np.array_equal(s, load("goods_seller", np.int64)),
            np.array_equal(q, load("goods_qty", np.float64)),
            np.array_equal(sup, load("goods_supplier", np.int64)),
        ]
    ),
    "credit": all(
        [
            np.array_equal(f, load("credit_firm", np.int64)),
            np.array_equal(bk, load("credit_bank", np.int64)),
            np.array_equal(amt, load("credit_amount", np.float64)),
            np.array_equal(rate, load("credit_rate", np.float64)),
        ]
    ),
}
print(f"trade count: goods={b.size} loans={f.size} hired={(hired >= 0).sum()}")
print("ตรงกับ Julia ทุกบิต:", checks)
for name, fn in (("labor", labor), ("goods", goods), ("credit", credit)):
    print(f"{name:8s}{best(fn):.1f} µs  (numba, รวม overhead การเรียกจาก Python)")
