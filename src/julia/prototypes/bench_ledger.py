"""เส้นทาง transfer ของ Ledger: Python (โค้ดจริงของโปรเจกต์) vs Julia บน state ขนาดจริง

uv run python src/julia/prototypes/bench_ledger.py export   # สร้าง state + รายการโอน และผลของ Python
julia -O3 src/julia/prototypes/bench_ledger.jl              # เวลาและผลของ Julia
uv run python src/julia/prototypes/bench_ledger.py compare  # เทียบผลทุกบิต + เวลา Python
"""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from abm.accounting.payments import Party, transfer
from abm.model import Model

from abm.accounting import FlowType, Sector
from abm.config import load_config

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).resolve().parents[2]
N_PAY = 3000


def state():
    config = load_config(ROOT / "configs" / "calibrated.toml")
    sim = config.simulation.model_copy(update={"periods": 40, "burn_in": 0})
    model = Model(config.model_copy(update={"simulation": sim}), 3)
    model.run()
    model.ledger.begin_period()  # ล้าง flow ที่ค้างจากไตรมาสสุดท้าย
    return model.ledger


def payments(ledger):
    rng = np.random.default_rng(11)
    firm = rng.integers(0, ledger.n_firms, N_PAY)
    hh = rng.integers(0, ledger.n_households, N_PAY)
    return firm, hh, rng.uniform(0, 1e-9, N_PAY)


def do(ledger, firm, hh, amount):
    transfer(ledger, FlowType.WAGES, Party(Sector.FIRM, firm), Party(Sector.HOUSEHOLD, hh), amount)


def main() -> None:
    mode = sys.argv[1]
    ledger = state()
    firm, hh, amount = payments(ledger)
    s = ledger.stocks
    if mode == "export":
        for name, arr in {
            "led_hh_deposit": s.hh_deposit,
            "led_firm_deposit": s.firm_deposit,
            "led_hh_bank": ledger.household_bank,
            "led_firm_bank": ledger.firm_bank,
            "led_bank_reserves": s.bank_reserves,
            "led_bank_dep_liab": s.bank_deposits_liab,
            "led_cb_res_liab": s.cb_reserves_liab,
            "pay_firm": firm,
            "pay_hh": hh,
            "pay_amount": amount,
        }.items():
            np.ascontiguousarray(arr).tofile(DATA / f"{name}.bin")
        (DATA / "ledger_meta.txt").write_text(
            f"{ledger.n_households} {ledger.n_firms} {ledger.n_banks} {len(FlowType)} {int(FlowType.WAGES)}\n"
        )
        do(ledger, firm, hh, amount)  # ผลของ Python หลังโอน 1 ครั้ง
        s = ledger.stocks
        for name, arr in {
            "py_hh_deposit": s.hh_deposit,
            "py_firm_deposit": s.firm_deposit,
            "py_bank_reserves": s.bank_reserves,
            "py_bank_dep_liab": s.bank_deposits_liab,
            "py_cb_res_liab": s.cb_reserves_liab,
            "py_flows_hh": ledger.flows_per_agent(Sector.HOUSEHOLD)[int(FlowType.WAGES)],
            "py_flows_firm": ledger.flows_per_agent(Sector.FIRM)[int(FlowType.WAGES)],
        }.items():
            np.ascontiguousarray(arr).tofile(DATA / f"{name}.bin")
        print("export เสร็จ")
        return
    # compare: เวลาของ Python (โอนซ้ำ 2000 ครั้ง บน state เดิม) แล้วเทียบผลของ Julia
    fresh = state()
    do(fresh, firm, hh, amount)
    fs = fresh.stocks
    ok = {}
    for name, arr in {
        "hh_deposit": fs.hh_deposit,
        "firm_deposit": fs.firm_deposit,
        "bank_reserves": fs.bank_reserves,
        "bank_dep_liab": fs.bank_deposits_liab,
        "cb_res_liab": fs.cb_reserves_liab,
        "flows_hh": fresh.flows_per_agent(Sector.HOUSEHOLD)[int(FlowType.WAGES)],
        "flows_firm": fresh.flows_per_agent(Sector.FIRM)[int(FlowType.WAGES)],
    }.items():
        ok[name] = np.array_equal(np.fromfile(DATA / f"julia_{name}.bin"), arr)
    print("ตรงกับ Julia ทุกบิต:", ok)
    times = []
    for _ in range(2000):
        t = perf_counter_ns()
        do(fresh, firm, hh, amount)
        times.append((perf_counter_ns() - t) / 1e3)
    print(
        f"transfer {N_PAY} รายการ (Python จริง): {min(times):.1f} µs (min), {np.median(times):.1f} µs (median)"
    )


main()
