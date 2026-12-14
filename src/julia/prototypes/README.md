# Prototype: Julia core (2026-12-04)

วัดว่า port ส่วน hot path ของ core ไป Julia แล้วเร็วขึ้นเท่าไร โดยเทียบกับโค้ดจริงของโปรเจกต์บน input เดียวกัน
**ไม่ใช่โมเดลเต็ม** ครอบคลุมเฉพาะ matching kernel 3 ตัว (`kernels.jl`) และเส้นทาง `transfer` firm → household (`ledger.jl`)

```bash
uv run python src/julia/prototypes/export_inputs.py
julia -O3 src/julia/prototypes/bench_kernels.jl && uv run python src/julia/prototypes/bench_kernels.py
uv run python src/julia/prototypes/bench_ledger.py export && julia -O3 src/julia/prototypes/bench_ledger.jl \
  && uv run python src/julia/prototypes/bench_ledger.py compare
```

ผลลัพธ์ของ Julia ตรงกับ Python ทุกบิต (stock, flow, trade, loan) เวลาอยู่ในผลที่รายงานตอนรัน

> **หมายเหตุ (M7):** ไฟล์ `*.py` ในโฟลเดอร์นี้ใช้ Python core (`abm.accounting`, `abm.init`) ซึ่งถูกลบจาก `main`
> แล้ว (Plan.md §1.5 M7) จะรันได้เฉพาะที่ tag `python-core-final` ผลการวัดที่ได้เขียนไว้ใน Plan.md §1.5 และ memory ของ
> โปรเจกต์แล้ว
