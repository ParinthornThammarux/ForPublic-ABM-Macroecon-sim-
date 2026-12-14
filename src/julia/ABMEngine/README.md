# ABMEngine (Julia): model core ของ SFC-ABM

Plan.md §1.5 · สถานะ: **M0–M7 เสร็จ — Julia เป็น engine ตัวเดียวของโมเดล** (Python core ถูกปลดและลบแล้ว: tag
`python-core-final` เก็บโค้ดและ fixture เดิม) Python ถือ config (pydantic), `experiments/`, observers สำหรับวิเคราะห์ผล,
dashboard, report และ CLI; Julia ถือโมเดลทั้งหมด: สร้าง state เริ่มต้น, 15 step, accounting + SFC checks, metric ทุกไตรมาส

```bash
# ใช้งาน (ผ่าน Python: เขียน job, เรียก julia, อ่านผลเป็น macro.parquet)
uv run abm run configs/calibrated.toml --seed 42
uv run python analysis/calibration/stylized_facts.py --config configs/calibrated.toml --seeds 25
uv run python analysis/calibration/docking_caiani2016.py --seeds 25
uv run abm experiment configs/scenarios/tax_cut.toml --runs 100 --jobs 12     # worker ค้างอยู่ 12 ตัว
uv run abm sensitivity configs/sensitivity/morris_local.toml --jobs 12        # robustness/calibrate เช่นกัน

# ครั้งแรกบนเครื่องที่มี network: julia --project=src/julia/ABMEngine -e 'using Pkg; Pkg.instantiate()'
# precompile ครั้งแรก (และหลังแก้โค้ด Julia หรือ config.py) ใช้ 20–60 วินาที: ครั้งต่อไปเริ่มใน < 1 วินาที

# test ฝั่ง Julia (Pkg.test ใช้ไม่ได้ในเครื่องที่ไม่มี registry)
julia --project=src/julia/ABMEngine src/julia/ABMEngine/test/runtests.jl

# ตัวอย่าง libm ของเครื่อง (ไม่ commit): ถ้าไม่มีไฟล์ test ส่วนนี้ถูกข้ามพร้อม warning
uv run python src/julia/ABMEngine/test/make_libm_fixtures.py

uv run pytest tests/engine/test_engine_contract.py -m slow   # รัน runtests.jl จาก pytest (สร้างตัวอย่าง libm ให้เอง)
```

## งานของแต่ละส่วน

- `src/NumpyRNG.jl`: `SeedSequence` + `PCG64` + `random/uniform/integers/permutation` ตรงกับ numpy ทุกบิต (ผลของทุก
  seed ต้องไม่เปลี่ยน: golden regression) `src/NumpySum.jl`: `np.sum` (pairwise summation) ตรงทุกบิต
- `src/streams.jl`: ตาราง RNG stream (เลขเป็นส่วนของ spawn_key **ห้ามเปลี่ยนเลขเดิม** เพิ่มต่อท้ายเท่านั้น)
- `src/libm.jl`: `python_pow`, `libm_exp`, `libm_log` เรียก libm ของระบบ (ตัวเดียวกับที่ CPython เรียกใน `**`,
  `math.exp`, `math.log`) เพราะ `^`/`exp` ของ Julia ต่างจาก glibc 1 ulp เป็นบางค่า (pow ≈ 1%, exp ≈ 5%)
  ต้องใช้ใน RoW (`q ** η`) และ PD เพื่อให้ผลตรง golden fixture
- `src/accounting/`: Ledger, payments, instruments, SFC checks (index ทุกตัว 1-based) `flows.jl` อ่านตาราง flow/sector
  จาก `contract` ที่ Python ส่งใน job (เจ้าของคือ `src/abm/accounting/flows.py`) `digest.jl`: SHA-256 ของ ledger
- `src/state/`: `bundle.jl` (ไฟล์ bundle), `config.jl` (config เป็น NamedTuple จาก schema: ไม่มีชื่อ/ค่า parameter ในโค้ด
  Julia), `types.jl` (state ของ agent และ `ModelState`), `flatten.jl` (state → dump แบบแบน + digest: ใช้ตอน `dump_state`
  และ golden regression)
- `src/init/simple.jl`: สร้าง state เริ่มต้นจาก config + seed (solver ของ steady state: `brentq` ตรง scipy ทุกบิต)
  เศรษฐกิจที่เริ่มไม่ได้ = `InitError` (Python เห็นเป็น `ValueError`)
- `src/steps/`: step ทั้ง 15 ตามลำดับใน `schedule.jl` (`STEP_FUNCTIONS`, `run_step!`, `run_period!`); `src/agents/`
  (กฎพฤติกรรมของ household, firm, bank, central bank, RoW), `src/markets/` (matching, labor, goods, credit, deposit),
  `src/policy/rules.jl` (กฎ monetary/fiscal/bank resolution + intervention), `src/observers/metrics.jl`
- `src/run.jl` (+ `bin/worker.jl`): `run_model!` รันถึง `simulation.periods` แล้วเก็บ metric ทุกไตรมาส (`m.metric_names` =
  ลำดับคอลัมน์ของ `macro.parquet`), `check_supported` ปฏิเสธกฎนโยบายที่ไม่รู้จักก่อนเริ่ม (ชื่อกฎต้องตรง
  `MONETARY_RULES` ฯลฯ ใน `config.py`: `tests/engine/test_engine_contract.py` ตรวจ) `write_result` เขียน bundle ผลลัพธ์
  (`abm.engine.run` ฝั่ง Python อ่านกลับ; ขอ `dump_state` ได้ state ทั้งโมเดลตอนจบด้วย)
- `serve` (src/run.jl) + `bin/worker.jl`: worker ค้างอยู่ อ่านคำสั่ง JSON ทีละบรรทัดจาก stdin (`run` / `init` / `quit`)
  ตอบ `ABM-REPLY {...}` ทาง stdout (stdout อื่นถูกส่งไป stderr) run ที่พังตอบ `error` พร้อมชนิด (`init` / `unsupported` /
  `sfc` / `error`) และ worker อยู่ต่อ ฝั่ง Python คือ `abm.engine.pool` (`JuliaPool`: ขนานแบบ process ไม่ใช่ thread:
  วัดแล้ว thread ใน process เดียวได้ 2.8× ที่ 12 thread แต่ 12 process ได้ 4.4×)
- `warmup/*.bundle` (gitignored; Python สร้างด้วย `abm.engine.run.ensure_warmup`): job ที่ใช้รัน economy จริงสั้นๆ ตอน
  precompile (`PrecompileTools`) จึงไม่มี JIT ≈ 18 s ใน run แรก

## test

- `test/runtests.jl`: RNG/numpy sum/libm (fixture จาก numpy จริง), ledger, digest, bundle, serve, ลำดับ step, และ
  - `accounting_tests.jl`: settlement, bail-out/write-off/bail-in, inventory, loan/bond/advance/capital book, SFC mutation,
    ธุรกรรมสุ่ม (ย้ายมาจาก `test_accounting`, `test_instruments`, `test_sfc_invariants` ของ Python core)
  - `rules_tests.jl`: กฎของ firm/household/bank, ตลาด, กฎนโยบาย, intervention, metric (ย้ายมาจาก `test_behavior`,
    `test_banking_rules`, `test_markets`, `test_policy_rules`)
  - golden regression (`run_parity.jl`): 23 run ของ Python core (`tests/engine/golden_python_core/runs/*.job` + `.digests`)
    state ทั้งโมเดลหลังทุกไตรมาสต้องตรง digest เดิมทุกบิต และผ่าน SFC invariants
  - state เริ่มต้นของ 7 job: SFC ผ่าน, NW ของ CB = 0, ทำซ้ำได้
- fixture ที่ commit (`test/fixtures/rng_cases.txt`, `sum_cases.txt`, `ledger_cases.txt`, `contract.txt`) สร้างจาก Python core
  ที่ tag `python-core-final` ไม่ต้องสร้างใหม่ (ตั้งแต่ M7 ไม่มีโค้ด Python ที่สร้างได้อีก)

## กับดักที่เจอตอน port (ยังใช้ได้ตอนแก้โค้ด)

`quote` เป็น keyword ของ Julia; `@. ifelse` ประเมินทั้งสองกิ่ง; ผลรวม/`bincount`/sort/median ต้องเรียงลำดับเหมือน
numpy (`npsum`, `bincount`, `stable_argsort`, `npmedian`) เพราะ golden regression เทียบทุกบิต; `np.bincount` ของ input
ว่างคืน int64; `round` ของ Python เป็น half-even (ใช้ `round(Int, x)`); `log`/`exp`/`pow` ของ numpy (SIMD) ต่างจาก Julia
1 ulp (metric `firm_growth_kurtosis` เป็น `APPROXIMATE_METRICS`: ปัดเป็น 10 หลักนัยสำคัญใน digest) ส่วนที่ต้องตรงทุกบิต
(`q ** η` ของ RoW, PD) ใช้ libm ของระบบ (`src/libm.jl`)
