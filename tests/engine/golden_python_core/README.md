# Golden fixture ของ Python core (Plan.md §1.5 M7 เกณฑ์ 4)

สร้างก่อนลบ Python core ที่ tag `python-core-final` ให้ Julia เทียบผลเดิมได้โดยไม่ต้องมี Python core

- `runs/` — 23 run: `<case>.job` (job bundle: config + seed ของ run นั้น ใช้สร้าง state เริ่มต้นที่ Julia) กับ
  `<case>.digests` (SHA-256 ของ state ทั้งโมเดลหลังแต่ละไตรมาสที่ **Python core** คำนวณ) รายการและความยาวใน
  `runs/runs.txt` ใช้กับ `src/julia/ABMEngine/test/run_parity.jl` (`julia ... test/runtests.jl`) ซึ่งสร้าง state เริ่มต้นเอง
  รันทีละไตรมาสและเทียบ digest ทุกไตรมาสทุกบิต (ครอบคลุมทุกตัวเลือกของโมเดล: ทุน, ล้มละลาย/fire sale, bank
  resolution, กฎนโยบาย, เศรษฐกิจเปิด, household credit, PD)
  ไฟล์ `.job` แปลงจาก bundle ของ state ตั้งต้นเดิมเป็น job (สร้าง config ของแต่ละ case ใหม่ด้วย `write_job`) และ
  ยืนยันแล้วว่า Julia ได้ digest ตรงกับ Python core ทุกไตรมาส
- `macro_<config>_seed<N>.csv.gz` — macro time series 600 ไตรมาส (`float_format=%.17g`) ของ
  `calibrated` และ `calibrated_open` seed 42 และ 7 เทียบด้วย `tests/test_engine_golden.py` (ทุกคอลัมน์ตรงทุกบิต
  ยกเว้น `firm_growth_kurtosis` ที่เทียบ `rtol=1e-9`: Plan.md §1.5 M3)
- `../snapshots/phase5_*_seed42.json` — snapshot 60 ไตรมาส 5 สถานการณ์ (`tests/test_regression.py`)

fixture ระดับ step (1,241 รายการ ≈ 1.7 GB) ไม่เก็บ: สร้างใหม่ได้จาก tag `python-core-final` ด้วย
`src/julia/ABMEngine/test/make_step_fixtures.py` ที่ tag นั้น
