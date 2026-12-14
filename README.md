# SFC-ABM: จำลองเศรษฐกิจมหภาคเพื่อวิเคราะห์นโยบายการคลังและการเงิน

Stock-Flow Consistent Agent-Based Model ของเศรษฐกิจปิดแบบ generic (ครัวเรือน, firm สองชนิด, bank, รัฐบาล,
ธนาคารกลาง) อิง Caiani et al. (2016) ใช้เปรียบเทียบ **scenario** (เปลี่ยน parameter นโยบาย ณ ไตรมาส t₀)
กับ **baseline** ที่ใช้เลขสุ่มชุดเดียวกัน แล้วรายงานผลต่างพร้อมช่วงความเชื่อมั่นจาก Monte Carlo

มีภาคต่างประเทศแบบย่อ (ส่งออก นำเข้า ค่าเงินเป็นตัวแปรภายนอก) เป็นตัวเลือกที่ **ปิดอยู่** ตามค่าเริ่มต้น: ใช้
`configs/variants/calibrated_open.toml` เปิด และ `configs/scenarios/depreciation.toml` เป็นตัวอย่าง (ค่าเงินอ่อน 10%)
ข้อจำกัด: fixed exchange rate โดยนัย นำเข้าเฉพาะสินค้าบริโภค parameter การค้าไม่ได้ calibrate (Plan.md §5.8)

> **อ่านก่อนใช้ผล** โมเดลไม่ได้ calibrate กับข้อมูลประเทศใด ผลคือทิศทางและลำดับขนาด ไม่ใช่การพยากรณ์
> ฝั่งการเงิน (สินเชื่อ, capital requirement, ล้มละลาย) **เชื่อถือไม่ได้** ระบบติดป้าย 🟢 ใช้ได้ · 🟡 ระวัง ·
> 🔴 เชื่อถือไม่ได้ ที่ทุก metric รายละเอียด: [docs/calibration/calibration_phase8.md](docs/calibration/calibration_phase8.md),
> [docs/archive/robustness.md](docs/archive/robustness.md)

## ติดตั้ง

ต้องมี [uv](https://docs.astral.sh/uv/), [Julia](https://julialang.org/) (≥ 1.13: model core อยู่ใน `src/julia/ABMEngine/`) และ Linux (dashboard ตรวจ process ด้วย `/proc` และผลตรงทุกบิตกับ fixture อาศัย libm ของ glibc)

```bash
uv sync
julia --project=src/julia/ABMEngine -e 'using Pkg; Pkg.instantiate()'   # ครั้งแรก (ต้องมี network)
uv run pytest            # test ทั้งหมด (ยกเว้น slow) ราว 1 นาที
```

## เริ่มใช้: dashboard

```bash
uv run abm dashboard               # เปิดที่ http://localhost:8501
uv run abm dashboard --port 8600 --outputs /path/to/outputs --configs /path/to/configs
```

หน้าเดียว แบ่งสองฝั่ง:

| ฝั่ง | ทำอะไร |
|---|---|
| **ซ้าย: ตั้งค่าการทดลอง** | เลือก **สร้างใหม่** (เริ่มจาก **ตัวอย่างสำเร็จรูป** 9 แบบ เช่น ลดภาษี ขึ้นดอกเบี้ย เพิ่มเงินช่วยว่างงาน แล้วกด **ใช้** เพื่อเติมฟอร์ม หรือเลือก parameter จากรายการที่แสดงหน่วย ที่มา ขอบเขต ค่าปัจจุบัน, ไตรมาสเริ่ม/สิ้นสุด, ขนาด agent, ความยาว; ตั้งหลาย parameter ได้ถึง 10 รายการที่ "ตัวเลือกเพิ่มเติม → จำนวน intervention" และเห็นแถบเวลากับภาคที่ถูกแตะทันทีใน "ภาพรวม scenario") หรือ **ใช้ scenario ที่มี** แล้วตั้งค่าการรัน (จำนวน seed, process, ตัวคูณสะสม, metric เพิ่มเติม) กด **รัน** (scenario ใหม่ถูกบันทึกเป็น `configs/scenarios/<ชื่อ>.toml` ให้เอง) มีแถบความคืบหน้า เวลาที่เหลือ และปุ่มยกเลิก รันได้ครั้งละงาน ปิดหน้าเว็บแล้วงานยังรันต่อ และมี **ตรวจ robustness** ของ scenario ที่เลือก |
| **ขวา: ผล** | เลือกผลการทดลอง (งานที่เพิ่งเสร็จถูกเลือกให้อัตโนมัติ) แล้วดูใน 4 แท็บ: **ภาพรวม** (ประโยคสรุปของช่วงที่เลือก, การ์ดตัวเลข GDP/ว่างงาน/เงินเฟ้อ/หนี้ต่อ GDP พร้อมเส้นแนวโน้มย่อ, ตารางสีทิศทางของผลต่อช่วง, แผนภาพภาคของโมเดลที่ scenario แตะ) · **ตามเวลา** (impulse response พร้อม CI 95%, baseline เทียบ scenario ของ metric ใดก็ได้, ตัวคูณสะสม) · **ความทนทาน** (ลองเปลี่ยนค่า parameter แล้วทิศทางของผลคงเดิมไหม: เมทริกซ์ variant × metric) · **ข้อจำกัดและเอกสาร** และปุ่มดาวน์โหลดรายงาน HTML |

ทุกกราฟโต้ตอบได้ (วางเมาส์ดูค่าและ CI) สีใช้ชุดที่ตรวจแล้วทั้งธีมสว่างและมืด (ฟ้า = เพิ่ม/scenario, แดง = ลด/กลับทิศ, เทา = baseline)
ทิศทางอ่านได้ไม่ต้องพึ่งสี (มีเครื่องหมาย + − ✱) และทุก metric ติดไอคอนความน่าเชื่อถือ

เวลาที่ใช้ (12 core): 100 seed ราว 2 นาที (scenario ยาว 600 ไตรมาส วัดจริง 1 นาที 55 วินาที) robustness ของ scenario เดียวราว 30–45 นาที

## ใช้จาก command line

```bash
uv run abm run configs/calibrated.toml --seed 42                       # 1 run
uv run abm experiment configs/scenarios/tax_cut.toml --runs 100        # scenario เทียบ baseline
uv run abm report outputs/<โฟลเดอร์ผล>                                  # รายงาน HTML ไฟล์เดียว
uv run abm robustness configs/robustness/policy.toml                   # ทิศทางของผลคงเดิมไหม
uv run abm sensitivity configs/sensitivity/morris.toml                 # Morris / Sobol
```

model core ทั้งหมดอยู่ใน `src/julia/ABMEngine/` (ต้องมี `julia` ใน PATH; ครั้งแรกหลังแก้โค้ด Julia หรือ schema ของ config
จะ precompile ราว 20–60 วินาที) Python เขียน job (config + seed) ส่งให้ worker Julia แล้วอ่านผลกลับ ทุกคำสั่งข้างบนและ
`analysis/calibration/calibrate.py`, `stylized_facts.py`, `docking_caiani2016.py` ใช้ engine เดียวกัน `--jobs 12` = worker Julia ค้างอยู่ 12 ตัว
(Morris จริง 1,800 run ใช้ 3.8 นาที) ตัวเลือกที่ปิดไว้ทั้งสามตัว (เศรษฐกิจเปิด `calibrated_open.toml`, household credit,
การคัดสินเชื่อด้วย PD) รันบน engine เดียวกัน Python core เดิมถูกปลดแล้ว (2026-12-05: tag `python-core-final`, golden fixture
ใน `tests/engine/golden_python_core/`)

scenario เขียนมือได้ด้วย TOML ที่ `extends` config ฐาน:

```toml
extends = "../calibrated.toml"

[[interventions]]
parameter = "government.income_tax_rate"
start = 300      # ไตรมาส (หลัง burn-in 300)
value = 0.15
```

## อ่านผลอย่างไร

- **Δ = scenario − baseline** เฉลี่ยข้าม seed (% สำหรับตัวแปรระดับ, ผลต่างตรงสำหรับ rate/สัดส่วน) ✱ = CI 95%
  ไม่คร่อม 0 ทุกไตรมาสในช่วง ก่อน t₀ ต้องได้ 0 ทุกตัว (ตรวจให้อัตโนมัติ: common random numbers)
- ใช้ **ผลต่าง** ไม่ใช่ระดับ: เศรษฐกิจที่ calibrate นิ่งได้ราว 600 ไตรมาส และหนี้/GDP กับ markup ไหลตามเวลา
- ผลที่จะสรุปควรผ่าน **robustness** ก่อน ("robust" = ทิศทางคงเดิมเมื่อเปลี่ยน parameter และพฤติกรรม)
  ตัวอย่าง: ผลของการลดภาษีต่อ GDP/การจ้างงาน robust ส่วนผลของการขึ้นดอกเบี้ยพึ่งช่องทางออมของครัวเรือนช่องทางเดียว
- ตัวเลขทุกตัวในรายงาน/dashboard มาจาก `comparison.csv` และ `ensemble.parquet` ในโฟลเดอร์ผล

## โครงสร้าง

| ที่ | เนื้อหา |
|---|---|
| [Plan.md](Plan.md) | การออกแบบ สมการ roadmap และเรื่องที่ยังไม่ตัดสินใจ (§10) |
| [docs/](docs/README.md) | เอกสารแยกหมวด: `model/` (ODD, parameters, แผนภาพ), `calibration/`, `validation/` (docking), `robustness/`, `features/` (ตัวเลือกที่ปิดไว้) |
| [src/julia/ABMEngine/](src/julia/ABMEngine/README.md) | **model core** (Julia): agents, markets, accounting + SFC checks, 15 step; `src/julia/prototypes/` = prototype ก่อนทำ core |
| `src/abm/` | Python: config (pydantic), `engine/` (สะพานไป Julia), `experiments/` (ensemble, เปรียบเทียบ, sensitivity), `observers/`, `reporting/` (รายงาน กราฟ), `builder/` (สร้าง scenario, งานเบื้องหลัง), CLI |
| `configs/` | `baseline.toml`, `calibrated.toml` (ฐานของ scenario), `scenarios/` (+ ชุดบนฐานอื่นในโฟลเดอร์ย่อย), `variants/` (ฐานทางเลือก), `calibration/`, `docking/`, `robustness/`, `sensitivity/`, `targets/` |
| `analysis/` | สคริปต์วิเคราะห์: `calibration/`, `policy/`, `tools/`, `aggregate/` ([analysis/README.md](analysis/README.md)) |
| `dashboard/app.py` | dashboard |
| `tests/` | `engine/` (Python ↔ Julia, golden), `model/`, `experiments/`, `analysis/`, `app/` |
| [CLAUDE.md](CLAUDE.md) | กติกาสำหรับผู้พัฒนา (SFC invariants ต้องผ่านทุก period ฯลฯ) |

ผลการรันอยู่ใน `outputs/` (ไม่ commit) ตั้งโฟลเดอร์อื่นด้วย `ABM_OUTPUTS` และโฟลเดอร์ config ด้วย `ABM_CONFIGS`
