# analysis/

สคริปต์วิเคราะห์ที่รันบน Julia engine (ผ่าน `abm.engine.run`) แยกตามงาน (รันจาก root ของ repo)

| โฟลเดอร์ | สคริปต์ |
|---|---|
| `calibration/` | `calibrate.py` (ค้นหา parameter), `stylized_facts.py` (facts 10 ข้อ), `docking_caiani2016.py`, `financial_targets.py` และ `fetch_financial_targets.py` (เป้าฝั่งการเงินรายประเทศ) |
| `policy/` | `channel_decomposition.py` (แยกช่องทางของนโยบายการเงิน), `robustness_confirm.py` |
| `tools/` | `benchmark.py` (เวลาต่อ run), `plot_run.py`, `parameter_table.py` (สร้าง `docs/model/parameters.md`) |
| `aggregate/` | โมเดล aggregate ใน Julia (`julia/`) กับ `closures_fit.py`, `closures_report.py` (อ่านผลที่มีอยู่แล้ว) |

## สคริปต์ที่เลิกใช้ตั้งแต่ M7 (Plan.md §1.5)

สคริปต์เหล่านี้เดินโมเดลทีละ step หรืออ่านโครงสร้างภายในของ Python core (`model.step()`, `model.firms`,
`abm.agents.*`) ซึ่งถูกลบตอนปลด Python core จึงไม่อยู่ใน `main` แล้ว ผลที่ได้เขียนไว้ใน `docs/` ครบ
(คำสั่งและตัวเลขอ้างอิงในเอกสารยังถูกต้อง) หากต้องรันซ้ำให้ checkout tag `python-core-final`:

```bash
git worktree add ../MacroEcon-core python-core-final   # รัน uv sync และสคริปต์ในโฟลเดอร์นั้น
git show python-core-final:analysis/firm_distress.py   # หรืออ่านโค้ดเดิม
```

| สคริปต์ | ใช้ทำอะไร | เอกสารผล |
|---|---|---|
| `aggregate_closures.py` | บันทึกตัวแปรรายไตรมาสเพื่อเทียบ closure ของโมเดล aggregate | docs/validation/aggregate_closures.md |
| `credit_diagnosis.py` | แยกสาเหตุที่สินเชื่อต่ำ (วินิจฉัยรายคำขอกู้) | docs/calibration/financial_structure.md |
| `financial_structure.py` | ตัวชี้วัดโครงสร้างการเงินเทียบ Caiani | docs/calibration/financial_structure.md |
| `firm_distress.py`, `fire_sale_stress.py` | ลำดับการล้มของ firm และ stress test fire sale | docs/calibration/financial_structure.md |
| `pd_slope_sweep.py`, `rate_hike_pd_channels.py` | ความชัน PD และช่องทางของ rate hike ผ่าน PD | docs/features/credit_pd.md |
| `rate_hike_irf.py` | impulse response ของ rate hike ต่อกลุ่ม household | docs/features/household_owners.md |
| `validate_candidates.py` | ตรวจ config ผู้สมัครกับเป้าการเงิน | docs/calibration/financial_targets.md |
| `julia/aggregate/{check_criterion_61,export_params}.py` | ส่งพารามิเตอร์จาก ABM ให้โมเดล aggregate | analysis/aggregate/julia/README.md |

ถ้าจะเขียนสคริปต์แบบนี้ใหม่บน Julia engine: `abm.engine.run.run_julia_state(config, seed)` คืน state ทั้งโมเดลตอนจบ
(`EngineRun.state`: ชื่อแบบ `firms.price`, `ledger.stocks.hh_deposit`) ส่วนการดูกลางไตรมาสต้องเพิ่มที่ฝั่ง Julia
