# โมเดล aggregate (Plan.md §10.1) — ระดับ A

เครื่องมือวินิจฉัยนอก model core: สมการรวมของเศรษฐกิจ generic ปิดที่ไม่มีทุน/สินเชื่อ/ดอกเบี้ย
หา steady state และ eigenvalue ของ Jacobian ไม่ import อะไรจาก `src/abm/` และไม่ถูกเรียกจาก `uv run pytest`

```bash
# 1) ส่งออก parameter จาก ModelConfig จริง (รวมค่า default ของ pydantic) เป็น JSON
uv run python analysis/aggregate/julia/export_params.py configs/test/aggregate_level_a.toml outputs/aggregate_params.json
# 2) steady state + eigenvalue ที่ markup μ ที่ระบุ (ค่าเริ่มต้น 0.15)
julia --project=analysis/aggregate/julia analysis/aggregate/julia/run_level_a.jl outputs/aggregate_params.json 0.15
# 3) เกณฑ์ 6.1: เทียบกับ solve_clearing_markup ที่ 5 จุด parameter (ต้องมี Julia ใน PATH)
PYTHONPATH=analysis/aggregate/julia uv run python analysis/aggregate/julia/check_criterion_61.py
```

ครั้งแรกใช้เวลาหลายนาทีเพราะ Julia คอมไพล์แพ็กเกจ (`Project.toml`/`Manifest.toml` ล็อกเวอร์ชันไว้)

| ไฟล์ | หน้าที่ |
|---|---|
| `src/AggregateModel.jl` | สมการข้อ 2 (`step`), steady state (`steady_state`, Newton), Jacobian (ForwardDiff) |
| `export_params.py` | ModelConfig → JSON (ไม่ copy ค่า parameter ไว้ใน Julia: golden rule ข้อ 6) |
| `run_level_a.jl` | พิมพ์ steady state และ eigenvalue |
| `solve_points.jl`, `check_criterion_61.py` | เกณฑ์ 6.1 |
| `run_closed.jl`, `propagate_se.jl`, `predict_gN.jl` | steady state/eigenvalue ที่ใส่ closure, ส่งผ่าน SE ของ closure, ทดสอบนอกตัวอย่าง (g_N) |

```bash
# 4) ใส่ closure C2/C1+C5 ที่ประมาณจาก ABM (ดู docs/validation/aggregate_closures.md ว่าสร้าง closures.json อย่างไร)
julia --project=analysis/aggregate/julia analysis/aggregate/julia/run_closed.jl outputs/aggregate_params.json outputs/aggregate_closures/closures.json
```

`run_closed.jl` ใช้ `Closures` (κ, u_f, θ, π_w) และแก้ F(x) = x ครบ 8 ตัว ถ้าไม่ส่ง closure `step` ใช้ `IDENTITY_CLOSURES`
(โมเดลของเกณฑ์ 6.1) ข้อจำกัด: C3, C4, C6 ยังเป็น identity และ closure ใช้ได้เฉพาะ N_f ≥ 50 ที่ N_h = 3,000
