# RNG stream ของโมเดล: ผูกกับ (component, period) เพื่อรักษา common random numbers
#
# เลขเหล่านี้เป็นส่วนของ spawn_key (เปลี่ยนแล้วผลของทุก seed เปลี่ยนและ golden regression พัง) จึงเป็นค่าคงที่เชิงโครงสร้าง
# **ห้ามเปลี่ยนเลขของ stream เดิม** เพิ่ม component ใหม่ต่อท้ายเท่านั้น (ตารางเดิมมาจาก `Stream` ของ Python core:
# tag `python-core-final`)

const STREAM_IDS = (
    INITIALIZATION=0, FIRM_SHOCKS=1, HOUSEHOLD_SHOCKS=2, LABOR_MARKET=3, GOODS_MARKET=4,
    CREDIT_MARKET=5, DEPOSIT_MARKET=6, ENTRY=7, REST_OF_WORLD=8, PUBLIC_EMPLOYMENT=9,
    PROCUREMENT=10, CAPITAL_MARKET=11, HOUSEHOLD_CREDIT=12, HOUSEHOLD_HETEROGENEITY=13,
    # เพิ่มหลัง freeze (sub-agent ของแต่ละ Sector: Plan.md §5.18) ใช้เฉพาะเมื่อตัวเลือกเปิด จึงไม่กระทบ stream เดิม
    FIRM_TIMING=14,        # เลขสุ่มของ "ปรับราคา/ค่าจ้างไตรมาสนี้ไหม" ต่อ period (ดึงขนาด n_f สองชุด)
    FIRM_HETEROGENEITY=15, # productivity ของ C-firm: ตอนเริ่ม (period 0) และตอนเข้าแทน (period t + 1)
    BANK_HETEROGENEITY=16, # ขนาดและส่วนต่างอัตราดอกเบี้ยของ bank ตอนเริ่ม
    HOUSEHOLD_SAVING=17,   # อัตราออมของ household ตอนเริ่ม
    FIRM_FINANCE=18,       # หนี้และเงินฝากเริ่มต้นของ firm (period 0: §5.18.5)
    HOUSEHOLD_SKILL=19,    # ทักษะของ household ตอนเริ่ม (period 0: §5.18.6)
    AGGREGATE_SHOCK=20,    # ε_t ของ shock ร่วมของการบริโภค: 1 ค่าต่อไตรมาส t ≥ 1 เฉพาะเมื่อ σ_z > 0 (§5.22)
    INVESTMENT_SHOCK=21,   # η_t ของ shock ของแผนลงทุน: 1 ค่าต่อไตรมาส t ≥ 1 เฉพาะเมื่อ σ_I > 0 (§5.22.1)
)

"""generator ของ (stream, period ปัจจุบัน) ของโมเดล: ได้เลขชุดเดียวกับ `model.streams.generator(stream, t)`"""
rng(m, stream::Symbol) = make_generator(m.seed, getfield(STREAM_IDS, stream), m.t)
