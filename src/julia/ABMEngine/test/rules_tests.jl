# test ของกฎพฤติกรรม ตลาด และกฎนโยบาย (Plan.md §5, §4; M7 แทน tests/test_behavior.py, test_banking_rules.py,
# test_policy_rules.py, test_markets.py ของ Python core) ทดสอบ pure function ของ Julia ตามความหมายเชิงเศรษฐศาสตร์
# ความตรงทุกบิตกับ Python เดิมอยู่ใน golden regression (`golden_run.jl`)

using ABMEngine
using ABMEngine: expected_sales, desired_output, update_markup, update_wage_offer, idle_firms, unit_price,
    desired_workers, credit_demand, credit_demand_investment_debt, expected_gross_margin, firm_net_worth, financed_labor_demand, is_insolvent,
    weighted_average_cost, profit_tax, dividends, operating_profit, capacity_utilization,
    update_income_expectation, income_propensity, consumption_budget, decay_reservation_wage,
    dividend_shares, public_job_target, split_public_employment,
    capital_ratio, lending_capacity, firm_leverage, leverage_room, loan_rate, deposit_rate,
    deduct_loss_carryforward, bank_dividends, bailout_amount, bail_in_haircuts, is_undercapitalised,
    service_room, bill_demand, required_reserves, reserve_rate, advance_rate, bond_rate,
    match_labor, select_workers_to_fire, match_goods, match_credit, allocate_bills, sales_by_firm,
    monetary_rate, fiscal_public_share, npclip, fire_sale_discount, UNEMPLOYED, PUBLIC

# config จริง (calibrated) ใช้เป็นฐานของกฎที่อ่านพารามิเตอร์: แก้เฉพาะ field ที่ทดสอบ
const BASE_CONFIG = ABMEngine.load_job(joinpath(@__DIR__, "..", "..", "..", "..", "tests", "engine", "golden_python_core", "runs",
                                                "calibrated.job"))[1].config
with(section::Symbol; kwargs...) = merge(getfield(BASE_CONFIG, section), NamedTuple(kwargs))

@testset "firm: ความคาดหวัง การวางแผน และราคา (§5.1)" begin
    @test expected_sales([100.0], [120.0], 0.25) ≈ [105.0]
    @test expected_sales([100.0], [100.0], 0.25) == [100.0]
    @test desired_output([100.0], [10.0], 0.1) ≈ [100.0 * 1.1 - 10.0]
    @test desired_output([100.0], [500.0], 0.1) == [0.0]                    # ของเหลือมาก ไม่ผลิตติดลบ
    @test desired_workers([95.0], [10.0]) == [10]                           # เพดานของ output ÷ productivity
    # markup (กฎ shortage): ของต่ำกว่าเป้า → ขึ้น; อื่นๆ → ลง
    up = update_markup([0.3], [1.0], [100.0], 0.1, [0.01], false, 0.0, 0.0, [0.3])
    down = update_markup([0.3], [50.0], [100.0], 0.1, [0.01], false, 0.0, 0.0, [0.3])
    @test up[1] > 0.3 > down[1]
    # กฎ gap: อยู่ที่เป้าพอดีไม่ขยับ, ขายหมด → ขึ้นเต็มที่, ไม่มียอดขายก็นิยามได้ (ลดที่ gap_floor)
    @test update_markup([0.3], [10.0], [100.0], 0.1, [0.02], true, -1.0, 0.0, [0.3]) ≈ [0.3]
    @test update_markup([0.3], [0.0], [100.0], 0.1, [0.02], true, -1.0, 0.0, [0.3]) ≈ [0.3 * (1 + 0.02)]
    @test isfinite(update_markup([0.3], [0.0], [0.0], 0.1, [0.02], true, -1.0, 0.0, [0.3])[1])
    # markup reversion ดึงกลับหา anchor
    @test update_markup([0.5], [10.0], [100.0], 0.1, [0.0], true, -1.0, 0.1, [0.3])[1] ≈ 0.5 - 0.1 * (0.5 - 0.3)
    # ราคา = markup บนต้นทุนแรงงานต่อหน่วย (+ cost channel ตามสัดส่วนที่กู้)
    @test unit_price([0.25], [2.0], [1.0], 0.0, [0.05]) ≈ [1.25 * 2.0]
    @test unit_price([0.25], [2.0], [1.0], 1.0, [0.05])[1] > unit_price([0.25], [2.0], [1.0], 0.0, [0.05])[1]
end

@testset "firm: ค่าจ้างเสนอ (§5.1)" begin
    raise = update_wage_offer([1.0], [3], [0], [0.01], 0.0, [false])
    cut = update_wage_offer([1.0], [0], [2], [0.01], 0.0, [false])
    @test raise[1] > 1.0 > cut[1]
    @test update_wage_offer([1.0], [0], [0], [0.01], 0.0, [false]) == [1.0]            # ไม่มีตำแหน่งว่างหรือปลดคน
    @test update_wage_offer([1.0], [2], [2], [0.01], 0.0, [false])[1] > 1.0            # ตำแหน่งว่างมาก่อนการปลด
    @test update_wage_offer([1.0], [0], [5], [0.9], 0.8, [false])[1] >= 0.8            # ไม่ต่ำกว่าค่าจ้างขั้นต่ำ
    @test idle_firms([0, 3, 0], [0, 0, 2]) == [true, false, false]
    @test update_wage_offer([1.0], [0], [0], [0.01], 0.0, [true])[1] < 1.0             # firm ที่ไม่มีคนเลยลดค่าจ้างเพื่อหลุดสภาวะดูด
end

@testset "firm: กำไร ภาษี และปันผล" begin
    @test weighted_average_cost([50.0], [10.0]) == [5.0] && weighted_average_cost([0.0], [0.0]) == [0.0]
    @test operating_profit([100.0], [60.0]) == [40.0]                      # กำไร = รายรับ − COGS ไม่ใช่ − wage bill
    @test profit_tax([40.0], 0.2) == [8.0] && profit_tax([-40.0], 0.2) == [0.0]   # ขาดทุนไม่ได้คืนภาษี
    @test dividends([40.0], [8.0], 0.5, [1000.0], [100.0], 0.0, 0.0) == [16.0]    # ส่วนแบ่งของกำไรหลังภาษี
    @test dividends([-40.0], [0.0], 0.5, [1000.0], [100.0], 0.0, 0.0) == [0.0]    # ไม่จ่ายจากขาดทุน
    @test dividends([40.0], [8.0], 1.0, [10.0], [100.0], 0.0, 0.0) == [10.0]      # ไม่เกินเงินฝาก
    # ปันผลส่วนเกินสภาพคล่อง: จ่ายเฉพาะเงินฝากที่เกินเป้า
    @test dividends([0.0], [0.0], 0.0, [500.0], [100.0], 0.5, 2.0) ≈ [0.5 * (500.0 - 200.0)]
    @test dividends([0.0], [0.0], 0.0, [150.0], [100.0], 0.5, 2.0) == [0.0]
    @test capacity_utilization([5.0, 5.0, 5.0], [10.0, Inf, 0.0]) == [0.5, 0.0, 0.0]
end

@testset "firm: เครดิตและ labor demand ที่จ่ายได้ (§5.3)" begin
    @test credit_demand([10], [1.0], 0.0, [2.0], [5.0], [0.0])[1] ≈ 10 * 1.0 + 2.0 - 5.0
    @test credit_demand([10], [1.0], 0.0, [0.0], [100.0], [0.0])[1] == 0.0         # เงินฝากพอ → ไม่กู้
    @test credit_demand([10], [1.0], 0.5, [0.0], [10.0], [0.0])[1] > credit_demand([10], [1.0], 0.0, [0.0], [10.0], [0.0])[1]
    @test expected_gross_margin([2.0], [100.0], [1.5]) ≈ [50.0]
    @test firm_net_worth([100.0], [50.0], [30.0], [20.0]) ≈ [140.0]
    @test !is_insolvent([-1e-14], [1000.0], [0.0], [0.0], [0.0])[1]                    # เศษ float ไม่ใช่การล้ม
    @test is_insolvent([-50.0], [10.0], [0.0], [60.0], [0.0])[1]
end

@testset "firm: สินเชื่อลงทุนตามสัดส่วนเป้า θ_I (§5.24)" begin
    # firm เงินฝากล้น: กฎเดิมไม่กู้เลย, θ_I = 0.5 กู้ครึ่งหนึ่งของค่าลงทุน และทั้งหมดเป็นส่วนลงทุน (ผ่อน η_I)
    demand, split = credit_demand_investment_debt([10], [1.0], 0.0, [0.0], [1000.0], [40.0], 0.5)
    @test credit_demand([10], [1.0], 0.0, [0.0], [1000.0], [40.0])[1] == 0.0
    @test demand ≈ [20.0] && split ≈ [1.0]
    # เงินฝากไม่พอ: ส่วน θ_I I^D + ช่องว่างของ (ค่าจ้าง + ส่วนลงทุนที่เหลือ) ช่องว่างแบ่งตามสัดส่วนรายจ่าย
    demand, split = credit_demand_investment_debt([10], [1.0], 0.0, [2.0], [12.0], [40.0], 0.5)
    gap = 10.0 + 20.0 + 2.0 - 12.0
    @test demand ≈ [20.0 + gap]
    @test split ≈ [(20.0 + gap * 20.0 / 30.0) / (20.0 + gap)]
    # θ_I = 0 ให้คำขอและสัดส่วนเท่ากฎเดิมของ §5.12
    demand, split = credit_demand_investment_debt([10], [1.0], 0.2, [3.0], [5.0], [40.0], 0.0)
    @test demand ≈ credit_demand([10], [1.0], 0.2, [3.0], [5.0], [40.0])
    @test split ≈ [40.0 / (12.0 + 40.0)]
    # θ_I = 1: ค่าลงทุนกู้ทั้งก้อน ช่องว่างเหลือเฉพาะค่าจ้าง (ส่วนลงทุนของช่องว่าง = 0)
    demand, split = credit_demand_investment_debt([10], [1.0], 0.0, [0.0], [4.0], [40.0], 1.0)
    @test demand ≈ [46.0] && split ≈ [40.0 / 46.0]
end

@testset "household (§5.2)" begin
    @test update_income_expectation([100.0], [120.0], 0.5) ≈ [110.0]
    @test consumption_budget([1000.0], [1000.0], [100.0], 0.8, 0.1, 0.0) ≈ [0.8 * 100.0 + 0.1 * 1000.0]
    @test consumption_budget([50.0], [1000.0], [100.0], 0.8, 0.1, 0.0) == [50.0]    # ไม่เกินเงินฝากที่มี
    @test consumption_budget([100.0], [0.0], [-100.0], 0.8, 0.1, 0.0)[1] == 0.0     # ไม่ติดลบ
    # wealth ที่ stock-flow norm D = (1−α₁)/α₂ · YD ทำให้งบ = รายได้
    a1, a2, yd = 0.7, 0.2, 100.0
    @test consumption_budget([(1 - a1) / a2 * yd], [(1 - a1) / a2 * yd], [yd], a1, a2, 0.0)[1] ≈ yd
    @test income_propensity(0.8, 1.0, [0.0, 0.01, 10.0]) == [0.8, 0.79, 0.0]       # ออมมากขึ้นเมื่อดอกเบี้ยเงินฝากสูง
    @test income_propensity(0.8, 0.0, [0.05]) == [0.8]                              # ปิด saving channel
    # reservation wage ลดเมื่อว่างงานนาน แต่ไม่ต่ำกว่า benefit
    lowered = decay_reservation_wage([1.0, 1.0, 1.0], [10, 2, 10], [true, true, false], 0.9, 5, [0.5, 0.5, 0.5])
    @test lowered == [0.9, 1.0, 1.0]
    # ปันผลแบ่งตาม wealth; wealth ติดลบ (เศษ float) ไม่ทำให้ส่วนแบ่งติดลบ; ไม่มี wealth เลย → แบ่งเท่ากัน
    @test dividend_shares([100.0, 300.0], nothing) ≈ [0.25, 0.75]
    @test all(>=(0.0), dividend_shares([100.0, -1e-12], nothing))
    @test dividend_shares([0.0, 0.0], nothing) == [0.5, 0.5]
    @test dividend_shares([1.0, 2.0], [0.9, 0.1]) == [0.9, 0.1]                     # น้ำหนักคงที่ของกลุ่มเจ้าของหุ้น
    @test UNEMPLOYED != PUBLIC && UNEMPLOYED < 1 && PUBLIC < 1                      # ค่าสถานะไม่ชนกับ index ของ firm
end

@testset "bank: ทุน สินเชื่อ และอัตราดอกเบี้ย (§5.3)" begin
    @test capital_ratio([10.0, 5.0], [100.0, 0.0]) == [0.1, Inf]                    # ไม่มีสินเชื่อ → ∞
    @test capital_ratio([10.0], [1e-12]) == [Inf]                                    # เศษ float นับเป็นไม่มีสินเชื่อ
    @test lending_capacity([10.0, 10.0, -5.0], [50.0, 200.0, 0.0], 0.1) == [50.0, 0.0, 0.0]
    @test firm_leverage([60.0], [40.0]) == [0.6] && firm_leverage([-1e-12], [10.0]) == [0.0]
    @test leverage_room([10.0], [100.0], 0.5) == [90.0]
    # อัตราเงินกู้ = policy + spread + premium ของทุน + premium ของ leverage (ไม่ติดลบ; bank ทุนดีไม่มี premium)
    @test loan_rate(0.01, 0.005, 0.1, [0.2], 0.2, 0.02, [0.5]) ≈ [0.01 + 0.005 + 0.0 + 0.02 * 0.5]
    @test loan_rate(0.01, 0.005, 0.1, [0.1], 0.2, 0.02, [0.5])[1] > loan_rate(0.01, 0.005, 0.1, [0.2], 0.2, 0.02, [0.5])[1]
    @test loan_rate(-0.5, 0.005, 0.1, [0.2], 0.2, 0.02, [0.5])[1] == 0.0
    @test loan_rate(0.02, 0.005, 0.1, [0.2], 0.2, 0.02, [0.5])[1] > loan_rate(0.01, 0.005, 0.1, [0.2], 0.2, 0.02, [0.5])[1]
    # อัตราเงินฝาก: สภาพคล่องพอ = policy − spread; ขาดสภาพคล่อง → จ่ายเพิ่ม; ไม่ติดลบ; beta ปรับรอบจุดหมุน
    ample = deposit_rate(0.02, 0.005, 0.5, [100.0], [100.0], 0.1, 1.0, 0.02)
    short = deposit_rate(0.02, 0.005, 0.5, [1.0], [100.0], 0.1, 1.0, 0.02)
    @test ample ≈ [0.015] && short[1] > ample[1]
    @test deposit_rate(0.0, 0.005, 0.0, [100.0], [100.0], 0.1, 1.0, 0.0) == [0.0]
    pivot = deposit_rate(0.02, 0.005, 0.0, [100.0], [100.0], 0.1, 0.5, 0.02)        # ที่จุดหมุนอัตราไม่เปลี่ยน
    @test pivot ≈ [0.015]
    @test deposit_rate(0.03, 0.005, 0.0, [100.0], [100.0], 0.1, 0.5, 0.02) ≈ [0.015 + 0.5 * 0.01]
    # corridor ของ CB: reserve < policy < advance
    @test reserve_rate(0.02, 0.005) < 0.02 < advance_rate(0.02, 0.01) && bond_rate(0.02, 0.0) == 0.02
end

@testset "bank: DSCR กำไร ปันผล และการล้ม" begin
    @test service_room([100.0], 2.0, [10.0], [5.0]) == [35.0]
    @test service_room([20.0], 2.0, [10.0], [5.0]) == [0.0]                          # ภาระเดิมเกิน cover แล้ว
    @test service_room([20.0], 0.0, [10.0], [5.0]) == [Inf]                          # ปิด DSCR
    taxable, carry = deduct_loss_carryforward([50.0, -20.0], [30.0, 0.0])
    @test taxable == [20.0, 0.0] && carry == [0.0, 20.0]                             # หักขาดทุนสะสมก่อนภาษี; ขาดทุนใหม่ทบไป
    @test bank_dividends([10.0, 10.0, -5.0], 0.5, [0.2, 0.1, 0.5], 0.15) == [5.0, 0.0, 0.0]
    @test bailout_amount([-10.0, 5.0], [100.0, 100.0], 0.1) == [20.0, 0.0]           # เติมให้ CR ถึงเป้า เฉพาะ bank ที่ล้ม
    @test is_undercapitalised([-1.0, -1e-14], [100.0, 100.0]) == [true, false]
    # bail-in: ตัดเฉพาะ deposit ที่ไม่ได้รับประกัน ตามสัดส่วนเท่ากัน; ตัดหมดเท่าที่มีถ้าไม่พอ
    cut = bail_in_haircuts([100.0, 300.0, 50.0], [1, 1, 2], [0.0, 0.0], 50.0, 2)
    @test cut == [0.0, 0.0, 0.0]
    cut = bail_in_haircuts([100.0, 300.0], [1, 1], [60.0], 50.0, 1)                   # uninsured = 50 + 250
    @test sum(cut) ≈ 60.0 && cut[2] ≈ 5 * cut[1]
    @test sum(bail_in_haircuts([100.0, 300.0], [1, 1], [1e6], 50.0, 1)) ≈ 300.0
    @test all(bail_in_haircuts([40.0], [1], [10.0], 50.0, 1) .== 0.0)                # ใต้เพดานประกัน ไม่ถูกตัด
end

@testset "bill market และ reserves" begin
    @test bill_demand([100.0], [0.0], [200.0], 0.1, 0.05) == [80.0]                  # ซื้อเฉพาะที่เกิน buffer
    @test bill_demand([100.0], [0.0], [200.0], 0.01, 0.1) == [80.0]                  # buffer ≥ reserve requirement
    @test bill_demand([10.0], [5.0], [200.0], 0.1, 0.05) == [0.0]                    # advances ค้างกิน reserves
    bank, cb = allocate_bills(100.0, [30.0, 20.0])
    @test bank == [30.0, 20.0] && cb == 50.0                                         # bank ซื้อก่อน CB ซื้อส่วนที่เหลือ
    bank, cb = allocate_bills(25.0, [30.0, 20.0])
    @test sum(bank) ≈ 25.0 && cb == 0.0 && bank[1] / bank[2] ≈ 1.5                    # ขาดแคลน: แบ่งตามสัดส่วน
    for issue in (0.0, 10.0, 1e5)
        b, c = allocate_bills(issue, [30.0, 20.0, 0.0])
        @test sum(b) + c ≈ issue                                                      # bill ที่ออกมีผู้ถือครบ
    end
    @test_throws ABMEngine.ValueError allocate_bills(-1.0, [1.0])
    @test required_reserves([100.0, -5.0], 0.1) == [10.0, 0.0]
end

@testset "ตลาดแรงงาน (§5.2)" begin
    # samples เป็นเมทริกซ์ (Z, n_households); ผู้หางานเลือกค่าจ้างสูงสุดที่ ≥ reservation wage และยังมีตำแหน่งว่าง
    wage, vac = [1.0, 2.0, 3.0], [1, 1, 1]
    hired = match_labor([1], reshape([1, 2, 3], 3, 1), [0.0], wage, vac)
    @test hired == [3]
    @test match_labor([1], reshape([1, 2, 3], 3, 1), [5.0], wage, vac) == [0]        # ต่ำกว่า reservation → ปฏิเสธ
    @test match_labor([1], reshape([1, 2, 3], 3, 1), [3.0], wage, vac) == [3]        # เท่ากับ reservation → รับ
    @test match_labor([1], reshape([1, 2, 3], 3, 1), [0.0], wage, [1, 1, 0]) == [2]  # ข้าม firm ที่ไม่มีตำแหน่งว่าง
    @test match_labor([1, 2], hcat([3, 2], [3, 2]), [0.0, 0.0], wage, [1, 1, 1]) == [3, 2]   # คนแรกได้ตำแหน่งที่ขาดแคลนก่อน
    @test match_labor([1], reshape([2, 2], 2, 1), [0.0], [1.0, 2.0, 3.0], [1, 1, 1]) == [2]
    g = ABMEngine.make_generator(7, 3, 0)
    for _ in 1:30  # property: ไม่เกินตำแหน่งว่าง ไม่ต่ำกว่า reservation และได้ตัวเลือกที่อยู่ใน sample
        n_h, n_f, z = 40, 6, 3
        samples = reshape(ABMEngine.integers!(g, 0, n_f, z * n_h) .+ 1, z, n_h)
        wage = ABMEngine.uniform!(g, 0.5, 1.5, n_f)
        reservation = ABMEngine.uniform!(g, 0.5, 1.5, n_h)
        vac = ABMEngine.integers!(g, 0, 4, n_f)
        searchers = collect(1:n_h)
        hired = match_labor(searchers, samples, reservation, wage, vac)
        for f in 1:n_f
            @test count(==(f), hired) <= vac[f]
        end
        for (h, f) in zip(searchers, hired)
            f == 0 && continue
            @test f in samples[:, h] && wage[f] >= reservation[h]
        end
    end
    # การปลดคน: ปลดส่วนเกินพอดี ไม่แตะคนว่างงาน/ข้าราชการ ปลดคน priority สูงสุดก่อน
    employer = [1, 1, 1, 2, UNEMPLOYED, PUBLIC, 2]
    fired = select_workers_to_fire(employer, [1, 2], [0.1, 0.9, 0.5, 0.2, 0.0, 0.0, 0.3])
    @test findall(fired) == [2, 3]                                                    # firm 1 ปลด 2 คน: priority 0.9, 0.5
    @test !fired[5] && !fired[6]
    @test !any(select_workers_to_fire([1, 1, 2], [5, 5], [0.1, 0.2, 0.3]))             # ความต้องการแรงงานพอ → ไม่ปลด
    @test !any(select_workers_to_fire([UNEMPLOYED, PUBLIC], [1], [0.0, 0.0]))          # ไม่มีพนักงานเอกชนเลย
end

bincount_by(index, weights, n) = ABMEngine.bincount(index, weights, n)

@testset "ตลาดสินค้า (§5.2)" begin
    price = [1.0, 0.5, 2.0]
    # ผู้ซื้อย้ายไป supplier ที่ถูกกว่ามากเมื่อ draw ต่ำ และอยู่ที่เดิมเมื่อ draw สูง ไม่ย้ายไปที่แพงกว่า
    t = match_goods([1], [10.0], [1], reshape([2], 1, 1), [0.0], price, [100.0, 100.0, 100.0], 1.0)
    @test t[4] == [2] && t[2] == [2]
    t = match_goods([1], [10.0], [1], reshape([2], 1, 1), [0.9999999], price, [100.0, 100.0, 100.0], 1.0)
    @test t[4] == [1]
    t = match_goods([1], [10.0], [1], reshape([3], 1, 1), [0.0], price, [100.0, 100.0, 100.0], 1.0)
    @test t[4] == [1]
    # สินค้าหมด → ไปรายถัดไปที่ถูกที่สุดในกลุ่มที่สุ่มได้; ซื้อไม่ได้เลย → งบไม่ถูกใช้
    t = match_goods([1], [10.0], [1], reshape([2, 3], 2, 1), [0.0], price, [100.0, 0.0, 100.0], 1.0)
    @test t[2] == [3] && t[3] ≈ [5.0]                                                # firm 2 (ถูกสุด) ของหมด → firm 3
    t = match_goods([1], [10.0], [1], reshape([2, 3], 2, 1), [0.0], price, [0.0, 0.0, 0.0], 1.0)
    @test isempty(t[1])
    # ผู้ซื้อก่อนใช้สต็อกที่ผู้ซื้อหลังจะไม่ได้
    t = match_goods([1, 2], [10.0, 10.0], [1, 1], reshape([1, 1], 1, 2), [0.9, 0.9], [1.0], [10.0], 1.0)
    @test sum(t[3]) ≈ 10.0
    g = ABMEngine.make_generator(11, 4, 0)
    for _ in 1:30  # property: ซื้อไม่เกินงบ ไม่เกินสต็อก และจ่ายเฉพาะ supplier ในกลุ่มที่สุ่มหรือเดิม
        n_h, n_f, z = 50, 5, 3
        buyers = collect(1:n_h)
        budget = ABMEngine.uniform!(g, 0.0, 20.0, n_h)
        supplier = ABMEngine.integers!(g, 0, n_f, n_h) .+ 1
        candidates = reshape(ABMEngine.integers!(g, 0, n_f, z * n_h) .+ 1, z, n_h)
        draw = ABMEngine.random!(g, n_h)
        p = ABMEngine.uniform!(g, 0.5, 2.0, n_f)
        stock = ABMEngine.uniform!(g, 0.0, 30.0, n_f)
        b, s, q, _ = match_goods(buyers, budget, supplier, candidates, draw, p, stock, 2.0)
        @test all(bincount_by(s, q, n_f) .<= stock .+ 1e-9)
        @test all(bincount_by(b, q .* p[s], n_h) .<= budget .+ 1e-9)
    end
    units, revenue = sales_by_firm([1, 1, 3], [2.0, 3.0, 1.0], [1.0, 9.0, 4.0])
    @test units == [5.0, 0.0, 1.0] && revenue == [5.0, 0.0, 4.0]
    @test eltype(sales_by_firm(Int[], Float64[], [1.0, 2.0])[1]) == Float64             # ไม่มีการซื้อขายเลยก็ยังเป็น float
end

@testset "ตลาดสินเชื่อ (§5.3)" begin
    # firm 1 เจอ bank 1,2: ขอจาก bank ที่ดอกเบี้ยต่ำสุดก่อน; วงเงินหมดก็ไป bank ถัดไป
    cands, offer = reshape([1, 2], 2, 1), reshape([0.03, 0.01], 2, 1)
    f, b, a, r = match_credit([1], [100.0], cands, offer, [Inf], [Inf], [1000.0, 1000.0], [0.1])
    @test b == [2] && a == [100.0] && r == [0.01]
    f, b, a, r = match_credit([1], [100.0], cands, offer, [Inf], [Inf], [1000.0, 60.0], [0.1])
    @test b == [2, 1] && a == [60.0, 40.0]
    # DSCR room ใช้พอดี: x (r + 1/η) = room
    f, b, a, r = match_credit([1], [100.0], reshape([1], 1, 1), reshape([0.02], 1, 1), [3.0], [Inf], [1000.0], [0.1])
    @test a[1] * (0.02 + 0.1) ≈ 3.0
    # leverage room จำกัดยอดรวมข้าม bank; ไม่มีที่ว่างก็ไม่ปล่อย; bank ที่สุ่มเจอซ้ำถูกขอครั้งเดียว
    f, b, a, r = match_credit([1], [100.0], cands, offer, [Inf], [70.0], [1000.0, 1000.0], [0.1])
    @test sum(a) ≈ 70.0
    @test isempty(match_credit([1], [100.0], cands, offer, [Inf], [0.0], [1000.0, 1000.0], [0.1])[1])
    f, b, a, r = match_credit([1], [100.0], reshape([2, 2], 2, 1), reshape([0.01, 0.01], 2, 1), [Inf], [Inf], [1000.0, 1000.0], [0.1])
    @test b == [2] && a == [100.0]
    # firm ก่อนใช้วงเงิน bank ที่ firm หลังจะไม่เหลือ
    f, b, a, r = match_credit([1, 2], [80.0, 80.0], reshape([1, 1], 1, 2), reshape([0.01, 0.01], 1, 2),
                              [Inf, Inf], [Inf, Inf], [100.0], [0.1, 0.1])
    @test a == [80.0, 20.0]
end

@testset "กฎนโยบาย (§5.4, §5.5)" begin
    cb = with(:central_bank; rule="fixed", policy_rate_annual=0.03)
    @test monetary_rate(cb, 0.05, 0.1, 0.2) == 0.03                                   # fixed ไม่สนใจเศรษฐกิจ
    cb = with(:central_bank; rule="taylor", smoothing=0.0, natural_rate_annual=0.02, inflation_target_annual=0.02,
              taylor_inflation_weight=1.5, taylor_unemployment_weight=0.5, natural_unemployment=0.07)
    @test monetary_rate(cb, 0.0, 0.02, 0.07) ≈ 0.04                                   # เป้าตรง → อัตราเป็นกลาง
    @test monetary_rate(cb, 0.0, 0.03, 0.07) ≈ 0.04 + 1.5 * 0.01                      # เงินเฟ้อสูงกว่าเป้า → ขึ้น φπ ต่อจุด
    @test monetary_rate(cb, 0.0, 0.02, 0.09) ≈ 0.04 - 0.5 * 0.02                      # ว่างงานสูง → ลด
    @test monetary_rate(cb, 0.0, NaN, 0.07) ≈ 0.04                                    # ยังไม่มีราคาครบปี → ไม่ตอบสนองต่อเงินเฟ้อ
    @test monetary_rate(with(:central_bank; rule="taylor", smoothing=0.0, natural_rate_annual=0.0,
                             inflation_target_annual=0.0, taylor_inflation_weight=1.5,
                             taylor_unemployment_weight=0.5, natural_unemployment=0.07), 0.0, -0.1, 0.5) == 0.0   # ไม่ติดลบ
    smooth = with(:central_bank; rule="taylor", smoothing=0.8, natural_rate_annual=0.02, inflation_target_annual=0.02,
                  taylor_inflation_weight=1.5, taylor_unemployment_weight=0.5, natural_unemployment=0.07)
    @test monetary_rate(smooth, 0.01, 0.02, 0.07) ≈ 0.8 * 0.01 + 0.2 * 0.04             # ปรับบางส่วนเข้าหาเป้า
    @test_throws ABMEngine.UnsupportedFeature monetary_rate(with(:central_bank; rule="future_rate"), 0.0, 0.0, 0.0)

    gov = with(:government; fiscal_rule="none", public_employment_share=0.2)
    @test fiscal_public_share(gov, 0.35, 5.0, 0.0) == 0.2                             # none ใช้สัดส่วนใน config เสมอ
    gov = with(:government; fiscal_rule="debt_target", public_employment_share=0.2, public_employment_max_share=0.4,
               fiscal_adjustment_speed=0.1, debt_target_ratio=0.5)
    @test fiscal_public_share(gov, 0.2, 0.8, 0.0) < 0.2 < fiscal_public_share(gov, 0.2, 0.2, 0.0)
    @test fiscal_public_share(gov, 0.2, 100.0, 0.0) == 0.0 && fiscal_public_share(gov, 0.2, -100.0, 0.0) == 0.4
    @test fiscal_public_share(gov, 0.2, NaN, 0.0) == 0.2                              # ยังไม่มีสัญญาณ → ไม่เปลี่ยน
    gov = with(:government; fiscal_rule="deficit_cap", public_employment_share=0.2, fiscal_adjustment_speed=0.1,
               deficit_cap_ratio=0.03)
    @test fiscal_public_share(gov, 0.2, 0.0, 0.08) < 0.2
    @test fiscal_public_share(gov, 0.15, 0.0, -0.5) == 0.2                            # กลับมาจ้างได้แต่ไม่เกินฐาน
    @test_throws ABMEngine.UnsupportedFeature fiscal_public_share(with(:government; fiscal_rule="future_fiscal"), 0.2, 0.0, 0.0)

    # การจ้างงานภาครัฐ
    @test public_job_target(0.2, 1000) == 200
    hired, fired = split_public_employment([false, false, false, false], [true, true, false, true], 2, [0.3, 0.1, 0.0, 0.2])
    @test hired == [2, 4] && isempty(fired)                                           # จ้างคนว่างงานตามลำดับ priority
    hired, _ = split_public_employment([false, false], [true, false], 5, [0.0, 0.0])
    @test hired == [1]                                                                # คนว่างไม่พอ → จ้างเท่าที่มี
    _, fired = split_public_employment([true, true, true], [false, false, false], 1, [0.3, 0.1, 0.2])
    @test fired == [2, 3]
    hired, fired = split_public_employment([true, true], [false, false], 2, [0.0, 0.0])
    @test isempty(hired) && isempty(fired)
end

@testset "intervention: ช่วงเวลาที่มีผลและตารางของ config" begin
    items = [ABMEngine.Intervention("government.income_tax_rate", 10, nothing, 0.3),
             ABMEngine.Intervention("central_bank.policy_rate_annual", 5, 8, 0.05)]
    @test ABMEngine.active_interventions(items, 4) == Int[]
    @test ABMEngine.active_interventions(items, 5) == [2]
    @test ABMEngine.active_interventions(items, 8) == Int[]                           # end ไม่รวม (ชั่วคราวแล้วกลับ)
    @test ABMEngine.active_interventions(items, 12) == [1]
end

@testset "metric: Gini และ excess kurtosis ของการเติบโตยอดขาย (§7.2 ข้อ 9)" begin
    using ABMEngine: gini, firm_growth_kurtosis
    @test gini([1.0, 1.0, 1.0, 1.0]) ≈ 0.0 atol = 1e-12
    @test gini([0.0, 0.0, 0.0, 10.0]) ≈ 0.75           # ทุกอย่างอยู่กับคนเดียวจาก 4 คน: (n−1)/n
    @test gini([-5.0, 2.0, 2.0]) ≈ gini([0.0, 2.0, 2.0])  # ค่าติดลบถูกตัดเป็น 0
    @test gini(Float64[]) == 0.0 && gini([0.0, 0.0]) == 0.0

    previous = ones(4000)
    g = ABMEngine.NumpyRNG.make_generator(1, 0, 0)
    u1, u2 = ABMEngine.NumpyRNG.random!(g, 4000), ABMEngine.NumpyRNG.random!(g, 4000)
    z = @. sqrt(-2 * log(1 - u1)) * cos(2π * u2)    # Box–Muller: normal มาตรฐาน
    normal = exp.(0.1 .* z)
    @test abs(firm_growth_kurtosis(normal, previous)) < 0.3
    # หางหนัก: firm ส่วนน้อยโตหรือหดแรง → excess kurtosis > 1
    heavy = ones(4000)
    heavy[1:40] .= 20.0
    heavy[41:80] .= 0.05
    @test firm_growth_kurtosis(heavy, previous) > 1.0
    # เฉพาะ firm ที่ขาย > 0 ทั้งสองไตรมาสนับ และน้อยกว่า 4 ราย = NaN
    sales = [1.0, 2.0, 0.0, 3.0, 4.0, 5.0]
    last_period = [1.0, 1.0, 1.0, 0.0, 2.0, 1.0]
    @test isfinite(firm_growth_kurtosis(sales, last_period))
    @test isnan(firm_growth_kurtosis(sales[1:3], last_period[1:3]))
    @test isnan(firm_growth_kurtosis(fill(2.0, 10), ones(10)))   # โตเท่ากันหมด: ไม่มีการกระจาย
end

# ---------------------------------------------------------------------------
# sub-agent ของ household, firm, bank (Plan.md §5.18: ตัวเลือกที่เพิ่มหลัง freeze)
# ---------------------------------------------------------------------------

@testset "sub-agent: เลขสุ่มปกติและ stream ใหม่" begin
    z = ABMEngine.normals!(make_generator(3, ABMEngine.STREAM_IDS.FIRM_HETEROGENEITY, 0), 20000)
    @test abs(sum(z) / length(z)) < 0.03
    @test 0.97 < sqrt(sum(abs2, z) / length(z)) < 1.03
    again = ABMEngine.normals!(make_generator(3, ABMEngine.STREAM_IDS.FIRM_HETEROGENEITY, 0), 20000)
    @test z == again                      # ทำซ้ำได้
    other = ABMEngine.normals!(make_generator(3, ABMEngine.STREAM_IDS.FIRM_TIMING, 0), 20000)
    @test z != other                      # stream ต่างกันได้เลขต่างกัน
    # stream เดิมไม่ถูกเปลี่ยนเลข (เพิ่มต่อท้ายเท่านั้น)
    @test ABMEngine.STREAM_IDS.FIRM_SHOCKS == 1 && ABMEngine.STREAM_IDS.HOUSEHOLD_HETEROGENEITY == 13
end

@testset "firm: Calvo ปรับด้วยความน่าจะเป็น θ และผู้ที่ไม่ปรับคงค่าเดิม (§5.18.1)" begin
    u = [0.05, 0.29, 0.30, 0.31, 0.99]
    adjust = ABMEngine.adjusts_now(u, 0.3)
    @test adjust == [true, true, false, false, false]
    @test ABMEngine.adjusts_now(u, 1.0) == trues(5)  # θ = 1 ปรับทุกราย
    @test ABMEngine.hold_unless(adjust, fill(2.0, 5), fill(1.0, 5)) == [2.0, 2.0, 1.0, 1.0, 1.0]
    g = make_generator(1, ABMEngine.STREAM_IDS.FIRM_TIMING, 0)
    @test abs(count(ABMEngine.adjusts_now(random!(g, 50000), 0.3)) / 50000 - 0.3) < 0.01
end

@testset "firm: productivity ต่างกัน ค่าเฉลี่ยตอนเริ่มเท่าเดิมเสมอ (§5.18.2)" begin
    z = ABMEngine.normals!(make_generator(2, ABMEngine.STREAM_IDS.FIRM_HETEROGENEITY, 0), 100)
    multiplier = ABMEngine.productivity_multipliers(z, 0.3)
    @test isapprox(sum(multiplier) / 100, 1.0; atol=1e-12)
    @test 0.25 < (sqrt(sum(abs2, log.(multiplier) .- sum(log.(multiplier)) / 100) / 99)) < 0.35
    @test all(ABMEngine.productivity_multipliers(z, 0.0) .== 1.0)
    # firm เข้าใหม่: ค่าคาดหวังเท่า a
    big = ABMEngine.normals!(make_generator(2, ABMEngine.STREAM_IDS.FIRM_HETEROGENEITY, 1), 200000)
    @test isapprox(sum(ABMEngine.entrant_productivity(1.5, big, 0.4)) / length(big), 1.5; rtol=0.01)
end

@testset "household: อัตราออมต่างกัน รักษาค่าเฉลี่ยถ่วงรายได้ (§5.18.3)" begin
    n = 500
    z = ABMEngine.normals!(make_generator(4, ABMEngine.STREAM_IDS.HOUSEHOLD_SAVING, 0), n)
    income = 1.0 .+ random!(make_generator(4, 98, 0), n)
    alpha1 = 0.9
    scale = ABMEngine.dispersed_mpc_scale(ones(n), alpha1, income, 0.5, z)
    @test scale !== nothing
    saving = 1.0 .- alpha1 .* scale
    weight = income ./ sum(income)
    @test isapprox(sum(weight .* saving), 1.0 - alpha1; atol=1e-12)   # อัตราออมเฉลี่ยถ่วงรายได้คงเดิม
    @test maximum(saving) > 2 * minimum(saving)                       # แต่ต่างกันรายคน
    @test all(ABMEngine.dispersed_mpc_scale(ones(n), alpha1, income, 0.0, z) .≈ 1.0)  # σ = 0 = เหมือนกัน
    # σ ใหญ่จนอัตราออมของบางคนเกิน 1 → ปฏิเสธ (คืน nothing)
    @test ABMEngine.dispersed_mpc_scale(ones(n), 0.5, income, 3.0, z) === nothing
    # ฐานออมเต็ม (α₁ = 0) แล้วกระจายอัตราออม: บางคนต้องออมเกิน 100% → ปฏิเสธ
    @test ABMEngine.dispersed_mpc_scale(zeros(n), alpha1, income, 0.5, z) === nothing
end

@testset "bank: ขนาดและส่วนต่างอัตราเงินกู้ต่างกัน (§5.18.4)" begin
    z = ABMEngine.normals!(make_generator(6, ABMEngine.STREAM_IDS.BANK_HETEROGENEITY, 0), 8)
    weights = ABMEngine.bank_size_weights(z, 1.0)
    @test isapprox(sum(weights), 1.0; atol=1e-14) && maximum(weights) > 2 * minimum(weights)
    @test all(ABMEngine.bank_size_weights(z, 0.0) .≈ 1 / 8)
    # inverse CDF: ความถี่ที่เลือกตรงกับน้ำหนัก และเลขสุ่มเดียวกันได้ bank เดิม
    u = random!(make_generator(6, ABMEngine.STREAM_IDS.BANK_HETEROGENEITY, 1), 200000)
    chosen = ABMEngine.weighted_bank(u, weights)
    @test all(1 .<= chosen .<= 8)
    share = [count(==(b), chosen) / length(chosen) for b in 1:8]
    @test maximum(abs.(share .- weights)) < 0.01
    @test ABMEngine.weighted_bank([0.0, 1.0 - 1e-16], [0.5, 0.5]) == [1, 2]
    offset = ABMEngine.loan_spread_offsets(z, 0.002)
    @test abs(sum(offset)) < 1e-15 && maximum(offset) > 0 > minimum(offset)
end

@testset "firm: หนี้และเงินฝากเริ่มต้นต่างกัน ผลรวมต่อชนิดคงเดิม (§5.18.5)" begin
    is_capital = [falses(30); trues(6)]
    z = ABMEngine.normals!(make_generator(8, ABMEngine.STREAM_IDS.FIRM_FINANCE, 0), 36)
    multiplier = ABMEngine.financial_multipliers(z, 0.5, is_capital)
    @test isapprox(sum(multiplier[1:30]) / 30, 1.0; atol=1e-12)    # C-firm เฉลี่ย 1
    @test isapprox(sum(multiplier[31:36]) / 6, 1.0; atol=1e-12)    # K-firm เฉลี่ย 1 แยกกัน
    @test maximum(multiplier[1:30]) > 2 * minimum(multiplier[1:30])
    @test all(ABMEngine.financial_multipliers(z, 0.0, is_capital) .== 1.0)
    @test ABMEngine.STREAM_IDS.FIRM_FINANCE == 18
end

@testset "household: ทักษะรายคน ค่าเฉลี่ยของกลุ่มอ้างอิง = 1 และจับคู่/ปลดตามค่าจ้างที่จ่ายไหว (§5.18.6)" begin
    z = ABMEngine.normals!(make_generator(6, ABMEngine.STREAM_IDS.HOUSEHOLD_SKILL, 0), 400)
    reference = collect(1:300)
    skill = ABMEngine.skill_levels(z, 0.62, reference)
    @test isapprox(sum(skill[reference]) / length(reference), 1.0; atol=1e-12)
    @test 0.5 < ABMEngine.npstd(log.(skill)) < 0.75
    @test all(ABMEngine.skill_levels(z, 0.0, reference) .== 1.0)       # σ = 0 → ทุกคน 1

    # firm 1 เสนอ 10 firm 2 เสนอ 8: คนทักษะ 2 ต้องการค่าจ้าง ≥ 18 → รับเฉพาะ firm 1 (20) แม้ firm 2 มาก่อน
    samples = reshape([2, 1], 2, 1)
    hired = ABMEngine.match_labor([1], samples, [18.0], [10.0, 8.0], [1, 1]; skill=[2.0])
    @test hired == [1]
    @test ABMEngine.match_labor([1], samples, [21.0], [10.0, 8.0], [1, 1]; skill=[2.0]) == [0]  # ไม่ถึง reservation
    # ไม่มีทักษะ = กฎเดิม
    @test ABMEngine.match_labor([1], samples, [9.0], [10.0, 8.0], [1, 1]) == [1]

    # วงเงินค่าจ้าง: firm 1 เหลือ 15 จ้างคนทักษะ 2 (ค่าจ้าง 20) ไม่ได้ → ไม่จ้าง และบันทึกว่าติดเพดาน
    blocked = [false, false]
    hired = ABMEngine.match_labor([1], reshape([1, 1], 2, 1), [0.0], [10.0, 8.0], [1, 1];
                                  skill=[2.0], payroll_room=[15.0, 0.0], blocked=blocked)
    @test hired == [0] && blocked == [true, false]
    @test ABMEngine.match_labor([1], reshape([1, 1], 2, 1), [0.0], [10.0, 8.0], [1, 1];
                                skill=[2.0], payroll_room=[20.0, 0.0]) == [1]    # พอดีวงเงิน = จ้างได้

    # ปลดตามวงเงิน: 3 คนใน firm เดียว ต้องการเก็บ 3 แต่ค่าจ้าง 4, 4, 1 กับวงเงิน 6 → คนที่ priority สูงสุดคนแรกที่เกินวงเงินถูกปลด
    employer = [1, 1, 1]
    priority = [0.1, 0.2, 0.3]
    fired = ABMEngine.select_workers_to_fire(employer, [3], priority; cost=[4.0, 4.0, 1.0], budget=[6.0])
    @test fired == [false, true, false]       # เก็บคน 1 (4) ปลดคน 2 (เกินวงเงิน) แล้วเก็บคน 3 (1) ที่ถูกกว่า
    @test ABMEngine.select_workers_to_fire(employer, [3], priority) == [false, false, false]
end

@testset "ภาษี: ค่าจ้างอัตราก้าวหน้า 2 ขั้น และภาษีรายได้จากทุนที่แยกอัตรา (§5.20)" begin
    flat = (income_tax_rate=0.2,)                       # ไม่มี field ใหม่ (job ของ golden) = ภาษีอัตราเดียว
    gross = [50.0, 100.0, 300.0]
    @test ABMEngine.wage_income_tax(flat, gross, 100.0) == 0.2 .* gross
    off = (income_tax_rate=0.2, income_tax_top_surcharge=0.0, income_tax_threshold=1.5)
    @test ABMEngine.wage_income_tax(off, gross, 100.0) == 0.2 .* gross   # τ_top = 0 เหมือนเดิมทุกบิต

    progressive = (income_tax_rate=0.2, income_tax_top_surcharge=0.3, income_tax_threshold=1.5)
    tax = ABMEngine.wage_income_tax(progressive, gross, 100.0)           # เกณฑ์ = 1.5 · 100 = 150
    @test tax[1] == 0.2 * 50.0 && tax[2] == 0.2 * 100.0                  # ต่ำกว่าเกณฑ์: อัตราฐาน
    @test tax[3] ≈ 0.2 * 300.0 + 0.3 * (300.0 - 150.0)                   # ส่วนที่เกินเกณฑ์เสียเพิ่ม
    @test tax[3] / gross[3] > tax[2] / gross[2]                          # อัตราเฉลี่ยเพิ่มตามรายได้
    @test ABMEngine.wage_income_tax(progressive, gross, 200.0)[3] ≈ 0.2 * 300.0   # เกณฑ์ขยับตามค่าจ้างอ้างอิง

    @test ABMEngine.capital_income_tax_rate(flat) == 0.2
    @test ABMEngine.capital_income_tax_rate((income_tax_rate=0.2, capital_income_tax_premium=0.0)) == 0.2
    @test ABMEngine.capital_income_tax_rate((income_tax_rate=0.2, capital_income_tax_premium=0.15)) ≈ 0.35
end

@testset "household: ทักษะเสื่อมเมื่อว่างงาน ฟื้นเมื่อมีงาน ไม่ต่ำกว่าพื้น (§5.21)" begin
    cfg = (skill_decay_rate=0.1, skill_recovery_rate=0.25, skill_floor=0.5)
    base = [1.0, 2.0, 1.0]
    hh = (employer=[ABMEngine.UNEMPLOYED, 3, ABMEngine.PUBLIC], skill=[1.0, 1.0, 0.6], skill_base=base)
    ABMEngine.decay_skill!(hh, cfg)
    @test hh.skill[1] ≈ 0.9                    # ว่างงาน: ลง 10%
    @test hh.skill[2] ≈ 1.0 + 0.25 * (2.0 - 1.0)   # มีงาน: ฟื้นเข้าหาทักษะตั้งต้น 25% ของส่วนที่หาย
    @test hh.skill[3] ≈ 0.6 + 0.25 * (1.0 - 0.6)   # ข้าราชการก็ฟื้น
    for _ in 1:50
        hh.employer[1] = ABMEngine.UNEMPLOYED
        ABMEngine.decay_skill!(hh, cfg)
    end
    @test hh.skill[1] ≈ 0.5 * base[1]          # ว่างงานนานไม่ต่ำกว่า φ · ทักษะตั้งต้น
    @test all(hh.skill .<= base .+ 1e-12)      # ฟื้นไม่เกินทักษะตั้งต้น
    off = (employer=[ABMEngine.UNEMPLOYED], skill=[1.0], skill_base=nothing)
    ABMEngine.decay_skill!(off, cfg)
    @test off.skill == [1.0]                   # ปิด (skill_base = nothing) = ไม่แตะอะไร
end

@testset "firm: กฎ investment ตัดรายได้ดอกเบี้ยเงินฝากและถ่วงภาระดอกเบี้ยตามหนี้ (§5.12.1)" begin
    ocf, di = [10.0, 4.0], [3.0, 0.5]
    @test ABMEngine.investment_cash_flow(ocf, di, false) === ocf        # ปิด = ไม่แตะอะไร (เดิมทุกบิต)
    @test ABMEngine.investment_cash_flow(ocf, di, true) == [7.0, 3.5]   # ตัดดอกเบี้ยเงินฝาก
    args = (target_profit_rate=0.04, reference_loan_rate=0.01, target_utilization=0.8,
            profit_weight=0.01, utilization_weight=0.02)
    g(; kw...) = ABMEngine.desired_capacity_growth([0.04, 0.04], [0.8, 0.8], 0.03; args..., kw...)
    @test g() == g(leverage=[0.0, 0.5], leverage_weight=0.0)            # β = 0 = เดิมทุกบิต
    @test g(leverage=[0.0, 0.5], leverage_weight=0.0)[1] == g()[1]
    on = g(leverage=[0.0, 0.5], leverage_weight=4.0)
    @test on[1] == g()[1]                                               # firm ไม่มีหนี้ไม่เปลี่ยน
    @test on[2] ≈ g()[2] - 0.01 * 4.0 * 0.5 * (0.03 - 0.01) / 0.04      # firm เป็นหนี้ลดตาม β (L/V)(r^L − r^L₀)
    flat = ABMEngine.desired_capacity_growth([0.04, 0.04], [0.8, 0.8], 0.01; args..., leverage=[0.0, 0.5], leverage_weight=4.0)
    @test flat[1] == flat[2]                                            # r^L = r^L₀ → ไม่กระทบ steady state
end

@testset "shock ร่วมของการบริโภค: งบคูณ κ ไม่คูณสินเชื่อ และ z, κ ตามสมการ (§5.22)" begin
    budget(; kw...) = consumption_budget([1000.0], [1000.0], [100.0], 0.8, 0.1, 5.0; kw...)
    # sentiment = nothing หรือ 1.0 ได้งบเท่ากับสมการเดิมทุกบิต (เปิดตัวเลือกด้วย κ = 1 ไม่เปลี่ยนอะไร)
    @test budget(sentiment=1.0) == budget() == [0.8 * 100.0 + 0.1 * 1000.0 + 5.0]
    # κ คูณเฉพาะส่วนรายได้ + wealth ไม่คูณสินเชื่อใหม่ (ψ x)
    @test budget(sentiment=1.1) ≈ [1.1 * (0.8 * 100.0 + 0.1 * 1000.0) + 5.0]
    @test budget(sentiment=0.9) ≈ [0.9 * (0.8 * 100.0 + 0.1 * 1000.0) + 5.0]
    # ผลของตลาดหุ้น (ε G) อยู่ในวงเล็บที่ถูกคูณ
    gain = [200.0]
    @test budget(equity_gain=gain, equity_effect=0.5, sentiment=1.1) ≈
          [1.1 * (0.8 * 100.0 + 0.1 * (1000.0 + 0.5 * 200.0)) + 5.0]
    @test budget(equity_gain=gain, equity_effect=0.5, sentiment=1.0) == budget(equity_gain=gain, equity_effect=0.5)
    # ยังไม่เกินเงินฝากที่มี (shock บวกไม่ทำให้ใช้เกินเงินฝาก) และไม่ติดลบ (shock ลบหรือรายได้ติดลบ)
    @test consumption_budget([50.0], [1000.0], [100.0], 0.8, 0.1, 0.0; sentiment=2.0) == [50.0]
    @test consumption_budget([100.0], [0.0], [-100.0], 0.8, 0.1, 0.0; sentiment=0.5)[1] == 0.0

    # เปิดเมื่อ config มี section และ σ_z > 0 เท่านั้น (config ของ golden job ไม่มี section นี้)
    on = merge(BASE_CONFIG, (aggregate_shock=(consumption_sigma=0.02, consumption_persistence=0.9),))
    zero = merge(BASE_CONFIG, (aggregate_shock=(consumption_sigma=0.0, consumption_persistence=0.9),))
    @test ABMEngine.consumption_shock_enabled(on)
    @test !ABMEngine.consumption_shock_enabled(zero)
    @test !ABMEngine.consumption_shock_enabled(BASE_CONFIG)

    # z_t = ρ z_{t−1} + σ ε และ κ = exp(z − Var(z)/2)
    @test ABMEngine.update_aggregate_shock(0.01, 0.9, 0.02, 1.5) ≈ 0.9 * 0.01 + 0.02 * 1.5
    @test ABMEngine.update_aggregate_shock(0.01, 0.9, 0.02, 0.0) ≈ 0.009
    @test ABMEngine.consumption_sentiment(0.0, 0.9, 0.02) ≈ exp(-0.5 * 0.02^2 / (1 - 0.9^2))
    @test ABMEngine.consumption_sentiment(0.03, 0.9, 0.02) > 1.0 > ABMEngine.consumption_sentiment(-0.03, 0.9, 0.02)

    # เส้นทางจริงจาก stream AGGREGATE_SHOCK (1 ค่าต่อไตรมาส): ความแปรปรวนของ z ใกล้ σ²/(1 − ρ²) และ E[κ] ≈ 1
    ρ, σ, n = 0.9, 0.02, 60_000
    z = zeros(n + 1)
    for t in 1:n
        ε = ABMEngine.normals!(ABMEngine.make_generator(11, ABMEngine.STREAM_IDS.AGGREGATE_SHOCK, t), 1)[1]
        z[t+1] = ABMEngine.update_aggregate_shock(z[t], ρ, σ, ε)
    end
    burned = z[1001:end]
    @test isapprox(sum(abs2, burned) / length(burned), σ^2 / (1 - ρ^2); rtol=0.1)
    kappa = ABMEngine.consumption_sentiment.(burned, ρ, σ)
    @test isapprox(sum(kappa) / length(kappa), 1.0; atol=0.003)
    # เลขสุ่มผูกกับ (seed, ไตรมาส): ซ้ำได้ และไม่เหมือนไตรมาส/seed อื่น
    draw(seed, t) = ABMEngine.normals!(ABMEngine.make_generator(seed, ABMEngine.STREAM_IDS.AGGREGATE_SHOCK, t), 1)[1]
    @test draw(11, 5) == draw(11, 5) && draw(11, 5) != draw(11, 6) && draw(11, 5) != draw(12, 5)
    @test ABMEngine.STREAM_IDS.AGGREGATE_SHOCK == 20  # ต่อท้ายตารางเดิม ห้ามเปลี่ยนเลข
end

@testset "shock ของแผนลงทุน: λ คูณเฉพาะแผนปกติ ไม่คูณกฎกันตัน และ ζ, λ ตามสมการ (§5.22.1)" begin
    growth, capital, retiring, required = [0.02, 0.02], [100.0, 10.0], [1.0, 0.0], [100.0, 100.0]
    plan(; kw...) = ABMEngine.desired_investment_units(growth, capital, retiring, required, 0.5; kw...)
    # sentiment = nothing หรือ 1.0 ได้แผนเท่าสมการเดิมทุกบิต
    @test plan(sentiment=1.0) == plan()
    # firm 1 (ทุนพอ): แผนปกติ max(0, g K + K^obs) = 0.02·100 + 1 = 3 ถูกคูณ λ
    @test plan(sentiment=1.2)[1] ≈ 1.2 * 3.0
    @test plan(sentiment=0.8)[1] ≈ 0.8 * 3.0
    # firm 2 (ทุน < ε K*): กฎกันตัน max(0, K* − K) = 90 ไม่ถูกคูณ λ
    @test plan()[2] == 90.0
    @test plan(sentiment=1.2)[2] == 90.0
    @test plan(sentiment=0.5)[2] == 90.0
    # แผนปกติติดลบ (ขายทุนไม่ได้) ยังเป็น 0 ไม่ว่า λ เท่าไร
    @test ABMEngine.desired_investment_units([-0.5], [10.0], [0.0], [10.0], 0.5; sentiment=3.0) == [0.0]

    # เปิดเมื่อ config มี section และ σ_I > 0 เท่านั้น แยกจาก shock การบริโภค
    inv = merge(BASE_CONFIG, (aggregate_shock=(consumption_sigma=0.0, consumption_persistence=0.9,
                                               investment_sigma=0.04, investment_persistence=0.9),))
    both = merge(BASE_CONFIG, (aggregate_shock=(consumption_sigma=0.02, consumption_persistence=0.9,
                                                investment_sigma=0.04, investment_persistence=0.9),))
    old = merge(BASE_CONFIG, (aggregate_shock=(consumption_sigma=0.02, consumption_persistence=0.9),))
    @test ABMEngine.investment_shock_enabled(inv) && !ABMEngine.consumption_shock_enabled(inv)
    @test ABMEngine.investment_shock_enabled(both) && ABMEngine.consumption_shock_enabled(both)
    @test !ABMEngine.investment_shock_enabled(old)          # config ที่ไม่มีฟิลด์ σ_I (ก่อน §5.22.1) = ปิด
    @test !ABMEngine.investment_shock_enabled(BASE_CONFIG)

    # ζ_t = ρ ζ_{t−1} + σ η และ λ = exp(ζ − Var(ζ)/2)
    @test ABMEngine.update_investment_shock(0.01, 0.9, 0.04, 1.5) ≈ 0.9 * 0.01 + 0.04 * 1.5
    @test ABMEngine.investment_sentiment(0.0, 0.9, 0.04) ≈ exp(-0.5 * 0.04^2 / (1 - 0.9^2))
    @test ABMEngine.investment_sentiment(0.05, 0.9, 0.04) > 1.0 > ABMEngine.investment_sentiment(-0.05, 0.9, 0.04)

    # เส้นทางจริงจาก stream INVESTMENT_SHOCK: ความแปรปรวนของ ζ ใกล้ σ²/(1 − ρ²), E[λ] ≈ 1
    ρ, σ, n = 0.9, 0.04, 60_000
    ζ = zeros(n + 1)
    for t in 1:n
        η = ABMEngine.normals!(ABMEngine.make_generator(11, ABMEngine.STREAM_IDS.INVESTMENT_SHOCK, t), 1)[1]
        ζ[t+1] = ABMEngine.update_investment_shock(ζ[t], ρ, σ, η)
    end
    burned = ζ[1001:end]
    @test isapprox(sum(abs2, burned) / length(burned), σ^2 / (1 - ρ^2); rtol=0.1)
    @test isapprox(sum(ABMEngine.investment_sentiment.(burned, ρ, σ)) / length(burned), 1.0; atol=0.006)
    # η อิสระจาก ε: คนละ stream ได้เลขคนละชุด (z_t ไม่เปลี่ยนเมื่อสลับ σ_I) และผูกกับ (seed, ไตรมาส)
    draw(seed, t, stream) = ABMEngine.normals!(ABMEngine.make_generator(seed, stream, t), 1)[1]
    @test draw(11, 5, ABMEngine.STREAM_IDS.INVESTMENT_SHOCK) == draw(11, 5, ABMEngine.STREAM_IDS.INVESTMENT_SHOCK)
    @test draw(11, 5, ABMEngine.STREAM_IDS.INVESTMENT_SHOCK) != draw(11, 5, ABMEngine.STREAM_IDS.AGGREGATE_SHOCK)
    @test draw(11, 5, ABMEngine.STREAM_IDS.INVESTMENT_SHOCK) != draw(11, 6, ABMEngine.STREAM_IDS.INVESTMENT_SHOCK)
    @test ABMEngine.STREAM_IDS.INVESTMENT_SHOCK == 21  # ต่อท้ายตารางเดิม ห้ามเปลี่ยนเลข
end

@testset "fire sale: ความลึกของตลาด ส่วนลดเพิ่มตามปริมาณที่ขายพร้อมกัน (§5.15.1)" begin
    ι, κ, s0, ιmax = 0.5, 50.0, 0.006, 0.95
    # κ = 0 → ι คงที่ตรงเดิมทุกบิต ไม่ว่าปริมาณจะเท่าไร (รวมกรณีหาร 0 ได้ Inf)
    @test fire_sale_discount(0.0, ι, 0.0, s0, ιmax) === ι
    @test fire_sale_discount(0.5, ι, 0.0, s0, ιmax) === ι
    @test fire_sale_discount(Inf, ι, 0.0, s0, ιmax) === ι
    # ปริมาณไม่เกินระดับปกติ s₀ → ส่วนลดปกติ ι
    @test fire_sale_discount(0.004, ι, κ, s0, ιmax) == ι
    @test fire_sale_discount(s0, ι, κ, s0, ιmax) == ι
    # เกิน s₀ → ι + κ (x − s₀)
    @test fire_sale_discount(0.010, ι, κ, s0, ιmax) ≈ 0.5 + 50.0 * 0.004
    @test fire_sale_discount(0.013, ι, κ, s0, ιmax) ≈ 0.5 + 50.0 * 0.007   # = 0.85 ยังต่ำกว่า ι̅
    # เอกภาพ: ขายมากขึ้น ส่วนลดไม่ลดลง และไม่ต่ำกว่า ι
    xs = 0.0:0.001:0.05
    d = [fire_sale_discount(x, ι, κ, s0, ιmax) for x in xs]
    @test issorted(d) && all(d .>= ι)
    # ขอบบน ι̅ กันราคาเป็นศูนย์
    @test fire_sale_discount(0.5, ι, κ, s0, ιmax) == ιmax
    @test fire_sale_discount(Inf, ι, κ, s0, ιmax) == ιmax
    # s₀ = 0: เชิงเส้นล้วนตามปริมาณ
    @test fire_sale_discount(0.01, ι, 10.0, 0.0, ιmax) ≈ 0.5 + 10.0 * 0.01
    # ค่าเริ่มต้นของ schema (config จริง) ปิดอยู่: ไม่มี field ในไฟล์ golden เก่า อ่านผ่าน option ได้ 0
    @test ABMEngine.option(BASE_CONFIG.firms, :fire_sale_depth_impact, 0.0) == 0.0
end

@testset "bank: PD ที่รวม leverage หลังกู้ เพดานผูกพอดีที่ pr* และย้ายวงเงินจาก firm leverage สูงไปต่ำ (§5.17.1)" begin
    pd_room = ABMEngine.pd_service_room
    lev_room = ABMEngine.pd_leverage_service_room
    pd_lev = ABMEngine.default_probability_leverage
    ocf = [3.0, 3.0, 3.0, -1.0]
    aversion = fill(-3.5, 4)
    rate = fill(0.01, 4)
    share = fill(1 / 22, 4)
    loans = [10.0, 10.0, 60.0, 10.0]
    nw = [40.0, 40.0, 5.0, 40.0]
    # γ = 0 คือสูตรเดิมของ §5.17 (เทียบรูปปิด K/d₀)
    @test lev_room(ocf, aversion, rate, share, 1.0, 0.0, loans, nw) ≈ pd_room(ocf, aversion, rate, 1.0)
    room = lev_room(ocf, aversion, rate, share, 1.0, 2.0, loans, nw)
    # ที่เงินกู้สูงสุด x* ความน่าจะเป็นผิดนัด = จุดคุ้มทุน pr* = i/(1+i) พอดี
    x = room ./ (rate .+ share)
    pr = pd_lev(ocf[1:3], room[1:3], aversion[1:3], 1.0, 2.0, loans[1:3], nw[1:3], x[1:3])
    @test all(isapprox.(pr, 0.01 / 1.01; rtol=1e-10))
    # γ เพิ่ม → วงเงินลดลง; firm ที่ leverage สูงได้น้อยกว่า firm ที่ OCF เท่ากันแต่ leverage ต่ำ
    @test all(room[1:3] .< pd_room(ocf, aversion, rate, 1.0)[1:3])
    @test room[3] < room[1]
    # OCF ≤ 0 → กู้ไม่ได้ (d₀ > 0) เหมือนเดิม; d₀ + γ ≤ 0 → ไม่จำกัด
    @test room[4] == 0.0
    @test isinf(lev_room([1.0], [-10.0], [0.01], [0.05], 1.0, 1.0, [10.0], [10.0])[1])
end
