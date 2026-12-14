# กฎของ central bank (src/abm/agents/central_bank.py, Plan.md §5.5)

"""r^R = max(0, r^cb − s^R) ดอกเบี้ยที่ CB จ่ายสำหรับ reserves (ความหมายเดียวกับ `max` ของ Python)"""
reserve_rate(policy_rate::Float64, spread::Float64) =
    (x = policy_rate - spread; 0.0 >= x ? 0.0 : x)

"""r^A = r^cb + s^A ดอกเบี้ยของ advances"""
advance_rate(policy_rate::Float64, spread::Float64) = policy_rate + spread

"""r^B = r^cb + s^B ดอกเบี้ยพันธบัตรรัฐบาล"""
bond_rate(policy_rate::Float64, spread::Float64) = policy_rate + spread

"""reserves ขั้นต่ำ ρ^req · D"""
required_reserves(deposits, ratio::Float64) = ratio .* npmax.(deposits, 0.0)

"""bank ที่ reserves ต่ำกว่าขั้นต่ำ (รวมติดลบ) กู้ advances เท่าส่วนที่ขาด"""
advance_demand(reserves, required) = npmax.(0.0, required .- reserves)

"""bank ที่ reserves เกินขั้นต่ำคืน advances เท่าที่เกิน (ไม่เกินยอดที่ค้าง)"""
advance_repayment(reserves, required, advances) =
    npmin.(advances, npmax.(0.0, reserves .- required))
