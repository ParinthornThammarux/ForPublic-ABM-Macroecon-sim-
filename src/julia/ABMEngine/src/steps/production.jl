# Step 5: การผลิต และ Step 6: จ่ายค่าจ้างและเงินโอน (src/abm/steps.py `produce`, `pay_wages_and_transfers`)

"""Step 5: y = min(a·N, μ_K·K) (K-firm: μ_N·N) เพิ่มเข้า inventory (หน่วยจริง) ต้นทุนบันทึกตอนจ่ายค่าจ้างใน step 6"""
function produce!(m::ModelState)
    f = m.firms
    # y = min(a · Σ s_h, μ_K K): หน่วยทักษะ (= จำนวนพนักงานเมื่อไม่มีทักษะต่างกัน: §5.18.6)
    f.production = npmin.(f.productivity .* effective_workers(m.households.employer, m.households.skill, f.n_workers), f.capacity)
    f.utilization = capacity_utilization(f.production, f.capacity)
    f.stock_for_sale = f.inventory .+ f.production
    return nothing
end

"""Step 6: จ่ายค่าจ้าง (หัก income tax ณ ที่จ่าย) และ unemployment benefit (Plan.md §4, §5.2)

ค่าจ้างภาคเอกชนถูก capitalize เป็นมูลค่า inventory (WAC: §5.1) ส่วนค่าจ้างข้าราชการเป็น G^w
"""
function pay_wages_and_transfers!(m::ModelState)
    hh, f, gov, l = m.households, m.firms, m.government, m.ledger
    n_f = length(f.price)

    employed = findall(>=(1), hh.employer)
    employer = hh.employer[employed]
    wage = f.wage_offer[employer]
    hh.skill === nothing || (wage = wage .* hh.skill[employed])  # ค่าจ้าง ∝ ทักษะ (§5.18.6)
    transfer!(l, flow(m, :WAGES), firms(employer), households(employed), wage)
    wage_bill = bincount(employer, wage, n_f)
    add_inventory_value!(l, everyone(n_f), wage_bill)
    hh.wage[employed] = wage

    public = findall(==(PUBLIC), hh.employer)
    transfer!(l, flow(m, :WAGES), government(), households(public), gov.public_wage)
    hh.wage[public] .= gov.public_wage
    gov.public_wage_bill = gov.public_wage * length(public)

    unemployed = findall(==(UNEMPLOYED), hh.employer)
    benefit = hh.skill === nothing ? gov.benefit : gov.benefit .* hh.skill[unemployed]  # ∝ ทักษะ (§5.18.6)
    transfer!(l, flow(m, :UNEMPLOYMENT_BENEFITS), government(), households(unemployed), benefit)

    # หักภาษีรายได้ ณ ที่จ่าย (benefit ไม่เสียภาษี)
    earners = vcat(employed, public)
    gross = vcat(wage, fill(gov.public_wage, length(public)))
    transfer!(l, flow(m, :INCOME_TAX), households(earners), government(),
             wage_income_tax(m.config.government, gross, gov.reference_wage))

    if sum(f.n_workers) > 0
        gov.reference_wage = npsum(wage_bill) / sum(f.n_workers)
    end
    return nothing
end
