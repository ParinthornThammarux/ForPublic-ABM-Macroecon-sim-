# ลำดับ step ต่อ period (src/abm/schedule.py, Plan.md §4)
#
# เลข step ตรงกับ Python ลำดับแก้ที่ `schedule.py` ที่เดียวแล้ว port ตาม step ที่เสร็จทีละตัว: step ที่ยังไม่มีในตารางนี้
# ยังรันบน Julia ไม่ได้ (`run_step!` error) ห้ามข้ามเงียบ

const STEP_FUNCTIONS = Dict{Int,Function}(
    1 => policy_update!,
    2 => plan_production!,
    3 => credit_market!,
    4 => labor_market!,
    5 => produce!,
    6 => pay_wages_and_transfers!,
    7 => goods_market!,
    8 => interest_and_repayment!,
    9 => pay_profit_tax!,
    10 => pay_dividends!,
    11 => deposit_market!,
    12 => bond_market!,
    13 => bankruptcy_and_entry!,
    14 => manage_liquidity!,
    15 => observe!,
)

function run_step!(m::ModelState, number::Integer)
    haskey(STEP_FUNCTIONS, number) || unsupported("step $number")
    STEP_FUNCTIONS[number](m)
    return m
end

"""จำลอง 1 ไตรมาสตามลำดับ step (`Model.step()` ของ Python): step 0 = เริ่ม period ของ ledger แล้ว step 1–15"""
function run_period!(m::ModelState)
    begin_period!(m.ledger)
    for number in STEP_ORDER
        run_step!(m, number)
    end
    m.t += 1
    return m
end
