"""ABMEngine: model core ของ SFC-ABM ใน Julia (Plan.md §1.5)

Python เป็นผู้ควบคุม (config, experiment, dashboard) Julia คำนวณอย่างเดียว ผลลัพธ์ต้องตรงกับ
`src/abm/` ทุกบิตในทุก step ที่ port แล้ว (เทียบด้วย golden fixture จากโค้ด Python จริง)
"""
module ABMEngine

include("NumpyRNG.jl")
include("NumpySum.jl")
using Printf
using PrecompileTools
using .NumpyRNG
using .NumpySum

# accounting: ลำดับ include ตามการพึ่งพา (util → flows → ledger → payments → instruments → ledger_ops → checks)
include("accounting/util.jl")
include("accounting/flows.jl")
include("accounting/ledger.jl")
include("accounting/payments.jl")
include("accounting/instruments.jl")
include("accounting/ledger_ops.jl")
include("accounting/checks.jl")
include("accounting/digest.jl")

# state: อ่าน config และ state ที่ Python ส่งออก (M2) แล้วแปลงกลับเป็น dump เพื่อเทียบ
include("state/bundle.jl")
include("state/config.jl")
include("state/types.jl")
include("state/flatten.jl")

# agents, markets, steps (M3): port ทีละ step ตามลำดับใน schedule.py แต่ละตัวผ่านเกณฑ์ step-level parity ก่อนตัวถัดไป
include("streams.jl")
include("libm.jl")
include("policy/rules.jl")
include("agents/households.jl")
include("agents/firms.jl")
include("agents/central_bank.jl")
include("agents/banks.jl")
include("agents/rest_of_world.jl")
include("markets/matching.jl")
include("markets/deposit.jl")
include("markets/labor.jl")
include("markets/credit.jl")
include("markets/goods.jl")
include("observers/metrics.jl")
include("steps/common.jl")
include("steps/plan_production.jl")
include("steps/credit_market.jl")
include("steps/labor_market.jl")
include("steps/policy_update.jl")
include("steps/production.jl")
include("steps/goods_market.jl")
include("steps/interest_and_repayment.jl")
include("steps/taxes_and_dividends.jl")
include("steps/bankruptcy_and_entry.jl")
include("steps/equity_market.jl")
include("steps/money_markets.jl")
include("steps/observe.jl")
include("steps/schedule.jl")

# state เริ่มต้น (M7: ย้ายมาจาก Python `abm/init/simple.py`)
include("init/simple.jl")

# run ทั้งก้อนและผลลัพธ์ (M4)
include("run.jl")

# JIT ของ run แรกใน process ≈ 18 วินาที (โค้ด specialize ตามชนิดของ config): รัน economy จริงสั้นๆ ตอน precompile
# เพื่อเก็บโค้ดที่คอมไพล์แล้วไว้ใน cache ของ package (state จาก Python: `abm.engine.run.ensure_warmup`) ถ้าไม่มีไฟล์
# หรือ schema ของ config เปลี่ยนจนอ่านไม่ได้ จะข้าม (ช้าลงแต่ไม่ผิด) ไฟล์ถูกลงทะเบียนเป็น dependency:
# เปลี่ยนเมื่อไหร่ package precompile ใหม่เอง `state.bundle` = เส้นทางหลัก, `options.bundle` = เปิด RoW + สินเชื่อ
# ครัวเรือน + PD ทั้งหมด (ฟังก์ชันของตัวเลือกเหล่านี้ไม่อยู่ในเส้นทางหลัก)
const WARMUP_STATES = [joinpath(@__DIR__, "..", "warmup", name) for name in ("state.bundle", "options.bundle")]
foreach(path -> isfile(path) && include_dependency(path), WARMUP_STATES)

@setup_workload begin
    @compile_workload begin
        for path in WARMUP_STATES
            isfile(path) || continue
            try
                result = tempname()
                run_job(path, result; periods=WARMUP_PERIODS)
                rm(result; force=true)
            catch err
                @warn "ข้าม warmup ของ precompile (state ของ Python อ่านหรือรันไม่ได้: regenerate ด้วย " *
                      "`abm.engine.run.ensure_warmup`)" path exception = err
            end
        end
    end
end

export NumpyRNG, NumpySum

end
