# Step 15: ตรวจ SFC invariants, เก็บ YD, คำนวณ metrics (src/abm/steps.py `observe`, Plan.md §6.4)
# การบันทึกผล (recorder) ไม่อยู่ใน state: ทำที่ผู้เรียก (M4)

"""Step 15: ตรวจ SFC invariants, เก็บ YD ไว้ให้ period หน้า, คำนวณ metrics"""
function observe!(m::ModelState)
    hh, f, l = m.households, m.firms, m.ledger
    # YD ของ household = รายได้หลังภาษีทุกประเภท (อ่านจาก TFM ราย agent)
    income = l.flows.data[HOUSEHOLD]
    kind(name) = flow_index(l.contract, name)
    hh.yd_last = income[kind("WAGES"), :] .+ income[kind("UNEMPLOYMENT_BENEFITS"), :] .+
                 income[kind("DIVIDENDS"), :] .+ income[kind("DEPOSIT_INTEREST"), :] .+
                 income[kind("INCOME_TAX"), :] .+ income[kind("LOAN_INTEREST"), :]

    if m.config.simulation.check_sfc_invariants
        check_all(l; operating_profit=Dict{Int,Vector{Float64}}(FIRM => f.profit, BANK => m.banks.profit),
                  after_liquidity=true)
    end
    ordered = collect_metrics(m)
    row = Dict(ordered)
    length(row) == length(ordered) || error("metric ชื่อซ้ำกัน: คอลัมน์ของผลลัพธ์ต้องไม่ซ้ำ")
    push!(m.cpi_history, row["cpi"])
    push!(m.price_history, row["price_domestic"])
    m.rest_of_world === nothing || (m.rest_of_world.previous_import_price = import_price(m.rest_of_world))
    m.last_metrics = row
    m.metric_names = first.(ordered)
    return nothing
end
