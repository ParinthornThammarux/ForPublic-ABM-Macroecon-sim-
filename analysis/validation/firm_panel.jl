# เก็บ panel รายตัวของ firm รายไตรมาส ณ จุดก่อน step 13 (ก่อน firm ล้มละลายถูกตัดและ firm ใหม่เข้าแทน)
# เพื่อวินิจฉัยว่า firm ที่ล้มต่างจากที่ไม่ล้มที่ตัวแปรไหน (งานข้อ 2: analysis/validation/firm_fragility.py)
#
#     julia --project=src/julia/ABMEngine analysis/validation/firm_panel.jl FROM PERIODS job1 out1 [job2 out2 ...]
#
# FROM = ไตรมาสแรกที่เก็บ (นับจาก 0; ก่อนหน้านี้รันแต่ไม่เก็บ), PERIODS = จำนวนไตรมาสทั้ง run
# job = bundle ที่ Python เขียน (`abm.engine.export.write_job`) out = bundle ผลลัพธ์: ตัวแปรละ 1 matrix
# (PERIODS − FROM) × จำนวน firm (แถวคือไตรมาสที่ FROM+1 … PERIODS) และอนุกรมรวม (AGGREGATES) ทุกไตรมาส
#
# **ไม่แก้โมเดล:** ลำดับ step เดียวกับ `run_period!` ทุกประการ ที่เพิ่มคืออ่าน state ก่อน step 13 และเรียก
# `update_profit_rate!` ซึ่งเป็นการคำนวณจาก snapshot ต้นไตรมาสที่เรียกซ้ำได้ค่าเดิม (step 13 เรียกซ้ำเอง)
# จึงเทียบ `model_digest` ของ run แรกกับ `run_model!` ปกติทุกครั้ง: ไม่ตรง = หยุด

using ABMEngine
const E = ABMEngine

const VARIABLES = (
    "deposit", "loans", "inventory_value", "capital_value", "net_worth", "n_workers", "wage_offer",
    "sales", "sales_expected", "price", "markup", "profit", "operating_cash_flow", "profit_rate",
    "credit_demand", "credit_granted", "deposit_interest_received", "illiquid", "insolvent", "failing",
    "revenue", "cogs", "depreciation", "loan_interest_paid", "units_sold", "production", "firm_inventory_units",
    # เพิ่ม 2026-12-11 (ขั้น 0 ของ Plan.md §10.5: analysis/validation/failure_channels.py)
    "principal_paid", "profit_tax", "dividends", "investment_spent", "credit_default_probability",
    "loans_investment")

"""หนี้คงค้างส่วนเงินกู้ลงทุนต่อ firm: แถวที่ active ซึ่งอายุ = `banks.investment_loan_term` (η_I: §5.12)
แยกด้วยอายุจึงต้องให้ η_I ≠ η (`banks.loan_term`) และถ้า η_I = อายุของหนี้เริ่มต้น (ตั้งตอน init ครบกำหนดภายใน
อายุนั้น) ต้องเก็บหลังไตรมาสนั้นแล้ว ไม่งั้นหยุด"""
function investment_loans(m)
    cfg_b, book = m.config.banks, m.ledger.loans
    initial_term = something(m.config.initial.consumption_loan_term, cfg_b.loan_term)
    cfg_b.investment_loan_term == cfg_b.loan_term && error("แยกเงินกู้ลงทุนด้วยอายุไม่ได้: η_I = η")
    cfg_b.investment_loan_term == initial_term && m.t <= initial_term &&
        error("แยกเงินกู้ลงทุนด้วยอายุไม่ได้: หนี้เริ่มต้นอายุ η_I ยังไม่ครบกำหนด")
    out = zeros(length(m.firms.price))
    for i in eachindex(book.active)
        book.active[i] && book.term[i] == cfg_b.investment_loan_term && (out[book.borrower[i]] += book.remaining[i])
    end
    return out
end

# อนุกรมรวมรายไตรมาสที่เก็บทุกไตรมาส (ชื่อเดียวกับคอลัมน์ macro)
const AGGREGATES = ("gdp_real", "gdp_nominal", "unemployment_rate", "cpi", "real_wage", "wage_mean",
                    "markup_realized", "markup_mean", "profit_total", "inventory_units")

function record_firms!(panel, row::Int, m)
    f, s = m.firms, m.ledger.stocks
    E.update_profit_rate!(m)
    nw = E.firm_net_worth(s.firm_deposit, s.firm_inventory_value, s.firm_loans, s.firm_capital_value)
    insolvent = E.is_insolvent(nw, s.firm_deposit, s.firm_inventory_value, s.firm_loans,
                               s.firm_capital_value)
    values = Dict{String,Any}(
        "deposit" => s.firm_deposit, "loans" => s.firm_loans,
        "inventory_value" => s.firm_inventory_value, "capital_value" => s.firm_capital_value,
        "net_worth" => nw, "n_workers" => f.n_workers, "wage_offer" => f.wage_offer,
        "sales" => f.sales, "sales_expected" => f.sales_expected, "price" => f.price,
        "markup" => f.markup, "profit" => f.profit, "operating_cash_flow" => f.operating_cash_flow,
        "profit_rate" => f.profit_rate, "credit_demand" => f.credit_demand,
        "credit_granted" => f.credit_granted, "deposit_interest_received" => f.deposit_interest_received,
        "illiquid" => f.illiquid, "insolvent" => insolvent, "failing" => f.illiquid .| insolvent,
        "revenue" => f.revenue, "cogs" => f.cogs, "depreciation" => f.depreciation,
        "loan_interest_paid" => f.loan_interest_paid, "units_sold" => f.units_sold,
        "production" => f.production, "firm_inventory_units" => f.inventory,
        "principal_paid" => f.principal_paid, "profit_tax" => f.profit_tax, "dividends" => f.dividends,
        "investment_spent" => f.investment_spent,
        "credit_default_probability" => f.credit_default_probability,
        "loans_investment" => investment_loans(m))
    for name in VARIABLES
        panel[name][row, :] = Float64.(values[name])
    end
    # กระแสเงินของไตรมาสนี้ราย firm แยกประเภท (`l.flows`, มีเครื่องหมาย: + = รับ) เพิ่ม 2026-12-12: Plan.md §10.8
    flows = m.ledger.flows.data[E.FIRM]
    for k in 1:size(flows, 1)
        panel["flow_$k"][row, :] = flows[k, :]
    end
    return nothing
end

function run_panel(job::AbstractString, out::AbstractString, from::Int, periods::Int; verify::Bool)
    m, _ = E.load_job(job)
    E.check_supported(m)
    n_firms = length(m.firms.price)
    panel = Dict(name => zeros(periods - from, n_firms) for name in VARIABLES)
    flow_names = m.ledger.contract.flow_names
    for k in eachindex(flow_names)
        panel["flow_$k"] = zeros(periods - from, n_firms)
    end
    aggregates = Dict(name => zeros(periods) for name in AGGREGATES)
    while m.t < periods
        E.begin_period!(m.ledger)
        for number in E.STEP_ORDER
            number == 13 && m.t >= from && record_firms!(panel, m.t - from + 1, m)
            E.run_step!(m, number)
        end
        m.t += 1
        for name in AGGREGATES
            aggregates[name][m.t] = m.last_metrics[name]
        end
    end
    if verify
        reference, _ = E.load_job(job)
        E.run_model!(reference; periods)
        E.model_digest(reference) == E.model_digest(m) ||
            error("ผลของ loop ที่เก็บ panel ไม่ตรงกับ run_model! (digest ต่างกัน): ห้ามใช้ panel นี้")
    end
    arrays = Pair{String,Any}["is_capital_firm" => m.firms.is_capital_firm]
    append!(arrays, [name => aggregates[name] for name in AGGREGATES])
    append!(arrays, [name => panel[name] for name in VARIABLES])
    append!(arrays, ["flow_$k" => panel["flow_$k"] for k in eachindex(flow_names)])
    E.write_bundle(out, Dict{String,Any}("kind" => "firm_panel", "from" => from, "periods" => periods,
                                         "seed" => m.seed, "verified" => verify,
                                         "flow_names" => collect(String, flow_names)), arrays)
    return nothing
end

function main(args)
    from, periods = parse(Int, args[1]), parse(Int, args[2])
    pairs = args[3:end]
    iseven(length(pairs)) || error("ต้องเป็นคู่ job out")
    for k in 1:2:length(pairs)
        run_panel(pairs[k], pairs[k+1], from, periods; verify=(k == 1))
        println("เสร็จ ", pairs[k+1])
    end
end

main(ARGS)
