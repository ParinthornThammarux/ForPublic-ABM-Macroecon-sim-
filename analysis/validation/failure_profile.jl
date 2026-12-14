# ถ่ายสถานะของ firm ที่ล้มละลายก่อน step 13 ทุกไตรมาส (ไม่แก้ engine: รัน step ทีละตัวแทน `run_period!`)
#
#   julia --project=src/julia/ABMEngine analysis/validation/failure_profile.jl <job> <โฟลเดอร์ผลลัพธ์> [ไตรมาสเริ่มบันทึก]
#
# เรียกโดย analysis/validation/failure_profile.py (เขียน job ให้) ผลลัพธ์ 2 ไฟล์ต่อ seed:
#   failures_<seed>.csv  1 แถวต่อ firm ที่ล้ม: งบดุลและตัวแปรการดำเนินงาน ณ ก่อน step 13 (+ อายุ, สาเหตุ)
#   periods_<seed>.csv   1 แถวต่อไตรมาส: GDP จริง และสถิติรวมของ C-firm/K-firm (จำนวนที่มีหนี้, หนี้รวม, จำนวนที่ล้ม)
# การระบุ firm ที่ล้มทำซ้ำสูตรของ `bankruptcy_and_entry!` ทุกประการ (illiquid ∨ NW < 0) โดยไม่เปลี่ยน state
# ผลของ run เท่ากับ `run_model!` ทุกบิต (ตรวจใน failure_profile.py ด้วย GDP เทียบกับ run ปกติ)

using ABMEngine
using ABMEngine: begin_period!, run_step!, STEP_ORDER, firm_net_worth, is_insolvent

const FAILURE_COLUMNS = ["seed", "t", "firm", "capital_firm", "age", "illiquid", "insolvent",
    "loans", "deposit", "inventory", "capital", "net_worth", "sales", "sales_expected", "revenue",
    "profit", "units_sold", "production", "capacity", "utilization", "workers", "productivity",
    "price", "markup", "wage_offer", "default_probability", "credit_demand", "credit_granted",
    "principal_paid", "interest_paid", "loan_rate"]
const PERIOD_COLUMNS = ["seed", "t", "gdp_real", "n_c", "n_c_debt", "debt_c", "assets_c", "n_k", "n_k_debt",
    "debt_k", "fail_c", "fail_c_debt", "fail_k", "fail_k_debt", "illiquid_only", "insolvent_only", "both"]

row(values) = join((v isa Bool ? Int(v) : v for v in values), ",")

function snapshot!(m, age::Vector{Int}, failures_io, periods_io, record::Bool)
    f, s = m.firms, m.ledger.stocks
    nw = firm_net_worth(s.firm_deposit, s.firm_inventory_value, s.firm_loans, s.firm_capital_value)
    insolvent = is_insolvent(nw, s.firm_deposit, s.firm_inventory_value, s.firm_loans, s.firm_capital_value)
    failing_mask = f.illiquid .| insolvent
    failing = findall(failing_mask)
    if record
        for i in failing
            println(failures_io, row((m.seed, m.t, i, f.is_capital_firm[i], age[i], f.illiquid[i], insolvent[i],
                s.firm_loans[i], s.firm_deposit[i], s.firm_inventory_value[i], s.firm_capital_value[i], nw[i],
                f.sales[i], f.sales_expected[i], f.revenue[i], f.profit[i], f.units_sold[i], f.production[i],
                f.capacity[i], f.utilization[i], f.n_workers[i], f.productivity[i], f.price[i], f.markup[i],
                f.wage_offer[i], f.credit_default_probability[i], f.credit_demand[i], f.credit_granted[i],
                f.principal_paid[i], f.loan_interest_paid[i], f.loan_rate[i])))
        end
        c, k = .!f.is_capital_firm, f.is_capital_firm
        indebted = s.firm_loans .> 0.0
        assets = @. abs(s.firm_deposit) + s.firm_inventory_value + s.firm_capital_value
        illiquid_only = failing_mask .& f.illiquid .& .!insolvent
        insolvent_only = failing_mask .& insolvent .& .!f.illiquid
        both = failing_mask .& insolvent .& f.illiquid
        # GDP ของไตรมาสนี้ยังไม่มี (คำนวณใน step 15): บันทึกคู่กันภายหลังด้วย t เดียวกัน
        return failing, (count(c), count(c .& indebted), sum(s.firm_loans[c]), sum(assets[c]),
            count(k), count(k .& indebted), sum(s.firm_loans[k]), count(failing_mask .& c),
            count(failing_mask .& c .& indebted), count(failing_mask .& k), count(failing_mask .& k .& indebted),
            count(illiquid_only), count(insolvent_only), count(both))
    end
    return failing, nothing
end

function main(job::String, outdir::String, from::Int)
    m, _ = ABMEngine.load_job(job)
    ABMEngine.check_supported(m)
    mkpath(outdir)
    seed = m.seed
    periods = m.base_config.simulation.periods
    age = zeros(Int, length(m.firms.price))
    open(joinpath(outdir, "failures_$(seed).csv"), "w") do failures_io
        open(joinpath(outdir, "periods_$(seed).csv"), "w") do periods_io
            println(failures_io, join(FAILURE_COLUMNS, ","))
            println(periods_io, join(PERIOD_COLUMNS, ","))
            while m.t < periods
                begin_period!(m.ledger)
                record = m.t >= from
                failing, stats = nothing, nothing
                t_now = m.t
                for number in STEP_ORDER
                    if number == 13
                        failing, stats = snapshot!(m, age, failures_io, periods_io, record)
                    end
                    run_step!(m, number)
                end
                age .+= 1
                failing === nothing || (age[failing] .= 0)
                m.t += 1
                if record
                    println(periods_io, row((seed, t_now, m.last_metrics["gdp_real"], stats...)))
                end
            end
        end
    end
    return nothing
end

main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 0)
