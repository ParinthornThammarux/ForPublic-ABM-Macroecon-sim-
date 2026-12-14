# ตัวชี้วัดมหภาครายไตรมาส (src/abm/observers/metrics.py, flow_matrix.py; Plan.md §7.1)
# เศรษฐกิจเปิด (RoW) ยังไม่ port (M6): ตัวชี้วัดฝั่งต่างประเทศของเศรษฐกิจปิดเป็น 0 ตามที่ Python ทำ

const QUARTERS_PER_YEAR = 4

"""ค่าสูงสุดแบบ `max(a, b)` ของ Python: เลือก b เมื่อ b > a เท่านั้น"""
pymax(a::Float64, b::Float64) = b > a ? b : a

"""ส่วนเบี่ยงเบนมาตรฐานประชากรแบบ `np.std` (ddof = 0): √(Σ(x − x̄)² / n)"""
function npstd(x::AbstractVector{Float64})
    centered = x .- npmean(x)
    return sqrt(npsum(centered .* centered) / length(x))
end

"""Gini coefficient (0 = เท่ากันทุกคน) ค่าติดลบถูกตัดเป็น 0 รวมเป็น 0 → 0"""
function gini(values::AbstractVector{Float64})
    x = sort(npmax.(values, 0.0))
    total = npsum(x)
    (isempty(x) || total <= 0) && return 0.0
    n = length(x)
    weighted = npsum(Float64.(1:n) .* x)
    return (2.0 * weighted / (n * total)) - (n + 1) / n
end

"""excess kurtosis ของ log growth ยอดขายข้าม C-firm ที่ขาย > 0 ทั้งสอง period (NaN ถ้าน้อยกว่า 4 ราย)

ใช้ `log` และ `^` ซึ่งต่างจาก numpy (SIMD) ได้ 1 ulp จึงปัดเป็น 10 หลักนัยสำคัญใน dump (`canonical_metric`)"""
function firm_growth_kurtosis(sales::AbstractVector{Float64}, previous::AbstractVector{Float64})
    both = findall(@. (sales > 0.0) & (previous > 0.0))
    length(both) < 4 && return NaN
    growth = log.(sales[both] ./ previous[both])
    spread = npstd(growth)
    spread == 0 && return NaN
    return npmean(((growth .- npmean(growth)) ./ spread) .^ 4.0) - 3.0
end

"""กระแสเงินระหว่าง sector รายไตรมาส: คู่ (ผู้จ่าย → ผู้รับ) ของแต่ละ flow และดุลของแต่ละภาค (flow_matrix.py)"""
function flow_matrix_metrics(l::Ledger, investment_nominal::Float64)
    c = l.contract
    by_sector = hcat((rowsum(m) for m in l.flows.data)...)  # (flow × sector)
    row = Pair{String,Float64}[]  # ลำดับเดียวกับ Python (คอลัมน์ของ macro.parquet)
    cb_profit = flow_index(c, "CB_PROFIT_TRANSFER")
    for flow in eachindex(c.flow_names)
        routes = [(p, q) for p in 1:N_SECTORS for q in 1:N_SECTORS if c.routes[flow, p, q]]
        payers = unique(first.(routes))
        receivers = unique(last.(routes))
        for (payer, receiver) in routes
            if payer == receiver
                amount = investment_nominal
            elseif flow == cb_profit
                amount = pymax(by_sector[flow, receiver], 0.0)
            elseif length(payers) == 1
                amount = by_sector[flow, receiver]
            else
                length(receivers) == 1 ||
                    error("$(c.flow_names[flow]): route มีทั้งหลายผู้จ่ายและหลายผู้รับ แยกคู่จากยอดสุทธิไม่ได้")
                amount = -by_sector[flow, payer]
            end
            push!(row, "flow_$(lowercase(c.flow_names[flow]))_$(lowercase(SECTOR_NAMES[payer]))_to_" *
                       "$(lowercase(SECTOR_NAMES[receiver]))" => amount)
        end
    end
    for sector in 1:N_SECTORS  # `by_sector.sum(axis=0)`: บวกทีละแถวตามลำดับ flow
        total = by_sector[1, sector]
        for k in 2:size(by_sector, 1)
            total += by_sector[k, sector]
        end
        push!(row, "net_lending_$(lowercase(SECTOR_NAMES[sector]))" => total)
    end
    return row
end

"""ตัวชี้วัดภาคทุน (Plan.md §5.12) เศรษฐกิจที่ไม่มี K-firm ได้ 0 ในทุกตัวที่ไม่มีความหมาย"""
function capital_metrics(m::ModelState, n_c::Int, investment_nominal::Float64, investment_units::Float64)
    f, s = m.firms, m.ledger.stocks
    planned = npsum(f.investment_demand[1:n_c])
    capacity = f.capacity[1:n_c]
    used = findall(@. isfinite(capacity) & (capacity > 0.0))
    has_k = any(f.is_capital_firm)
    return Pair{String,Float64}[
        "investment_nominal" => investment_nominal,
        "investment_real" => investment_units * f.relative_capital_price,
        "investment_units" => investment_units,
        "investment_planned" => planned,
        "investment_fill_rate" => planned > 0 ? npsum(f.investment_spent[1:n_c]) / planned : 1.0,
        "capital_units" => npsum(f.capital_units[1:n_c]),
        "capital_value" => npsum(s.firm_capital_value),
        "depreciation_total" => npsum(f.depreciation),
        "utilization_mean" => isempty(used) ? 0.0 : npmean(f.utilization[1:n_c][used]),
        "profit_rate_mean" => has_k ? npmean(f.profit_rate[1:n_c]) : 0.0,
        "capital_price_mean" => has_k ? npmean(f.price[n_c+1:end]) : 0.0,
        "capital_markup_mean" => has_k ? npmean(f.markup[n_c+1:end]) : 0.0,
        "capital_inventory_units" => has_k ? npsum(f.inventory[n_c+1:end]) : 0.0]
end

"""pr^D เฉลี่ยของผู้ขอกู้แยกชนิด firm: 0 เมื่อไม่ใช้การคัดแบบ PD (Plan.md §5.17)"""
function credit_pd_metrics(m::ModelState)
    f = m.firms
    applicants = f.credit_demand .> 0.0
    out = Pair{String,Float64}[]
    for (name, kind) in (("credit_pd_consumption", .!f.is_capital_firm),
                         ("credit_pd_capital", f.is_capital_firm))
        chosen = findall(applicants .& kind)
        push!(out, name => (isempty(chosen) ? 0.0 : npmean(f.credit_default_probability[chosen])))
    end
    return out
end

"""ตัวชี้วัดภาคการเงิน: สินเชื่อ, เงิน, ทุนของ bank, ล้มละลาย (Plan.md §7.1)"""
function financial_metrics(m::ModelState, annual_gdp::Float64)
    f, bank_state, l = m.firms, m.banks, m.ledger
    s = l.stocks
    loans = npsum(s.firm_loans)
    bank_nw = net_worth(s)[BANK]
    ratio = capital_ratio(bank_nw, s.bank_loans)
    has_loans = ratio[findall(isfinite, ratio)]  # bank ที่ไม่มีสินเชื่อไม่มี CR ที่มีความหมาย
    demand, granted = npsum(f.credit_demand), npsum(f.credit_granted)
    book = l.loans
    ids = active_ids(book)
    remaining = book.remaining[ids]
    stock_rate = isempty(remaining) ? NaN : npsum(book.rate[ids] .* remaining) / npsum(remaining)
    net_worth_f = firm_net_worth(s.firm_deposit, s.firm_inventory_value, s.firm_loans, 0.0)
    hh_loans = npsum(s.hh_loans)
    exposure = m.firm_default_exposure
    out = Pair{String,Float64}[
        "loans" => loans,
        "household_loans" => hh_loans,
        "household_loans_to_gdp" => annual_gdp > 0 ? hh_loans / annual_gdp : NaN,
        "household_credit_granted" => npsum(m.households.loan_proceeds),
        "household_debt_service" => m.household_debt_service,
        "household_defaults" => Float64(m.household_defaults),
        "household_default_loss" => m.household_default_loss,
        "loans_to_gdp" => annual_gdp > 0 ? loans / annual_gdp : NaN,
        "money" => npsum(s.hh_deposit) + npsum(s.firm_deposit),
        "credit_demand" => demand,
        "credit_granted" => granted]
    append!(out, credit_pd_metrics(m))
    append!(out, Pair{String,Float64}[
        "credit_gap" => demand > 0 ? 1.0 - granted / demand : 0.0,
        "loan_rate" => stock_rate,
        "deposit_rate" => npmean(bank_state.deposit_rate),
        "policy_rate" => m.central_bank.policy_rate,
        "bank_capital_ratio_min" => isempty(has_loans) ? NaN : minimum(has_loans),
        "bank_capital_ratio_median" => isempty(has_loans) ? NaN : npmedian(has_loans),
        "bank_leverage" => loans / pymax(npsum(bank_nw), 1e-9),
        "bank_profit" => npsum(bank_state.profit),
        "bank_loan_losses" => npsum(bank_state.loan_losses),
        "bank_failures" => Float64(count(bank_state.failed)),
        "advances" => npsum(s.bank_advances),
        "reserves_to_deposits" => npsum(s.bank_reserves) / npsum(s.bank_deposits_liab),
        "firm_failures" => Float64(m.firm_failures),
        "firm_failures_consumption" => Float64(m.firm_failures_consumption),
        "fire_sale_book_value" => m.fire_sale_book_value,
        "fire_sale_proceeds" => m.fire_sale_proceeds,
        "firm_failure_rate" => m.firm_failures / length(f.price),
        "firm_default_exposure" => exposure,
        "firm_default_loss" => m.firm_default_loss,
        "loan_default_rate" => loans + exposure > 0 ? exposure / (loans + exposure) : 0.0,
        "loan_loss_rate" => loans + exposure > 0 ? m.firm_default_loss / (loans + exposure) : 0.0,
        "firm_failures_illiquid" => Float64(m.firm_failures_illiquid),
        "firm_leverage_mean" => npmean(firm_leverage(s.firm_loans, net_worth_f))])
    # เลิกกิจการโดยสมัครใจ (§5.23): คอลัมน์มีเฉพาะเมื่อเปิด (ปิด = macro เดิมทุกบิต)
    option(m.config.firms, :exit_loss_quarters, 0) > 0 &&
        append!(out, Pair{String,Float64}["firm_exits" => Float64(m.firm_exits),
                                          "firm_exit_loss" => m.firm_exit_loss])
    return out
end

"""ตัวชี้วัดตลาดหุ้น (§5.19) เฉพาะเมื่อเปิด: q (ราคาตลาด ÷ มูลค่าตามบัญชี), มูลค่าหุ้นรวม/GDP รายปี, ส่วนต่างของ
อัตราคิดลด r + ρ − g รายปี และ ρ รายปี (NaN จนกว่าจะตั้งค่า)"""
function equity_metrics(m::ModelState, annual_gdp::Float64)
    equity_enabled(m.config) || return Pair{String,Float64}[]
    f, s = m.firms, m.ledger.stocks
    r = npmean(m.banks.deposit_rate)
    g = m.config.firms.wage_indexation
    return Pair{String,Float64}["equity_q" => f.equity_q,
                                "equity_value_to_gdp" => annual_gdp > 0 ? npsum(s.firm_equity_liab) / annual_gdp : NaN,
                                "equity_premium_annual" => QUARTERS_PER_YEAR * f.equity_premium,
                                "equity_discount_rate_annual" => QUARTERS_PER_YEAR * (r + f.equity_premium - g)]
end

"""ตัวชี้วัด shock ร่วม เฉพาะเมื่อเปิด: `aggregate_shock` = z_t ของการบริโภค (§5.22) และ `investment_shock` = ζ_t
ของแผนลงทุน (§5.22.1) (เปิดแล้ว z₀ = ζ₀ = 0 ที่ไตรมาสแรก)"""
function aggregate_shock_metrics(m::ModelState)
    out = Pair{String,Float64}[]
    consumption_shock_enabled(m.config) && push!(out, "aggregate_shock" => m.aggregate_shock)
    investment_shock_enabled(m.config) && push!(out, "investment_shock" => m.investment_shock)
    return out
end

"""ตัวชี้วัดการกระจายตามทักษะ (§5.18.6) เฉพาะเมื่อเปิดตัวเลือกทักษะ: ส่วนแบ่งรายได้หลังภาษี/เงินโอนของ top 10% และ
bottom 50% และอัตราว่างงานของ household ทักษะต่ำสุด/สูงสุด 1 ใน 3 (หารด้วยจำนวนคนในกลุ่ม ตามนิยามของ `unemployment_rate`)"""
function skill_metrics(m::ModelState)
    hh = m.households
    hh.skill === nothing && return Pair{String,Float64}[]
    n = length(hh.skill)
    income = npmax.(hh.yd_last, 0.0)
    total = npsum(income)
    by_income = sort(income)
    top10 = total > 0 ? npsum(by_income[end-div(n, 10)+1:end]) / total : NaN
    bottom50 = total > 0 ? npsum(by_income[1:div(n, 2)]) / total : NaN
    by_skill = sortperm(hh.skill; alg=MergeSort)
    third = div(n, 3)
    low, high = by_skill[1:third], by_skill[end-third+1:end]
    jobless(group) = count(==(UNEMPLOYED), hh.employer[group]) / length(group)
    pairs = Pair{String,Float64}["income_share_top10" => top10, "income_share_bottom50" => bottom50,
                                 "unemployment_rate_low_skill" => jobless(low),
                                 "unemployment_rate_high_skill" => jobless(high)]
    # ทักษะเสื่อมเมื่อว่างงาน (§5.21): สัดส่วนทักษะที่หายไปเฉลี่ยทั้งระบบ (0 = ยังไม่เสื่อม)
    hh.skill_base === nothing || push!(pairs, "skill_loss" => 1.0 - npmean(hh.skill ./ hh.skill_base))
    return pairs
end

"""ตัวชี้วัดฝั่งต่างประเทศ (Plan.md §5.8): เศรษฐกิจปิดได้ 0 ในทุกตัวที่ไม่มีความหมาย (ไม่ใช่ NaN)

ดุลการค้า = X − M และ ΔF = M − X (F = บัญชีของ RoW ที่ CB: §3.4) จึงเป็นเครื่องหมายตรงข้ามกัน"""
function open_economy_metrics(m::ModelState, price_domestic::Float64, gdp_nominal::Float64)
    row = m.rest_of_world
    row === nothing && return Pair{String,Float64}[
        "price_domestic" => price_domestic,
        "exports_nominal" => 0.0, "exports_real" => 0.0, "imports_nominal" => 0.0,
        "imports_real" => 0.0, "trade_balance" => 0.0, "trade_balance_to_gdp" => 0.0,
        "exports_to_gdp" => 0.0, "imports_to_gdp" => 0.0, "row_account" => 0.0,
        "real_exchange_rate" => 0.0, "exchange_rate" => 0.0, "foreign_price" => 0.0,
        "import_share" => 0.0]
    balance = row.exports_value - row.imports_value
    return Pair{String,Float64}[
        "price_domestic" => price_domestic,
        "exports_nominal" => row.exports_value,
        "exports_real" => row.exports_units,
        "imports_nominal" => row.imports_value,
        "imports_real" => row.imports_units,
        "trade_balance" => balance,
        "trade_balance_to_gdp" => gdp_nominal > 0 ? balance / gdp_nominal : NaN,
        "exports_to_gdp" => gdp_nominal > 0 ? row.exports_value / gdp_nominal : NaN,
        "imports_to_gdp" => gdp_nominal > 0 ? row.imports_value / gdp_nominal : NaN,
        "row_account" => m.ledger.stocks.row_account[1],
        "real_exchange_rate" => row.real_exchange_rate,
        "exchange_rate" => row.exchange_rate,
        "foreign_price" => row.foreign_price,
        "import_share" => row.import_share]
end

"""ตัวชี้วัดของ period ที่เพิ่งจบ (เรียกท้าย period หลัง invariants ผ่านแล้ว) คืนรายการ (ชื่อ => ค่า) เรียงตาม
ลำดับคอลัมน์ของ `macro.parquet` (เหมือน `metrics.collect` ของ Python: dict ของ Python เรียงตามลำดับที่ใส่)"""
function collect_metrics(m::ModelState)
    hh, f, gov, l = m.households, m.firms, m.government, m.ledger
    s, before = l.stocks, l.snapshot
    n_h = length(hh.employer)
    n_f = length(f.price)

    unemployed = count(==(UNEMPLOYED), hh.employer)
    public = count(==(PUBLIC), hh.employer)
    private = n_h - unemployed - public

    n_c = n_f - count(f.is_capital_firm)
    sales_nominal = npsum(f.revenue[1:n_c])  # รายรับของ C-firm จากทั้ง HH และรัฐ
    sales_real = npsum(f.units_sold[1:n_c])
    row = m.rest_of_world
    exports_value = row === nothing ? 0.0 : row.exports_value
    exports_units = row === nothing ? 0.0 : row.exports_units
    # การบริโภคของ HH ในประเทศ (ไม่รวมสินค้านำเข้า) = ยอดขายที่เหลือหลังรัฐและ RoW
    consumption_nominal = sales_nominal - gov.purchases_value - exports_value
    consumption_real = sales_real - gov.purchases_units - exports_units
    investment_nominal = npsum(f.revenue[n_c+1:end])  # K-firm ขายสินค้าทุนให้ C-firm
    investment_units = npsum(f.units_sold[n_c+1:end])
    production_real = npsum(f.production[1:n_c]) + f.relative_capital_price * npsum(f.production[n_c+1:end])
    previous_price = m.price_history[end]
    price_domestic = sales_real > 0 ? sales_nominal / sales_real : previous_price
    if row === nothing
        cpi = price_domestic
    else
        spending = consumption_nominal + row.imports_value
        cpi = chain_cpi(m.cpi_history[end], price_domestic, previous_price, import_price(row),
                        row.previous_import_price, spending > 0 ? row.imports_value / spending : 0.0)
    end

    inventory_change_value = npsum(s.firm_inventory_value) - npsum(before.firm_inventory_value)
    gdp_nominal = consumption_nominal + gov.purchases_value + investment_nominal +
                  gov.public_wage_bill + inventory_change_value + exports_value
    gdp_real = production_real + gov.public_wage_bill / price_domestic

    history = m.cpi_history  # [CPI ก่อนเริ่ม, CPI ของ t=0, ...] ยังไม่รวมของ period นี้
    year_ago = length(history) >= QUARTERS_PER_YEAR ? history[end-QUARTERS_PER_YEAR+1] : NaN

    government_net_assets = s.gov_account[1] - s.gov_bonds[1]
    government_net_assets_before = before.gov_account[1] - before.gov_bonds[1]
    deficit = government_net_assets_before - government_net_assets
    annual_gdp = QUARTERS_PER_YEAR * gdp_nominal

    sales_total = npsum(f.units_sold[1:n_c])
    vacancies = sum(f.unfilled_vacancies)
    inventory_c = npsum(f.inventory[1:n_c])
    metrics = Pair{String,Float64}[
        "unemployment_rate" => unemployed / n_h,
        "vacancy_rate" => vacancies / n_h,
        "employment_private" => private / n_h,
        "employment_public" => public / n_h,
        "gdp_nominal" => gdp_nominal,
        "gdp_real" => gdp_real,
        "consumption_nominal" => consumption_nominal,
        "consumption_real" => consumption_real,
        "government_purchases_nominal" => gov.purchases_value,
        "government_purchases_real" => gov.purchases_units,
        "public_employment_target" => gov.public_share,
        "bills_outstanding" => s.gov_bonds[1],
        "bills_held_by_central_bank" => s.cb_bonds[1],
        "production_real" => production_real,
        "inventory_units" => inventory_c,
        "inventory_to_sales" => sales_total > 0 ? inventory_c / sales_total : NaN,
        "cpi" => cpi,
        "inflation_qoq" => cpi / m.cpi_history[end] - 1.0,
        "inflation_yoy" => cpi / year_ago - 1.0,
        "price_mean" => npmean(f.price[1:n_c]),
        "wage_mean" => gov.reference_wage,
        "real_wage" => gov.reference_wage / cpi,
        "markup_mean" => npmean(f.markup[1:n_c]),
        # markup ที่เกิดจริง = ราคาเฉลี่ย / ต้นทุนค่าจ้างต่อหน่วย − 1 (ลดลงเมื่อค่าจ้างวิ่งนำราคา)
        "markup_realized" => price_domestic * npmean(f.productivity[1:n_c]) / gov.reference_wage - 1.0,
        "markup_std" => npstd(f.markup[1:n_c]),
        "profit_total" => npsum(f.profit),
        "dividends_total" => npsum(f.dividends),
        "profit_tax_total" => npsum(f.profit_tax),
        "firm_deposits" => npsum(s.firm_deposit),
        "household_deposits" => npsum(s.hh_deposit),
        "wealth_gini" => gini(s.hh_deposit),
        "income_gini" => gini(hh.yd_last),
        "government_deficit" => deficit,
        "government_deficit_to_gdp" => annual_gdp > 0 ? deficit / annual_gdp : NaN,
        "government_debt" => -government_net_assets,
        "government_debt_to_gdp" => annual_gdp > 0 ? -government_net_assets / annual_gdp : NaN,
        "workers_per_firm_std" => npstd(Float64.(f.n_workers)),
        "firm_growth_kurtosis" => firm_growth_kurtosis(f.units_sold[1:n_c], f.units_sold_previous[1:n_c]),
        "firms_without_workers" => Float64(count(==(0), f.n_workers))]
    append!(metrics, financial_metrics(m, annual_gdp))
    append!(metrics, capital_metrics(m, n_c, investment_nominal, investment_units))
    append!(metrics, open_economy_metrics(m, price_domestic, gdp_nominal))
    append!(metrics, flow_matrix_metrics(l, investment_nominal))
    append!(metrics, skill_metrics(m))
    append!(metrics, equity_metrics(m, annual_gdp))
    append!(metrics, aggregate_shock_metrics(m))
    return metrics
end
