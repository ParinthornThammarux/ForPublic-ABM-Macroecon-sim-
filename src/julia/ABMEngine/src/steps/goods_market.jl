# Step 7: ตลาดสินค้า (src/abm/steps.py `goods_market`, Plan.md §4, §5.2)
# รัฐ C-firm และ RoW (ส่งออก) ซื้อก่อน แล้ว household ตั้งงบบริโภค (ส่วนหนึ่งซื้อสินค้านำเข้า) และซื้อสินค้า
# firm บันทึกต้นทุนขายและค่าเสื่อมของทุน

"""หน่วยจัดซื้อของรัฐซื้อสินค้าก่อน HH ด้วยงบ G^p · p̄_{t−1} แบ่งเท่ากัน (Plan.md §5.4)

เลขสุ่มดึงเป็น array ขนาดคงที่ทุก period แม้ G^p = 0 (CRN) คืน (firm ผู้ขาย, จำนวนหน่วย) ของแต่ละรายการ
"""
function government_purchases!(m::ModelState, n_partners::Int)
    f, gov, l = m.firms, m.government, m.ledger
    cfg_g, cfg_h = m.config.government, m.config.households
    units = cfg_g.procurement_units
    n_c = count(!, f.is_capital_firm)
    if length(gov.purchase_supplier) != units  # intervention เปลี่ยนจำนวนหน่วยจัดซื้อ
        gov.purchase_supplier = mod.(0:units-1, n_c) .+ 1
    end
    g = rng(m, :PROCUREMENT)
    entry_key = random!(g, units)
    candidates = draw_candidates(g, 0, n_c, units, n_partners)
    switch_draw = random!(g, units)
    total = cfg_g.purchases_share * gov.reference_output * m.price_history[end]
    budget = fill(total / units, units)
    buyers = total > 0 ? stable_argsort(entry_key) : Int[]
    buyer, seller, quantity, gov.purchase_supplier = match_goods(
        buyers, budget, gov.purchase_supplier, candidates, switch_draw, f.price, f.stock_for_sale,
        cfg_h.goods_choice_intensity)
    payment = npmin.(quantity .* f.price[seller], budget[buyer])
    transfer!(l, flow(m, :GOVERNMENT_PURCHASES), government(), firms(seller), payment)
    gov.purchases_value = npsum(payment)
    gov.purchases_units = npsum(quantity)
    return seller, quantity
end

"""C-firm ซื้อสินค้าทุนจาก K-firm ก่อนตลาดสินค้าบริโภค (Plan.md §5.12) ทุนที่ซื้อใช้ผลิตได้ตั้งแต่ period ถัดไป"""
function capital_goods_market!(m::ModelState)
    f, l, cfg = m.firms, m.ledger, m.config.firms
    n_f = length(f.price)
    n_c = count(!, f.is_capital_firm)
    f.investment_spent = zeros(n_f)
    f.investment_bought = zeros(n_f)
    any(f.is_capital_firm) || return Int[], Float64[]
    g = rng(m, :CAPITAL_MARKET)
    entry_key = random!(g, n_f)
    candidates = draw_candidates(g, n_c, n_f, n_f, cfg.capital_search_partners - 1)
    switch_draw = random!(g, n_f)
    principal_due, interest_due = debt_service_by_firm(l.loans, n_f)
    cash = npmax.(l.stocks.firm_deposit .- principal_due .- interest_due, 0.0)
    budget = npmin.(f.investment_demand, cash)
    active = findall(>(0.0), budget)
    buyers = active[stable_argsort(entry_key[active])]
    buyer, seller, quantity, f.capital_supplier = match_goods(
        buyers, budget, f.capital_supplier, candidates, switch_draw, f.price, f.stock_for_sale,
        cfg.capital_choice_intensity)
    payment = npmin.(quantity .* f.price[seller], budget[buyer])
    transfer!(l, flow(m, :INVESTMENT), firms(buyer), firms(seller), payment)
    f.investment_spent = bincount(buyer, payment, n_f)
    f.investment_bought = bincount(buyer, quantity, n_f)
    bought = findall(>(0.0), f.investment_spent)
    if !isempty(bought)  # ทุนใหม่ 1 batch ต่อ firm ต่อ period ที่ต้นทุนที่จ่ายจริง
        acquire!(l, l.capital, bought, f.investment_bought[bought], f.investment_spent[bought],
                 m.t, cfg.capital_duration)
    end
    return seller, quantity
end

"""RoW ซื้อสินค้าส่งออกจาก C-firm หลังรัฐ ก่อน HH ด้วยงบ X^d · p̄_{t−1} แบ่งเท่ากันทุกหน่วยซื้อ (§5.8)

ตลาดเดียวกับ `government_purchases!` เลขสุ่มจาก stream ของ RoW ดึงเป็น array ขนาดคงที่ทุก period (CRN)
คืน (firm ผู้ขาย, จำนวนหน่วย) ของแต่ละรายการ"""
function exports!(m::ModelState, n_partners::Int, stock::Vector{Float64})
    row, f, l = m.rest_of_world, m.firms, m.ledger
    cfg = m.config.open_economy
    units = cfg.export_buyers
    n_c = count(!, f.is_capital_firm)
    if length(row.export_supplier) != units  # intervention เปลี่ยนจำนวนหน่วยซื้อ
        row.export_supplier = mod.(0:units-1, n_c) .+ 1
    end
    g = rng(m, :REST_OF_WORLD)
    entry_key = random!(g, units)
    candidates = draw_candidates(g, 0, n_c, units, n_partners)
    switch_draw = random!(g, units)
    demand_units = export_demand(row.export_scale, row.real_exchange_rate, cfg.export_price_elasticity)
    total = demand_units * m.price_history[end]
    budget = fill(total / units, units)
    buyers = total > 0 ? stable_argsort(entry_key) : Int[]
    buyer, seller, quantity, row.export_supplier = match_goods(
        buyers, budget, row.export_supplier, candidates, switch_draw, f.price, stock,
        m.config.households.goods_choice_intensity)
    payment = npmin.(quantity .* f.price[seller], budget[buyer])
    transfer!(l, flow(m, :EXPORTS), rest_of_world(), firms(seller), payment)
    row.exports_value = npsum(payment)
    row.exports_units = npsum(quantity)
    return seller, quantity
end

function goods_market!(m::ModelState)
    hh, f, l = m.households, m.firms, m.ledger
    cfg_h = m.config.households
    s = l.stocks
    n_f = length(f.price)

    hh.yd_expected = update_income_expectation(hh.yd_expected, hh.yd_last,
                                               cfg_h.income_expectation_speed)
    # saving channel: ดอกเบี้ยเงินฝากสูง → ออมมากขึ้น (α₁ ลด) ตาม bank ที่ HH ฝากอยู่
    mpc_income = income_propensity(cfg_h.propensity_to_consume_income,
                                   cfg_h.saving_interest_sensitivity, m.banks.deposit_rate[l.hh_bank])
    if hh.mpc_scale !== nothing  # กลุ่มเจ้าของหุ้น: α₁ ต่างกันตามกลุ่ม (Plan.md §5.2.1)
        mpc_income = npclip.(mpc_income .* hh.mpc_scale, 0.0, 1.0)
    end
    equity_gain = equity_enabled(m.config) ? equity_valuation_gap(l.snapshot, hh.equity_weight) : nothing
    # shock ร่วม (§5.22): κ_t คูณงบรายได้ + wealth ของ household ทุกคน (ปิด = nothing = สมการเดิมทุกบิต)
    sentiment = consumption_shock_enabled(m.config) ?
                consumption_sentiment(m.aggregate_shock, m.config.aggregate_shock.consumption_persistence,
                                      m.config.aggregate_shock.consumption_sigma) : nothing
    budget = consumption_budget(s.hh_deposit, l.snapshot.hh_deposit, hh.yd_expected, mpc_income,
                                cfg_h.propensity_to_consume_wealth,
                                m.config.household_credit.spending_share .* hh.loan_proceeds;
                                equity_gain, equity_effect=option(option(m.config, :equity_market, (;)), :wealth_effect, 0.0),
                                sentiment)

    n_partners = cfg_h.goods_search_partners - 1
    public_seller, public_quantity = government_purchases!(m, n_partners)
    capital_seller, capital_quantity = capital_goods_market!(m)
    # ของที่รัฐซื้อไปแล้วไม่เหลือให้ RoW และ HH
    stock_left = npmax.(f.stock_for_sale .- bincount(public_seller, public_quantity, n_f), 0.0)
    row = m.rest_of_world
    export_seller, export_quantity = Int[], Float64[]
    if row !== nothing
        export_seller, export_quantity = exports!(m, n_partners, stock_left)
        stock_left = npmax.(stock_left .- bincount(export_seller, export_quantity, n_f), 0.0)
        # HH ใช้งบส่วนหนึ่ง m_t ซื้อสินค้านำเข้า (RoW ขายได้ไม่จำกัดที่ราคา p^m) ที่เหลือซื้อในประเทศ
        import_spend = row.import_share .* budget
        buyers_abroad = findall(>(0.0), import_spend)
        transfer!(l, flow(m, :IMPORTS), households(buyers_abroad), rest_of_world(),
                  import_spend[buyers_abroad])
        row.imports_value = npsum(import_spend)
        row.imports_units = row.imports_value / import_price(row)
        budget = budget .- import_spend
    end

    n_c = count(!, f.is_capital_firm)
    g = rng(m, :GOODS_MARKET)
    n_h = length(hh.employer)
    entry_key = random!(g, n_h)
    candidates = draw_candidates(g, 0, n_c, n_h, n_partners)
    switch_draw = random!(g, n_h)
    active = findall(>(0.0), budget)
    buyers = active[stable_argsort(entry_key[active])]
    buyer, seller, quantity, hh.supplier = match_goods(
        buyers, budget, hh.supplier, candidates, switch_draw, f.price, stock_left,
        cfg_h.goods_choice_intensity)
    payment = npmin.(quantity .* f.price[seller], budget[buyer])
    transfer!(l, flow(m, :CONSUMPTION), households(buyer), firms(seller), payment)

    f.sales, f.revenue = sales_by_firm(vcat(public_seller, capital_seller, export_seller, seller),
                                       vcat(public_quantity, capital_quantity, export_quantity, quantity),
                                       f.price)
    f.units_sold_previous = f.units_sold
    f.units_sold = copy(f.sales)  # ค่าจริงของ period นี้ (f.sales อาจถูกตั้งใหม่เมื่อ firm เข้าแทน)
    # ต้นทุนขาย = ต้นทุนเฉลี่ยถ่วงน้ำหนัก × หน่วยที่ขาย (V ตอนนี้ = V_{t−1} + W_t)
    value = npmax.(s.firm_inventory_value, 0.0)
    average_cost = weighted_average_cost(value, f.stock_for_sale)
    f.cogs = npmin.(average_cost .* f.sales, value)
    remove_inventory_value!(l, everyone(n_f), f.cogs)
    f.inventory = f.stock_for_sale .- f.sales
    f.depreciation = depreciate!(l, l.capital, m.t)
    # π^op ยังไม่รวมดอกเบี้ย (step 8) แต่หักค่าเสื่อมของทุน (ไม่ใช่เงินสด: Plan.md §5.12)
    f.profit = operating_profit(f.revenue, f.cogs) .- f.depreciation
    return nothing
end
