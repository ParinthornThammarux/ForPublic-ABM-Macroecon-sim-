# Step 2: วางแผนการผลิต (src/abm/steps.py `plan_production`, `_plan_investment`, Plan.md §4, §5.1, §5.12)

"""C-firm คำนวณกำลังการผลิตของทุนและแผนลงทุน แล้วตัด y^d ไม่เกินกำลังการผลิต (Plan.md §5.12)

คืน desired output ที่ถูกตัดแล้ว (K-firm ไม่ถูกตัด) แผนลงทุนเก็บใน `f.investment_*`
"""
function plan_investment!(m::ModelState, desired::Vector{Float64}, lending_rate::Float64)
    f, cfg, l = m.firms, m.config.firms, m.ledger
    n_f = length(f.price)
    consumption = .!f.is_capital_firm
    f.capital_units = units_in_service(l.capital, m.t, n_f)
    capacity = output_capacity(f.capital_units, f.productivity, cfg.capital_labor_ratio)
    f.capacity = @. ifelse(consumption, capacity, Inf)

    needed = @. ifelse(capacity > 0.0, desired / capacity, 1.0)
    # L/V^cap ต้น period ของแต่ละ firm: ตัวถ่วงภาระดอกเบี้ยของหนี้ (ไม่มีทุน → 0)
    leverage = @. ifelse(l.stocks.firm_capital_value > 1e-12,
                         l.stocks.firm_loans / l.stocks.firm_capital_value, 0.0)
    growth = desired_capacity_growth(
        f.profit_rate, npmin.(1.0, needed), lending_rate;
        target_profit_rate=f.target_profit_rate, reference_loan_rate=f.reference_loan_rate,
        target_utilization=cfg.target_utilization, profit_weight=cfg.investment_profit_weight,
        utilization_weight=cfg.investment_utilization_weight,
        interest_multiplier=option(cfg, :investment_interest_multiplier, 1.0),
        leverage=leverage, leverage_weight=option(cfg, :investment_leverage_interest_weight, 0.0))
    # shock ของแผนลงทุน (§5.22.1): λ_t คูณแผนปกติของ C-firm ทุกราย (ปิด = nothing = สมการเดิมทุกบิต)
    sentiment = investment_shock_enabled(m.config) ?
                investment_sentiment(m.investment_shock, m.config.aggregate_shock.investment_persistence,
                                     m.config.aggregate_shock.investment_sigma) : nothing
    units = desired_investment_units(
        growth, f.capital_units, units_retiring(l.capital, m.t, n_f),
        required_capital(f.sales_expected, f.productivity, cfg.capital_labor_ratio,
                         cfg.target_utilization),
        cfg.capital_extinction_floor; sentiment)
    f.investment_units = @. ifelse(consumption, units, 0.0)
    f.investment_demand = f.investment_units .* f.price[f.capital_supplier]
    # K-firm เห็นคำสั่งซื้อของ period นี้: ยอดขายที่คาด = max(ค่าคาดแบบ adaptive, คำสั่งซื้อ) (Plan.md §5.12)
    buyers = findall(consumption)
    orders = bincount(f.capital_supplier[buyers], f.investment_units[buyers], n_f)
    f.sales_expected = @. ifelse(consumption, f.sales_expected, npmax(f.sales_expected, orders))
    desired = @. ifelse(consumption, desired,
                        desired_output(f.sales_expected, f.inventory, cfg.inventory_target))
    return @. npmin(desired, f.capacity)
end

"""Step 2: bank ประกาศดอกเบี้ยเงินฝาก, firm อัปเดต expected sales, ค่าจ้างเสนอ, markup, ราคา (รวม cost
channel) และความต้องการแรงงานก่อนข้อจำกัดทางการเงิน (Plan.md §5.1, §5.3)"""
function plan_production!(m::ModelState)
    f, cfg, cfg_b, l = m.firms, m.config.firms, m.config.banks, m.ledger
    s = l.stocks
    policy = m.central_bank.policy_rate
    n_f = length(f.price)

    m.banks.deposit_rate = deposit_rate(
        policy, cfg_b.deposit_spread, cfg_b.liquidity_premium, s.bank_reserves,
        s.bank_deposits_liab, cfg_b.liquidity_target, cfg_b.deposit_rate_beta, m.deposit_rate_pivot)

    g = rng(m, :FIRM_SHOCKS)
    markup_shock = uniform!(g, 0.0, cfg.markup_shock_max, n_f)
    wage_shock = uniform!(g, 0.0, cfg.wage_shock_max, n_f)

    f.loan_rate = average_loan_rate(l.loans, n_f, policy + cfg_b.loan_spread)
    # จังหวะปรับราคา/ค่าจ้างต่างกัน (Calvo: Plan.md §5.18.1) 1.0 = ปรับทุกไตรมาสเหมือนเดิมทุกบิต (ไม่ดึงเลขสุ่ม)
    theta_price = option(cfg, :price_adjust_probability, 1.0)
    theta_wage = option(cfg, :wage_adjust_probability, 1.0)
    adjust_price = adjust_wage = nothing
    if theta_price < 1.0 || theta_wage < 1.0
        timing = rng(m, :FIRM_TIMING)
        adjust_price = adjusts_now(random!(timing, n_f), theta_price)
        adjust_wage = adjusts_now(random!(timing, n_f), theta_wage)
    end
    idle = cfg.idle_wage_cut ? idle_firms(f.n_workers, f.unfilled_vacancies) : nothing
    if cfg.wage_rule == "threshold"
        last = m.last_metrics
        unemployment = last === nothing ? m.config.initial.unemployment_rate :
                       last["unemployment_rate"]
        wage_offer = update_wage_offer_threshold(
            f.wage_offer, f.fired, unemployment, cfg.wage_unemployment_threshold, wage_shock,
            cfg.minimum_wage, idle)
    else
        wage_offer = update_wage_offer(f.wage_offer, f.unfilled_vacancies, f.fired, wage_shock,
                                       cfg.minimum_wage, idle)
    end
    # nominal growth: ค่าจ้างเสนอโตตามเป้า g_SS ทุกไตรมาส ราคาตามผ่าน markup on unit cost (Plan.md §5.12)
    wage_offer = index_wage_offer(wage_offer, cfg.wage_indexation)
    if adjust_wage !== nothing
        # ผู้ที่ไม่ปรับ: คงค่าเดิม หรือขยับตาม g_SS ทุกไตรมาส (Plan.md §5.18.1: calvo_wage_trend_indexation)
        held = option(cfg, :calvo_wage_trend_indexation, false) ?
               index_wage_offer(f.wage_offer, cfg.wage_indexation) : f.wage_offer
        wage_offer = hold_unless(adjust_wage, wage_offer, held)
    end
    f.wage_offer = wage_offer
    anchor = @. ifelse(f.is_capital_firm, f.markup_anchor_capital, f.markup_anchor_consumption)
    markup = update_markup(f.markup, f.inventory, f.sales, cfg.inventory_target, markup_shock,
                           cfg.markup_rule == "gap", cfg.markup_gap_floor, cfg.markup_reversion,
                           anchor)
    adjust_price === nothing || (markup = hold_unless(adjust_price, markup, f.markup))
    f.markup = markup
    f.sales_expected = expected_sales(f.sales_expected, f.sales, cfg.expectation_speed)
    price = unit_price(f.markup, f.wage_offer, f.productivity, cfg.cost_channel_share, f.loan_rate)
    adjust_price === nothing || (price = hold_unless(adjust_price, price, f.price))
    f.price = price
    desired = desired_output(f.sales_expected, f.inventory, cfg.inventory_target)
    if any(f.is_capital_firm)
        desired = plan_investment!(m, desired, policy + cfg_b.loan_spread)
    end
    # ทักษะต่างกัน (§5.18.6): firm รู้ทักษะเฉลี่ยของพนักงานตัวเอง จึงวางแผนหัวจากผลผลิตต่อหัวที่เป็นจริง
    skill_avg = mean_skill_by_firm(m.households.employer, m.households.skill, f.n_workers)
    f.labor_demand = desired_workers(desired, skill_avg === nothing ? f.productivity : f.productivity .* skill_avg)
    return nothing
end
