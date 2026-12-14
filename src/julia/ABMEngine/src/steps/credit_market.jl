# Step 3: ตลาดสินเชื่อ (src/abm/steps.py `credit_market`, Plan.md §4, §5.1, §5.3, §5.12)
# การคัดด้วย PD (`banks.credit_rationing`: §5.17) ใช้ที่ว่างด้านภาระหนี้จาก OCF แทนเพดาน leverage

"""Step 3 (ต่อ): HH ขอกู้เข้าหาหนี้เป้าหมาย ภายใต้เพดาน DSTI และวงเงินที่ bank เหลือ (Plan.md §5.16)

ใช้ `match_credit` ตัวเดิม: HH เป็น "ผู้กู้" ที่ว่างด้านภาระหนี้ = ที่ว่าง DSTI และไม่มีเพดาน leverage
เงินกู้เข้า deposit ทันที ส่วนที่ใช้จ่ายได้ใน period นี้เก็บใน `hh.loan_proceeds` (ใช้ตั้งงบบริโภคใน step 7)"""
function household_credit_market!(m::ModelState, capacity::Vector{Float64}, ratio::Vector{Float64})
    hh, l = m.households, m.ledger
    cfg, cfg_b = m.config.household_credit, m.config.banks
    book = l.household_loans
    n_h = length(hh.employer)
    principal_due, interest_due_ = service_due_by_borrower(book, n_h)  # รวมต่อผู้กู้ในรอบเดียว (ไม่สร้าง array รายแถว)
    demand = household_credit_demand(hh.yd_expected, l.stocks.hh_loans, cfg.target_debt_to_income,
                                     cfg.adjustment_speed)
    room = household_service_room(hh.yd_expected, principal_due, interest_due_, cfg.max_service_to_income)
    g = rng(m, :HOUSEHOLD_CREDIT)
    entry_key = random!(g, n_h)
    candidates = draw_candidates(g, 0, n_banks(l), n_h, cfg_b.credit_search_partners)
    offer = loan_rate(m.central_bank.policy_rate, cfg_b.loan_spread + cfg.spread,
                      cfg_b.capital_shortfall_premium, ratio[candidates], cfg_b.capital_ratio_target,
                      0.0, 0.0)  # ไม่มี leverage premium ของ HH
    wanting = findall(i -> demand[i] > 0.0 && room[i] > 0.0, 1:n_h)
    borrowers = wanting[stable_argsort(entry_key[wanting])]
    household, bank, amount, rate = match_credit(borrowers, demand, candidates, offer, room,
                                                 fill(Inf, n_h), capacity, fill(1.0 / cfg.loan_term, n_h))
    hh.loan_proceeds = bincount(household, amount, n_h)
    isempty(amount) || originate!(l, book, household, bank, amount, rate, cfg.loan_term)
    return nothing
end

"""Step 3: firm คำนวณความต้องการสินเชื่อแล้วขอกู้จาก bank ที่สุ่มเจอ bank อนุมัติตามวงเงินทุน, leverage
และ DSCR สินเชื่อสร้างเงินฝากใหม่ ส่วนที่ไม่ได้ครบทำให้ firm ลดการจ้างงาน"""
function credit_market!(m::ModelState)
    f, cfg, cfg_b, l = m.firms, m.config.firms, m.config.banks, m.ledger
    s = l.stocks
    n_f = length(f.price)

    principal_due, interest_due = debt_service_by_firm(l.loans, n_f)
    service = principal_due .+ interest_due
    workers = Float64.(f.labor_demand)
    # ต้นทุนต่อหัว = ค่าจ้างเสนอ × ทักษะเฉลี่ยของพนักงานตัวเอง (§5.18.6; ไม่มีทักษะ = ค่าจ้างเสนอเดิม)
    skill_avg = mean_skill_by_firm(m.households.employer, m.households.skill, f.n_workers)
    wage_per_head = skill_avg === nothing ? f.wage_offer : f.wage_offer .* skill_avg
    debt_share = option(cfg, :investment_debt_share, 0.0)
    if debt_share == 0.0  # pecking order ของ §5.12 (เดิมทุกบิต)
        f.credit_demand = credit_demand(workers, wage_per_head, cfg.liquidity_buffer, service,
                                        s.firm_deposit, f.investment_demand)
        # เงินกู้แบ่งเป็นส่วนค่าจ้าง (ผ่อน η) กับส่วนลงทุน (ผ่อน η_I) ตามสัดส่วนของรายจ่าย (Plan.md §5.12)
        spending = @. wage_per_head * workers * (1.0 + cfg.liquidity_buffer) + f.investment_demand
        investment_share = @. ifelse(spending > 0.0, f.investment_demand / spending, 0.0)
    else  # กู้ θ_I ของค่าลงทุนเสมอ (§5.24) ส่วนลงทุนของคำขอผ่อน η_I
        f.credit_demand, investment_share = credit_demand_investment_debt(
            workers, wage_per_head, cfg.liquidity_buffer, service, s.firm_deposit,
            f.investment_demand, debt_share)
    end
    principal_share = @. (1.0 - investment_share) / cfg_b.loan_term +
                         (investment_share / cfg_b.investment_loan_term)

    # ฝั่ง bank: ทุน → วงเงินและส่วนต่างอัตราดอกเบี้ย
    net_worth_b = net_worth(s)[BANK]
    ratio = capital_ratio(net_worth_b, s.bank_loans)
    capacity = lending_capacity(net_worth_b, s.bank_loans, cfg_b.capital_ratio_min)
    # ฝั่ง firm: NW ที่ bank ใช้วัด leverage ปกติไม่นับมูลค่าทุน (`leverage_includes_capital` นับตาม §3.1)
    capital_value = cfg_b.leverage_includes_capital ? s.firm_capital_value : 0.0
    net_worth_f = firm_net_worth(s.firm_deposit, s.firm_inventory_value, s.firm_loans, capital_value)
    leverage = firm_leverage(s.firm_loans, net_worth_f)
    lev_room = leverage_room(s.firm_loans, net_worth_f, cfg_b.max_firm_leverage)
    margin = expected_gross_margin(f.price, f.sales_expected, f.wage_offer ./ f.productivity)
    svc_room = service_room(margin, cfg_b.dscr_min, principal_due, interest_due)

    g = rng(m, :CREDIT_MARKET)
    entry_key = random!(g, n_f)
    candidates = draw_candidates(g, 0, n_banks(l), n_f, cfg_b.credit_search_partners)
    offer = loan_rate(m.central_bank.policy_rate, cfg_b.loan_spread, cfg_b.capital_shortfall_premium,
                      ratio[candidates], cfg_b.capital_ratio_target, cfg_b.leverage_premium,
                      reshape(leverage, 1, :))
    # sub-agent ของ bank: ส่วนต่างอัตราเงินกู้ของ bank แต่ละแห่งต่างกัน (§5.18.4) firm เห็นราคาของ bank ที่สุ่มเจอ
    m.banks.loan_spread_offset === nothing ||
        (offer = npmax.(offer .+ m.banks.loan_spread_offset[candidates], 0.0))

    if cfg_b.credit_rationing != "leverage"  # คัดด้วย PD จาก OCF แทนเพดาน leverage (§5.17)
        aversion = ifelse.(f.is_capital_firm, f.pd_risk_aversion_capital, f.pd_risk_aversion_consumption)
        best_quote = vec(minimum(offer; dims=1))
        # `pd_consumption`: K-firm ยังใช้เพดาน leverage เดิม (ไม่ถูกคัดด้วย PD)
        by_pd = cfg_b.credit_rationing == "pd_consumption" ? .!f.is_capital_firm : trues(n_f)
        # OCF ที่ bank ใช้: ปกติของ period ก่อน; K-firm เลือกใช้ OCF ที่คาดได้ (§5.17: ผลิตตามคำสั่งซื้อที่เห็นแล้ว)
        ocf_seen = f.operating_cash_flow
        # ดอกเบี้ยเงินฝากที่ firm ได้รับ (period ก่อน: คู่กับ OCF) ไม่นับเป็นกระแสเงินสดที่ใช้จ่ายภาระหนี้ (§5.17)
        cfg_b.pd_ocf_excludes_deposit_interest && (ocf_seen = ocf_seen .- f.deposit_interest_received)
        cfg_b.pd_capital_expected_cash_flow &&
            (ocf_seen = ifelse.(f.is_capital_firm, margin .- principal_due, ocf_seen))
        demand_service = (best_quote .+ principal_share) .* f.credit_demand
        weight = option(cfg_b, :pd_leverage_weight, 0.0)
        if weight == 0.0  # Eq. 3.13 เดิม (ทุกบิต)
            pd_room = pd_service_room(ocf_seen, aversion, best_quote, cfg_b.pd_ocf_slope)
            f.credit_default_probability = default_probability(ocf_seen, demand_service, aversion,
                                                               cfg_b.pd_ocf_slope)
        else  # PD รวม leverage หลังกู้ (§5.17.1)
            pd_room = pd_leverage_service_room(ocf_seen, aversion, best_quote, principal_share,
                                               cfg_b.pd_ocf_slope, weight, s.firm_loans, net_worth_f)
            f.credit_default_probability = default_probability_leverage(
                ocf_seen, demand_service, aversion, cfg_b.pd_ocf_slope, weight, s.firm_loans, net_worth_f,
                f.credit_demand)
        end
        lev_room = ifelse.(by_pd, Inf, lev_room)
        svc_room = ifelse.(by_pd, npmin.(svc_room, pd_room), svc_room)
    end
    wanting = findall(>(0.0), f.credit_demand)
    borrowers = wanting[stable_argsort(entry_key[wanting])]
    firm, bank, amount, rate = match_credit(borrowers, f.credit_demand, candidates, offer, svc_room,
                                            lev_room, capacity, principal_share)
    if !isempty(amount) && !any(f.is_capital_firm)
        originate!(l, l.loans, firm, bank, amount, rate, cfg_b.loan_term)
    elseif !isempty(amount)
        invest = amount .* investment_share[firm]
        for (part, term) in ((amount .- invest, cfg_b.loan_term), (invest, cfg_b.investment_loan_term))
            made = findall(>(0.0), part)
            isempty(made) || originate!(l, l.loans, firm[made], bank[made], part[made], rate[made], term)
        end
    end
    f.credit_granted = bincount(firm, amount, n_f)
    if m.config.household_credit.enabled  # firm ได้คิวก่อน HH ใช้วงเงินที่ bank เหลือ (§5.16)
        left = capacity .- bincount(bank, amount, n_banks(l))
        household_credit_market!(m, npmax.(left, 0.0), ratio)
    end

    # เงินฝากตอนนี้รวมสินเชื่อที่ได้แล้ว: firm จ้างได้เท่าที่เงินหลังกันภาระหนี้รองรับ
    f.labor_demand = financed_labor_demand(workers, s.firm_deposit, zeros(n_f), service,
                                           wage_per_head, cfg.liquidity_buffer)
    # ทักษะต่างกัน (§5.18.6): ค่าจ้างรวมที่จ่ายได้จริง ≤ เงินฝากหลังกันภาระหนี้ (ใช้เป็นเพดานแข็งตอนปลด/จ้างใน step 4)
    m.households.skill === nothing ||
        (f.payroll_budget = (1.0 - 1e-9) .* npmax.(s.firm_deposit .- service, 0.0))
    return nothing
end
