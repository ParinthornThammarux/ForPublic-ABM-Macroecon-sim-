# ค่าเริ่มต้นแบบ steady state (Plan.md §5.9, §5.12, §5.16, §5.17; port ของ `abm/init/simple.py`)
#
# **M7:** ตัวสร้าง state เริ่มต้นย้ายมาอยู่ฝั่ง Julia เพื่อให้ Julia เป็นแหล่งความจริงเดียวของโมเดล Python ส่งแค่
# config กับ seed (`write_job` ใน abm/engine/export.py) ลำดับการดึงเลขสุ่มและลำดับการคำนวณทุกขั้นตรงกับ Python
# เดิม (state เริ่มต้นตรงทุกบิต: เทียบ digest ได้จาก `tests/engine/golden_python_core/`)
#
# หลักการ: ตั้ง state เริ่มต้นให้ **สอดคล้องกันทางบัญชี** (ทุก instrument สมดุล, NW_cb = 0) และอยู่ใกล้สมดุลของ
# วงจรรายได้ เพื่อไม่ให้ช่วงแรกของการจำลองเป็น transient ใหญ่ (ส่วนที่เหลือใช้ burn-in) markup เริ่มต้นหาด้วย
# root finding (`solve_clearing_markup`) ให้ตลาดสินค้าบริโภค clear เมื่อ HH รักษา wealth คงที่

"""เศรษฐกิจเริ่มต้นไม่ได้ (ตรงกับ `ValueError` ของ Python ใน `build_initial_state`): Python แปลงกลับเป็น `ValueError`"""
struct InitError <: Exception
    msg::String
end
Base.showerror(io::IO, e::InitError) = print(io, e.msg)

# ---- ตัวช่วยที่ตรงกับ Python/numpy ----

"""`round(x)` ของ Python (half-even) เป็นจำนวนเต็ม"""
pyround(x::Float64) = round(Int, x)

"""Brent root finding ตรงกับ `scipy.optimize.brentq` (zeros/brentq.c) ทุกบิต: ใช้ลำดับการคำนวณเดียวกัน"""
function brentq(f, xa::Float64, xb::Float64; xtol::Float64, rtol::Float64, maxiter::Int=100)
    xpre, xcur = xa, xb
    xblk = fblk = spre = scur = 0.0
    fpre = f(xpre)
    fcur = f(xcur)
    fpre == 0 && return xpre
    fcur == 0 && return xcur
    signbit(fpre) == signbit(fcur) && error("f(a) และ f(b) ต้องมีเครื่องหมายต่างกัน")
    for _ in 1:maxiter
        if fpre != 0 && fcur != 0 && signbit(fpre) != signbit(fcur)
            xblk = xpre
            fblk = fpre
            spre = scur = xcur - xpre
        end
        if abs(fblk) < abs(fcur)
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        end
        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        (fcur == 0 || abs(sbis) < delta) && return xcur
        if abs(spre) > delta && abs(fcur) < abs(fpre)
            if xpre == xblk
                stry = -fcur * (xcur - xpre) / (fcur - fpre)          # interpolate
            else
                dpre = (fpre - fcur) / (xpre - xcur)                  # extrapolate
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            end
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta)  # ก้าวสั้นที่ดี
                spre = scur
                scur = stry
            else
                spre = sbis
                scur = sbis
            end
        else
            spre = sbis
            scur = sbis
        end
        xpre = xcur
        fpre = fcur
        xcur += abs(scur) > delta ? scur : (sbis > 0 ? delta : -delta)
        fcur = f(xcur)
    end
    error("brentq ไม่ลู่เข้าใน $maxiter รอบ")
end

# ---- กฎที่ใช้เฉพาะตอนเริ่มต้น ----

"""r^D เมื่อสภาพคล่องเกินเป้า: max(0, r^cb − μ^D) (จุดหมุนของ deposit beta: §5.3)"""
deposit_rate_floor(policy_rate::Float64, spread::Float64) = pymax(0.0, policy_rate - spread)

"""กลุ่มเจ้าของหุ้น (§5.2.1): คนที่ draw ต่ำสุด N_o = max(1, round(f N)) คน; คืน (is_owner, equity_weight)"""
function owner_class(n::Int, fraction::Float64, equity_share::Float64, draw::Vector{Float64})
    n_owner = min(max(1, pyround(fraction * n)), n - 1)
    is_owner = zeros(Bool, n)
    is_owner[stable_argsort(draw)[1:n_owner]] .= true
    weight = [o ? equity_share / n_owner : (1.0 - equity_share) / (n - n_owner) for o in is_owner]
    return is_owner, weight
end

"""ตัวคูณ α₁ ของแต่ละคน: เจ้าของ = ratio × คนอื่น และค่าเฉลี่ยถ่วงรายได้ = α₁ เดิม (§5.2.1)"""
function owner_mpc_scale(is_owner, income::Vector{Float64}, ratio::Float64, alpha1::Float64)
    share = npsum(income[is_owner]) / npsum(income)
    other = 1.0 / (1.0 - share + share * ratio)
    if other * alpha1 > 1.0
        throw(InitError("owner_mpc_ratio = $ratio ต่ำเกินไป: คงค่าเฉลี่ย α₁ ไว้ได้ต้องให้คนอื่นมี α₁ > 1"))
    end
    return [o ? ratio * other : other for o in is_owner]
end

"""markup ของ C-firm ที่ทำให้ตลาดสินค้า clear (หน่วย: ยอดรวมต่อไตรมาส) คืน (effective_markup, household_income,
net_dividends) โดย m_eff = (1+μ)(1+χ r^L) − 1 รวมต้นทุนดอกเบี้ยแล้ว (ผู้เรียกแปลงกลับเป็น μ)"""
function solve_clearing_markup(config; private_wage_bill::Float64, public_wage_bill::Float64,
                               n_unemployed::Int, firm_loans::Float64, firm_loan_interest::Float64,
                               firm_deposits::Float64, capital_wage_bill::Float64=0.0)
    gov, firms, hh, banks, cb = config.government, config.firms, config.households, config.banks,
                                config.central_bank
    r_d = deposit_rate_floor(cb.policy_rate, banks.deposit_spread)
    r_r = reserve_rate(cb.policy_rate, cb.reserve_spread)
    r_b = bond_rate(cb.policy_rate, cb.bond_spread)
    alpha1 = income_propensity(hh.propensity_to_consume_income, hh.saving_interest_sensitivity, [r_d])[1]
    norm = (1.0 - alpha1) / hh.propensity_to_consume_wealth
    keep = 1.0 - gov.income_tax_rate
    benefit = gov.benefit_replacement_rate * config.initial.wage
    base = keep * (private_wage_bill + capital_wage_bill + public_wage_bill) + benefit * n_unemployed
    k = keep * r_d * norm
    tau_pi = gov.profit_tax_rate

    function solve_income(markup::Float64)
        profit_f = markup * private_wage_bill - capital_wage_bill - firm_loan_interest + r_d * firm_deposits
        dividends_f = firms.dividend_payout * pymax(profit_f * (1 - tau_pi), 0.0)
        dividends_b = 0.0
        deposits_h = norm * (base + keep * dividends_f) / (1.0 - k)
        income = (base + keep * (dividends_f + dividends_b)) / (1.0 - k)
        for _ in 1:100
            deposits = deposits_h + firm_deposits
            liquid = deposits - firm_loans + banks.capital_ratio_target * firm_loans
            bills = bill_demand([liquid], zeros(1), [deposits], banks.liquidity_target,
                                banks.reserve_requirement)[1]
            profit_b = firm_loan_interest + r_r * (liquid - bills) + r_b * bills - r_d * deposits
            dividends_b = banks.dividend_payout * pymax(profit_b * (1 - tau_pi), 0.0)
            income = (base + keep * (dividends_f + dividends_b)) / (1.0 - k)
            updated = norm * income
            abs(updated - deposits_h) <= 1e-13 * pymax(1.0, deposits_h) && break
            deposits_h = updated
        end
        return income, keep * (dividends_f + dividends_b)
    end

    residual(markup) = (1.0 + markup) * private_wage_bill - solve_income(markup)[1]
    low, high = -0.9, 5.0
    residual(low) < 0.0 < residual(high) ||
        throw(InitError("ไม่มี markup เริ่มต้นที่ทำให้ตลาดสินค้า clear (Plan.md §5.9)"))
    markup = brentq(residual, low, high; xtol=1e-14, rtol=1e-14)
    income, net_dividends = solve_income(markup)
    return (effective_markup=markup, household_income=income, net_dividends=net_dividends)
end

function split_evenly(total::Int, parts::Int)
    counts = fill(total ÷ parts, parts)
    counts[1:(total%parts)] .+= 1
    return counts
end

"""ς_c, ς_k ของการคัดสินเชื่อแบบ PD (§5.17): ค่าที่ระบุใน config หรือหาจาก OCF และภาระหนี้ของ steady state

PD ที่รวม leverage (γ = `pd_leverage_weight` > 0: §5.17.1) หัก γ·lev₀ ออก (lev₀ = ΣL/(ΣL + ΣNW⁺) ของ firm ชนิดนั้น)
ให้ firm ตัวแทนยังเริ่มที่ pr^D = pr⁰"""
function pd_risk_aversion(cfg_b, ocf, service, is_capital, n_k::Int, loans, net_worth)
    cfg_b.credit_rationing == "leverage" && return 0.0, 0.0
    n_k == 0 && throw(InitError("credit_rationing = 'pd' ต้องมี K-firm: OCF ของ steady state มาจากภาคทุน (§5.17)"))
    offset = libm_log(1.0 / cfg_b.pd_steady_state_probability - 1.0)
    weight = option(cfg_b, :pd_leverage_weight, 0.0)
    derived = Float64[]
    for kind in (.!is_capital, is_capital)
        total_service = npsum(service[kind])
        total_service <= 0.0 &&
            throw(InitError("ไม่มีหนี้เริ่มต้นให้หา ς จาก steady state: ระบุ banks.pd_risk_aversion_* เอง"))
        value = cfg_b.pd_ocf_slope * npsum(ocf[kind]) / total_service - offset
        if weight != 0.0
            debt = npsum(npmax.(loans[kind], 0.0))
            equity = npsum(npmax.(net_worth[kind], 0.0))
            value -= weight * (debt + equity > 0.0 ? debt / (debt + equity) : 0.0)
        end
        push!(derived, value)
    end
    given_c, given_k = cfg_b.pd_risk_aversion_consumption, cfg_b.pd_risk_aversion_capital
    return (given_c === nothing ? derived[1] : given_c, given_k === nothing ? derived[2] : given_k)
end

"""แตกหนี้ของแต่ละ firm เป็น `term` รุ่นอายุ 0..η−1 (รุ่นอายุ a คงเหลือ q (1 − a/η), q = 2 L / (η + 1))
คืน (borrower, principal, remaining, term) ของทุกรุ่นทุก firm"""
function loan_cohorts(firm_loans::Vector{Float64}, terms::Vector{Int})
    n_f = length(firm_loans)
    principal = 2.0 .* firm_loans ./ (terms .+ 1.0)
    borrower = reduce(vcat, [fill(i, terms[i]) for i in 1:n_f]; init=Int[])
    cohort_term = terms[borrower]
    first = cumsum(terms) .- terms
    ages = (1:length(borrower)) .- 1 .- first[borrower]
    loan_principal = principal[borrower]
    remaining = loan_principal .* (1.0 .- ages ./ cohort_term)
    return borrower, loan_principal, remaining, cohort_term
end

"""state เริ่มต้นของ RoW ที่ q₀ = 1 และ X = M (balanced trade: §5.8)"""
function initial_rest_of_world(cfg; domestic_price::Float64, household_income::Float64, n_consumption_firms::Int)
    exchange_rate = cfg.exchange_rate_initial * cfg.exchange_rate_index
    foreign_price = domestic_price / cfg.exchange_rate_initial
    return RestOfWorld(
        collect(0:cfg.export_buyers-1) .% n_consumption_firms .+ 1,   # export_supplier
        exchange_rate, foreign_price,
        cfg.import_share * household_income / domestic_price,         # export_scale
        exchange_rate * foreign_price,                                # previous_import_price
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
end

"""สร้าง state ทั้งโมเดลที่สอดคล้องกันทางบัญชีและ clear ตลาดสินค้า (`Model(config, seed)` ของ Python) ที่ไตรมาส 0

`header` คือ header ของ job (schema, config, config_table, interventions, contract); `seed` คือ seed ของ run"""
function build_initial_state(header, seed::Int)
    contract = parse_contract(header["contract"])
    config = load_config(header["schema"], header["config"], "config")
    base_config = load_config(header["schema"], header["base_config"], "base_config")
    n_h, n_c, n_k, n_b = config.population.n_households, config.population.n_cfirms,
                         config.population.n_kfirms, config.population.n_banks
    n_f = n_c + n_k
    cfg_f, cfg_h, cfg_g, cfg_b, cfg_cb, init = config.firms, config.households, config.government,
                                               config.banks, config.central_bank, config.initial
    g = make_generator(seed, STREAM_IDS.INITIALIZATION, 0)
    equity_on = equity_enabled(config)  # ตลาดหุ้น (§5.19): job ของ golden ไม่มี section นี้
    wage0 = init.wage
    life = cfg_f.capital_duration

    # ---- การจ้างงานและ bank ที่ฝากเงิน ----
    n_public = pyround(cfg_g.public_employment_share * n_h)
    n_unemployed = pyround(init.unemployment_rate * n_h)
    n_private = n_h - n_public - n_unemployed
    n_private < n_f && throw(InitError("ภาคเอกชนมีผู้จ้างงาน $n_private คน น้อยกว่าจำนวน firm $n_f"))
    n_capital_workers = 0
    if n_k > 0  # K-sector ผลิตสินค้าทุนเท่ากับการซื้อทดแทน K/κ พอดี (real stationary: §5.12)
        q = cfg_f.capital_labor_ratio / (cfg_f.target_utilization * life * cfg_f.capital_good_productivity)
        n_capital_workers = max(pyround(n_private * q / (1.0 + q)), n_k)
    end
    n_consumption_workers = n_private - n_capital_workers
    n_consumption_workers < n_c &&
        throw(InitError("C-firm มีพนักงาน $n_consumption_workers คน น้อยกว่าจำนวน C-firm $n_c"))
    order = permutation!(g, n_h) .+ 1
    employer = fill(UNEMPLOYED, n_h)
    employer[order[1:n_public]] .= PUBLIC
    workers_per_firm = split_evenly(n_consumption_workers, n_c)
    n_k > 0 && (workers_per_firm = vcat(workers_per_firm, split_evenly(n_capital_workers, n_k)))
    employer[order[n_public+1:n_public+n_private]] = reduce(vcat, [fill(i, workers_per_firm[i]) for i in 1:n_f])
    # ทักษะรายคน (§5.18.6): ตัวเลือกปิด (σ_k = 0) ไม่ดึงเลขสุ่มและไม่มี field นี้
    skill_dispersion = option(cfg_h, :skill_dispersion, 0.0)
    skill = skill_dispersion > 0.0 ?
            skill_levels(normals!(make_generator(seed, STREAM_IDS.HOUSEHOLD_SKILL, 0), n_h), skill_dispersion,
                         findall(>=(1), employer)) : nothing
    # ทักษะเสื่อมเมื่อว่างงาน (§5.21): ต้องมีอาร์เรย์ทักษะรายคน เก็บค่าตั้งต้นไว้ฟื้นกลับ (ไม่ดึงเลขสุ่ม)
    skill_decay = option(cfg_h, :skill_decay_rate, 0.0) > 0.0
    skill_decay && skill === nothing && (skill = ones(n_h))
    skill_base = skill_decay ? copy(skill) : nothing
    household_bank = integers!(g, 0, n_b, n_h) .+ 1
    firm_bank = integers!(g, 0, n_b, n_f) .+ 1
    # sub-agent ของ bank (§5.18.4): ขนาดและส่วนต่างอัตราเงินกู้ต่างกัน เลขสุ่มมาจาก stream ของตัวเอง
    # (g ยังดึงเท่าเดิมเพื่อไม่ให้เลขของส่วนอื่นเลื่อน)
    size_dispersion = option(cfg_b, :size_dispersion, 0.0)
    spread_dispersion = option(cfg_b, :loan_spread_dispersion, 0.0)
    bank_weights = nothing
    loan_spread_offset = nothing
    gb = make_generator(seed, STREAM_IDS.BANK_HETEROGENEITY, 0)
    if size_dispersion > 0.0
        bank_weights = bank_size_weights(normals!(gb, n_b), size_dispersion)
        household_bank = weighted_bank(random!(gb, n_h), bank_weights)
        firm_bank = weighted_bank(random!(gb, n_f), bank_weights)
    end
    if spread_dispersion > 0.0
        loan_spread_offset = loan_spread_offsets(normals!(make_generator(seed, STREAM_IDS.BANK_HETEROGENEITY, 1), n_b),
                                                 spread_dispersion)
    end

    # ---- firm: หนี้ เงินฝาก สต็อก ----
    is_capital = [i > n_c for i in 1:n_f]
    productivity = [c ? cfg_f.capital_good_productivity : cfg_f.labor_productivity for c in is_capital]
    productivity_dispersion = option(cfg_f, :productivity_dispersion, 0.0)
    if productivity_dispersion > 0.0  # C-firm มี productivity ต่างกัน ค่าเฉลี่ยเท่าเดิม (§5.18.2)
        gf = make_generator(seed, STREAM_IDS.FIRM_HETEROGENEITY, 0)
        z = normals!(gf, n_f)
        productivity[1:n_c] .*= productivity_multipliers(z[1:n_c], productivity_dispersion)
    end
    workers_f = Float64.(workers_per_firm)
    wage_bill = wage0 .* workers_f
    sales0 = productivity .* workers_f
    inventory0 = cfg_f.inventory_target .* sales0
    inventory_value = (wage0 ./ productivity) .* inventory0
    firm_deposit = init.firm_deposit_to_wage_bill .* wage_bill
    capital_firm_ratio = init.loan_to_wage_bill_capital_firms === nothing ? init.loan_to_wage_bill :
                         init.loan_to_wage_bill_capital_firms
    firm_loans = [c ? capital_firm_ratio : init.loan_to_wage_bill for c in is_capital] .* wage_bill
    consumption_term = init.consumption_loan_term === nothing ? cfg_b.loan_term : init.consumption_loan_term
    firm_term = [c ? cfg_b.loan_term : consumption_term for c in is_capital]
    # sub-agent ของ firm: หนี้และเงินฝากเริ่มต้นต่างกัน ผลรวมต่อชนิดเท่าเดิม (§5.18.5)
    loan_dispersion = option(cfg_f, :loan_dispersion, 0.0)
    deposit_dispersion = option(cfg_f, :deposit_dispersion, 0.0)
    if loan_dispersion > 0.0 || deposit_dispersion > 0.0
        gfin = make_generator(seed, STREAM_IDS.FIRM_FINANCE, 0)
        z_loan, z_deposit = normals!(gfin, n_f), normals!(gfin, n_f)  # ดึงครบทั้งสองชุดเสมอ
        firm_loans = firm_loans .* financial_multipliers(z_loan, loan_dispersion, is_capital)
        firm_deposit = firm_deposit .* financial_multipliers(z_deposit, deposit_dispersion, is_capital)
    end

    policy = cfg_cb.policy_rate
    loan_rate_ref = policy + cfg_b.loan_spread  # อัตราอ้างอิงของ firm ที่ไม่มีหนี้ (cost channel)

    function quotes(deposit, capital_value)
        net_worth = deposit .+ inventory_value .+ capital_value .- firm_loans
        offer = loan_rate(policy, cfg_b.loan_spread, cfg_b.capital_shortfall_premium,
                          cfg_b.capital_ratio_target, cfg_b.capital_ratio_target,
                          cfg_b.leverage_premium, firm_leverage(firm_loans, net_worth))
        return [firm_loans[i] > 0 ? offer[i] : loan_rate_ref for i in 1:n_f]
    end

    capital_value = zeros(n_f)
    capital_batch_cost = zeros(n_f)
    capital_units_total = zeros(n_f)
    capital_price0 = 1.0
    if n_k > 0
        k_rate = quotes(firm_deposit, capital_value)[is_capital]
        k_price = ((1.0 + cfg_f.capital_firm_markup) * wage0 / cfg_f.capital_good_productivity) .*
                  (1.0 .+ cfg_f.cost_channel_share .* k_rate)
        capital_price0 = npmean(k_price)
        total_units = life * cfg_f.capital_good_productivity * n_capital_workers
        for i in 1:n_c
            capital_units_total[i] = total_units * workers_per_firm[i] / n_consumption_workers
            capital_batch_cost[i] = capital_price0 * capital_units_total[i] / life
        end
        capital_value = capital_batch_cost .* (life + 1) ./ 2.0
        firm_deposit = firm_deposit .+ capital_batch_cost  # ค่าลงทุนทดแทนจ่ายก่อนรายรับ จึงต้องมีเงินฝากรองรับ
    end
    if loan_dispersion > 0.0 || deposit_dispersion > 0.0
        net_worth0 = firm_net_worth(firm_deposit, inventory_value, firm_loans, capital_value)
        any(<(0.0), net_worth0) &&
            throw(InitError("firms.loan_dispersion/deposit_dispersion ใหญ่เกินไป: firm $(findfirst(<(0.0), net_worth0)) " *
                            "มีมูลค่าสุทธิติดลบตั้งแต่เริ่ม (§5.18.5)"))
    end
    firm_loan_rate = quotes(firm_deposit, capital_value)
    offer = firm_loan_rate
    cohort_firm, cohort_principal, cohort_remaining, cohort_term = loan_cohorts(firm_loans, firm_term)
    has_loan = cohort_remaining .> 0
    cohort_firm, cohort_principal, cohort_remaining, cohort_term =
        cohort_firm[has_loan], cohort_principal[has_loan], cohort_remaining[has_loan], cohort_term[has_loan]
    interest_paid = isempty(cohort_firm) ? 0.0 : npsum(offer[cohort_firm] .* cohort_remaining)

    # ---- markup ที่ทำให้ตลาดสินค้าบริโภค clear (รวม cost channel) ----
    solution = solve_clearing_markup(
        config; private_wage_bill=npsum(wage_bill[.!is_capital]), public_wage_bill=wage0 * n_public,
        n_unemployed, firm_loans=npsum(firm_loans), firm_loan_interest=interest_paid,
        firm_deposits=npsum(firm_deposit), capital_wage_bill=npsum(wage_bill[is_capital]))
    cost_factor = 1.0 .+ cfg_f.cost_channel_share .* firm_loan_rate
    markup0 = (1.0 + solution.effective_markup) ./ cost_factor .- 1.0
    all(markup0[.!is_capital] .> 0.0) ||
        throw(InitError("markup เริ่มต้นไม่เป็นบวก (คำนวณได้ $(minimum(markup0[.!is_capital]))): เพิ่ม " *
                        "public_employment_share หรือ benefit_replacement_rate หรือลด income_tax_rate หรือเพิ่ม " *
                        "initial.unemployment_rate (Plan.md §5.9)"))
    markup0[is_capital] .= cfg_f.capital_firm_markup
    price0 = (1.0 .+ markup0) .* wage0 ./ productivity .* cost_factor

    # ---- profit rate ของ steady state (r̄ ที่ไม่ระบุใน config: §5.12) ----
    profit_rate0 = 0.0
    ocf = zeros(n_f)
    service0 = zeros(n_f)
    deposit_interest0 = zeros(n_f)
    if n_k > 0
        consumption = .!is_capital
        interest_by_firm = bincount(cohort_firm, offer[cohort_firm] .* cohort_remaining, n_f)
        principal_by_firm = bincount(cohort_firm, cohort_principal ./ cohort_term, n_f)
        r_d = deposit_rate_floor(policy, cfg_b.deposit_spread)
        deposit_interest0 = r_d .* firm_deposit
        profit = solution.effective_markup .* wage_bill .- capital_batch_cost .- interest_by_firm .+ deposit_interest0
        after_tax = profit .- cfg_g.profit_tax_rate .* npmax.(profit, 0.0)
        ocf = after_tax .+ capital_batch_cost .- principal_by_firm
        service0 = interest_by_firm .+ principal_by_firm
        # r̄ ต้องวัดบนฐานเดียวกับ r ของกฎ investment (§5.12.1: ตัดรายได้ดอกเบี้ยเงินฝาก)
        ocf_investment = investment_cash_flow(ocf, deposit_interest0,
            option(cfg_f, :investment_excludes_deposit_interest, false))
        profit_rate0 = npsum(ocf_investment[consumption]) / npsum(capital_value[consumption])
        if cfg_f.target_profit_rate === nothing && profit_rate0 <= 0.0
            throw(InitError("profit rate ของ steady state ไม่เป็นบวก ($profit_rate0): ตั้ง " *
                            "firms.target_profit_rate เอง (Plan.md §5.12)"))
        end
    end
    target_profit_rate = (cfg_f.target_profit_rate === nothing || cfg_f.target_profit_rate == 0.0) ?
                         profit_rate0 : cfg_f.target_profit_rate
    ocf_seen0 = cfg_b.pd_ocf_excludes_deposit_interest ? ocf .- deposit_interest0 : ocf
    # NW ที่ bank ใช้วัด leverage (นับทุนตาม `leverage_includes_capital`: เหมือน step 3)
    net_worth_pd = firm_net_worth(firm_deposit, inventory_value, firm_loans,
                                  cfg_b.leverage_includes_capital ? capital_value : 0.0)
    aversion_c, aversion_k = pd_risk_aversion(cfg_b, ocf_seen0, service0, is_capital, n_k, firm_loans,
                                              net_worth_pd)
    capital_supplier = ones(Int, n_f)  # K-firm ประจำของ C-firm แต่ละรายกระจายเท่าๆ กัน (Python: 0 = firm แรก)
    if n_k > 0
        for i in 1:n_f
            capital_supplier[i] = is_capital[i] ? 1 : n_c + (i - 1) % n_k + 1
        end
    end
    zero_f() = zeros(n_f)
    zero_i() = zeros(Int, n_f)
    firm_values = Dict{Symbol,Any}(
        :price => price0, :markup => copy(markup0), :wage_offer => fill(wage0, n_f),
        :inventory => inventory0, :sales => copy(sales0), :sales_expected => copy(sales0),
        :labor_demand => copy(workers_per_firm), :n_workers => copy(workers_per_firm),
        :unfilled_vacancies => zero_i(), :fired => zero_i(), :production => zero_f(),
        :stock_for_sale => zero_f(), :units_sold_previous => zero_f(), :units_sold => zero_f(),
        :revenue => zero_f(), :cogs => zero_f(), :profit => zero_f(), :profit_tax => zero_f(),
        :dividends => zero_f(), :loan_interest_paid => zero_f(), :principal_paid => zero_f(),
        :deposit_interest_received => copy(deposit_interest0), :credit_demand => zero_f(),
        :credit_granted => zero_f(), :illiquid => zeros(Bool, n_f), :loan_rate => copy(firm_loan_rate),
        :productivity => copy(productivity), :is_capital_firm => is_capital,
        :capital_units => copy(capital_units_total), :capacity => fill(Inf, n_f),
        :utilization => zero_f(), :depreciation => zero_f(), :profit_rate => fill(profit_rate0, n_f),
        :operating_cash_flow => copy(ocf), :credit_default_probability => zero_f(),
        :investment_units => zero_f(), :investment_demand => zero_f(), :investment_spent => zero_f(),
        :investment_bought => zero_f(), :capital_supplier => capital_supplier,
        :target_profit_rate => target_profit_rate, :pd_risk_aversion_consumption => aversion_c,
        :pd_risk_aversion_capital => aversion_k,
        :markup_anchor_consumption => npmean(markup0[.!is_capital]),
        :markup_anchor_capital => cfg_f.capital_firm_markup, :reference_loan_rate => loan_rate_ref,
        :relative_capital_price => capital_price0 / npmean(price0[.!is_capital]),
        :equity_q => equity_on ? config.equity_market.tobin_q0 : nothing,
        :equity_premium => equity_on ? NaN : nothing, :dividend_expected => equity_on ? NaN : nothing,
        :payroll_budget => nothing,
        :loss_streak => option(cfg_f, :exit_loss_quarters, 0) > 0 ? zeros(Int, n_f) : nothing)
    Set(keys(firm_values)) == Set(fieldnames(Firms)) ||
        error("Firms กับตัวสร้างเริ่มต้นไม่ตรงกัน: $(symdiff(Set(keys(firm_values)), Set(fieldnames(Firms))))")
    firms = Firms((firm_values[name] for name in fieldnames(Firms))...)

    # ---- household: wealth ตาม stock-flow norm D = (1−α₁)/α₂ · YD^e (§5.2) ----
    r_d = deposit_rate_floor(policy, cfg_b.deposit_spread)
    alpha1 = income_propensity(cfg_h.propensity_to_consume_income, cfg_h.saving_interest_sensitivity, [r_d])[1]
    norm = (1.0 - alpha1) / cfg_h.propensity_to_consume_wealth
    keep = 1.0 - cfg_g.income_tax_rate
    benefit0 = cfg_g.benefit_replacement_rate * wage0
    # ลูกจ้างเอกชนได้ค่าจ้าง ∝ ทักษะ (§5.18.6); ข้าราชการและคนว่างงานไม่เปลี่ยน
    own_skill = skill === nothing ? ones(n_h) : skill
    base_income = [e == UNEMPLOYED ? benefit0 * own_skill[h] : keep * wage0 * (e >= 1 ? own_skill[h] : 1.0)
                   for (h, e) in enumerate(employer)]
    base_weight = base_income ./ npsum(base_income)
    equity_weight = nothing
    mpc_scale = nothing
    saving_dispersion = option(cfg_h, :saving_dispersion, 0.0)
    saving_z = saving_dispersion > 0.0 ?
               normals!(make_generator(seed, STREAM_IDS.HOUSEHOLD_SAVING, 0), n_h) : nothing
    function dispersed_scale(scale, gross)  # อัตราออมต่างกันรายคน (§5.18.3)
        result = dispersed_mpc_scale(scale, alpha1, gross, saving_dispersion, saving_z)
        result === nothing && throw(InitError("households.saving_dispersion = $saving_dispersion ใหญ่เกินไป: " *
                                              "อัตราออมของบางคนเกิน 1 หรือ α₁ ติดลบ"))
        return result
    end
    if cfg_h.owner_fraction > 0
        gh = make_generator(seed, STREAM_IDS.HOUSEHOLD_HETEROGENEITY, 0)
        is_owner, equity_weight = owner_class(n_h, cfg_h.owner_fraction, cfg_h.owner_equity_share, random!(gh, n_h))
        gross = base_income .+ solution.net_dividends .* equity_weight
        mpc_scale = owner_mpc_scale(is_owner, gross, cfg_h.owner_mpc_ratio, alpha1)
        saving_dispersion > 0.0 && (mpc_scale = dispersed_scale(mpc_scale, gross))
        norm_h = (1.0 .- npclip.(alpha1 .* mpc_scale, 0.0, 1.0)) ./ cfg_h.propensity_to_consume_wealth
        yd0 = gross ./ (1.0 .- keep .* r_d .* norm_h)
        household_deposit = norm_h .* yd0
    elseif saving_dispersion > 0.0
        gross = base_income .+ solution.net_dividends .* base_weight
        mpc_scale = dispersed_scale(ones(n_h), gross)
        norm_h = (1.0 .- npclip.(alpha1 .* mpc_scale, 0.0, 1.0)) ./ cfg_h.propensity_to_consume_wealth
        yd0 = gross ./ (1.0 .- keep .* r_d .* norm_h)
        household_deposit = norm_h .* yd0
    else
        yd0 = (base_income .+ solution.net_dividends .* base_weight) ./ (1.0 - keep * r_d * norm)
        household_deposit = norm .* yd0
    end
    initial_wage = [e == PUBLIC ? wage0 : wage0 * own_skill[h] for (h, e) in enumerate(employer)]
    # ตลาดหุ้น: ถือคงที่ ปันผลแบ่งตามน้ำหนักเดียวกับที่ใช้คำนวณรายได้ตอนเริ่ม (§5.19)
    equity_on && equity_weight === nothing && (equity_weight = copy(base_weight))
    households = Households(
        employer, initial_wage, copy(initial_wage), zeros(Int, n_h), copy(yd0), copy(yd0),
        integers!(g, 0, n_c, n_h) .+ 1, zeros(Int, n_h), zeros(n_h), equity_weight, mpc_scale, skill, skill_base)

    # ---- bank: ทุนเริ่มต้น = CR* · สินเชื่อ และ reserves เป็นตัวปรับสมดุลของงบดุล ----
    lender = integers!(g, 0, n_b, length(cohort_firm)) .+ 1
    bank_weights === nothing || (lender = weighted_bank(random!(gb, length(cohort_firm)), bank_weights))
    bank_loans = bincount(lender, cohort_remaining, n_b)
    bank_deposits = bincount(household_bank, household_deposit, n_b) .+ bincount(firm_bank, firm_deposit, n_b)
    reserves = bank_deposits .- bank_loans .+ cfg_b.capital_ratio_target .* bank_loans
    reserves = npmax.(reserves, required_reserves(bank_deposits, cfg_b.reserve_requirement))
    bank_bills = bill_demand(reserves, zeros(n_b), bank_deposits, cfg_b.liquidity_target, cfg_b.reserve_requirement)
    reserves = reserves .- bank_bills

    ledger = Ledger(contract; household_bank, firm_bank, n_banks=n_b, equity=equity_on)
    initialize_balance_sheet!(ledger; household_deposit, firm_deposit, firm_inventory_value=inventory_value,
                              bank_reserves=reserves, bank_bonds=bank_bills, government_account=0.0)
    if n_k > 0
        owners = findall(.!is_capital)
        age = repeat(1:life, length(owners))   # batch ที่ซื้อเมื่อ period −age
        owner = repeat(owners; inner=life)
        cost = capital_batch_cost[owner]
        load_initial!(ledger, ledger.capital, owner, capital_units_total[owner] ./ life, cost,
                      cost .* (1.0 .- (age .- 1) ./ life), .-age, life)
        begin_period!(ledger)
    end
    isempty(cohort_firm) || load_initial!(ledger, ledger.loans, cohort_firm, lender, cohort_remaining,
                                          offer[cohort_firm], cohort_term; principal=cohort_principal)
    if equity_on  # หุ้นของ firm ตอนเริ่มที่ q₀ × มูลค่าตามบัญชี (ไม่มีเงินเคลื่อน)
        s0 = ledger.stocks
        book0 = npmax.(firm_net_worth(s0.firm_deposit, s0.firm_inventory_value, s0.firm_loans,
                                      s0.firm_capital_value), 0.0)
        initialize_equity!(ledger, households.equity_weight, config.equity_market.tobin_q0 .* book0)
        begin_period!(ledger)
    end
    government = Government(
        (0:cfg_g.procurement_units-1) .% n_c .+ 1, wage0, wage0, benefit0, cfg_g.public_employment_share,
        productivity_dispersion > 0.0 ? npsum(productivity[1:n_c] .* workers_f[1:n_c]) :
        cfg_f.labor_productivity * n_consumption_workers,
        bond_rate(policy, cfg_cb.bond_spread), 0.0, 0.0, 0.0)

    banks = Banks(zeros(n_b), zeros(n_b), zeros(n_b), zeros(n_b), zeros(n_b), zeros(n_b),
                  zeros(Bool, n_b), zeros(n_b), zeros(n_b), loan_spread_offset)
    cpi = npmean(firms.price)
    price_history = [cpi]
    rest_of_world = nothing
    if config.open_economy.enabled
        base_price = npmean(firms.price[1:n_c])
        price_history = [base_price]
        rest_of_world = initial_rest_of_world(config.open_economy; domestic_price=base_price,
                                              household_income=npsum(households.yd_expected),
                                              n_consumption_firms=n_c)
    end
    S = ModelState{typeof(config)}
    values = Dict{Symbol,Any}(
        :config => config, :base_config => base_config,
        :config_table => load_config_table(header, config),
        :interventions => load_interventions(header["interventions"]),
        :active_interventions => Int[], :seed => seed, :t => 0,
        :ledger => ledger, :households => households, :firms => firms, :government => government,
        :banks => banks, :central_bank => CentralBank(policy), :rest_of_world => rest_of_world,
        :deposit_rate_pivot => policy, :firm_failures => 0, :household_defaults => 0,
        :household_default_loss => 0.0, :household_debt_service => 0.0, :fire_sale_book_value => 0.0,
        :fire_sale_proceeds => 0.0, :firm_failures_consumption => 0, :firm_failures_illiquid => 0,
        :firm_default_exposure => 0.0, :firm_default_loss => 0.0, :firm_exits => 0, :firm_exit_loss => 0.0,
        :last_metrics => nothing,
        :metric_names => String[], :cpi_history => [cpi], :price_history => price_history,
        :aggregate_shock => 0.0, :investment_shock => 0.0)
    Set(keys(values)) == Set(fieldnames(S)) ||
        error("ModelState กับตัวสร้างเริ่มต้นไม่ตรงกัน: $(symdiff(Set(keys(values)), Set(fieldnames(S))))")
    return S((values[name] for name in fieldnames(S))...)
end
