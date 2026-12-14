# Step 13: firm ล้มละลาย/เข้าใหม่ และการแก้ไข bank (src/abm/steps.py `bankruptcy_and_entry`, Plan.md §4, §5.1, §5.3, §5.15)
# สินเชื่อครัวเรือน (`household_credit.enabled`): ตัดหนี้ของ HH ที่ผิดนัดนาน (§5.16)

"""หักภาษีรายได้ ณ ที่จ่ายจากปันผลที่ HH แต่ละคนได้รับ"""
function withhold_income_tax!(m::ModelState, received::Vector{Float64})
    n_h = length(m.households.employer)
    transfer!(m.ledger, flow(m, :INCOME_TAX), households(everyone(n_h)), government(),
              capital_income_tax_rate(m.config.government) .* received)
    return nothing
end

"""โอนจาก HH ทุกคน (ตามสัดส่วน `share`) ไปยัง firm `targets` รายละ `amount[i]` เรียงตาม (firm, HH) แบบ C-order"""
function transfer_from_all_households!(m::ModelState, flow_id::Int, targets::Vector{Int},
                                       amount::Vector{Float64}, share::Vector{Float64})
    n_h = length(share)
    payer = repeat(everyone(n_h), length(targets))
    payee = repeat(targets; inner=n_h)
    values = [amount[i] * share[j] for j in 1:n_h, i in eachindex(targets)]
    transfer!(m.ledger, flow_id, households(payer), firms(payee), vec(values))
    return nothing
end

"""r = OCF / V^cap ของ period นี้ เก็บไว้เป็นตัวแปรของกฎ investment ใน period ถัดไป (Plan.md §5.12)

คิดก่อน firm ล้มละลายถูกตัดทอน (firm ใหม่ถูกตั้งเป็น r̄ ตอนเข้าแทน) ทุนต่ำกว่าเกณฑ์ → r̄
"""
function update_profit_rate!(m::ModelState)
    f, l = m.firms, m.ledger
    before = l.snapshot
    inventory_change = l.stocks.firm_inventory_value .- before.firm_inventory_value
    ocf = operating_cash_flow(f.profit, f.profit_tax, f.depreciation, inventory_change, f.principal_paid)
    ocf_investment = investment_cash_flow(
        ocf, f.deposit_interest_received,
        option(m.config.firms, :investment_excludes_deposit_interest, false))
    f.profit_rate = profit_rate(ocf_investment, before.firm_capital_value, f.target_profit_rate)
    f.operating_cash_flow = ocf
    return nothing
end

"""ขายทุนของ firm ที่ล้มให้เจ้าของใหม่ (HH) ที่ราคา P = (1 − ι_t) × มูลค่าตามบัญชี (Plan.md §5.15, §5.15.1)
ι_t = ι คงที่ เมื่อ `fire_sale_depth_impact` = 0 หรือเพิ่มตามปริมาณที่ขายพร้อมกัน (`fire_sale_discount`)

จ่ายเท่าที่เจ้าหนี้ต้องการ min(P, หนี้ − เงินฝากของ firm) เป็น capital transfer ตามสัดส่วน wealth แล้วตัดมูลค่าทุน
V − P ทั้งก้อน (`CAPITAL_WRITE_DOWN`) ถ้า HH ซื้อรวมกันเกินเพดาน ราคา P ลดตามสัดส่วน
"""
function fire_sale_capital!(m::ModelState, failing::Vector{Int})
    cfg, l = m.config.firms, m.ledger
    s = l.stocks
    book_value = s.firm_capital_value[failing]
    has_capital = findall(>(0.0), book_value)
    sellers, book_value = failing[has_capital], book_value[has_capital]
    isempty(sellers) && return nothing
    wealth = npmax.(s.hh_deposit, 0.0)
    haircut = fire_sale_discount(npsum(book_value) / npsum(wealth), cfg.fire_sale_haircut,
                                 option(cfg, :fire_sale_depth_impact, 0.0),
                                 option(cfg, :fire_sale_depth_normal, 0.0),
                                 option(cfg, :fire_sale_haircut_max, 0.95))
    price = (1.0 - haircut) .* book_value
    cap = cfg.fire_sale_wealth_cap * npsum(wealth)
    npsum(price) > cap && (price = price .* (cap / npsum(price)))

    loans = l.loans
    ids = active_ids(loans)
    owed = bincount(loans.borrower[ids], loans.remaining[ids], length(m.firms.price))
    cash = npmax.(s.firm_deposit, 0.0)
    payment = npmin.(price, npmax.(owed[sellers] .- cash[sellers], 0.0))
    paying = findall(>(0.0), payment)
    if !isempty(paying)
        share = dividend_shares(wealth, nothing)
        transfer_from_all_households!(m, flow(m, :CAPITAL_TRANSFER_ENTRY), sellers[paying],
                                      payment[paying], share)
    end
    write_down_capital!(l, firms(sellers), npmax.(book_value .- price, 0.0))
    m.fire_sale_book_value = npsum(book_value)
    m.fire_sale_proceeds = npsum(price)
    return nothing
end

"""ปิด firm ที่ล้มละลาย: ชำระหนี้จากเงินฝาก → ตัดหนี้ส่วนที่เหลือ → คืนเงินที่เหลือให้ HH → ตัด inventory

recovery ของ bank เกิดจากเงินฝากที่เหลือของ firm ไม่ใช่ parameter (Plan.md §5.1) firm ที่เลิกกิจการเอง (§5.23) ปิดด้วยขั้นตอนเดียวกัน
แต่ไม่นับใน exposure/loss ของการผิดนัด (`defaulting` = ธงของ firm ที่ล้มละลาย) loss ที่เหลือของ firm ที่เลิกเองไปที่ `firm_exit_loss`
"""
function liquidate_firms!(m::ModelState, failing::Vector{Int}, defaulting::BitVector)
    f, hh, bank_state, l = m.firms, m.households, m.banks, m.ledger
    n_f = length(f.price)
    m.config.firms.fire_sale && fire_sale_capital!(m, failing)  # เงินจากการขายทุนเข้าบัญชี firm ก่อนชำระหนี้ bank
    in_failing = falses(n_f)
    in_failing[failing] .= true

    book = l.loans
    ids = active_ids(book)
    ids = ids[in_failing[book.borrower[ids]]]
    if !isempty(ids)
        borrower = book.borrower[ids]
        owed = bincount(borrower, book.remaining[ids], n_f)
        m.firm_default_exposure += npsum(owed .* defaulting)
        cash = npmax.(l.stocks.firm_deposit, 0.0)
        covered = @. ifelse(owed > 0.0, npmin(owed, cash) / owed, 0.0)
        repay!(l, book, ids, book.remaining[ids] .* covered[borrower])
        remaining_ids = ids[book.active[ids]]
        if !isempty(remaining_ids)
            losses = book.remaining[remaining_ids]
            defaulted = defaulting[book.borrower[remaining_ids]]
            m.firm_default_loss += npsum(losses[defaulted])
            m.firm_exit_loss += npsum(losses[.!defaulted])
            bank_state.loan_losses = bank_state.loan_losses .+
                                     bincount(book.lender[remaining_ids], losses, n_banks(l))
            write_off!(l, book, remaining_ids)
        end
    end

    leftover = npmax.(l.stocks.firm_deposit[failing], 0.0)
    positive = findall(>(0.0), leftover)
    if !isempty(positive)
        received = pay_dividends_from!(m, firms(failing[positive]), leftover[positive])
        withhold_income_tax!(m, received)
    end

    write_off_inventory!(l, firms(failing), npmax.(l.stocks.firm_inventory_value[failing], 0.0))
    laid_off = findall(e -> e >= 1 && in_failing[e], hh.employer)
    hh.employer[laid_off] .= UNEMPLOYED
    hh.unemployment_duration[laid_off] .= 0
    hh.reservation_wage[laid_off] = hh.wage[laid_off]
    return nothing
end

"""firm ใหม่ชนิดเดียวกัน: ราคา ค่าจ้างเสนอ และ markup เท่าค่าเฉลี่ยของ `reference` ยอดขายที่คาดเป็นสัดส่วน
ของค่าเฉลี่ย ไม่มีพนักงาน สต็อก และหนี้ ทุนมาจาก HH (capital transfer ตามสัดส่วน wealth)"""
function enter_kind!(m::ModelState, entrants::Vector{Int}, reference::Vector{Int})
    f, l, cfg = m.firms, m.ledger, m.config.firms
    markup = npmean(f.markup[reference])
    wage = npmean(f.wage_offer[reference])
    expected = cfg.entry_size_ratio * npmean(f.sales_expected[reference])
    capital = cfg.entry_capital_to_wage_bill *
              npmean(f.wage_offer[reference] .* f.n_workers[reference])
    loan_rate = npmean(f.loan_rate[reference])

    f.markup[entrants] .= markup
    f.wage_offer[entrants] .= wage
    f.loan_rate[entrants] .= loan_rate
    f.price[entrants] = @. (1.0 + markup) * wage / f.productivity[entrants] *
                           (1.0 + cfg.cost_channel_share * loan_rate)
    f.sales_expected[entrants] .= expected
    f.sales[entrants] .= expected
    f.inventory[entrants] .= 0.0
    f.n_workers[entrants] .= 0
    f.labor_demand[entrants] .= 0
    f.unfilled_vacancies[entrants] .= 0
    f.fired[entrants] .= 0
    f.illiquid[entrants] .= false
    f.profit_rate[entrants] .= f.target_profit_rate
    f.operating_cash_flow[entrants] .= npmedian(f.operating_cash_flow[reference])
    f.deposit_interest_received[entrants] .= npmedian(f.deposit_interest_received[reference])
    f.credit_default_probability[entrants] .= 0.0
    f.investment_units[entrants] .= 0.0
    f.investment_demand[entrants] .= 0.0

    wealth = npmax.(l.stocks.hh_deposit, 0.0)
    total = capital * length(entrants)
    wealth_sum = npsum(wealth)
    total > 0.5 * wealth_sum && (capital *= 0.5 * wealth_sum / total)  # HH ลงทุนได้ไม่เกินครึ่งของ wealth รวม
    share = dividend_shares(wealth, nothing)
    transfer_from_all_households!(m, flow(m, :CAPITAL_TRANSFER_ENTRY), entrants,
                                  fill(capital, length(entrants)), share)
    return nothing
end

"""firm ใหม่เข้าแทนที่ index เดิม ค่าเฉลี่ยอ้างอิงคิดภายในชนิดเดียวกัน (C-firm กับ K-firm แยกกัน: Plan.md §5.12)"""
function enter_firms!(m::ModelState, entrants::Vector{Int}, survivors::BitVector)
    f = m.firms
    dispersion = option(m.config.firms, :productivity_dispersion, 0.0)
    z = dispersion > 0.0 ? normals!(make_generator(m.seed, STREAM_IDS.FIRM_HETEROGENEITY, m.t + 1),
                                   length(f.price)) : nothing
    for kind in (.!f.is_capital_firm, f.is_capital_firm)
        newcomers = entrants[kind[entrants]]
        isempty(newcomers) && continue
        # C-firm ใหม่สุ่ม productivity ของตัวเอง (§5.18.2) ก่อนตั้งราคา; K-firm ใช้ค่ากลาง
        if z !== nothing && !f.is_capital_firm[newcomers[1]]
            f.productivity[newcomers] = entrant_productivity(m.config.firms.labor_productivity,
                                                             z[newcomers], dispersion)
        end
        reference = findall(survivors .& kind)
        isempty(reference) && (reference = findall(kind))
        enter_kind!(m, newcomers, reference)
    end
    return nothing
end

"""bank ที่ NW < 0 ถูกแก้ตามกฎที่เลือก: รัฐเติมทุน (bail_out) หรือตัด deposits (bail_in) (Plan.md §5.3)"""
function resolve_banks!(m::ModelState)
    bank_state, l, cfg_b = m.banks, m.ledger, m.config.banks
    s = l.stocks
    nb = net_worth(s)[BANK]
    bank_state.failed = is_undercapitalised(nb, s.bank_deposits_liab .+ s.bank_loans)
    any(bank_state.failed) || return nothing
    n_h = length(m.households.employer)
    if cfg_b.resolution == "bail_out"
        amount = bailout_amount(nb, s.bank_loans, cfg_b.capital_ratio_target)
        injection = @. ifelse(bank_state.failed, amount, 0.0)
        haircut = zeros(n_h + length(m.firms.price))
    elseif cfg_b.resolution == "bail_in"
        shortfall = @. ifelse(bank_state.failed, npmax(cfg_b.capital_ratio_min * s.bank_loans - nb, 0.0), 0.0)
        haircut = bail_in_haircuts(vcat(s.hh_deposit, s.firm_deposit), vcat(l.hh_bank, l.firm_bank),
                                   shortfall, cfg_b.insured_deposit_limit, n_banks(l))
        injection = zeros(n_banks(l))
    else
        unsupported("banks.resolution = $(cfg_b.resolution)")
    end
    injected = findall(>(0.0), injection)
    isempty(injected) ||
        transfer!(l, flow(m, :CAPITAL_TRANSFER_BAILOUT), government(), banks(injected), injection[injected])
    hit_h = findall(>(0.0), haircut[1:n_h])
    hit_f = findall(>(0.0), haircut[n_h+1:end])
    isempty(hit_h) || bail_in!(l, households(hit_h), haircut[1:n_h][hit_h])
    isempty(hit_f) || bail_in!(l, firms(hit_f), haircut[n_h+1:end][hit_f])
    return nothing
end

"""Step 13 (ต่อ): HH ที่ arrears ≥ default_after ถูกตัดหนี้ทั้งก้อน ความสูญเสียเป็นของ bank (§5.16)"""
function household_defaults!(m::ModelState)
    hh, l = m.households, m.ledger
    book = l.household_loans
    m.household_defaults = 0
    m.household_default_loss = 0.0
    defaulting = hh.arrears .>= m.config.household_credit.default_after
    any(defaulting) || return nothing
    # แถวที่ยัง active ของผู้ผิดนัด (เรียงตามแถว) = `active_ids` กรองด้วย `defaulting[borrower]` โดยไม่สร้าง array ชั่วคราว
    ids = findall(i -> book.active[i] && defaulting[book.borrower[i]], eachindex(book.active))
    if !isempty(ids)
        losses = copy(book.remaining[ids])
        lender = copy(book.lender[ids])
        write_off!(l, book, ids)
        m.banks.loan_losses = m.banks.loan_losses .+ bincount(lender, losses, n_banks(l))
        m.household_default_loss = npsum(losses)
    end
    m.household_defaults = count(defaulting)
    hh.arrears = ifelse.(defaulting, 0, hh.arrears)
    return nothing
end

"""firm ที่เลิกกิจการเอง (Plan.md §5.23): ขาดทุนติดกัน ≥ k ไตรมาส ไม่ล้มละลายในไตรมาสนี้ และ
เงินฝาก + 𝟙[fire_sale](1 − ι) × มูลค่าทุน ≥ หนี้ (ขายสินทรัพย์แล้วคืนหนี้ได้ครบ) ปรับตัวนับ ℓ ของทุก firm ก่อน
k = 0 (ปิด) → ไม่มี"""
function voluntary_exits(m::ModelState, failing_mask::BitVector)
    cfg = m.config.firms
    k = option(cfg, :exit_loss_quarters, 0)
    k > 0 || return Int[]
    f, s = m.firms, m.ledger.stocks
    f.loss_streak = ifelse.(f.profit .< 0.0, f.loss_streak .+ 1, 0)
    capital = cfg.fire_sale ? (1.0 - cfg.fire_sale_haircut) .* s.firm_capital_value : zeros(length(f.price))
    liquidation_value = s.firm_deposit .+ capital
    return findall(i -> !failing_mask[i] && f.loss_streak[i] >= k && liquidation_value[i] >= s.firm_loans[i],
                   eachindex(f.price))
end

"""Step 13: firm ที่ NW < 0 หรือ illiquid ล้มละลายและมี firm ใหม่เข้าแทน (firm ที่เลิกเองตาม §5.23 ด้วย),
bank ที่ NW < 0 ถูกแก้ไข"""
function bankruptcy_and_entry!(m::ModelState)
    f, l = m.firms, m.ledger
    s = l.stocks
    n_f = length(f.price)
    m.banks.loan_losses = zeros(n_banks(l))
    m.fire_sale_book_value = 0.0  # มูลค่าตามบัญชีของทุนที่ขายใน period นี้ (Plan.md §5.15)
    m.fire_sale_proceeds = 0.0
    m.firm_default_exposure = 0.0
    m.firm_default_loss = 0.0
    m.firm_exit_loss = 0.0
    m.config.household_credit.enabled && household_defaults!(m)
    update_profit_rate!(m)
    nw = firm_net_worth(s.firm_deposit, s.firm_inventory_value, s.firm_loans, s.firm_capital_value)
    insolvent = is_insolvent(nw, s.firm_deposit, s.firm_inventory_value, s.firm_loans,
                             s.firm_capital_value)
    failing_mask = f.illiquid .| insolvent
    failing = findall(failing_mask)
    n_consumption = n_f - count(f.is_capital_firm)
    m.firm_failures = length(failing)
    m.firm_failures_consumption = count(<=(n_consumption), failing)
    m.firm_failures_illiquid = count(f.illiquid)  # นับก่อน flag ถูก reset ตอนเข้าแทน
    exiting = voluntary_exits(m, failing_mask)
    m.firm_exits = length(exiting)
    if isempty(exiting)
        if !isempty(failing)
            liquidate_firms!(m, failing, failing_mask)
            enter_firms!(m, failing, .!failing_mask)
        end
    else  # ปิดพร้อมกันในรอบเดียว (fire sale ของทุนรวมปริมาณทั้งหมด: §5.15.1)
        closing_mask = copy(failing_mask)
        closing_mask[exiting] .= true
        closing = findall(closing_mask)
        liquidate_firms!(m, closing, failing_mask)
        enter_firms!(m, closing, .!closing_mask)
    end
    f.loss_streak === nothing || (f.loss_streak[failing] .= 0; f.loss_streak[exiting] .= 0)
    m.banks.loss_carryforward = m.banks.loss_carryforward .+ m.banks.loan_losses
    resolve_banks!(m)

    equity_enabled(m.config) && update_equity_market!(m)

    # ตารางเงินกู้/ทุนไม่โตเกินจำเป็น (ไม่มีใครถือ loan id ค้างหลังจบ step นี้)
    for book in (l.loans, l.household_loans)
        length(book.borrower) > 2 * count(book.active) + 2048 && compact!(book)
    end
    length(l.capital.owner) > 2 * count(l.capital.active) + 2048 && compact!(l.capital)
    return nothing
end
