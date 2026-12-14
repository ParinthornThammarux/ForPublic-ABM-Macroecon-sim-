# กฎของ firm (src/abm/agents/firms.py, Plan.md §5.1)

"""ต้นทุนเฉลี่ยต่อหน่วย c̄ = (V_{t−1} + W_t) / (inv_{t−1} + y_t) ไม่มีของขาย → 0"""
weighted_average_cost(inventory_value, stock_for_sale) =
    @. ifelse(stock_for_sale > 0.0, inventory_value / stock_for_sale, 0.0)

"""π = p s − COGS"""
operating_profit(revenue, cogs) = revenue .- cogs

"""u = y / (μ_K K) ทุนเป็น 0 หรือไม่จำกัด → 0"""
capacity_utilization(output, capacity) =
    @. ifelse(isfinite(capacity) & (capacity > 0.0), output / capacity, 0.0)

"""T = τ_π max(0, π) (ขาดทุนไม่ได้คืนภาษี)"""
profit_tax(profit, rate::Float64) = @. rate * npmax(profit, 0.0)

"""Div = min(ρ_f max(0, π − T) + φ max(0, D − κ W), D) (Plan.md §5.1, §5.13)"""
function dividends(profit, tax, payout::Float64, deposit, wage_bill, liquidity_payout::Float64,
                   liquidity_target::Float64)
    regular = @. payout * npmax(profit - tax, 0.0)
    if liquidity_payout > 0.0
        excess = @. npmax(deposit - liquidity_target * wage_bill, 0.0)
        regular = @. regular + liquidity_payout * excess
    end
    return @. npmin(regular, npmax(deposit, 0.0))
end

# ---- การวางแผนการผลิต (Plan.md §5.1, §5.12) ----

"""s^e_t = s^e_{t−1} + λ (s_{t−1} − s^e_{t−1}) (adaptive expectations)"""
expected_sales(sales_expected, sales_last, speed::Float64) =
    @. sales_expected + speed * (sales_last - sales_expected)

"""y^d = max(0, s^e (1+ν) − inv_{t−1})"""
desired_output(sales_expected, inventory, inventory_target::Float64) =
    @. npmax(0.0, sales_expected * (1.0 + inventory_target) - inventory)

"""markup สูงขึ้นเมื่อของขาด ลดลงเมื่อของเหลือ (กฎ "shortage" หรือ "gap" ตาม `proportional`: Plan.md §5.1, §5.14)

`reversion = κ > 0` ดึง markup กลับหา anchor: μ ← μ − κ (μ − μ⁰)
"""
function update_markup(markup, inventory, sales_last, inventory_target::Float64, shock,
                       proportional::Bool, gap_floor::Float64, reversion::Float64, anchor)
    if proportional
        required = @. inventory_target * sales_last
        gap = @. ifelse(required > 0.0, (required - inventory) / required, gap_floor)
        moved = @. markup * (1.0 + shock * npclip(gap, gap_floor, 1.0))
    else
        shortage = @. inventory < inventory_target * sales_last
        moved = @. ifelse(shortage, markup * (1.0 + shock), markup * (1.0 - shock))
    end
    reversion > 0.0 && (moved = @. moved - reversion * (moved - anchor))
    return moved
end

"""firm ที่ไม่มีพนักงานและไม่มีตำแหน่งว่างใน period ก่อน (Plan.md §5.1)"""
idle_firms(n_workers, unfilled_vacancies) = @. (n_workers == 0) & (unfilled_vacancies == 0)

"""ค่าจ้างเสนอ: หาคนไม่ครบ → ขึ้น, หาคนครบและต้องปลดคน → ลด, อื่นๆ คงเดิม floor ที่ minimum_wage"""
function update_wage_offer(wage, unfilled_vacancies, fired, shock, minimum_wage::Float64, idle)
    should_cut = idle === nothing ? (@. fired > 0) : (@. (fired > 0) | idle)
    updated = @. ifelse(unfilled_vacancies > 0, wage * (1.0 + shock),
                        ifelse(should_cut, wage * (1.0 - shock), wage))
    return @. npmax(updated, minimum_wage)
end

"""w ← w (1 + g_SS) ปรับค่าจ้างตามเป้า nominal growth หลังกฎ vacancy/threshold (Plan.md §5.12)"""
index_wage_offer(wage, indexation::Float64) = @. wage * (1.0 + indexation)

"""ค่าจ้างเสนอแบบ threshold (Caiani et al. 2016 eq. 3.15: Plan.md §5.12)"""
function update_wage_offer_threshold(wage, fired, unemployment_previous::Float64, threshold::Float64,
                                     shock, minimum_wage::Float64, idle)
    tight = unemployment_previous <= threshold
    should_cut = idle === nothing ? (@. fired > 0) : (@. (fired > 0) | idle)
    updated = @. ifelse(tight, wage * (1.0 + shock),
                        ifelse(should_cut, wage * (1.0 - shock), wage))
    return @. npmax(updated, minimum_wage)
end

"""p = (1 + μ) · (w / a) · (1 + χ r^L) (markup on unit cost รวม cost channel: Plan.md §5.1)"""
unit_price(markup, wage, productivity, cost_channel_share::Float64, loan_rate) =
    @. (1.0 + markup) * wage / productivity * (1.0 + cost_channel_share * loan_rate)

"""N^d = ⌈y^d / a⌉ (ยังไม่ผ่านข้อจำกัดทางการเงิน) แปลงเป็นจำนวนเต็มแบบ C cast เหมือน `astype(np.int64)`"""
desired_workers(desired, productivity) = unsafe_trunc.(Int, ceil.(desired ./ productivity))

"""กำลังการผลิตของทุน μ_K K โดย μ_K = a / l_K (Leontief: Plan.md §5.12)"""
output_capacity(capital_units, productivity, capital_labor_ratio::Float64) =
    @. capital_units * productivity / capital_labor_ratio

"""K* = s^e / (ū μ_K) ทุนที่ต้องใช้ผลิตตามยอดขายที่คาดที่ระดับการใช้กำลังการผลิตปกติ"""
required_capital(sales_expected, productivity, capital_labor_ratio::Float64,
                 target_utilization::Float64) =
    @. sales_expected * capital_labor_ratio / (target_utilization * productivity)

"""g^D = γ₁ (r − r̄ − m (r^L − r^L₀)) / r̄ + γ₂ (u^D − ū) / ū (Plan.md §5.12; m = ตัวคูณเทอมดอกเบี้ย 1 = สูตรเดิม)"""
function desired_capacity_growth(profit_rate, desired_utilization, loan_rate::Float64;
                                 target_profit_rate::Float64, reference_loan_rate::Float64,
                                 target_utilization::Float64, profit_weight::Float64,
                                 utilization_weight::Float64, interest_multiplier::Float64=1.0,
                                 leverage=nothing, leverage_weight::Float64=0.0)
    excess_return = @. (profit_rate - target_profit_rate -
                        interest_multiplier * (loan_rate - reference_loan_rate)) / target_profit_rate
    if leverage !== nothing && leverage_weight != 0.0
        # ภาระดอกเบี้ยของหนี้ที่ reprice ตามอัตราปัจจุบัน ต่อทุน: β (L/V)(r^L − r^L₀) (Plan.md §5.12.1)
        excess_return = @. excess_return -
                           leverage_weight * leverage * (loan_rate - reference_loan_rate) / target_profit_rate
    end
    return @. profit_weight * excess_return +
              utilization_weight * ((desired_utilization - target_utilization) / target_utilization)
end

"""i^D = max(0, g^D K + K^obs) ทุนต่ำกว่า ε K* → ซื้อให้ถึง K* (Plan.md §5.12)

`sentiment` (§5.22.1, ไม่บังคับ): λ_t ของ shock การลงทุน คูณเฉพาะแผนปกติ ไม่คูณกฎกันตัน (กฎความอยู่รอด)
`nothing` = สมการเดิมทุกบิต"""
function desired_investment_units(growth, capital, retiring, required, extinction_floor::Float64;
                                  sentiment::Union{Nothing,Float64}=nothing)
    regular = sentiment === nothing ? (@. npmax(0.0, growth * capital + retiring)) :
              (@. sentiment * npmax(0.0, growth * capital + retiring))
    starved = @. capital < extinction_floor * required
    return @. ifelse(starved, npmax(0.0, required - capital), regular)
end

"""ζ_t = ρ_I ζ_{t−1} + σ_I η_t (§5.22.1) รูปเดียวกับ z_t ของ shock การบริโภค"""
update_investment_shock(zeta::Float64, persistence::Float64, sigma::Float64, innovation::Float64) =
    persistence * zeta + sigma * innovation

"""λ_t = exp(ζ_t − Var(ζ)/2), Var(ζ) = σ_I²/(1 − ρ_I²) (§5.22.1): E[λ] = 1 ที่สถานะนิ่ง"""
investment_sentiment(zeta::Float64, persistence::Float64, sigma::Float64) =
    exp(zeta - 0.5 * sigma^2 / (1.0 - persistence^2))

# ---- ความต้องการสินเชื่อและข้อจำกัดทางการเงิน (Plan.md §5.1, §5.12) ----

"""L^d = max(0, w N^d (1+σ) + I^d + debt service − D)"""
credit_demand(workers, wage, liquidity_buffer::Float64, service, deposit, investment) =
    @. npmax(0.0, wage * workers * (1.0 + liquidity_buffer) + investment + service - deposit)

"""สินเชื่อลงทุนตามสัดส่วนเป้า (Plan.md §5.24): firm ขอกู้ θ_I I^D เสมอ ส่วนที่เหลือของรายจ่ายใช้เงินฝากก่อน

L^d = θ_I I^D + G,  G = max(0, S + (1 − θ_I) I^D + debt service − D),  S = w N^d (1+σ)
s^I = (θ_I I^D + G (1 − θ_I) I^D / (S + (1 − θ_I) I^D)) / L^d = สัดส่วนส่วนลงทุนของคำขอ (ผ่อน η_I)

คืน (L^d, s^I) firm ที่ไม่ขอกู้ได้ s^I ตามสัดส่วนรายจ่ายของ §5.12 (ไม่ถูกใช้: ไม่มีเงินกู้ให้แบ่ง)"""
function credit_demand_investment_debt(workers, wage, liquidity_buffer::Float64, service, deposit,
                                       investment, share::Float64)
    wages = @. wage * workers * (1.0 + liquidity_buffer)
    rest = @. (1.0 - share) * investment
    borrowed = share .* investment
    gap = @. npmax(0.0, wages + rest + service - deposit)
    demand = borrowed .+ gap
    spending = wages .+ investment
    split = @. ifelse(demand > 0.0,
                      (borrowed + ifelse(wages + rest > 0.0, gap * rest / (wages + rest), 0.0)) / demand,
                      ifelse(spending > 0.0, investment / spending, 0.0))
    return demand, split
end

"""GM^e = (p − w/a) s^e กำไรขั้นต้นจากยอดขายที่คาดไว้ ใช้ทดสอบ DSCR ของสินเชื่อ"""
expected_gross_margin(price, sales_expected, unit_cost) = @. (price - unit_cost) * sales_expected

"""NW_i = D + V^inv + V^cap − L (Plan.md §3.1)"""
firm_net_worth(deposit, inventory_value, loans, capital_value) =
    @. deposit + inventory_value + capital_value - loans

"""N^d ที่การเงินรองรับได้: w N (1+σ) ≤ D + L_granted − debt service"""
function financed_labor_demand(workers, deposit, loans_granted, service, wage,
                               liquidity_buffer::Float64)
    funds = @. npmax(deposit + loans_granted - service, 0.0)
    affordable = @. floor(funds / (wage * (1.0 + liquidity_buffer)))
    return unsafe_trunc.(Int, npmin.(workers, affordable))
end

# ---- ล้มละลายและ investment (Plan.md §5.1, §5.12) ----

"""firm ที่ NW < 0 ตัดสินด้วย tolerance เทียบกับขนาดงบดุล กันเศษ float"""
function is_insolvent(net_worth, deposit, inventory_value, loans, capital_value)
    scale = @. npmax(1.0, abs(deposit) + abs(inventory_value) + abs(capital_value) + loans)
    return @. net_worth < -1e-9 * scale
end

"""OCF = π − T + Dep − ΔV^inv − P เงินสดที่เหลือหลังภาษีและชำระหนี้ (Plan.md §5.12)"""
operating_cash_flow(profit, tax, depreciation, inventory_value_change, principal_paid) =
    @. profit - tax + depreciation - inventory_value_change - principal_paid

"""OCF ที่ใช้ในกฎ investment (Plan.md §5.12.1): ตัดรายได้ดอกเบี้ยเงินฝากออกเมื่อ `excludes_deposit_interest`

เงินสดจากการดำเนินงานไม่ควรรวมรายได้การเงิน: firm ที่ถือเงินฝากเกินหนี้จะไม่ลงทุนมากขึ้นเพราะดอกเบี้ยสูงขึ้น
ปิด → คืน OCF เดิมทุกบิต"""
investment_cash_flow(ocf, deposit_interest, excludes_deposit_interest::Bool) =
    excludes_deposit_interest ? ocf .- deposit_interest : ocf

"""r = OCF / V^cap (ทุนตามบัญชีต้น period) ไม่มีทุน → `default`"""
profit_rate(ocf, capital_value_start, default::Float64) =
    @. ifelse(capital_value_start > 1e-12, ocf / capital_value_start, default)

# ---- sub-agent ของ firm (Plan.md §5.18, เพิ่มหลัง freeze: ปิดไว้เป็นค่าเริ่มต้น) ----

"""ค่าของ parameter ที่อาจไม่มีใน schema: job ของ golden (Python core เดิม) ไม่มี field ที่เพิ่มหลัง freeze
`hasproperty` ของ NamedTuple ตัดสินตอน compile จึงไม่เสียความเร็ว"""
option(section, name::Symbol, default) = hasproperty(section, name) ? getproperty(section, name) : default

"""ภาษีเงินได้ค่าจ้างของแต่ละคน (Plan.md §5.20): τ_w · w + τ_top · max(w − θ · w_ref, 0)
(τ_top = 0 → ภาษีอัตราเดียวเหมือนเดิมทุกบิต: ไม่คำนวณส่วนของขั้นบน)"""
function wage_income_tax(cfg_gov, gross::Vector{Float64}, reference_wage::Float64)
    tax = cfg_gov.income_tax_rate .* gross
    top = option(cfg_gov, :income_tax_top_surcharge, 0.0)
    top > 0.0 || return tax
    threshold = option(cfg_gov, :income_tax_threshold, 1.5) * reference_wage
    return tax .+ top .* npmax.(gross .- threshold, 0.0)
end

"""อัตราภาษีรายได้จากทุน (ปันผล, ดอกเบี้ยเงินฝาก) = τ_w + π_k (Plan.md §5.20)"""
capital_income_tax_rate(cfg_gov) = cfg_gov.income_tax_rate + option(cfg_gov, :capital_income_tax_premium, 0.0)

"""ตลาดหุ้น (Plan.md §5.19) เปิดอยู่หรือไม่: job ของ golden ไม่มี section `equity_market`"""
equity_enabled(config) = hasproperty(config, :equity_market) && config.equity_market.enabled

"""firm ที่ปรับในไตรมาสนี้ (Calvo): a_i = 1[u_i < θ] u_i ~ U(0, 1) ของทุก firm ดึงครบทุกราย (CRN)"""
adjusts_now(draw, probability::Float64) = @. draw < probability

"""ผู้ที่ปรับใช้ค่าใหม่ ผู้ที่ไม่ปรับคงค่าเดิมของไตรมาสก่อน"""
hold_unless(adjust, updated, current) = @. ifelse(adjust, updated, current)

"""ตัวคูณ productivity ของแต่ละ C-firm ตอนเริ่ม: a_i = exp(σ z_i) / mean(exp(σ z)) (ค่าเฉลี่ยของกลุ่มเท่าเดิมทุกครั้ง)"""
function productivity_multipliers(z, dispersion::Float64)
    raw = @. exp(dispersion * z)
    return raw ./ npmean(raw)
end

"""productivity ของ firm ที่เข้าแทน: a · exp(σ z − σ²/2) (ค่าคาดหวังเท่า a)"""
entrant_productivity(base::Float64, z, dispersion::Float64) =
    @. base * exp(dispersion * z - 0.5 * dispersion^2)

"""ตัวคูณหนี้/เงินฝากเริ่มต้นของ firm: m_i = exp(σ z_i) / ค่าเฉลี่ยของ exp(σ z) ภายในชนิดเดียวกัน (C-firm, K-firm แยกกัน)
ผลรวมของแต่ละชนิดคงเดิม (Plan.md §5.18.5)"""
function financial_multipliers(z, dispersion::Float64, is_capital)
    raw = @. exp(dispersion * z)
    out = copy(raw)
    for kind in (.!is_capital, is_capital)
        any(kind) && (out[kind] = raw[kind] ./ npmean(raw[kind]))
    end
    return out
end

# ---- ความลึกของตลาดทุนมือสอง (Plan.md §5.15.1: เพิ่มหลัง freeze, ปิดไว้เป็นค่าเริ่มต้น) ----

"""ส่วนลดของราคา fire sale ใน period หนึ่ง: ι_t = min(ι̅, ι + κ · max(0, x − s₀)) (Plan.md §5.15.1)
`depth_ratio` x = ΣV ÷ ΣD = มูลค่าตามบัญชีของทุนที่ขายพร้อมกัน ÷ เงินฝากของ HH รวม (ความลึกที่ถูกใช้)
κ = `impact` = 0 คืน ι ตรงๆ ไม่แตะ x (ตรงเดิมทุกบิต) ราคาเดียวกันทุก firm ที่ขายใน period เดียวกัน"""
function fire_sale_discount(depth_ratio::Float64, haircut::Float64, impact::Float64, normal::Float64,
                            haircut_max::Float64)
    impact == 0.0 && return haircut
    return min(haircut_max, haircut + impact * max(0.0, depth_ratio - normal))
end
