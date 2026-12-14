# กฎของ household (src/abm/agents/households.py, Plan.md §5.2): pure function ไม่แก้ balance
# ลำดับการคำนวณต่อสมาชิกตรงกับ numpy ทุกตัว (ไม่ใช้ fastmath/muladd จึงไม่มี FMA)

"""`np.clip(x, lo, hi)` = minimum(maximum(x, lo), hi) ด้วยความหมายของ numpy (NaN ผ่าน, เลขศูนย์มีเครื่องหมาย)"""
npclip(x::Float64, lo::Float64, hi::Float64) = npmin(npmax(x, lo), hi)

"""YD^e_t = YD^e_{t−1} + ξ (YD_{t−1} − YD^e_{t−1})"""
update_income_expectation(yd_expected, yd_last, speed::Float64) =
    @. yd_expected + speed * (yd_last - yd_expected)

"""α₁ = α₁₀ − ι r^D ตัดให้อยู่ใน [0, 1]"""
income_propensity(base::Float64, sensitivity::Float64, deposit_rate) =
    @. npclip(base - sensitivity * deposit_rate, 0.0, 1.0)

"""C^d = min(D^avail, α₁ YD^e + α₂ D_{t−1} + ψ x) ไม่ติดลบ

`equity_gain` (§5.19, ไม่บังคับ): ส่วนต่างราคาตลาดกับมูลค่าตามบัญชีของหุ้นที่ถือ ณ ต้นไตรมาส เข้าฟังก์ชันด้วย α₂ ε
`sentiment` (§5.22, ไม่บังคับ): κ_t ของ shock ร่วม คูณเฉพาะส่วนรายได้ + wealth (ไม่คูณ ψ x) `nothing` = สมการเดิมทุกบิต"""
function consumption_budget(deposit_now, deposit_start, yd_expected, mpc_income, mpc_wealth::Float64,
                            credit_spending; equity_gain=nothing, equity_effect::Float64=0.0,
                            sentiment::Union{Nothing,Float64}=nothing)
    if sentiment === nothing
        return equity_gain === nothing ?
               (@. npclip(mpc_income * yd_expected + mpc_wealth * deposit_start + credit_spending, 0.0,
                          npmax(deposit_now, 0.0))) :
               (@. npclip(mpc_income * yd_expected + mpc_wealth * (deposit_start + equity_effect * equity_gain) +
                          credit_spending, 0.0, npmax(deposit_now, 0.0)))
    end
    return equity_gain === nothing ?
           (@. npclip(sentiment * (mpc_income * yd_expected + mpc_wealth * deposit_start) + credit_spending,
                      0.0, npmax(deposit_now, 0.0))) :
           (@. npclip(sentiment * (mpc_income * yd_expected + mpc_wealth * (deposit_start + equity_effect * equity_gain)) +
                      credit_spending, 0.0, npmax(deposit_now, 0.0)))
end

"""shock ของการบริโภคเปิดอยู่ไหม (§5.22): config มี section `aggregate_shock` และ σ_z > 0 (golden job ของ Python core ไม่มี section นี้)"""
consumption_shock_enabled(config) = hasproperty(config, :aggregate_shock) && config.aggregate_shock.consumption_sigma > 0.0

"""shock ของแผนลงทุนเปิดอยู่ไหม (§5.22.1): config มี section `aggregate_shock` และ σ_I > 0"""
investment_shock_enabled(config) =
    hasproperty(config, :aggregate_shock) && option(config.aggregate_shock, :investment_sigma, 0.0) > 0.0

"""z_t = ρ_z z_{t−1} + σ_z ε_t (§5.22)"""
update_aggregate_shock(z::Float64, persistence::Float64, sigma::Float64, innovation::Float64) =
    persistence * z + sigma * innovation

"""κ_t = exp(z_t − Var(z)/2), Var(z) = σ_z²/(1 − ρ_z²) (§5.22): E[κ] = 1 ที่สถานะนิ่ง"""
consumption_sentiment(z::Float64, persistence::Float64, sigma::Float64) =
    exp(z - 0.5 * sigma^2 / (1.0 - persistence^2))

"""G_h = φ_h (M − B) ณ ต้นไตรมาส: ส่วนต่างระหว่างมูลค่าตลาดของหุ้น firm ทั้งหมดกับมูลค่าตามบัญชี
(Σ max(NW ตามบัญชี, 0)) แบ่งตามสัดส่วนที่ถือ (§5.19)"""
function equity_valuation_gap(start::Stocks, holding::Vector{Float64})
    book = npsum(npmax.(firm_net_worth(start.firm_deposit, start.firm_inventory_value, start.firm_loans,
                                       start.firm_capital_value), 0.0))
    return holding .* (npsum(start.firm_equity_liab) - book)
end

"""x^d = max(0, κ_h (L* − L)) โดย L* = ℓ · YD^e  ปรับหนี้เข้าหาเป้าทีละส่วน (Plan.md §5.16)"""
household_credit_demand(yd_expected, debt, debt_to_income::Float64, adjustment_speed::Float64) =
    @. npmax(0.0, adjustment_speed * (debt_to_income * npmax(yd_expected, 0.0) - debt))

"""ที่ว่างของภาระหนี้ที่ DSTI ยังไม่เกินเพดาน: max(0, θ YD^e − S)  (Plan.md §5.16)

เงินกู้ใหม่ x ใช้ที่ว่างนี้ไป x (r + 1/η) ต่องวด (`match_credit`)"""
household_service_room(yd_expected, principal_due, interest_due, max_service_to_income::Float64) =
    @. npmax(0.0, max_service_to_income * npmax(yd_expected, 0.0) - principal_due - interest_due)

"""สัดส่วนปันผลของ household แต่ละคน ∝ wealth (wealth รวม = 0 → แบ่งเท่ากัน) หรือน้ำหนักคงที่ของกลุ่มเจ้าของหุ้น"""
function dividend_shares(wealth::AbstractVector{Float64}, weights::Union{Nothing,Vector{Float64}})
    weights === nothing || return weights
    positive = npmax.(wealth, 0.0)
    total = npsum(positive)
    total <= 0 && return fill(1.0 / length(wealth), length(wealth))
    return positive ./ total
end

"""คนว่างงานนานกว่า d* period ลด reservation wage: max(b, w^r (1 − FN_r)) (Plan.md §5.2)

`unemployed` เป็น mask ของคนที่ว่างงานอยู่ ณ ต้น step, `shock` = FN_r ~ U(0, δ_r) ของ household ทุกคน
"""
function decay_reservation_wage(reservation_wage, unemployment_duration, unemployed, benefit::Union{Float64,Vector{Float64}},
                                patience::Int, shock)
    decays = unemployed .& (unemployment_duration .> patience)
    lowered = @. npmax(benefit, reservation_wage * (1.0 - shock))
    return @. ifelse(decays, lowered, reservation_wage)
end

"""จำนวนข้าราชการเป้าหมาย N^g = round(g_N · N_h) (ปัดแบบ round-half-even เหมือน `round()` ของ Python)"""
public_job_target(share::Float64, n_households::Int) = round(Int, share * n_households)

"""เลือก HH ที่ถูกจ้างเป็นข้าราชการเพิ่ม (จากคนว่างงาน) หรือถูกปลดจากการเป็นข้าราชการ

เรียงตาม `priority` (สุ่ม U(0,1) ของ HH ทุกคนเพื่อ CRN) ต่ำก่อน คืน (hired, fired) เป็น index ของ HH
"""
function split_public_employment(employer_is_public, employer_is_unemployed, target::Int,
                                 priority::Vector{Float64})
    public = findall(employer_is_public)
    if target > length(public)
        pool = findall(employer_is_unemployed)
        pool = pool[stable_argsort(priority[pool])]
        return pool[1:min(target - length(public), length(pool))], Int[]
    elseif target < length(public)
        public = public[stable_argsort(priority[public])]
        return Int[], public[1:length(public)-target]
    end
    return Int[], Int[]
end

# ---- sub-agent ของ household (Plan.md §5.18.3) ----

"""ตัวคูณ α₁ รายคนเมื่ออัตราออมต่างกัน: α₁,h = 1 − (1 − α₁ฐาน,h) s_h, s_h = exp(σ z_h) / Σ_h w_h exp(σ z_h)
โดย w_h = ส่วนของรายได้ (รวม 1) จึงรักษาอัตราออมเฉลี่ยถ่วงรายได้ไว้เท่าเดิม คืน α₁,h / α₁ (ใช้เป็น `mpc_scale`)

`scale` เดิม (เช่น ของกลุ่มเจ้าของหุ้น) ถูกนับเป็นฐานก่อน คืน `nothing` ถ้า α₁,h หลุด [0, 1] (σ ใหญ่เกินไป)"""
function dispersed_mpc_scale(scale::Vector{Float64}, alpha1::Float64, gross_income::Vector{Float64},
                             dispersion::Float64, z::Vector{Float64})
    base = npclip.(alpha1 .* scale, 0.0, 1.0)
    weight = gross_income ./ npsum(gross_income)
    raw = @. exp(dispersion * z)
    s = raw ./ npsum(weight .* raw)
    alpha_h = @. 1.0 - (1.0 - base) * s
    all(a -> 0.0 <= a <= 1.0, alpha_h) || return nothing
    return alpha_h ./ alpha1
end

# ---- ทักษะรายคน (Plan.md §5.18.6) ----

"""ทักษะเสื่อมเมื่อว่างงาน และฟื้นเมื่อมีงาน (Plan.md §5.21, in-place): ว่างงาน s ← max((1 − δ) s, φ s⁰);
มีงาน (เอกชนหรือข้าราชการ) s ← s + ρ (s⁰ − s) ใช้ต้นไตรมาสก่อนจับคู่งาน (สถานะการจ้างของไตรมาสก่อน)"""
function decay_skill!(hh, cfg_h)
    base = hh.skill_base
    base === nothing && return nothing
    delta, rho, floor = cfg_h.skill_decay_rate, cfg_h.skill_recovery_rate, cfg_h.skill_floor
    for h in eachindex(hh.skill)
        if hh.employer[h] == UNEMPLOYED
            hh.skill[h] = max((1.0 - delta) * hh.skill[h], floor * base[h])
        else
            hh.skill[h] += rho * (base[h] - hh.skill[h])
        end
    end
    return nothing
end

"""ทักษะ s_h = exp(σ_k z_h) / ค่าเฉลี่ยของ exp(σ_k z) ในกลุ่ม `reference` (ลูกจ้างเอกชนตอนเริ่ม)
จึงทักษะเฉลี่ยของกลุ่มนั้นเป็น 1 พอดี ค่าจ้างรวมเริ่มต้นเท่าเดิม"""
function skill_levels(z::Vector{Float64}, dispersion::Float64, reference::Vector{Int})
    raw = @. exp(dispersion * z)
    return raw ./ npmean(raw[reference])
end
