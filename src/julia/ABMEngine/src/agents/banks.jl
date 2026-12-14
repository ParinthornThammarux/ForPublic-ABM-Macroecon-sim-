# กฎของ bank (src/abm/agents/banks.py, Plan.md §5.3)

"""ความคลาดเคลื่อนของ float64 เมื่อตัดสินว่ามีสินเชื่อ/ทุนติดลบ "จริง" (ค่าคงที่เชิงตัวเลข = `DUST` ของ Python)"""
const DUST = 1e-9

"""CR = NW / RWA โดย RWA = สินเชื่อ ไม่มีสินเชื่อ (< DUST) → ∞"""
capital_ratio(net_worth, loans) = @. ifelse(loans > DUST, net_worth / loans, Inf)

"""หักขาดทุนสะสมจากกำไรก่อนคิดภาษีและปันผล: (กำไรที่ต้องเสียภาษี, ขาดทุนสะสมที่เหลือ)"""
function deduct_loss_carryforward(profit, carryforward)
    total_loss = @. carryforward + npmax(-profit, 0.0)
    positive = @. npmax(profit, 0.0)
    used = @. npmin(total_loss, positive)
    return positive .- used, total_loss .- used
end

"""ปันผล ρ_b ของกำไรหลังภาษี เฉพาะ bank ที่ CR ≥ CR*"""
bank_dividends(after_tax_profit, payout::Float64, ratio, capital_target::Float64) =
    @. ifelse(ratio >= capital_target, payout * npmax(after_tax_profit, 0.0), 0.0)

"""D^B_b = max(0, R_b − A_b − max(LR*, ρ^req) D_b) reserves ส่วนเกินที่ไม่ต้องกันไว้ → ความต้องการ bill"""
function bill_demand(reserves, advances, deposits, liquidity_target::Float64,
                     reserve_requirement::Float64)
    buffer = npmax(liquidity_target, reserve_requirement) .* npmax.(deposits, 0.0)
    return npmax.(0.0, reserves .- advances .- buffer)
end

"""r^D = max(0, (r^cb − μ^D) + φ_liq max(0, LR* − LR)), LR = R / D (deposit beta β_D < 1: Plan.md §5.3)"""
function deposit_rate(policy_rate::Float64, spread::Float64, liquidity_premium::Float64, reserves,
                      deposits, liquidity_target::Float64, beta::Float64, pivot_rate::Float64)
    liquidity = @. ifelse(deposits > 0.0, reserves / deposits, Inf)
    gap = @. npmax(0.0, liquidity_target - liquidity)
    beta == 1.0 && return @. npmax(0.0, policy_rate - spread + liquidity_premium * gap)
    passed = (pivot_rate - spread) + beta * (policy_rate - pivot_rate)
    return @. npmax(0.0, passed + liquidity_premium * gap)
end

# ---- การปล่อยสินเชื่อ (Plan.md §5.3) ----

"""r^L = r^cb + μ^L + φ_CR max(0, CR* − CR) + φ_lev · lev (broadcast ได้)"""
loan_rate(policy_rate::Float64, spread::Float64, capital_premium::Float64, bank_capital_ratio,
          capital_target::Float64, leverage_premium::Float64, leverage) =
    @. npmax(0.0, policy_rate + spread + capital_premium * npmax(0.0, capital_target - bank_capital_ratio) +
                  leverage_premium * leverage)

"""วงเงินที่ปล่อยเพิ่มได้ L^s = max(0, NW / CR̄ − L) bank ที่ NW ≤ 0 ปล่อยไม่ได้"""
lending_capacity(net_worth, loans, minimum_ratio::Float64) =
    @. ifelse(net_worth > 0.0, npmax(0.0, net_worth / minimum_ratio - loans), 0.0)

"""lev = L / (L + max(NW, 0)) ∈ [0, 1] ไม่มีทั้งหนี้และทุน → 0"""
function firm_leverage(loans, net_worth)
    debt = npmax.(loans, 0.0)
    equity = npmax.(net_worth, 0.0)
    return @. ifelse(debt + equity > 0.0, debt / (debt + equity), 0.0)
end

"""วงเงินกู้เพิ่มที่ทำให้ lev หลังกู้ยัง ≤ lev^max: L + x ≤ lev^max/(1 − lev^max) · NW⁺"""
function leverage_room(loans, net_worth, max_leverage::Float64)
    ratio = max_leverage / (1.0 - max_leverage)
    return @. npmax(0.0, ratio * npmax(net_worth, 0.0) - loans)
end

"""ที่ว่างของภาระหนี้ใหม่ที่ DSCR ยังผ่าน: GM^e / dscr^min − P^due − I^due (dscr^min = 0 → ไม่จำกัด)"""
function service_room(gross_margin, dscr_min::Float64, principal_due, interest_due)
    dscr_min <= 0 && return fill(Inf, length(gross_margin))
    return @. npmax(0.0, gross_margin / dscr_min - principal_due - interest_due)
end

# ---- การแก้ไข bank ที่ล้ม (Plan.md §5.3) ----

"""เงินที่รัฐเติมให้ bank ที่ NW < 0 จน CR ถึงเป้า: CR*·L − NW"""
bailout_amount(net_worth, loans, target_ratio::Float64) =
    @. ifelse(net_worth < 0.0, npmax(target_ratio * loans, 0.0) - net_worth, 0.0)

"""ตัด deposits ส่วนที่เกินวงเงินประกันของผู้ฝากที่ bank ที่ขาดทุน ตามสัดส่วนเท่ากันทุกราย

คืนจำนวนที่ถูกตัดของผู้ฝากแต่ละราย ถ้า deposits ที่ไม่ได้รับประกันของ bank มีไม่พอ ตัดหมดเท่าที่มี
"""
function bail_in_haircuts(deposits, depositor_bank, shortfall, insured_limit::Float64, n_banks::Int)
    uninsured = @. npmax(deposits - insured_limit, 0.0)
    pool = bincount(depositor_bank, uninsured, n_banks)
    fraction = @. ifelse(pool > 0.0, npmin(shortfall, pool) / pool, 0.0)
    return uninsured .* fraction[depositor_bank]
end

"""bank ที่ต้องแก้ไข (resolution): NW < 0 ตัดสินด้วย tolerance เทียบกับขนาดงบดุล"""
is_undercapitalised(net_worth, scale) = @. net_worth < -DUST * npmax(1.0, scale)

# ---- การคัดสินเชื่อด้วยความน่าจะเป็นผิดนัด (Plan.md §5.17; src/abm/agents/banks.py) ----

const EXPONENT_LIMIT = 700.0  # กัน overflow ของ exp (ค่าคงที่เชิงตัวเลข)

"""pr^D = 1 / (1 + exp(β·OCF/ds − ς)) ความน่าจะเป็นผิดนัดรายไตรมาสที่ bank ประเมิน (Eq. 3.13) ds ≤ 0 → 0

exp เรียก libm ของระบบ (`libm_exp`) เหมือนที่ Python เรียกผ่าน `abm._libm` (ดู libm.jl)"""
function default_probability(ocf, debt_service, risk_aversion, slope::Float64)
    out = similar(ocf)
    for i in eachindex(ocf)
        ratio = debt_service[i] > 0.0 ? ocf[i] / debt_service[i] : Inf
        exponent = npclip(slope * ratio - risk_aversion[i], -EXPONENT_LIMIT, EXPONENT_LIMIT)
        out[i] = 1.0 / (1.0 + libm_exp(exponent))
    end
    return out
end

"""เพดานภาระหนี้ใหม่ต่องวด ds ≤ β·max(OCF, 0) / (ς + ln(1/pr* − 1)) โดย pr* = i/(1+i) (Plan.md §5.17)

ตัวหารไม่เป็นบวก → ไม่จำกัด (inf)"""
function pd_service_room(ocf, risk_aversion, rate, slope::Float64)
    out = similar(ocf)
    for i in eachindex(ocf)
        safe_rate = npmax(rate[i], 1e-12)
        breakeven = safe_rate / (1.0 + safe_rate)
        denominator = risk_aversion[i] + libm_log(1.0 / breakeven - 1.0)
        out[i] = denominator > 0.0 ? slope * npmax(ocf[i], 0.0) / denominator : Inf
    end
    return out
end

"""leverage หลังกู้เพิ่ม x: lev⁺ = (L + x)/(L + x + NW⁺) (ไม่มีทั้งหนี้และทุน → 0: เหมือน `firm_leverage`)"""
function leverage_after(loans::Float64, net_worth::Float64, x::Float64)
    debt = npmax(loans, 0.0) + x
    total = debt + npmax(net_worth, 0.0)
    return total > 0.0 ? debt / total : 0.0
end

"""pr^D = 1 / (1 + exp(β·OCF/ds − ς − γ·lev⁺)) ของเงินกู้ `amount` (Plan.md §5.17.1) ds ≤ 0 → 0"""
function default_probability_leverage(ocf, debt_service, risk_aversion, slope::Float64, weight::Float64,
                                      loans, net_worth, amount)
    out = similar(ocf)
    for i in eachindex(ocf)
        ratio = debt_service[i] > 0.0 ? ocf[i] / debt_service[i] : Inf
        lev = leverage_after(loans[i], net_worth[i], amount[i])
        exponent = npclip(slope * ratio - risk_aversion[i] - weight * lev, -EXPONENT_LIMIT, EXPONENT_LIMIT)
        out[i] = 1.0 / (1.0 + libm_exp(exponent))
    end
    return out
end

"""ที่ว่างของภาระหนี้ใหม่ต่องวดเมื่อ PD รวม leverage หลังกู้ (Plan.md §5.17.1)

เงินกู้สูงสุด x* แก้ c·x·(d₀ + γ·lev⁺(x)) ≤ K โดย c = i + α, d₀ = ς + ln(1/i), K = β·max(OCF, 0)
คูณ A + x (A = L + NW⁺) ได้ a x² + b x + c₀ ≤ 0: a = c(d₀ + γ), b = c(d₀A + γL) − K, c₀ = −KA
คืน c·x* (หน่วยเดียวกับ `pd_service_room`) a ≤ 0 → ไม่จำกัด (inf)"""
function pd_leverage_service_room(ocf, risk_aversion, rate, principal_share, slope::Float64, weight::Float64,
                                  loans, net_worth)
    out = similar(ocf)
    for i in eachindex(ocf)
        safe_rate = npmax(rate[i], 1e-12)
        breakeven = safe_rate / (1.0 + safe_rate)
        d0 = risk_aversion[i] + libm_log(1.0 / breakeven - 1.0)
        c = rate[i] + principal_share[i]
        a = c * (d0 + weight)
        if a <= 0.0 || c <= 0.0
            out[i] = Inf
            continue
        end
        debt = npmax(loans[i], 0.0)
        assets = debt + npmax(net_worth[i], 0.0)
        k = slope * npmax(ocf[i], 0.0)
        b = c * (d0 * assets + weight * debt) - k
        c0 = -k * assets
        root = sqrt(b * b - 4.0 * a * c0)
        x = b > 0.0 ? (-2.0 * c0) / (b + root) : (-b + root) / (2.0 * a)
        out[i] = c * npmax(x, 0.0)
    end
    return out
end

# ---- sub-agent ของ bank (Plan.md §5.18.4) ----

"""น้ำหนักขนาดของ bank: w_b ∝ exp(σ z_b) (รวม 1)"""
function bank_size_weights(z::Vector{Float64}, dispersion::Float64)
    raw = @. exp(dispersion * z)
    return raw ./ npsum(raw)
end

"""เลือก bank (1-based) ตามน้ำหนัก `weights` จาก u ~ U(0, 1) แบบ inverse CDF (ดึง u ครบทุก agent: CRN)"""
function weighted_bank(u::Vector{Float64}, weights::Vector{Float64})
    cumulative = cumsum(weights)
    cumulative[end] = 1.0
    return [searchsortedfirst(cumulative, x) for x in u]
end

"""ส่วนต่างอัตราเงินกู้ของแต่ละ bank ε_b = σ_μ z_b − ค่าเฉลี่ย (ผลรวมเป็นศูนย์: ส่วนต่างเฉลี่ยเท่าเดิม)"""
loan_spread_offsets(z::Vector{Float64}, dispersion::Float64) = dispersion .* (z .- npmean(z))
