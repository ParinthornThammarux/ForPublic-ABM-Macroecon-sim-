# Step 1: นโยบาย (src/abm/steps.py `policy_update`, Plan.md §4, §5.4, §5.5, §5.8, §5.11)

"""CB ตั้ง policy rate ตาม monetary rule ที่เลือกจากข้อมูลของ period ก่อน (Plan.md §5.5)"""
function set_policy_rate!(m::ModelState)
    cfg, last = m.config, m.last_metrics
    inflation = last === nothing ? NaN : last["inflation_yoy"]
    unemployment = last === nothing ? cfg.initial.unemployment_rate : last["unemployment_rate"]
    rate_annual = monetary_rate(cfg.central_bank, m.central_bank.policy_rate * 4, inflation, unemployment)
    m.central_bank.policy_rate = rate_annual / 4
    return nothing
end

"""เงินกู้ firm ลอยตัวบางส่วน: อัตราของหนี้ที่ค้างอยู่เลื่อนตาม φ_f · Δr^cb (Plan.md §5.3)"""
function reprice_floating_loans!(m::ModelState, policy_rate_change::Float64)
    share = m.config.banks.floating_rate_share
    (share == 0.0 || policy_rate_change == 0.0) && return nothing
    book = m.ledger.loans
    ids = active_ids(book)
    isempty(ids) || reprice!(book, ids, share * policy_rate_change)
    return nothing
end

"""รัฐปรับสัดส่วนข้าราชการ g_N ตาม fiscal rule แล้วจ้าง (จากคนว่างงาน) หรือปลดให้ได้ตามเป้า (Plan.md §5.4)

สุ่มลำดับจ้าง/ปลดด้วยเลขสุ่มของ HH ทุกคนทุก period (CRN) แม้เป้าไม่เปลี่ยน
"""
function set_public_employment!(m::ModelState)
    gov, hh, cfg, last = m.government, m.households, m.config.government, m.last_metrics
    n_h = length(hh.employer)
    debt = last === nothing ? NaN : last["government_debt_to_gdp"]
    # deficit_to_gdp ใน metrics = ดุลต่อไตรมาส / GDP ต่อปี → คูณ 4 ให้เป็นดุลต่อปี / GDP ต่อปี
    deficit = last === nothing ? NaN : 4.0 * last["government_deficit_to_gdp"]
    gov.public_share = fiscal_public_share(cfg, gov.public_share, debt, deficit)
    priority = random!(rng(m, :PUBLIC_EMPLOYMENT), n_h)
    hired, fired = split_public_employment(hh.employer .== PUBLIC, hh.employer .== UNEMPLOYED,
                                           public_job_target(gov.public_share, n_h), priority)
    hh.employer[hired] .= PUBLIC
    hh.unemployment_duration[hired] .= 0
    hh.employer[fired] .= UNEMPLOYED
    hh.unemployment_duration[fired] .= 0
    hh.reservation_wage[fired] = hh.wage[fired]
    return nothing
end

"""อัปเดตตัวแปรต่างประเทศ e_t, p*_t แล้วคำนวณ q_t และส่วนแบ่งการนำเข้า m_t (Plan.md §5.8)

e_t = e₀ × ดัชนี (exogenous: เปลี่ยนด้วย intervention) p*_t = p*_{t−1}(1 + π*) และ q_t ใช้ราคา
ในประเทศ p̄_{t−1} (ข้อมูลที่รู้แล้วตอนต้น period) ไม่ทำอะไรเมื่อปิด `open_economy`"""
function update_rest_of_world!(m::ModelState)
    row = m.rest_of_world
    row === nothing && return nothing
    cfg = m.config.open_economy
    row.exchange_rate = cfg.exchange_rate_initial * cfg.exchange_rate_index
    m.t > 0 && (row.foreign_price *= 1.0 + cfg.foreign_inflation)
    row.real_exchange_rate = real_exchange_rate(row.exchange_rate, row.foreign_price, m.price_history[end])
    row.import_share = import_share(cfg.import_share, cfg.import_share_max, row.real_exchange_rate,
                                    cfg.import_price_elasticity)
    return nothing
end

"""อัปเดต z_t ของ shock ร่วมของการบริโภค (§5.22) ดึง ε_t 1 ค่าต่อไตรมาส (ขนาดคงที่ ไม่ขึ้นกับ state: CRN)

ที่ t = 0 ไม่อัปเดต (z₀ = 0) ปิด (σ_z = 0 หรือไม่มี section) ไม่ทำอะไรและไม่ดึงเลขสุ่ม"""
function update_aggregate_shock!(m::ModelState)
    consumption_shock_enabled(m.config) || return nothing
    m.t > 0 || return nothing
    cfg = m.config.aggregate_shock
    innovation = normals!(rng(m, :AGGREGATE_SHOCK), 1)[1]
    m.aggregate_shock = update_aggregate_shock(m.aggregate_shock, cfg.consumption_persistence,
                                               cfg.consumption_sigma, innovation)
    return nothing
end

"""อัปเดต ζ_t ของ shock การลงทุน (§5.22.1) เหมือน `update_aggregate_shock!` แต่ใช้ stream INVESTMENT_SHOCK
(อิสระจาก shock การบริโภค และ z_t ไม่เปลี่ยนเมื่อสลับ σ_I) ปิด (σ_I = 0) ไม่ทำอะไรและไม่ดึงเลขสุ่ม"""
function update_investment_shock!(m::ModelState)
    investment_shock_enabled(m.config) || return nothing
    m.t > 0 || return nothing
    cfg = m.config.aggregate_shock
    innovation = normals!(rng(m, :INVESTMENT_SHOCK), 1)[1]
    m.investment_shock = update_investment_shock(m.investment_shock, cfg.investment_persistence,
                                                 cfg.investment_sigma, innovation)
    return nothing
end

"""Step 1: ใช้ intervention ที่ถึงเวลา, shock ร่วม, CB ตั้ง policy rate, รัฐปรับข้าราชการตาม fiscal rule แล้วตั้งค่าจ้าง
ข้าราชการและ unemployment benefit จากค่าจ้างเฉลี่ยของภาคเอกชนใน period ก่อน"""
function policy_update!(m::ModelState)
    apply_interventions!(m)
    update_aggregate_shock!(m)
    update_investment_shock!(m)
    previous_rate = m.central_bank.policy_rate
    set_policy_rate!(m)
    reprice_floating_loans!(m, m.central_bank.policy_rate - previous_rate)
    set_public_employment!(m)
    update_rest_of_world!(m)
    gov, cfg = m.government, m.config.government
    gov.public_wage = gov.reference_wage
    gov.benefit = cfg.benefit_replacement_rate * gov.reference_wage
    return nothing
end
