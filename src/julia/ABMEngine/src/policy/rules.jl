# กฎนโยบาย (src/abm/policy/rules.py: monetary / fiscal, interventions.py) Plan.md §5.4, §5.5, §5.11
# เลือกกฎด้วยชื่อใน config; กฎที่ลงทะเบียนเพิ่มใน Python แต่ Julia ไม่รู้จักจะ fail ชัดเจน (M6)

"""ลำดับ (index 1-based) ของ intervention ที่มีผลใน period นี้: start ≤ t < end"""
active_interventions(items::Vector{Intervention}, period::Int) =
    [i for (i, item) in enumerate(items)
     if item.start <= period && (item.stop === nothing || period < item.stop)]

"""ตั้ง `config` ของ period นี้จาก intervention ที่ active (เปลี่ยนเฉพาะเมื่อชุดที่ active เปลี่ยน)

Python คำนวณ config ของทุกชุดไว้ให้ใน `config_table` (ค่า derive อยู่ใน `config.py`)"""
function apply_interventions!(m::ModelState)
    active = active_interventions(m.interventions, m.t)
    active == m.active_interventions && return nothing
    position = findfirst(entry -> first(entry) == active, m.config_table)
    position === nothing &&
        error("ไม่มี config ของชุด intervention $(active .- 1) ในตาราง (Python ต้องส่งทุกชุดที่ active)")
    m.config = last(m.config_table[position])
    m.active_interventions = active
    return nothing
end

"""Monetary rule (Plan.md §5.5): คืน policy rate รายปี"""
function monetary_rate(cfg, previous_rate_annual::Float64, inflation_yoy::Float64, unemployment::Float64)
    cfg.rule == "fixed" && return cfg.policy_rate_annual
    cfg.rule == "taylor" || unsupported("central_bank.rule = $(cfg.rule)")
    inflation = isfinite(inflation_yoy) ? inflation_yoy : cfg.inflation_target_annual
    target = cfg.natural_rate_annual + cfg.inflation_target_annual +
             cfg.taylor_inflation_weight * (inflation - cfg.inflation_target_annual) +
             cfg.taylor_unemployment_weight * (cfg.natural_unemployment - unemployment)
    smoothed = cfg.smoothing * previous_rate_annual + (1.0 - cfg.smoothing) * target
    return smoothed > 0.0 ? smoothed : 0.0  # `max(0.0, smoothed)` ของ Python
end

"""Fiscal rule (Plan.md §5.4): คืนสัดส่วนข้าราชการ g_{N,t}"""
function fiscal_public_share(cfg, public_share::Float64, debt_to_gdp::Float64, deficit_to_gdp::Float64)
    cfg.fiscal_rule == "none" && return cfg.public_employment_share
    if cfg.fiscal_rule == "debt_target"
        isfinite(debt_to_gdp) || return public_share
        share = public_share - cfg.fiscal_adjustment_speed * (debt_to_gdp - cfg.debt_target_ratio)
        return npclip(share, 0.0, cfg.public_employment_max_share)
    elseif cfg.fiscal_rule == "deficit_cap"
        isfinite(deficit_to_gdp) || return public_share
        share = public_share - cfg.fiscal_adjustment_speed * (deficit_to_gdp - cfg.deficit_cap_ratio)
        return npclip(share, 0.0, cfg.public_employment_share)
    end
    unsupported("government.fiscal_rule = $(cfg.fiscal_rule)")
end
