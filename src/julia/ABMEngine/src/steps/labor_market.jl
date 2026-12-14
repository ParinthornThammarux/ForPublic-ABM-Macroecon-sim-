# Step 4: ตลาดแรงงาน (src/abm/steps.py `labor_market`, Plan.md §4, §5.2)

"""Step 4: firm ปลดคนส่วนเกิน/ประกาศรับคน แล้วคนว่างงานค้นหางาน"""
function labor_market!(m::ModelState)
    hh, f = m.households, m.firms
    cfg_h = m.config.households
    n_h, n_f = length(hh.employer), length(f.price)
    decay_skill!(hh, cfg_h)  # §5.21: ทักษะเสื่อม/ฟื้นตามสถานะการจ้างของไตรมาสก่อน (ปิดเมื่อ δ_k = 0)
    g = rng(m, :LABOR_MARKET)
    firing_priority = random!(g, n_h)
    entry_key = random!(g, n_h)
    samples = draw_candidates(g, 0, n_f, n_h, cfg_h.labor_search_partners)
    shock = uniform!(rng(m, :HOUSEHOLD_SHOCKS), 0.0, cfg_h.reservation_wage_shock_max, n_h)

    # คนที่ว่างงานนาน ลด reservation wage ลงก่อนเริ่มหางาน
    hh.reservation_wage = decay_reservation_wage(
        hh.reservation_wage, hh.unemployment_duration, hh.employer .== UNEMPLOYED,
        hh.skill === nothing ? m.government.benefit : m.government.benefit .* hh.skill,
        cfg_h.reservation_wage_patience, shock)

    # firm ที่มีพนักงานเกิน N^d ปลดส่วนเกิน (คนที่ถูกปลดมี reservation wage = ค่าจ้างเดิม)
    # ทักษะต่างกัน (§5.18.6): ค่าจ้างรวมต้องไม่เกินวงเงินของ firm (ปลดเพิ่มถ้าเกิน และไม่จ้างคนที่จ่ายไม่ไหว)
    pay_each = nothing
    if hh.skill !== nothing
        pay_each = [e >= 1 ? f.wage_offer[e] * hh.skill[h] : 0.0 for (h, e) in enumerate(hh.employer)]
    end
    fired = findall(select_workers_to_fire(hh.employer, f.labor_demand, firing_priority;
                                           cost=pay_each, budget=f.payroll_budget))
    f.fired = bincount(hh.employer[fired], n_f)
    hh.employer[fired] .= UNEMPLOYED
    hh.unemployment_duration[fired] .= 0
    hh.reservation_wage[fired] = hh.wage[fired]

    workers = private_workforce(hh.employer, n_f)
    vacancies = max.(f.labor_demand .- workers, 0)

    # คนว่างงานเข้าตลาดตามลำดับสุ่ม
    unemployed = findall(==(UNEMPLOYED), hh.employer)
    searchers = unemployed[stable_argsort(entry_key[unemployed])]
    payroll_room, blocked = nothing, nothing
    if hh.skill !== nothing
        retained = findall(>=(1), hh.employer)
        payroll_room = f.payroll_budget .- bincount(hh.employer[retained], pay_each[retained], n_f)
        blocked = fill(false, n_f)
    end
    hired_firm = match_labor(searchers, samples, hh.reservation_wage, f.wage_offer, vacancies;
                             skill=hh.skill, payroll_room=payroll_room, blocked=blocked)
    hired = hired_firm .>= 1
    hh.employer[searchers[hired]] = hired_firm[hired]
    hh.unemployment_duration[searchers[hired]] .= 0
    hh.unemployment_duration[searchers[.!hired]] .+= 1

    f.n_workers = private_workforce(hh.employer, n_f)
    f.unfilled_vacancies = vacancies .- (f.n_workers .- workers)
    # firm ที่ติดเพดานค่าจ้างไม่นับเป็นตำแหน่งว่างที่ดันค่าจ้างเสนอ (เหมือน firm ที่การเงินจำกัด N^d อยู่แล้ว)
    blocked === nothing || (f.unfilled_vacancies[blocked] .= 0)
    return nothing
end
