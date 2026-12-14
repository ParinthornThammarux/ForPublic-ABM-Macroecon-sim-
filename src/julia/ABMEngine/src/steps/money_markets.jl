# Step 11: ตลาดเงินฝาก, Step 12: ตลาด bill รัฐบาล, Step 14: สภาพคล่องของ bank
# (src/abm/steps.py `deposit_market`, `bond_market`, `manage_liquidity`)

"""Step 11: HH และ firm อาจย้ายไป bank ที่ให้ดอกเบี้ยเงินฝากสูงกว่า (reserves ย้ายตาม) (Plan.md §4)"""
function deposit_market!(m::ModelState)
    hh, f, l = m.households, m.firms, m.ledger
    cfg = m.config.banks
    n_h, n_f = length(hh.employer), length(f.price)
    n_agents = n_h + n_f
    g = rng(m, :DEPOSIT_MARKET)
    candidates = draw_candidates(g, 0, n_banks(l), n_agents, cfg.deposit_search_partners)
    switch_draw = random!(g, n_agents)

    current = vcat(l.hh_bank, l.firm_bank)
    chosen = choose_deposit_bank(current, candidates, switch_draw, m.banks.deposit_rate,
                                 cfg.deposit_choice_intensity)
    moved = findall(chosen .!= current)
    moved_hh = filter(<=(n_h), moved)
    moved_firms = filter(>(n_h), moved) .- n_h
    isempty(moved_hh) || switch_bank!(l, HOUSEHOLD, moved_hh, chosen[moved_hh])
    isempty(moved_firms) || switch_bank!(l, FIRM, moved_firms, chosen[n_h .+ moved_firms])
    return nothing
end

"""Step 12: ไถ่ถอน bill ที่ครบกำหนด แล้วรัฐออก bill ใหม่ชดเชยบัญชีที่ติดลบ (Plan.md §5.4)

bank ซื้อตามส่วนที่ reserves เกินที่ต้องการ CB ซื้อส่วนที่เหลือ อัตรา r^B = r^cb + s^B ของ period นี้
ถูกเก็บไว้จ่ายดอกเบี้ยใน period ถัดไป (step 8)
"""
function bond_market!(m::ModelState)
    l, gov = m.ledger, m.government
    cfg_b, cfg_cb = m.config.banks, m.config.central_bank
    s = l.stocks
    all_banks = everyone(n_banks(l))

    held_by_banks, held_by_cb = copy(s.bank_bonds), s.cb_bonds[1]
    any(!iszero, held_by_banks) && redeem_bonds!(l, banks(all_banks), held_by_banks)
    held_by_cb > 0 && redeem_bonds!(l, central_bank(), held_by_cb)

    need = npmax(0.0, -s.gov_account[1])
    if need > 0
        demand = bill_demand(s.bank_reserves, s.bank_advances, s.bank_deposits_liab,
                             cfg_b.liquidity_target, cfg_b.reserve_requirement)
        to_banks, to_cb = allocate_bills(need, demand)
        any(!iszero, to_banks) && issue_bonds!(l, banks(all_banks), to_banks)
        to_cb > 0 && issue_bonds!(l, central_bank(), to_cb)
    end
    gov.bill_rate = bond_rate(m.central_bank.policy_rate, cfg_cb.bond_spread)
    return nothing
end

"""Step 14: bank ที่ reserves ต่ำกว่าขั้นต่ำกู้ advances จาก CB ส่วนที่เกินคืน advances (Plan.md §5.3, §5.5)

อยู่หลัง step 13 เพราะการชำระหนี้ของ firm ที่ล้ม การคืนเงินให้ HH และทุนของ firm ใหม่ย้ายเงินฝากข้าม bank
"""
function manage_liquidity!(m::ModelState)
    l = m.ledger
    s = l.stocks
    all_banks = everyone(n_banks(l))
    required = required_reserves(s.bank_deposits_liab, m.config.banks.reserve_requirement)
    repay_advance!(l, all_banks, advance_repayment(s.bank_reserves, required, s.bank_advances))
    grant_advance!(l, all_banks, advance_demand(s.bank_reserves, required))
    return nothing
end
