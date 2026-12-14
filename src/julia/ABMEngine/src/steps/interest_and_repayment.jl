# Step 8: ดอกเบี้ยเงินฝาก, ดอกเบี้ยและเงินต้นของเงินกู้, ดอกเบี้ย reserves/advances/พันธบัตร
# (src/abm/steps.py `interest_and_repayment`, Plan.md §4, §5.3)
#
# ดอกเบี้ยคิดจากยอดต้น period (snapshot) firm จ่ายดอกเบี้ยก่อนเงินต้น เท่าที่มีเงินฝาก (pro rata ระหว่างเงินกู้ของ
# firm เดียวกัน) ส่วนที่จ่ายไม่ครบทำให้ firm ถูก flag `illiquid` (§5.1) กำไรของ firm และ bank นับเฉพาะดอกเบี้ยที่
# จ่าย/รับจริง เงินกู้ครัวเรือน (household_credit: §5.16) ใช้กฎเดียวกันและนับ arrears

"""ความคลาดเคลื่อนของ float64 เมื่อเทียบ "จ่ายครบ" (ค่าคงที่เชิงตัวเลข = `_PAID_RTOL` ของ Python)"""
const PAID_RTOL = 1e-9

"""อัตราส่วนที่จ่ายได้จริง (0 เมื่อไม่มีภาระ)"""
paid_share(paid, due) = @. ifelse(due > 0.0, paid / due, 0.0)

"""ยอดรายแถว × อัตราส่วนของผู้กู้ของแถวนั้น (`x .* share[index]` ทุกบิต แต่ไม่ gather `share[index]` เป็น array ชั่วคราว)"""
function scale_by_borrower(x::Vector{Float64}, share::Vector{Float64}, index::Vector{Int})
    out = similar(x)
    @inbounds for k in eachindex(x)
        out[k] = x[k] * share[index[k]]
    end
    return out
end

"""Step 8 (ต่อ): HH จ่ายดอกเบี้ยก่อนเงินต้นเท่าที่มีเงินฝาก นับ arrears (Plan.md §5.16)

คืนดอกเบี้ยที่ bank แต่ละแห่งได้รับ (รวมในกำไรของ bank) จ่ายไม่ครบ → arrears + 1 จ่ายครบ → รีเซ็ต"""
function household_debt_service!(m::ModelState)
    hh, l = m.households, m.ledger
    book = l.household_loans
    n_h, n_b = length(hh.employer), n_banks(l)
    # ตารางชำระรายแถวและผลรวมต่อผู้กู้ในรอบเดียว (ผลทุกบิตเท่า `active_ids` + `interest_due` + `scheduled_principal`
    # + `bincount` เดิม: ไม่สร้าง array ขนาด ~100,000 ตัวซ้ำหลายรอบ)
    sched = service_schedule(book, n_h)
    ids, borrower, lender = sched.ids, sched.borrower, sched.lender
    interest_due_, principal_due = sched.interest_due, sched.principal_due
    due_interest, due_principal = sched.interest_by_borrower, sched.principal_by_borrower
    cash = npmax.(l.stocks.hh_deposit, 0.0)
    paid_interest = npmin.(due_interest, cash)
    paid_principal = npmin.(due_principal, cash .- paid_interest)
    share_interest = paid_share(paid_interest, due_interest)
    share_principal = paid_share(paid_principal, due_principal)
    interest_paid = scale_by_borrower(interest_due_, share_interest, borrower)
    transfer!(l, flow(m, :LOAN_INTEREST), households(borrower), banks(lender), interest_paid)
    principal_paid = scale_by_borrower(principal_due, share_principal, borrower)
    repay!(l, book, ids, principal_paid)
    missed = @. (due_interest - paid_interest > PAID_RTOL * npmax(1.0, due_interest)) |
                (due_principal - paid_principal > PAID_RTOL * npmax(1.0, due_principal))
    owes = @. (due_interest > 0.0) | (due_principal > 0.0)
    hh.arrears = [owes[i] ? (missed[i] ? hh.arrears[i] + 1 : 0) : 0 for i in 1:n_h]
    m.household_debt_service = npsum(interest_paid) + npsum(principal_paid)
    return bincount(lender, interest_paid, n_b)
end

function interest_and_repayment!(m::ModelState)
    f, bank_state, l = m.firms, m.banks, m.ledger
    cfg_g, cfg_cb = m.config.government, m.config.central_bank
    policy = m.central_bank.policy_rate
    before = l.snapshot
    n_h, n_f, n_b = length(m.households.employer), length(f.price), n_banks(l)

    # (ก) bank จ่ายดอกเบี้ยเงินฝากให้ HH (หักภาษี ณ ที่จ่าย) และ firm
    hh_bank, firm_bank = l.hh_bank, l.firm_bank
    # เศษ float ติดลบของ deposit (ที่บัญชียอมให้) ต้องไม่กลายเป็นดอกเบี้ยติดลบ
    interest_h = bank_state.deposit_rate[hh_bank] .* npmax.(before.hh_deposit, 0.0)
    interest_f = bank_state.deposit_rate[firm_bank] .* npmax.(before.firm_deposit, 0.0)
    transfer!(l, flow(m, :DEPOSIT_INTEREST), banks(hh_bank), households(everyone(n_h)), interest_h)
    transfer!(l, flow(m, :INCOME_TAX), households(everyone(n_h)), government(),
              capital_income_tax_rate(cfg_g) .* interest_h)
    transfer!(l, flow(m, :DEPOSIT_INTEREST), banks(firm_bank), firms(everyone(n_f)), interest_f)
    f.deposit_interest_received = interest_f

    # (ข) firm จ่ายภาระหนี้: ดอกเบี้ยก่อน แล้วเงินต้น เท่าที่มีเงินฝาก
    book = l.loans
    ids = active_ids(book)
    borrower, lender = book.borrower[ids], book.lender[ids]
    interest_due_ = interest_due(book, ids)
    principal_due = scheduled_principal(book, ids)
    due_interest = bincount(borrower, interest_due_, n_f)
    due_principal = bincount(borrower, principal_due, n_f)
    cash = npmax.(l.stocks.firm_deposit, 0.0)
    paid_interest = npmin.(due_interest, cash)
    paid_principal = npmin.(due_principal, cash .- paid_interest)
    share_interest = paid_share(paid_interest, due_interest)
    share_principal = paid_share(paid_principal, due_principal)
    interest_paid = interest_due_ .* share_interest[borrower]
    transfer!(l, flow(m, :LOAN_INTEREST), firms(borrower), banks(lender), interest_paid)
    principal_paid = principal_due .* share_principal[borrower]
    repay!(l, book, ids, principal_paid)
    f.principal_paid = bincount(borrower, principal_paid, n_f)
    f.loan_interest_paid = bincount(borrower, interest_paid, n_f)
    f.illiquid = @. (due_interest - paid_interest > PAID_RTOL * npmax(1.0, due_interest)) |
                    (due_principal - paid_principal > PAID_RTOL * npmax(1.0, due_principal))
    f.profit = f.profit .+ f.deposit_interest_received .- f.loan_interest_paid

    # (ค) CB จ่ายดอกเบี้ย reserves, bank จ่ายดอกเบี้ย advances, รัฐจ่ายดอกเบี้ยพันธบัตร
    r_reserve = reserve_rate(policy, cfg_cb.reserve_spread)
    r_advance = advance_rate(policy, cfg_cb.advance_spread)
    r_bond = m.government.bill_rate  # อัตราตอนออก bill ใน period ก่อน (§5.4)
    all_banks = banks(everyone(n_b))
    reserve_income = r_reserve .* npmax.(before.bank_reserves, 0.0)
    advance_cost = r_advance .* before.bank_advances
    bond_income = r_bond .* before.bank_bonds
    transfer!(l, flow(m, :RESERVE_INTEREST), central_bank(), all_banks, reserve_income)
    transfer!(l, flow(m, :ADVANCE_INTEREST), all_banks, central_bank(), advance_cost)
    transfer!(l, flow(m, :BOND_INTEREST), government(), all_banks, bond_income)
    transfer!(l, flow(m, :BOND_INTEREST), government(), central_bank(), r_bond * before.cb_bonds[1])
    deposit_cost = bincount(hh_bank, interest_h, n_b) .+ bincount(firm_bank, interest_f, n_b)
    loan_income = bincount(lender, interest_paid, n_b)
    m.config.household_credit.enabled && (loan_income = loan_income .+ household_debt_service!(m))
    bank_state.profit = loan_income .+ reserve_income .+ bond_income .- deposit_cost .- advance_cost
    bank_state.deposit_interest_paid = deposit_cost
    return nothing
end
