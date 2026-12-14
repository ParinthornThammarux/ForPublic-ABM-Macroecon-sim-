# Step 9: ภาษีกำไร และ Step 10: ปันผล (src/abm/steps.py `pay_profit_tax`, `pay_dividends`)

"""Step 9: firm และ bank จ่ายภาษีกำไร (Plan.md §5.1, §5.3)

firm: T = τ_π max(0, π) จ่ายได้ไม่เกินเงินฝาก ส่วนที่ขาดทำให้ flag `illiquid`
bank: ภาษีคิดจากกำไรหลังหักขาดทุนสะสม (ขาดทุนเงินกู้และขาดทุนจากการดำเนินงาน)
"""
function pay_profit_tax!(m::ModelState)
    f, bank_state, l = m.firms, m.banks, m.ledger
    rate = m.config.government.profit_tax_rate

    due = profit_tax(f.profit, rate)
    cash = npmax.(l.stocks.firm_deposit, 0.0)
    f.profit_tax = npmin.(due, cash)
    f.illiquid = @. f.illiquid | (due - f.profit_tax > PAID_RTOL * npmax(1.0, due))
    transfer!(l, flow(m, :PROFIT_TAX), firms(everyone(length(f.price))), government(), f.profit_tax)

    taxable, bank_state.loss_carryforward =
        deduct_loss_carryforward(bank_state.profit, bank_state.loss_carryforward)
    bank_state.profit_tax = rate .* taxable
    bank_state.after_tax_profit = taxable .- bank_state.profit_tax
    transfer!(l, flow(m, :PROFIT_TAX), banks(everyone(n_banks(l))), government(),
              bank_state.profit_tax)
    return nothing
end

"""จ่ายปันผลจาก firm/bank ให้ HH ตามสัดส่วน wealth (§2.2) คืนจำนวนที่ HH แต่ละคนได้รับ

`transfer_pooled!` มีผลทางบัญชีเท่ากับโอนทุกคู่ (firm × HH) แต่งานเป็น O(N_f + N_h)
"""
function pay_dividends_from!(m::ModelState, payers::Party, amount::Vector{Float64})
    l = m.ledger
    n_h = length(m.households.employer)
    share = dividend_shares(l.stocks.hh_deposit, m.households.equity_weight)
    received = npsum(amount) .* share
    transfer_pooled!(l, flow(m, :DIVIDENDS), payers, amount, households(everyone(n_h)), received)
    return received
end

"""Step 10: firm และ bank จ่ายปันผลให้ HH (หักภาษี ณ ที่จ่าย) แล้ว CB โอนกำไร/ขาดทุนให้รัฐ (Plan.md §5.1, §5.3, §5.5)

bank จ่ายปันผลเฉพาะที่ CR ≥ CR* CB โอนกำไรทั้งหมด (ขาดทุน → รัฐชดเชย) NW_cb จึงเป็น 0 ตลอด
"""
function pay_dividends!(m::ModelState)
    f, bank_state, l = m.firms, m.banks, m.ledger
    cfg_b, cfg_f = m.config.banks, m.config.firms
    n_h = length(m.households.employer)
    received = zeros(n_h)

    f.dividends = dividends(f.profit, f.profit_tax, cfg_f.dividend_payout, l.stocks.firm_deposit,
                            f.wage_offer .* effective_workers(m.households.employer, m.households.skill, f.n_workers), cfg_f.liquidity_payout,
                            cfg_f.liquidity_target)
    payers = findall(>(0.0), f.dividends)
    if !isempty(payers)
        received .+= pay_dividends_from!(m, firms(payers), f.dividends[payers])
    end

    ratio = capital_ratio(net_worth(l.stocks)[BANK], l.stocks.bank_loans)
    bank_state.dividends = bank_dividends(bank_state.after_tax_profit, cfg_b.dividend_payout, ratio,
                                          cfg_b.capital_ratio_target)
    paying_banks = findall(>(0.0), bank_state.dividends)
    if !isempty(paying_banks)
        received .+= pay_dividends_from!(m, banks(paying_banks), bank_state.dividends[paying_banks])
    end
    transfer!(l, flow(m, :INCOME_TAX), households(everyone(n_h)), government(),
              capital_income_tax_rate(m.config.government) .* received)

    profit = net_worth(l.stocks)[CENTRAL_BANK][1]
    if profit >= 0
        transfer!(l, flow(m, :CB_PROFIT_TRANSFER), central_bank(), government(), profit)
    else
        transfer!(l, flow(m, :CB_PROFIT_TRANSFER), government(), central_bank(), -profit)
    end
    return nothing
end
