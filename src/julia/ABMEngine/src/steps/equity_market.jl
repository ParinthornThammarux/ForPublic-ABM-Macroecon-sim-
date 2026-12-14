# ตลาดหุ้นของ firm (Plan.md §5.19): ราคา fundamental ของ index ของทุก firm, revaluation และ wealth effect
# เรียกปลาย step 13 (หลัง firm ล้ม/เข้าใหม่) เมื่อ `equity_market.enabled` เท่านั้น: ไม่เพิ่ม step ใหม่ใน schedule

"""ปรับราคาหุ้น: q ← q + κ (q* − q), q* = (D̂/B) / max(r + ρ − g, y_min)

D̂ = ปันผลรวมของ firm ที่คาดไว้ (ปรับเรียบด้วย λ), B = Σ max(NW ตามบัญชี, 0), r = ดอกเบี้ยเงินฝากเฉลี่ย,
g = การเติบโตของ nominal ที่คาด (`wage_indexation`) และ ρ ตั้งตอนไตรมาสแรกที่ D̂ > 0 ให้ q* = q₀ (ไม่ใช่ค่าจากข้อมูล)
แล้วตั้งมูลค่าตลาด M_f = q · max(NW_f, 0) ผ่าน `revalue_equity!` (HH ได้/เสียตามสัดส่วนที่ถือ)"""
function update_equity_market!(m::ModelState)
    f, l, cfg = m.firms, m.ledger, m.config.equity_market
    s = l.stocks
    book = npmax.(firm_net_worth(s.firm_deposit, s.firm_inventory_value, s.firm_loans, s.firm_capital_value), 0.0)
    total_book = npsum(book)
    dividends_now = npsum(f.dividends)
    expected = isnan(f.dividend_expected) ? dividends_now :
               f.dividend_expected + cfg.dividend_smoothing * (dividends_now - f.dividend_expected)
    f.dividend_expected = expected
    r = npmean(m.banks.deposit_rate)
    g = m.config.firms.wage_indexation
    if total_book > 0.0 && expected > 0.0
        isnan(f.equity_premium) && (f.equity_premium = (expected / total_book) / cfg.tobin_q0 - r + g)
        yield_now = npmax(r + f.equity_premium - g, cfg.minimum_yield)
        target = (expected / total_book) / yield_now
        f.equity_q += cfg.price_adjustment * (target - f.equity_q)
    end
    revalue_equity!(l, m.households.equity_weight, f.equity_q .* book)
    return nothing
end
