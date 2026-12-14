# ข้อมูลของตลาดสินเชื่อที่ firm และ bank ใช้ก่อนจับคู่ (src/abm/markets/credit.py, Plan.md §4 step 3, §5.3)

"""เงินต้นที่ถึงกำหนดและดอกเบี้ยของ period นี้ รวมต่อ firm (จากเงินกู้ที่ยัง active)"""
function debt_service_by_firm(book::LoanBook, n_firms::Int)
    ids = active_ids(book)
    borrower = book.borrower[ids]
    return bincount(borrower, scheduled_principal(book, ids), n_firms),
           bincount(borrower, interest_due(book, ids), n_firms)
end

"""อัตราดอกเบี้ยเฉลี่ยของหนี้แต่ละ firm (ถ่วงน้ำหนักด้วยยอดคงเหลือ) ไม่มีหนี้ → `default` (r^L ใน cost channel)"""
function average_loan_rate(book::LoanBook, n_firms::Int, default::Float64)
    ids = active_ids(book)
    borrower = book.borrower[ids]
    remaining = book.remaining[ids]
    weighted = bincount(borrower, book.rate[ids] .* remaining, n_firms)
    total = bincount(borrower, remaining, n_firms)
    return @. ifelse(total > 0.0, weighted / total, default)
end
