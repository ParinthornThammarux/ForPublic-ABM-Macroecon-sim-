# SHA-256 ของ state ทั้งหมดของ Ledger ใช้เทียบกับ Python ทุกบิต (Plan.md §1.5 เกณฑ์ 1)
#
# รูปแบบ byte (ต้องตรงกับ `digest()` ใน src/julia/ABMEngine/test/parity.py):
#   stocks ทุก field ตามลำดับ → snapshot ทุก field → hh_bank, firm_bank (int64, 0-based)
#   → flows แต่ละ sector (row-major: kind แล้ว agent) → revaluations แต่ละ sector
#   → LoanBook (firm) → LoanBook (household) → CapitalBook
# float64 little-endian; -0.0 ถูกแปลงเป็น 0.0 (บวก 0.0) ก่อนเขียน เพราะเครื่องหมายของศูนย์ไม่มีผลต่อโมเดล
# แต่ numpy กับ Julia อาจให้ศูนย์ต่างเครื่องหมายใน max/min; id/index เขียนแบบ 0-based เหมือน Python

using SHA

put_f64(io, x::AbstractVector{Float64}) = foreach(v -> write(io, v + 0.0), x)
put_i64(io, x::AbstractVector{Int}, shift::Int=0) = foreach(v -> write(io, Int64(v + shift)), x)
put_bool(io, x::AbstractVector{Bool}) = foreach(v -> write(io, UInt8(v)), x)
function put_rows(io, m::Matrix{Float64})
    for k in 1:size(m, 1), j in 1:size(m, 2)
        write(io, m[k, j] + 0.0)
    end
end

function put_loans(io, b::LoanBook)
    write(io, Int64(length(b.active)))
    put_i64(io, b.borrower, -1); put_i64(io, b.lender, -1)
    put_f64(io, b.principal); put_f64(io, b.rate)
    put_i64(io, b.term); put_f64(io, b.remaining); put_bool(io, b.active)
end

# period ที่ใช้ถามทุนที่ใช้งานอยู่/ครบอายุ (ต้องตรงกับ QUERY_PERIODS ใน test/parity.py)
const QUERY_PERIODS = (0, 3, 9)

"""ค่าที่ book คำนวณให้ (ตารางชำระหนี้, ยอดคงเหลือรายผู้ให้กู้/ผู้กู้, มูลค่าและหน่วยทุนรายเจ้าของ)"""
function put_queries(io, l::Ledger)
    for (book, n_borrowers) in ((l.loans, n_firms(l)), (l.household_loans, n_households(l)))
        put_f64(io, scheduled_principal(book)); put_f64(io, interest_due(book))
        put_f64(io, remaining_by_lender(book, n_banks(l))); put_f64(io, remaining_by_borrower(book, n_borrowers))
    end
    put_f64(io, value_by_owner(l.capital, n_firms(l)))
    for period in QUERY_PERIODS
        put_f64(io, units_in_service(l.capital, period, n_firms(l)))
        put_f64(io, units_retiring(l.capital, period, n_firms(l)))
    end
end

function state_digest(l::Ledger)
    io = IOBuffer()
    fields = digest_stock_fields(l.equity_enabled)
    for f in fields
        put_f64(io, getfield(l.stocks, f))
    end
    for f in fields
        put_f64(io, getfield(l.snapshot, f))
    end
    put_i64(io, l.hh_bank, -1); put_i64(io, l.firm_bank, -1)
    foreach(m -> put_rows(io, m), l.flows.data)
    foreach(m -> put_rows(io, m), l.revaluations.data)
    put_loans(io, l.loans); put_loans(io, l.household_loans)
    c = l.capital
    write(io, Int64(length(c.active)))
    put_i64(io, c.owner, -1); put_f64(io, c.units); put_f64(io, c.cost); put_f64(io, c.value)
    put_i64(io, c.bought_at); put_i64(io, c.life); put_bool(io, c.active)
    put_queries(io, l)
    return bytes2hex(sha256(take!(io)))
end
