# LoanBook, BondBook, AdvanceBook, CapitalBook (src/abm/accounting/instruments.py, Plan.md §3.3, §5.12)
#
# ธุรกรรมในไฟล์นี้แค่เปลี่ยนรูปสินทรัพย์ (NFA ของทุก sector ไม่เปลี่ยน) ส่วนที่เงินเคลื่อนใช้ primitive เดียวกับ
# `transfer!` (debit/credit settlement) จึงได้ interbank settlement เองตามลำดับชั้นการชำระเงิน
# ตรวจข้อมูลครบก่อนแก้ balance เสมอ ถ้า error state ไม่เปลี่ยน

# งวดสุดท้ายของเงินกู้จ่ายยอดคงเหลือทั้งหมด เพื่อไม่ให้เหลือเศษจาก float (ค่าคงที่เชิงตัวเลข)
const FINAL_INSTALLMENT_RTOL = 1e-9

borrower_stock(l::Ledger, book::LoanBook) =
    book.borrower_sector == HOUSEHOLD ? l.stocks.hh_loans : l.stocks.firm_loans

# ---------- LoanBook ----------

active_ids(b::LoanBook) = findall(b.active)

"""ยอดคงเหลือรวมต่อ bank ของเงินกู้ที่ active: loop เดียวตามลำดับแถว = `bincount(lender[ids], remaining[ids], n)`
ทุกบิต แต่ไม่สร้าง array รายแถว (สมุดเงินกู้ครัวเรือนมี ~100,000 แถว และเรียกทุกไตรมาสจาก `check_all`)"""
function remaining_by_lender(b::LoanBook, n_banks::Int)
    out = zeros(n_banks)
    @inbounds for i in eachindex(b.active)
        b.active[i] && (out[b.lender[i]] += b.remaining[i])
    end
    return out
end

"""ยอดคงเหลือรวมต่อผู้กู้ของเงินกู้ที่ active (loop เดียวตามลำดับแถว: ดู `remaining_by_lender`)"""
function remaining_by_borrower(b::LoanBook, n_borrowers::Int)
    out = zeros(n_borrowers)
    @inbounds for i in eachindex(b.active)
        b.active[i] && (out[b.borrower[i]] += b.remaining[i])
    end
    return out
end

"""ตรวจว่า `ids` อยู่ในช่วง ไม่ซ้ำ และยัง active ทุกรายการ (เงื่อนไขและข้อความ error เดิม)

ตรวจความซ้ำด้วย mask Bool ยาวเท่าสมุด (O(n) ไม่ใช้ hash): `length(unique(ids))` สร้าง `Dict` ทุกครั้งที่เรียก
และเรียกหลายครั้งต่อไตรมาสกับ id ราว 42,000 ตัวเมื่อเปิดสินเชื่อครัวเรือน (profile 2026-12-09: ≈ 38% ของเวลา
ทั้ง run: docs/features/household_credit.md) ผลลัพธ์ไม่เปลี่ยน (ไม่มีผลรวมหรือการเรียงลำดับเกี่ยวข้อง)"""
function require_active_unique(b::LoanBook, ids::AbstractVector{Int})
    isempty(ids) && return
    lo, hi = extrema(ids)
    (lo < 1 || hi > length(b.active)) &&
        throw(IndexError("loan id ต้องอยู่ในช่วง 1..$(length(b.active))"))
    # id เรียงเข้มงวด (เช่นจาก `active_ids`) = ไม่ซ้ำแน่นอน ข้ามการสร้าง mask ยาวเท่าสมุด (ผลและ error เหมือนเดิม)
    if !strictly_increasing(ids)
        seen = falses(length(b.active))
        @inbounds for i in ids
            seen[i] && throw(ValueError("loan id ซ้ำกันใน call เดียว (ผลลัพธ์จะกำกวม)"))
            seen[i] = true
        end
    end
    all(@view b.active[ids]) || throw(ValueError("เงินกู้บางรายการชำระครบหรือถูกตัดหนี้ไปแล้ว"))
    return nothing
end

function select_loans(b::LoanBook, loan_ids)
    loan_ids === nothing && return active_ids(b)
    ids = asindex(loan_ids)
    require_active_unique(b, ids)
    return ids
end

"""เงินต้นที่ต้องชำระงวดนี้ = principal / term งวดสุดท้ายชำระยอดคงเหลือทั้งหมด"""
function scheduled_principal(b::LoanBook, loan_ids=nothing)
    ids = select_loans(b, loan_ids)
    installment = b.principal[ids] ./ b.term[ids]
    remaining = b.remaining[ids]
    final = remaining .<= installment .* (1.0 + FINAL_INSTALLMENT_RTOL)
    return ifelse.(final, remaining, installment)
end

"""ดอกเบี้ยงวดนี้ = rate × remaining (ต้นงวด)"""
function interest_due(b::LoanBook, loan_ids=nothing)
    ids = select_loans(b, loan_ids)
    return b.rate[ids] .* b.remaining[ids]
end

"""เงินต้นที่ถึงกำหนดงวดนี้ของเงินกู้แถว `i` (สูตรเดียวกับ `scheduled_principal`: งวดสุดท้ายจ่ายยอดคงเหลือทั้งหมด)

ทุก operation เหมือน `principal ./ term`, `remaining .<= installment .* (1 + rtol)`, `ifelse` ทีละตัวเลข จึงได้ทุกบิตเท่ากัน"""
@inline function scheduled_principal_of(b::LoanBook, i::Int)
    installment = b.principal[i] / b.term[i]
    remaining = b.remaining[i]
    return remaining <= installment * (1.0 + FINAL_INSTALLMENT_RTOL) ? remaining : installment
end

"""เงินต้นและดอกเบี้ยที่ถึงกำหนดงวดนี้ **รวมต่อผู้กู้** ของเงินกู้ที่ active (Plan.md §5.16: ใช้หาที่ว่าง DSTI)

เท่ากับ `bincount(borrower, scheduled_principal(b, ids), n)` และ `bincount(borrower, interest_due(b, ids), n)` ทุกบิต
(บวกตามลำดับแถวเดิม) แต่ loop เดียวและไม่สร้าง array รายแถว: สมุดเงินกู้ครัวเรือนมี ~100,000 แถว (profile
2026-12-10: เดิมแต่ละไตรมาสสร้าง array ขนาดนี้ ~10 ตัวเฉพาะส่วนนี้ ≈ 3.4 ms/ไตรมาส: docs/features/household_credit.md)"""
function service_due_by_borrower(b::LoanBook, n_borrowers::Int)
    principal_due = zeros(n_borrowers)
    interest = zeros(n_borrowers)
    @inbounds for i in eachindex(b.active)
        b.active[i] || continue
        j = b.borrower[i]
        principal_due[j] += scheduled_principal_of(b, i)
        interest[j] += b.rate[i] * b.remaining[i]
    end
    return principal_due, interest
end

"""ตารางชำระของเงินกู้ที่ active ทุกแถว (เรียงตามแถว) พร้อมผลรวมต่อผู้กู้ ใน loop เดียว (Plan.md §5.16, step 8)

`ids`, `borrower`, `lender`, `principal_due`, `interest_due` รายแถว และ `principal_by_borrower`, `interest_by_borrower`
รายผู้กู้ ค่าทุกตัวเท่ากับที่ได้จาก `active_ids` + `scheduled_principal` + `interest_due` + `bincount` ทุกบิต"""
function service_schedule(b::LoanBook, n_borrowers::Int)
    ids = findall(b.active)
    n = length(ids)
    borrower = Vector{Int}(undef, n)
    lender = Vector{Int}(undef, n)
    principal_due = Vector{Float64}(undef, n)
    interest = Vector{Float64}(undef, n)
    principal_by_borrower = zeros(n_borrowers)
    interest_by_borrower = zeros(n_borrowers)
    @inbounds for k in 1:n
        i = ids[k]
        j = b.borrower[i]
        borrower[k] = j
        lender[k] = b.lender[i]
        p = scheduled_principal_of(b, i)
        r = b.rate[i] * b.remaining[i]
        principal_due[k] = p
        interest[k] = r
        principal_by_borrower[j] += p
        interest_by_borrower[j] += r
    end
    return (; ids, borrower, lender, principal_due, interest_due=interest,
            principal_by_borrower, interest_by_borrower)
end

"""ลดยอดคงเหลือของเงินกู้ `ids` ลง `amount` (ตัดพื้นที่ 0) แล้วปิดรายการที่หมด

`ids` ต้องไม่ซ้ำ (ผู้เรียกทุกตัวตรวจด้วย `require_active_unique` แล้ว) จึงอัปเดตในที่เดิมทีละแถวได้ผลเท่า
การคำนวณทั้งชุดจากค่าเดิมแล้วค่อยเขียน โดยไม่สร้าง array ชั่วคราว 3 ตัว"""
function reduce_loans!(b::LoanBook, ids::AbstractVector{Int}, amount::AbstractVector{Float64})
    @inbounds for k in eachindex(ids)
        i = ids[k]
        left = npmax(b.remaining[i] - amount[k], 0.0)
        b.remaining[i] = left
        b.active[i] = left > 0.0
    end
    return nothing
end

function append_loans!(b::LoanBook, borrower, lender, principal, rate, term, remaining)
    start = length(b.active)
    append!(b.borrower, borrower); append!(b.lender, lender); append!(b.principal, principal)
    append!(b.rate, rate); append!(b.term, term); append!(b.remaining, remaining)
    append!(b.active, trues(length(borrower)))
    return collect(start + 1:start + length(borrower))
end

"""ปล่อยกู้: bank จ่ายเงินให้ผู้กู้แล้วบันทึกเงินกู้ คืน id ของเงินกู้ใหม่ (rate รายไตรมาส, term = จำนวนงวด)"""
function originate!(l::Ledger, b::LoanBook, borrower, lender, amount, rate, term)
    firm, bank, x, r, periods = broadcast_1d(asindex(borrower), asindex(lender),
                                             as_amount(amount; allow_zero=false), as_amount(rate),
                                             asindex(term))
    validate_index(l, b.borrower_sector, firm)
    validate_index(l, BANK, bank)
    any(<(1), periods) && throw(ValueError("term ต้องมากกว่าหรือเท่ากับ 1 งวด"))
    debit_settlement!(l, BANK, bank, x)
    credit_settlement!(l, b.borrower_sector, firm, x)
    scatter_add!(l.stocks.bank_loans, bank, x)
    scatter_add!(borrower_stock(l, b), firm, x)
    return append_loans!(b, firm, bank, x, r, periods, x)
end

"""ชำระเงินต้น: ผู้กู้จ่ายให้ bank แล้วยอดคงเหลือลด (ห้ามจ่ายเกินยอดคงเหลือหรือเกินเงินฝาก)"""
function repay!(l::Ledger, b::LoanBook, loan_ids, amount)
    ids, x = broadcast_1d(asindex(loan_ids), as_amount(amount))
    require_active_unique(b, ids)
    require_balance(b.remaining, ids, x, "loan remaining")
    firm, bank = b.borrower[ids], b.lender[ids]
    debit_settlement!(l, b.borrower_sector, firm, x)
    credit_settlement!(l, BANK, bank, x)
    paid_down = -x
    scatter_add!(l.stocks.bank_loans, bank, paid_down)
    scatter_add!(borrower_stock(l, b), firm, paid_down)
    reduce_loans!(b, ids, x)
    return nothing
end

"""เลื่อนอัตราดอกเบี้ยของเงินกู้ที่ค้างอยู่ทีละ `delta` (ตัดพื้นที่ 0) ไม่มีเงินเคลื่อน"""
function reprice!(b::LoanBook, loan_ids, delta::Real)
    ids = asindex(loan_ids)
    require_active_unique(b, ids)
    b.rate[ids] = npmax.(b.rate[ids] .+ Float64(delta), 0.0)
    return nothing
end

"""ใส่เงินกู้ที่มีอยู่แล้วตอน initialization โดยไม่มีเงินเคลื่อน แล้ว `begin_period!` ใหม่"""
function load_initial!(l::Ledger, b::LoanBook, borrower, lender, remaining, rate, term;
                       principal=nothing)
    outstanding = as_amount(remaining; allow_zero=false)
    original = principal === nothing ? outstanding : as_amount(principal; allow_zero=false)
    firm, bank, left, orig, r, periods = broadcast_1d(asindex(borrower), asindex(lender), outstanding,
                                                      original, as_amount(rate), asindex(term))
    validate_index(l, b.borrower_sector, firm)
    validate_index(l, BANK, bank)
    (any(<(1), periods) || any(left .> orig .* (1.0 + FINAL_INSTALLMENT_RTOL))) &&
        throw(ValueError("term ≥ 1 และ remaining ต้องไม่เกิน principal"))
    scatter_add!(l.stocks.bank_loans, bank, left)
    scatter_add!(borrower_stock(l, b), firm, left)
    ids = append_loans!(b, firm, bank, orig, r, periods, left)
    begin_period!(l)
    return ids
end

function compact_columns!(cols::Tuple, active::Vector{Bool})
    keep = findall(active)
    for col in cols
        col[1:length(keep)] = col[keep]
        resize!(col, length(keep))
    end
    return nothing
end

"""ลบ record ที่ชำระครบหรือตัดหนี้แล้ว (id เปลี่ยน เรียกท้าย period เท่านั้น)"""
function compact!(b::LoanBook)
    compact_columns!((b.borrower, b.lender, b.principal, b.rate, b.term, b.remaining), b.active)
    filter!(identity, b.active)
    return nothing
end

# ---------- BondBook ----------

function validated_bond_party(l::Ledger, party::Party, amount)
    party.sector in (BANK, CENTRAL_BANK) ||
        throw(ValueError("พันธบัตรถือโดย bank หรือ CB เท่านั้น"))
    index, x = broadcast_1d(party.index, as_amount(amount))
    validate_index(l, party.sector, index)
    return index, x
end

function post_bond_holdings!(l::Ledger, sector::Int, index, delta)
    if sector == BANK
        scatter_add!(l.stocks.bank_bonds, index, delta)
    else
        l.stocks.cb_bonds[1] += npsum(delta)
    end
    return nothing
end

"""รัฐออกพันธบัตรขายให้ bank หรือ CB: ผู้ซื้อจ่ายเข้า gov account"""
function issue_bonds!(l::Ledger, buyer::Party, amount)
    index, x = validated_bond_party(l, buyer, amount)
    debit_settlement!(l, buyer.sector, index, x)
    credit_settlement!(l, GOVERNMENT, ones(Int, length(index)), x)
    post_bond_holdings!(l, buyer.sector, index, x)
    l.stocks.gov_bonds[1] += npsum(x)
    return nothing
end

"""รัฐไถ่ถอนพันธบัตร: จ่ายจาก gov account ให้ผู้ถือ (ห้ามเกินยอดที่ผู้ถือมี)"""
function redeem_bonds!(l::Ledger, holder::Party, amount)
    index, x = validated_bond_party(l, holder, amount)
    held = holder.sector == BANK ? l.stocks.bank_bonds : l.stocks.cb_bonds
    require_balance(held, index, x, lowercase(SECTOR_NAMES[holder.sector]) * " bonds")
    debit_settlement!(l, GOVERNMENT, ones(Int, length(index)), x)
    credit_settlement!(l, holder.sector, index, x)
    post_bond_holdings!(l, holder.sector, index, -x)
    l.stocks.gov_bonds[1] -= npsum(x)
    return nothing
end

# ---------- AdvanceBook ----------

"""CB ให้ advance แก่ bank: reserves เพิ่ม และ advance เพิ่ม"""
function grant_advance!(l::Ledger, bank, amount)
    index, x = broadcast_1d(asindex(bank), as_amount(amount))
    validate_index(l, BANK, index)
    credit_settlement!(l, BANK, index, x)
    scatter_add!(l.stocks.bank_advances, index, x)
    l.stocks.cb_advances[1] += npsum(x)
    return nothing
end

"""bank คืน advance จาก reserves (ห้ามเกินยอด advance ที่ค้าง)"""
function repay_advance!(l::Ledger, bank, amount)
    index, x = broadcast_1d(asindex(bank), as_amount(amount))
    validate_index(l, BANK, index)
    require_balance(l.stocks.bank_advances, index, x, "bank advances")
    debit_settlement!(l, BANK, index, x)
    scatter_add!(l.stocks.bank_advances, index, -x)
    l.stocks.cb_advances[1] -= npsum(x)
    return nothing
end

# ---------- CapitalBook ----------

active_ids(c::CapitalBook) = findall(c.active)

function in_service(c::CapitalBook, period::Integer)
    ids = active_ids(c)
    return ids[c.bought_at[ids] .< period]
end

function units_in_service(c::CapitalBook, period::Integer, n_firms::Int)
    ids = in_service(c, period)
    return bincount(c.owner[ids], c.units[ids], n_firms)
end

function units_retiring(c::CapitalBook, period::Integer, n_firms::Int)
    ids = in_service(c, period)
    ids = ids[c.bought_at[ids] .+ c.life[ids] .<= period]
    return bincount(c.owner[ids], c.units[ids], n_firms)
end

function value_by_owner(c::CapitalBook, n_firms::Int)
    ids = active_ids(c)
    return bincount(c.owner[ids], c.value[ids], n_firms)
end

function append_capital!(c::CapitalBook, owner, units, cost, value, bought_at, life)
    n = length(owner)
    append!(c.owner, owner); append!(c.units, units); append!(c.cost, cost); append!(c.value, value)
    append!(c.bought_at, bought_at); append!(c.life, fill(life, n))
    append!(c.active, value .> 0.0)
    return nothing
end

"""firm ได้ทุนใหม่ (batch) มูลค่าตามบัญชี = ต้นทุน ต้องคู่กับ `transfer!(INVESTMENT)` ที่จ่ายเงิน"""
function acquire!(l::Ledger, c::CapitalBook, owner, units, cost, period::Integer, life::Integer)
    firm, n, cst = broadcast_1d(asindex(owner), as_amount(units; allow_zero=false),
                                as_amount(cost; allow_zero=false))
    validate_index(l, FIRM, firm)
    life < 1 && throw(ValueError("อายุของทุนต้องไม่น้อยกว่า 1 period"))
    append_capital!(c, firm, n, cst, copy(cst), fill(Int(period), length(firm)), life)
    scatter_add!(l.stocks.firm_capital_value, firm, cst)
    return nothing
end

"""ตั้ง batch เริ่มต้นที่ถูกตัดค่าเสื่อมไปแล้วบางส่วน (initialization)"""
function load_initial!(l::Ledger, c::CapitalBook, owner, units, cost, value, bought_at, life::Integer)
    firm, n, cst, v, bought = broadcast_1d(asindex(owner), as_amount(units; allow_zero=false),
                                           as_amount(cost; allow_zero=false), as_amount(value),
                                           asindex(bought_at))
    validate_index(l, FIRM, firm)
    any(v .> cst .* (1.0 + 1e-12)) && throw(ValueError("มูลค่าตามบัญชีต้องไม่เกินต้นทุน"))
    append_capital!(c, firm, n, cst, v, bought, life)
    scatter_add!(l.stocks.firm_capital_value, firm, v)
    return nothing
end

"""ตัดค่าเสื่อมของ batch ที่ใช้งานใน period นี้ คืนค่าเสื่อมราย firm (ครบอายุ → ตัดส่วนที่เหลือทั้งหมด)"""
function depreciate!(l::Ledger, c::CapitalBook, period::Integer)
    ids = in_service(c, period)
    installment = c.cost[ids] ./ c.life[ids]
    expired = c.bought_at[ids] .+ c.life[ids] .<= period
    charge = ifelse.(expired, c.value[ids], npmin.(installment, c.value[ids]))
    owner = c.owner[ids]
    c.value[ids] = c.value[ids] .- charge
    c.active[ids] = .!expired .& (c.value[ids] .> 0.0)
    by_firm = bincount(owner, charge, n_firms(l))
    l.stocks.firm_capital_value .-= by_firm
    return by_firm
end

"""คูณต้นทุนและมูลค่าของ batch ที่ใช้งานด้วยตัวคูณของเจ้าของ (เรียกจาก revalue CAPITAL_WRITE_DOWN)"""
function scale_values!(c::CapitalBook, factor_by_firm::AbstractVector{Float64})
    ids = active_ids(c)
    factor = factor_by_firm[c.owner[ids]]
    c.cost[ids] = c.cost[ids] .* factor
    c.value[ids] = c.value[ids] .* factor
    c.active[ids] = c.value[ids] .> 0.0
    return nothing
end

function compact!(c::CapitalBook)
    compact_columns!((c.owner, c.units, c.cost, c.value, c.bought_at, c.life), c.active)
    filter!(identity, c.active)
    return nothing
end
