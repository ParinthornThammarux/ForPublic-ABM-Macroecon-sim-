# การดำเนินการของ Ledger: initialize_balance_sheet, switch_bank, inventory และ revalue
# (src/abm/accounting/ledger.py, Plan.md §3.2, §5.1, §5.15)

function vector_or_zeros(value, size::Int, name::AbstractString)
    value === nothing && return zeros(size)
    array = value isa Real ? fill(Float64(value), size) : collect(Float64, value)
    length(array) == size || throw(ValueError("$name ต้องมีขนาด $size ได้ $(length(array))"))
    (all(isfinite, array) && !any(<(0.0), array)) ||
        throw(ValueError("$name ต้องเป็นจำนวนจำกัดที่ไม่ติดลบ"))
    return array
end

"""ตั้ง balance เริ่มต้นแบบสอดคล้องกัน (ครั้งเดียวตอน initialization) รับฝั่งผู้ถือแล้วคำนวณฝั่งผู้ออกให้
CB remit กำไรทั้งหมดทุก period จึงตั้ง NW_cb = 0 ถ้าไม่ระบุ `central_bank_bonds` (Plan.md §5.5)"""
function initialize_balance_sheet!(l::Ledger; household_deposit=nothing, firm_deposit=nothing,
                                   firm_inventory_value=nothing, bank_reserves=nothing,
                                   bank_bonds=nothing, bank_advances=nothing,
                                   government_account::Real=0.0, central_bank_bonds=nothing)
    s = l.stocks
    hh_deposit = vector_or_zeros(household_deposit, length(s.hh_deposit), "household_deposit")
    f_deposit = vector_or_zeros(firm_deposit, length(s.firm_deposit), "firm_deposit")
    inventory = vector_or_zeros(firm_inventory_value, length(s.firm_inventory_value),
                                "firm_inventory_value")
    reserves = vector_or_zeros(bank_reserves, n_banks(l), "bank_reserves")
    bonds = vector_or_zeros(bank_bonds, n_banks(l), "bank_bonds")
    advances = vector_or_zeros(bank_advances, n_banks(l), "bank_advances")
    isfinite(government_account) || throw(ValueError("government_account ต้องเป็นจำนวนจำกัด"))
    plug = npsum(reserves) + Float64(government_account) - npsum(advances)
    if central_bank_bonds === nothing
        plug < 0 && throw(ValueError("ตั้ง NW_cb = 0 ไม่ได้: พันธบัตรที่ CB ถือต้องเป็นลบ ($plug)"))
        central_bank_bonds = plug
    elseif !isfinite(central_bank_bonds) || central_bank_bonds < 0
        throw(ValueError("central_bank_bonds ต้องเป็นจำนวนจำกัดที่ไม่ติดลบ"))
    end
    s.hh_deposit .= hh_deposit
    s.firm_deposit .= f_deposit
    s.firm_inventory_value .= inventory
    s.bank_reserves .= reserves
    s.bank_bonds .= bonds
    s.bank_advances .= advances
    s.bank_deposits_liab .= bincount(l.hh_bank, hh_deposit, n_banks(l)) .+
                            bincount(l.firm_bank, f_deposit, n_banks(l))
    s.cb_reserves_liab[1] = npsum(reserves)
    s.gov_account[1] = government_account
    s.cb_gov_account_liab[1] = government_account
    s.cb_advances[1] = npsum(advances)
    s.cb_bonds[1] = central_bank_bonds
    s.gov_bonds[1] = npsum(bonds) + central_bank_bonds
    begin_period!(l)
    return nothing
end

"""ย้าย HH/firm ไปฝากเงินที่ bank อื่น: deposit และ reserves ย้ายตามลูกค้า (Plan.md §4 step 11)"""
function switch_bank!(l::Ledger, sector::Int, index, new_bank)
    sector in (HOUSEHOLD, FIRM) || throw(ValueError("มีแต่ HH และ firm ที่ฝากเงินกับ bank"))
    agents, target = broadcast_1d(asindex(index), asindex(new_bank))
    validate_index(l, sector, agents)
    validate_index(l, BANK, target)
    length(unique(agents)) == length(agents) || throw(ValueError("agent ซ้ำกันใน call เดียว"))
    s = l.stocks
    deposit = sector == HOUSEHOLD ? s.hh_deposit : s.firm_deposit
    mapping = sector == HOUSEHOLD ? l.hh_bank : l.firm_bank
    old, amount = mapping[agents], deposit[agents]
    scatter_add!(s.bank_deposits_liab, old, -amount)
    scatter_add!(s.bank_reserves, old, -amount)
    scatter_add!(s.bank_deposits_liab, target, amount)
    scatter_add!(s.bank_reserves, target, amount)
    mapping[agents] = target
    return nothing
end

"""บันทึกต้นทุนการผลิตเป็นมูลค่า inventory (ค่าจ้างที่จ่ายถูก capitalize) NW ไม่เปลี่ยน"""
function add_inventory_value!(l::Ledger, firm, value)
    index, amount = broadcast_1d(asindex(firm), as_amount(value))
    validate_index(l, FIRM, index)
    scatter_add!(l.stocks.firm_inventory_value, index, amount)
    return nothing
end

"""ตัดมูลค่า inventory เป็นต้นทุนขาย (COGS) ซึ่งลด NW ของ firm (ไม่ใช่ revaluation)"""
function remove_inventory_value!(l::Ledger, firm, value)
    index, amount = broadcast_1d(asindex(firm), as_amount(value))
    validate_index(l, FIRM, index)
    require_balance(l.stocks.firm_inventory_value, index, amount, "firm inventory value")
    scatter_add!(l.stocks.firm_inventory_value, index, -amount)
    return nothing
end

# ---------- revalue: การเปลี่ยนแปลงที่ไม่มีเงินเคลื่อน ----------

"""LOAN_WRITE_OFF: L_bank −x, หนี้ผู้กู้ −x (NW_bank −x, NW ผู้กู้ +x)"""
function write_off_loans!(l::Ledger, book::LoanBook, loan_ids, amount)
    ids, x = broadcast_1d(asindex(loan_ids), as_amount(amount))
    require_active_unique(book, ids)
    require_balance(book.remaining, ids, x, "loan remaining")
    lender, borrower = book.lender[ids], book.borrower[ids]
    reduce_loans!(book, ids, x)
    scatter_add!(l.stocks.bank_loans, lender, -x)
    scatter_add!(borrower_stock(l, book), borrower, -x)
    kind = reval_index(l.contract, "LOAN_WRITE_OFF")
    add!(l.revaluations, kind, BANK, lender, -x)
    add!(l.revaluations, kind, book.borrower_sector, borrower, x)
    return nothing
end

"""ตัดหนี้สูญ (revaluation) ไม่ระบุ amount = ตัดทั้งยอดคงเหลือ"""
function write_off!(l::Ledger, book::LoanBook, loan_ids, amount=nothing)
    ids = asindex(loan_ids)
    require_active_unique(book, ids)
    x = amount === nothing ? book.remaining[ids] : amount
    return write_off_loans!(l, book, ids, x)
end

"""BAIL_IN: deposit ของผู้ถือ −x, deposit liability ของ bank −x"""
function bail_in!(l::Ledger, holder::Party, amount)
    holder.sector in (HOUSEHOLD, FIRM) ||
        throw(ValueError("BAIL_IN ใช้กับ deposit ของ HH หรือ firm เท่านั้น"))
    index, x = broadcast_1d(holder.index, as_amount(amount))
    validate_index(l, holder.sector, index)
    s = l.stocks
    deposit = holder.sector == HOUSEHOLD ? s.hh_deposit : s.firm_deposit
    require_balance(deposit, index, x, lowercase(SECTOR_NAMES[holder.sector]) * " deposit")
    bank = bank_of(l, holder.sector, index)
    scatter_add!(deposit, index, -x)
    scatter_add!(s.bank_deposits_liab, bank, -x)
    kind = reval_index(l.contract, "BAIL_IN")
    add!(l.revaluations, kind, holder.sector, index, -x)
    add!(l.revaluations, kind, BANK, bank, x)
    return nothing
end

"""INVENTORY_WRITE_OFF: มูลค่า inventory −x (other changes in volume)"""
function write_off_inventory!(l::Ledger, holder::Party, amount)
    holder.sector == FIRM || throw(ValueError("INVENTORY_WRITE_OFF ใช้กับ firm เท่านั้น"))
    index, x = broadcast_1d(holder.index, as_amount(amount))
    validate_index(l, FIRM, index)
    require_balance(l.stocks.firm_inventory_value, index, x, "firm inventory value")
    scatter_add!(l.stocks.firm_inventory_value, index, -x)
    add!(l.revaluations, reval_index(l.contract, "INVENTORY_WRITE_OFF"), FIRM, index, -x)
    return nothing
end

"""CAPITAL_WRITE_DOWN: ตัดมูลค่าทุนตามบัญชีลง x (fire sale: §5.15) batch ถูก scale เท่ากันทั้งต้นทุนและมูลค่า
revaluation ที่บันทึก = ส่วนต่างจริงของ stock ก่อน/หลัง (ไม่ใช่ x ที่ขอ) เพื่อไม่ให้มีเศษ float"""
function write_down_capital!(l::Ledger, holder::Party, amount)
    holder.sector == FIRM || throw(ValueError("CAPITAL_WRITE_DOWN ใช้กับ firm เท่านั้น"))
    index, x = broadcast_1d(holder.index, as_amount(amount))
    validate_index(l, FIRM, index)
    s = l.stocks
    total = bincount(index, x, n_firms(l))
    hit = findall(>(0.0), total)
    isempty(hit) && return nothing
    require_balance(s.firm_capital_value, hit, total[hit], "firm capital value")
    before = s.firm_capital_value[hit]
    factor = ones(n_firms(l))
    factor[hit] = clamp.(1.0 .- total[hit] ./ before, 0.0, 1.0)
    scale_values!(l.capital, factor)
    after = value_by_owner(l.capital, n_firms(l))[hit]
    s.firm_capital_value[hit] = after
    add!(l.revaluations, reval_index(l.contract, "CAPITAL_WRITE_DOWN"), FIRM, hit, after .- before)
    return nothing
end

# ---------- ตลาดหุ้นของ firm (Plan.md §5.19) ----------

"""ตั้งมูลค่าตลาดของหุ้นของ firm ครั้งแรกตอน initialization (ไม่มีเงินเคลื่อน ไม่บันทึก revaluation: เหมือน
`initialize_balance_sheet!`) HH ถือตาม `holding` (รวม 1) แล้วเรียก `begin_period!` เองไม่ได้: ผู้เรียกทำหลังตั้งทุกอย่าง"""
function initialize_equity!(l::Ledger, holding::Vector{Float64}, firm_value::Vector{Float64})
    l.equity_enabled || throw(ValueError("ledger นี้ไม่ได้เปิดตลาดหุ้น"))
    length(holding) == n_households(l) || throw(ValueError("holding ต้องมีขนาด $(n_households(l))"))
    length(firm_value) == n_firms(l) || throw(ValueError("firm_value ต้องมีขนาด $(n_firms(l))"))
    (all(isfinite, firm_value) && !any(<(0.0), firm_value)) || throw(ValueError("firm_value ต้องไม่ติดลบ"))
    isapprox(npsum(holding), 1.0; atol=1e-12) || throw(ValueError("holding ต้องรวมเป็น 1"))
    s = l.stocks
    s.firm_equity_liab .= firm_value
    s.hh_equity .= holding .* npsum(firm_value)
    return nothing
end

"""EQUITY_REVALUATION: ตั้งมูลค่าตลาดของหุ้นแต่ละ firm เป็น `firm_value` (ไม่มีเงินเคลื่อน) HH รับ/เสียส่วนต่างตาม
สัดส่วนที่ถือ `holding` (index fund ของทุก firm) หนี้สินของ firm เปลี่ยนตรงข้าม จึงรวมทุก sector เป็น 0"""
function revalue_equity!(l::Ledger, holding::Vector{Float64}, firm_value::Vector{Float64})
    l.equity_enabled || throw(ValueError("ledger นี้ไม่ได้เปิดตลาดหุ้น"))
    length(firm_value) == n_firms(l) || throw(ValueError("firm_value ต้องมีขนาด $(n_firms(l))"))
    length(holding) == n_households(l) || throw(ValueError("holding ต้องมีขนาด $(n_households(l))"))
    (all(isfinite, firm_value) && !any(<(0.0), firm_value)) || throw(ValueError("firm_value ต้องไม่ติดลบ"))
    s = l.stocks
    delta_firm = firm_value .- s.firm_equity_liab
    new_household = holding .* npsum(firm_value)
    delta_household = new_household .- s.hh_equity
    s.firm_equity_liab .= firm_value
    s.hh_equity .= new_household
    kind = reval_index(l.contract, "EQUITY_REVALUATION")
    add!(l.revaluations, kind, FIRM, collect(1:n_firms(l)), -delta_firm)
    add!(l.revaluations, kind, HOUSEHOLD, collect(1:n_households(l)), delta_household)
    return nothing
end
