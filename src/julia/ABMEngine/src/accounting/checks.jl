# SFC invariants 7 ข้อ (src/abm/accounting/checks.py, Plan.md §6.4)
#
# tolerance: |residual| ≤ max(rtol × max(1, scale), FLOAT_NOISE × system_scale) ห้ามเพิ่ม rtol หรือ FLOAT_NOISE
# เพื่อให้ test ผ่าน: ถ้า invariant พังแปลว่าเงินรั่ว (golden rule ข้อ 3) label (ชื่อ agent) สร้างเมื่อพังเท่านั้น
# (Python สร้าง string ทุก agent ทุก period ซึ่งเป็นประมาณ 30% ของเวลา run: Plan.md §1.5)
# label ใช้เลข agent แบบ 0-based เหมือน Python เพื่อให้ข้อความเทียบกันได้

const DEFAULT_RTOL = 1e-9
const FLOAT_NOISE = 1000.0 * eps(Float64)
const MAX_REPORTED = 20

struct Violation
    invariant::String
    where_::String
    residual::Float64
    scale::Float64
end

Base.show(io::IO, v::Violation) = print(io, "[", v.invariant, "] ", v.where_, ": residual ",
                                        v.residual, " (scale ", v.scale, ")")

struct SFCViolationError <: Exception
    violations::Vector{Violation}
end

function Base.showerror(io::IO, e::SFCViolationError)
    println(io, "SFC invariant พัง ", length(e.violations), " รายการ:")
    for v in first(e.violations, MAX_REPORTED)
        println(io, "  ", v)
    end
    length(e.violations) > MAX_REPORTED && println(io, "  ... และอีก ", length(e.violations) - MAX_REPORTED, " รายการ")
end

"""ขนาดงบดุลทั้งระบบ = ผลรวมค่าสัมบูรณ์ของ stock ที่ finite ทุกตัว (ฐานของพื้นเศษ float)"""
function system_scale(l::Ledger)
    total = 0.0
    for f in STOCK_FIELDS
        arr = getfield(l.stocks, f)
        all(isfinite, arr) && (total += npsum(abs.(arr)))
    end
    return total
end

agent_label(prefix::AbstractString, i::Int) = "$prefix $(i - 1)"
sector_label(sector::Int, i::Int, n::Int) = n == 1 ? SECTOR_LABELS[sector] : agent_label(SECTOR_LABELS[sector], i)

"""รายการที่ |residual| > max(rtol × max(1, scale), floor) (NaN ถือว่าไม่ผ่าน) label เรียกเมื่อพังเท่านั้น"""
function flag(invariant::AbstractString, label::Function, residual::AbstractVector{Float64},
              scale, rtol::Float64, floor::Float64=0.0)
    out = Violation[]
    for i in eachindex(residual)
        sc = scale isa Real ? Float64(scale) : scale[i]
        ok = abs(residual[i]) <= npmax(rtol * npmax(1.0, sc), floor)
        ok || push!(out, Violation(invariant, label(i), residual[i], sc))
    end
    return out
end

flag(invariant, label, residual::Real, scale, rtol, floor=0.0) =
    flag(invariant, label, Float64[residual], scale, rtol, floor)

total_label(_) = "total"

# ---- 1. Instrument balance ----

function check_instrument_balance(l::Ledger, rtol::Float64=DEFAULT_RTOL)
    floor = FLOAT_NOISE * system_scale(l)
    s, nb = l.stocks, n_banks(l)
    held = bincount(l.hh_bank, s.hh_deposit, nb) .+ bincount(l.firm_bank, s.firm_deposit, nb)
    gross = bincount(l.hh_bank, abs.(s.hh_deposit), nb) .+ bincount(l.firm_bank, abs.(s.firm_deposit), nb)
    v = flag("instrument_balance:deposits", i -> agent_label("bank", i), s.bank_deposits_liab .- held,
             gross .+ abs.(s.bank_deposits_liab), rtol, floor)
    totals = (
        ("reserves (Σ bank = CB liability)", npsum(s.bank_reserves), s.cb_reserves_liab[1]),
        ("government account (gov = CB liability)", s.gov_account[1], s.cb_gov_account_liab[1]),
        ("RoW account at CB (RoW = CB liability)", s.row_account[1], s.cb_row_account_liab[1]),
        ("advances (Σ bank = CB asset)", npsum(s.bank_advances), s.cb_advances[1]),
        ("government bonds (bank + CB = gov liability)", npsum(s.bank_bonds) + s.cb_bonds[1], s.gov_bonds[1]),
        ("loans (Σ bank = Σ firm + Σ household)", npsum(s.bank_loans), npsum(s.firm_loans) + npsum(s.hh_loans)),
        ("equity (Σ household = Σ firm liability)", npsum(s.hh_equity), npsum(s.firm_equity_liab)),
    )
    for (name, asset, liability) in totals
        append!(v, flag("instrument_balance:$name", total_label, asset - liability,
                        abs(asset) + abs(liability), rtol, floor))
    end
    return v
end

# ---- 2. Book consistency ----

"""ตรวจรายแถวของสมุดเงินกู้ 3 ข้อ (remaining ไม่เกิน principal, remaining ไม่ติดลบ, flag active ตรงกับ remaining > 0)
ในรอบเดียว: เงื่อนไข ค่า residual/scale และลำดับของ violation เท่ากับเรียก `flag` ทีละข้อบน array ที่คำนวณทั้งสมุด
(ข้อ 1 ทุกแถว แล้วข้อ 2 แล้วข้อ 3) แต่ไม่สร้าง array ชั่วคราวยาวเท่าสมุดเงินกู้ (ครัวเรือน ~100,000 แถว เช็คทุกไตรมาส)"""
function check_loan_rows(lb::LoanBook, rtol::Float64, floor::Float64)
    over, negative, flagged = Violation[], Violation[], Violation[]
    tol_flag = npmax(rtol * npmax(1.0, 1.0), floor)  # ข้อ 3 มี scale = 1.0 ทุกแถว
    @inbounds for i in eachindex(lb.remaining)
        left, principal = lb.remaining[i], lb.principal[i]
        tol = npmax(rtol * npmax(1.0, principal), floor)
        above = npmax(left - principal, 0.0)
        abs(above) <= tol ||
            push!(over, Violation("book_consistency:remaining above principal", agent_label("loan", i), above, principal))
        below = npmin(left, 0.0)
        abs(below) <= tol ||
            push!(negative, Violation("book_consistency:negative remaining", agent_label("loan", i), below, principal))
        mismatch = Float64(lb.active[i] != (left > 0.0))
        abs(mismatch) <= tol_flag ||
            push!(flagged, Violation("book_consistency:active flag differs from remaining > 0",
                                     agent_label("loan", i), mismatch, 1.0))
    end
    return vcat(over, negative, flagged)
end

function check_book_consistency(l::Ledger, rtol::Float64=DEFAULT_RTOL)
    floor = FLOAT_NOISE * system_scale(l)
    s, book, hh_book = l.stocks, l.loans, l.household_loans
    by_lender = remaining_by_lender(book, n_banks(l)) .+ remaining_by_lender(hh_book, n_banks(l))
    by_borrower = remaining_by_borrower(book, n_firms(l))
    by_household = remaining_by_borrower(hh_book, n_households(l))
    v = flag("book_consistency:loans by lender", i -> agent_label("bank", i), s.bank_loans .- by_lender,
             abs.(s.bank_loans) .+ by_lender, rtol, floor)
    append!(v, flag("book_consistency:loans by borrower", i -> agent_label("firm", i),
                    s.firm_loans .- by_borrower, abs.(s.firm_loans) .+ by_borrower, rtol, floor))
    append!(v, flag("book_consistency:loans by household borrower", i -> agent_label("household", i),
                    s.hh_loans .- by_household, abs.(s.hh_loans) .+ by_household, rtol, floor))
    cap = l.capital
    by_owner = value_by_owner(cap, n_firms(l))
    append!(v, flag("book_consistency:capital value by owner", i -> agent_label("firm", i),
                    s.firm_capital_value .- by_owner, abs.(s.firm_capital_value) .+ by_owner, rtol, floor))
    append!(v, flag("book_consistency:capital value above cost", i -> agent_label("batch", i),
                    npmax.(cap.value .- cap.cost, 0.0) .- npmin.(cap.value, 0.0), cap.cost, rtol, floor))
    for lb in (book, hh_book)
        append!(v, check_loan_rows(lb, rtol, floor))
    end
    return v
end

# ---- 3. Net worth ----

function check_net_worth(l::Ledger, rtol::Float64=DEFAULT_RTOL; require_cb_net_worth_zero::Bool=true)
    floor = FLOAT_NOISE * system_scale(l)
    s = l.stocks
    worth, nfa = net_worth(s), net_financial_assets(s)
    real = npsum(s.firm_inventory_value) + npsum(s.firm_capital_value)
    total_worth = 0.0
    for w in worth
        total_worth += npsum(w)
    end
    scale = 0.0
    for a in nfa
        scale += npsum(abs.(a))
    end
    scale += abs(real)
    v = flag("net_worth:Σ NW = real assets", total_label, total_worth - real, scale, rtol, floor)
    if require_cb_net_worth_zero
        cb = worth[CENTRAL_BANK][1]
        cb_scale = abs(s.cb_bonds[1]) + abs(s.cb_advances[1]) + abs(s.cb_reserves_liab[1]) +
                   abs(s.cb_gov_account_liab[1]) + abs(s.cb_row_account_liab[1])
        append!(v, flag("net_worth:NW_cb = 0", _ -> "central bank", cb, cb_scale, rtol, floor))
    end
    return v
end

# ---- 4. TFM ----

rowsum(m::AbstractMatrix{Float64}) = [npsum(@view m[k, :]) for k in 1:size(m, 1)]

function colsum(m::AbstractMatrix{Float64}, rows=1:size(m, 1))
    out = zeros(size(m, 2))
    first_row = true
    for k in rows
        if first_row
            out .= @view m[k, :]
            first_row = false
        else
            out .+= @view m[k, :]
        end
    end
    return out
end

function check_transaction_flow_matrix(l::Ledger, rtol::Float64=DEFAULT_RTOL)
    floor = FLOAT_NOISE * system_scale(l)
    c = l.contract
    now, before = net_financial_assets(l.stocks), net_financial_assets(l.snapshot)
    fin_rows = findall(c.reval_financial)
    nflow = length(c.flow_names)

    by_sector = hcat((rowsum(m) for m in l.flows.data)...)       # (kind × sector)
    gross = zeros(nflow)
    for m in l.flows.data
        gross = gross .+ rowsum(abs.(m))
    end
    v = flag("tfm:row sum", i -> c.flow_labels[i], [npsum(@view by_sector[k, :]) for k in 1:nflow],
             gross, rtol, floor)

    reval_by_sector = hcat((rowsum(m) for m in l.revaluations.data)...)
    reval_gross = zeros(length(c.reval_names))
    for m in l.revaluations.data
        reval_gross = reval_gross .+ rowsum(abs.(m))
    end
    append!(v, flag("tfm:financial revaluation sum", i -> c.reval_names[fin_rows[i]],
                    [npsum(@view reval_by_sector[k, :]) for k in fin_rows], reval_gross[fin_rows], rtol, floor))

    for sector in 1:N_SECTORS
        flows = l.flows.data[sector]
        reval = l.revaluations.data[sector]
        delta = now[sector] .- before[sector]
        residual = delta .- colsum(flows) .- colsum(reval, fin_rows)
        scale = abs.(delta) .+ colsum(abs.(flows)) .+ colsum(abs.(reval), fin_rows)
        n = length(delta)
        append!(v, flag("tfm:column ΔNFA = Σ flow + reval ($(SECTOR_LABELS[sector]))",
                        i -> sector_label(sector, i, n), residual, scale, rtol, floor))
    end
    return v
end

# ---- 5. Profit consistency ----

function check_profit_consistency(l::Ledger, operating_profit::AbstractDict{Int,<:AbstractVector{Float64}},
                                  rtol::Float64=DEFAULT_RTOL)
    floor = FLOAT_NOISE * system_scale(l)
    c = l.contract
    now, before = net_worth(l.stocks), net_worth(l.snapshot)
    fin_rows = findall(c.reval_financial)
    real_rows = findall(.!c.reval_financial)
    tax_i, div_i = flow_index(c, "PROFIT_TAX"), flow_index(c, "DIVIDENDS")
    entry_i, bailout_i = flow_index(c, "CAPITAL_TRANSFER_ENTRY"), flow_index(c, "CAPITAL_TRANSFER_BAILOUT")
    v = Violation[]
    for sector in (FIRM, BANK)
        haskey(operating_profit, sector) || continue
        profit = operating_profit[sector]
        flows, reval = l.flows.data[sector], l.revaluations.data[sector]
        length(profit) == length(now[sector]) ||
            throw(ValueError("operating_profit ของ $(SECTOR_NAMES[sector]) ต้องมีขนาด $(length(now[sector]))"))
        tax = -flows[tax_i, :]
        dividends = -flows[div_i, :]
        capital_transfer = flows[entry_i, :] .+ flows[bailout_i, :]
        explained = profit .- tax .- dividends .+ capital_transfer .+ colsum(reval, fin_rows) .+
                    colsum(reval, real_rows)
        delta = now[sector] .- before[sector]
        scale = abs.(delta) .+ abs.(profit) .+ abs.(tax) .+ abs.(dividends)
        scale = scale .+ abs.(capital_transfer) .+ colsum(abs.(reval))
        n = length(delta)
        append!(v, flag("profit_consistency ($(SECTOR_LABELS[sector]))",
                        i -> sector_label(sector, i, n), delta .- explained, scale, rtol, floor))
    end
    return v
end

# ---- 6. Non-negativity ----

function check_non_negativity(l::Ledger, rtol::Float64=DEFAULT_RTOL; after_liquidity::Bool=false)
    floor = FLOAT_NOISE * system_scale(l)
    s = l.stocks
    items = [("household deposit", s.hh_deposit), ("firm deposit", s.firm_deposit),
             ("firm loans", s.firm_loans), ("household loans", s.hh_loans),
             ("firm inventory value", s.firm_inventory_value), ("firm capital value", s.firm_capital_value),
             ("bank advances", s.bank_advances), ("bank bonds", s.bank_bonds), ("bank loans", s.bank_loans),
             ("household equity", s.hh_equity), ("firm equity liability", s.firm_equity_liab)]
    after_liquidity && push!(items, ("bank reserves", s.bank_reserves))
    v = Violation[]
    for (name, values) in items
        append!(v, flag("non_negativity:$name", i -> agent_label(name, i), npmin.(values, 0.0), 0.0, rtol, floor))
    end
    return v
end

# ---- 7. Finite ----

function check_finite(l::Ledger)
    v = Violation[]
    for f in STOCK_FIELDS
        bad = count(!isfinite, getfield(l.stocks, f))
        bad > 0 && push!(v, Violation("finite:stocks.$f", "$bad ค่า", NaN, 0.0))
    end
    for sector in 1:N_SECTORS
        for (name, acc) in (("flows", l.flows), ("revaluations", l.revaluations))
            bad = count(!isfinite, acc.data[sector])
            bad > 0 && push!(v, Violation("finite:$name.$(SECTOR_NAMES[sector])", "$bad ค่า", NaN, 0.0))
        end
    end
    return v
end

# ---- รวม ----

"""ตรวจ invariant ทั้ง 7 ข้อแล้วคืนรายการที่ไม่ผ่าน (ว่าง = ผ่านทั้งหมด) ข้อ 5 ตรวจเมื่อระบุ `operating_profit`"""
function find_violations(l::Ledger; rtol::Float64=DEFAULT_RTOL, operating_profit=nothing,
                         require_cb_net_worth_zero::Bool=true, after_liquidity::Bool=false)
    v = check_finite(l)
    append!(v, check_instrument_balance(l, rtol))
    append!(v, check_book_consistency(l, rtol))
    append!(v, check_net_worth(l, rtol; require_cb_net_worth_zero))
    append!(v, check_transaction_flow_matrix(l, rtol))
    operating_profit === nothing || append!(v, check_profit_consistency(l, operating_profit, rtol))
    append!(v, check_non_negativity(l, rtol; after_liquidity))
    return v
end

"""ตรวจ invariant ทั้งหมด throw `SFCViolationError` ถ้ามีข้อใดไม่ผ่าน"""
function check_all(l::Ledger; kwargs...)
    v = find_violations(l; kwargs...)
    isempty(v) || throw(SFCViolationError(v))
    return nothing
end
