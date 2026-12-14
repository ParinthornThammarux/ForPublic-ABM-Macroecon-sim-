# test ของทางลัด (fast path) ที่เพิ่มเมื่อ 2026-12-10 เพื่อให้สมุดเงินกู้ครัวเรือน (~100,000 แถว) ไม่ช้าเกินไป:
# ผลต้องเท่าโค้ดเดิม **ทุกบิต** ทั้งกรณีปกติและกรณีผิดปกติ (id ซ้ำ, ยอดไม่พอ, ข้อมูลเสียหาย) โค้ดเดิมคัดลอกมาเป็น
# reference ในไฟล์นี้ (ห้ามแก้ reference ให้ตรงกับโค้ดใหม่: ถ้า test ล้ม ต้องหาว่าทางลัดต่างจากเดิมตรงไหน)
# ภาพรวมที่ตรวจด้วย digest ของ state ทั้งโมเดลหลัง 600 ไตรมาสอยู่ใน docs/features/household_credit.md

using Test
using Random
using ABMEngine
using ABMEngine: LoanBook, HOUSEHOLD, bincount, npmax, npmin, FINAL_INSTALLMENT_RTOL, BALANCE_RTOL,
    service_schedule, service_due_by_borrower, remaining_by_lender, remaining_by_borrower, require_balance,
    require_active_unique, reduce_loans!, broadcast_1d, check_loan_rows, flag, agent_label, Violation,
    scale_by_borrower, ValueError, IndexError, InsufficientFundsError, households, banks, transfer!, Ledger,
    initialize_balance_sheet!, load_contract, flow_index

# ---------- reference: โค้ดเดิมก่อนทางลัด ----------

bits(x::AbstractVector{Float64}) = reinterpret(UInt64, x)
same(a::AbstractVector{Float64}, b::AbstractVector{Float64}) = length(a) == length(b) && bits(a) == bits(b)

function old_scheduled_principal(b::LoanBook, ids)
    installment = b.principal[ids] ./ b.term[ids]
    remaining = b.remaining[ids]
    final = remaining .<= installment .* (1.0 + FINAL_INSTALLMENT_RTOL)
    return ifelse.(final, remaining, installment)
end
old_interest_due(b::LoanBook, ids) = b.rate[ids] .* b.remaining[ids]

function old_require_balance(balance, index, amount, label)
    isempty(index) && return
    total = bincount(index, amount, length(balance))
    touched = falses(length(balance))
    @inbounds for i in index
        touched[i] = true
    end
    worst = 0
    worst_gap = -Inf
    @inbounds for a in 1:length(balance)
        touched[a] || continue
        available = balance[a]
        shortfall = total[a] - available
        limit = BALANCE_RTOL * npmax(1.0, abs(available))
        if shortfall > limit && shortfall - limit > worst_gap
            worst, worst_gap = a, shortfall - limit
        end
    end
    worst > 0 && throw(InsufficientFundsError(
        "$label $(worst - 1): ต้องการ $(total[worst]) แต่มี $(balance[worst])"))
    return nothing
end

function old_require_active_unique(b::LoanBook, ids)
    isempty(ids) && return
    lo, hi = extrema(ids)
    (lo < 1 || hi > length(b.active)) &&
        throw(IndexError("loan id ต้องอยู่ในช่วง 1..$(length(b.active))"))
    seen = falses(length(b.active))
    @inbounds for i in ids
        seen[i] && throw(ValueError("loan id ซ้ำกันใน call เดียว (ผลลัพธ์จะกำกวม)"))
        seen[i] = true
    end
    all(@view b.active[ids]) || throw(ValueError("เงินกู้บางรายการชำระครบหรือถูกตัดหนี้ไปแล้ว"))
    return nothing
end

function old_reduce_loans!(b::LoanBook, ids, amount)
    remaining = npmax.(b.remaining[ids] .- amount, 0.0)
    b.remaining[ids] = remaining
    b.active[ids] = remaining .> 0.0
    return nothing
end

function old_loan_row_violations(lb::LoanBook, rtol, floor)
    label = i -> agent_label("loan", i)
    v = Violation[]
    append!(v, flag("book_consistency:remaining above principal", label,
                    npmax.(lb.remaining .- lb.principal, 0.0), lb.principal, rtol, floor))
    append!(v, flag("book_consistency:negative remaining", label,
                    npmin.(lb.remaining, 0.0), lb.principal, rtol, floor))
    append!(v, flag("book_consistency:active flag differs from remaining > 0", label,
                    Float64.(lb.active .!= (lb.remaining .> 0.0)), 1.0, rtol, floor))
    return v
end

# ---------- สมุดเงินกู้สุ่ม (เครื่องสุ่มของ test เอง: ไม่ใช่ RNG ของโมเดล) ----------

"""สมุดสุ่ม n แถว: มีแถวที่ชำระใกล้ครบ (งวดสุดท้าย), แถวที่ปิดแล้ว (remaining = 0, active = false) และอัตราดอกเบี้ยต่างกัน"""
function random_book(rng, n; n_borrowers=40, n_banks=5)
    b = LoanBook(HOUSEHOLD)
    for _ in 1:n
        principal = 0.5 + 20rand(rng)
        term = rand(rng, 1:40)
        installment = principal / term
        kind = rand(rng)
        remaining = kind < 0.15 ? installment * (1.0 + 0.5e-9 * (rand(rng) - 0.5)) :   # งวดสุดท้าย (ชิดเกณฑ์)
                    kind < 0.25 ? 0.0 : principal * rand(rng)
        push!(b.borrower, rand(rng, 1:n_borrowers)); push!(b.lender, rand(rng, 1:n_banks))
        push!(b.principal, principal); push!(b.rate, 0.03rand(rng)); push!(b.term, term)
        push!(b.remaining, remaining); push!(b.active, remaining > 0.0)
    end
    return b
end

@testset "ตารางชำระ loop เดียว = scheduled_principal + interest_due + bincount เดิมทุกบิต" begin
    for seed in 1:5
        rng = MersenneTwister(seed)
        b = random_book(rng, 800)
        ids = findall(b.active)
        s = service_schedule(b, 40)
        @test s.ids == ids
        @test s.borrower == b.borrower[ids] && s.lender == b.lender[ids]
        @test same(s.principal_due, old_scheduled_principal(b, ids))
        @test same(s.interest_due, old_interest_due(b, ids))
        @test same(s.principal_by_borrower, bincount(b.borrower[ids], old_scheduled_principal(b, ids), 40))
        @test same(s.interest_by_borrower, bincount(b.borrower[ids], old_interest_due(b, ids), 40))
        by_p, by_i = service_due_by_borrower(b, 40)
        @test same(by_p, s.principal_by_borrower) && same(by_i, s.interest_by_borrower)
        @test same(remaining_by_lender(b, 5), bincount(b.lender[ids], b.remaining[ids], 5))
        @test same(remaining_by_borrower(b, 40), bincount(b.borrower[ids], b.remaining[ids], 40))
    end
    empty_book = LoanBook(HOUSEHOLD)
    s = service_schedule(empty_book, 3)
    @test isempty(s.ids) && all(iszero, s.principal_by_borrower) && all(iszero, remaining_by_lender(empty_book, 2))
end

@testset "ยอดรายแถว × อัตราส่วนของผู้กู้ = x .* share[index] ทุกบิต" begin
    rng = MersenneTwister(7)
    x = 10rand(rng, 500); share = rand(rng, 30); index = rand(rng, 1:30, 500)
    @test same(scale_by_borrower(x, share, index), x .* share[index])
end

@testset "require_balance: id เรียงเข้มงวดและไม่เรียง ให้ผลและข้อความ error เท่าทางเดิม" begin
    function outcome(f)
        try
            f(); return nothing
        catch err
            return (typeof(err), err.msg)
        end
    end
    rng = MersenneTwister(11)
    for trial in 1:300
        n = rand(rng, 1:60)
        balance = 3 .+ 5rand(rng, n)
        kind = trial % 3
        index = kind == 0 ? sort!(unique(rand(rng, 1:n, rand(rng, 1:n)))) :          # เรียงเข้มงวด (ทางลัด)
                kind == 1 ? shuffle(rng, unique(rand(rng, 1:n, rand(rng, 1:n)))) :   # ไม่ซ้ำ แต่ไม่เรียง
                            rand(rng, 1:n, rand(rng, 1:2n))                            # อาจซ้ำ
        amount = [rand(rng) < 0.03 ? 12rand(rng) : 2rand(rng) for _ in index]         # บางตัวเกินยอดคงเหลือ (ราว 1 ใน 3 ของ trial)
        @test outcome(() -> require_balance(balance, index, amount, "test")) ==
              outcome(() -> old_require_balance(balance, index, amount, "test"))
    end
    # เสมอกันที่ขนาดของส่วนที่ขาด: รายงาน agent ที่ index ต่ำสุด เหมือนเดิม
    tied = outcome(() -> require_balance([1.0, 1.0, 1.0], [1, 2, 3], [5.0, 5.0, 5.0], "tie"))
    @test tied == outcome(() -> old_require_balance([1.0, 1.0, 1.0], [1, 2, 3], [5.0, 5.0, 5.0], "tie"))
    @test tied[2] == "tie 0: ต้องการ 5.0 แต่มี 1.0"
end

@testset "require_active_unique: id ซ้ำ ไม่ active หรือนอกช่วง ได้ error ชนิดและข้อความเดิม" begin
    function outcome(f)
        try
            f(); return nothing
        catch err
            return (typeof(err), err.msg)
        end
    end
    rng = MersenneTwister(21)
    b = random_book(rng, 120)
    n = length(b.active)
    cases = Vector{Int}[
        findall(b.active),                           # ปกติ เรียงเข้มงวด
        findall(.!b.active)[1:3],                    # เรียงเข้มงวด แต่ไม่ active
        reverse(findall(b.active))[1:10],            # ไม่เรียง ไม่ซ้ำ
        [findall(b.active)[1], findall(b.active)[1]],# ซ้ำ
        [3, 3, 5], [1, n + 1], [0, 2], Int[],
        [findall(b.active)[2], findall(b.active)[1]],# ไม่เรียง
    ]
    for ids in cases
        @test outcome(() -> require_active_unique(b, ids)) == outcome(() -> old_require_active_unique(b, ids))
    end
end

@testset "reduce_loans! ในที่เดิม = คำนวณทั้งชุดแล้วเขียน (ตัดพื้นที่ 0 และปิดรายการที่หมด)" begin
    for seed in 1:5
        rng = MersenneTwister(100 + seed)
        a, c = random_book(rng, 400), nothing
        c = LoanBook(HOUSEHOLD, copy(a.borrower), copy(a.lender), copy(a.principal), copy(a.rate), copy(a.term),
                     copy(a.remaining), copy(a.active))
        ids = findall(a.active)
        amount = [rand(rng) < 0.3 ? 30rand(rng) : a.remaining[i] * rand(rng) for i in ids]  # บางแถวจ่ายเกิน → ติดพื้น 0
        reduce_loans!(a, ids, amount)
        old_reduce_loans!(c, ids, amount)
        @test same(a.remaining, c.remaining) && a.active == c.active
    end
end

@testset "broadcast_1d: ขยายขนาด 1, ขนาดไม่ตรง = ValueError, view เป็น Vector, ไม่แก้ array ของผู้เรียก" begin
    a, b = broadcast_1d([7], [1.0, 2.0, 3.0])
    @test a == [7, 7, 7] && b == [1.0, 2.0, 3.0]
    @test_throws ValueError broadcast_1d([1, 2], [1.0, 2.0, 3.0])
    v = collect(1:6)
    (w,) = broadcast_1d(view(v, 2:4))
    @test w == [2, 3, 4] && w isa Vector{Int}
    # transfer! ไม่แก้ array ที่ส่งเข้ามา (broadcast_1d ไม่ copy แล้ว จึงต้องอ่านอย่างเดียว)
    contract = load_contract(joinpath(@__DIR__, "fixtures", "contract.txt"))
    l = Ledger(contract; household_bank=[1, 2, 1, 2, 1, 2], firm_bank=[1, 2, 1], n_banks=2)
    initialize_balance_sheet!(l; household_deposit=100.0, firm_deposit=200.0, firm_inventory_value=100.0,
                              bank_reserves=200.0, bank_bonds=150.0, bank_advances=10.0, government_account=-100.0)
    payer, payee, amount = [1, 3, 5], [2, 1, 2], [1.5, 2.5, 3.5]
    payer0, payee0, amount0 = copy(payer), copy(payee), copy(amount)
    transfer!(l, flow_index(contract, "CONSUMPTION"), households(payer), ABMEngine.firms(payee), amount)
    @test payer == payer0 && payee == payee0 && amount == amount0
end

@testset "check_loan_rows: แถวเสียหาย 3 แบบได้ violation ชุดเดียวกับ flag เดิม ตามลำดับเดิม" begin
    rng = MersenneTwister(31)
    b = random_book(rng, 300)
    for rtol in (1e-9, 1e-3), floor in (0.0, 1e-6)
        lb = LoanBook(HOUSEHOLD, copy(b.borrower), copy(b.lender), copy(b.principal), copy(b.rate), copy(b.term),
                      copy(b.remaining), copy(b.active))
        @test isempty(check_loan_rows(lb, rtol, floor))                       # สมุดปกติผ่านทุกข้อ
        lb.remaining[5] = lb.principal[5] * 1.5                               # remaining เกิน principal
        lb.remaining[9] = -0.25                                               # ติดลบ (และ flag active ไม่ตรง)
        lb.active[14] = !lb.active[14]                                        # flag ไม่ตรงกับ remaining > 0
        lb.remaining[20] = NaN                                                # NaN ต้องถูกจับเหมือนเดิม
        lb.remaining[30] = lb.principal[30] * (1.0 + 5e-10)                   # เกินเล็กน้อยในเกณฑ์ ต้องไม่ถูกจับ
        new = check_loan_rows(lb, rtol, floor)
        ref = old_loan_row_violations(lb, rtol, floor)
        @test !isempty(new)
        @test length(new) == length(ref)
        @test all(isequal((x.invariant, x.where_, x.residual, x.scale), (y.invariant, y.where_, y.residual, y.scale))
                  for (x, y) in zip(new, ref))
    end
end
