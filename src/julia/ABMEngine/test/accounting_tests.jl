# test ของ accounting ใน Julia (Plan.md §6.4; M7 แทน tests/test_accounting.py, test_instruments.py,
# test_sfc_invariants.py ของ Python core ที่ถูกลบ) ตรวจพฤติกรรมเชิงเศรษฐศาสตร์ของ ledger ด้วย API ของ Julia โดยตรง
# ส่วนความตรงทุกบิตกับ Python เดิมอยู่ใน `ledger_parity.jl` (fixture ที่สร้างก่อนลบ core)

using ABMEngine
using ABMEngine: Ledger, Party, transfer!, transfer_pooled!, originate!, repay!, write_off!, issue_bonds!,
    redeem_bonds!, grant_advance!, repay_advance!, acquire!, depreciate!, load_initial!, begin_period!,
    initialize_balance_sheet!, switch_bank!, add_inventory_value!, remove_inventory_value!, bail_in!,
    write_off_inventory!, write_down_capital!, find_violations, check_all, SFCViolationError, flow_index,
    load_contract, net_worth, HOUSEHOLD, FIRM, BANK, GOVERNMENT, CENTRAL_BANK, ValueError, IndexError,
    InsufficientFundsError, households, firms, banks, government, central_bank, state_digest

const CONTRACT = load_contract(joinpath(@__DIR__, "fixtures", "contract.txt"))
flow(name) = flow_index(CONTRACT, name)

"""ledger เล็กที่ balance สอดคล้องกันทุกข้อ (NW_cb = 0) และมีเงินกู้เริ่มต้น 3 รายการ
HH 1,3,5 และ firm 1,3 ฝากที่ bank 1; HH 2,4,6 และ firm 2 ฝากที่ bank 2"""
function make_ledger()
    l = Ledger(CONTRACT; household_bank=[1, 2, 1, 2, 1, 2], firm_bank=[1, 2, 1], n_banks=2)
    initialize_balance_sheet!(l; household_deposit=100.0, firm_deposit=200.0, firm_inventory_value=100.0,
                              bank_reserves=200.0, bank_bonds=150.0, bank_advances=10.0,
                              government_account=-100.0)
    load_initial!(l, l.loans, [1, 2, 3], [1, 2, 1], 300.0, 0.01, 8)
    return l
end

function rejects(f, ::Type{E}, l::Ledger) where {E<:Exception}
    before = state_digest(l)
    threw = try f(); false catch err; err isa E end
    return threw && state_digest(l) == before   # error แล้ว state ต้องไม่เปลี่ยน (atomic)
end

nw(l, sector) = net_worth(l.stocks)[sector]
reserves(l) = copy(l.stocks.bank_reserves)

@testset "ledger เริ่มต้นสอดคล้องกันและ NW ของ CB = 0" begin
    l = make_ledger()
    check_all(l)
    @test nw(l, CENTRAL_BANK)[1] == 0.0
    @test isempty(find_violations(l))
end

@testset "การจ่ายเงินตามลำดับชั้นของ settlement" begin
    @testset "ข้าม bank ใช้ reserves; bank เดียวกันไม่ขยับ reserves" begin
        l = make_ledger()
        r0 = reserves(l)
        transfer!(l, flow("CONSUMPTION"), households(1), firms(2), 30.0)   # HH1 (bank1) → firm2 (bank2)
        @test l.stocks.hh_deposit[1] == 70.0 && l.stocks.firm_deposit[2] == 230.0
        @test reserves(l) == r0 .+ [-30.0, 30.0]
        r1 = reserves(l)
        transfer!(l, flow("CONSUMPTION"), households(1), firms(1), 10.0)   # bank เดียวกัน
        @test reserves(l) == r1
        check_all(l)
    end
    @testset "ผลประโยชน์ว่างงานเพิ่ม deposit ของผู้รับและ reserves ของ bank ผู้รับ; ภาษีเป็นขาตรงข้าม" begin
        l = make_ledger()
        transfer!(l, flow("UNEMPLOYMENT_BENEFITS"), government(), households(2), 5.0)
        @test l.stocks.gov_account[1] == -105.0 && l.stocks.hh_deposit[2] == 105.0
        @test l.stocks.bank_reserves[2] == 205.0 && l.stocks.cb_gov_account_liab[1] == -105.0
        transfer!(l, flow("INCOME_TAX"), households(2), government(), 5.0)
        @test l.stocks.gov_account[1] == -100.0 && l.stocks.hh_deposit[2] == 100.0
        check_all(l)
    end
    @testset "ดอกเบี้ยเงินกู้เพิ่ม NW ของ bank ผู้ให้กู้ ดอกเบี้ยเงินฝากลด NW ของ bank" begin
        l = make_ledger()
        nw_bank = nw(l, BANK)
        transfer!(l, flow("LOAN_INTEREST"), firms(1), banks(1), 4.0)
        @test nw(l, BANK)[1] ≈ nw_bank[1] + 4.0 && nw(l, BANK)[2] == nw_bank[2]
        transfer!(l, flow("DEPOSIT_INTEREST"), banks(2), households(2), 3.0)
        @test nw(l, BANK)[2] ≈ nw_bank[2] - 3.0 && l.stocks.hh_deposit[2] == 103.0
        check_all(l)
    end
    @testset "CB จ่ายดอกเบี้ย reserves โดยสร้าง reserves และโอนกำไรทั้งหมดจน NW_cb กลับเป็น 0" begin
        l = make_ledger()
        transfer!(l, flow("RESERVE_INTEREST"), central_bank(), banks(1), 2.0)
        @test l.stocks.bank_reserves[1] == 202.0 && l.stocks.cb_reserves_liab[1] == 402.0
        @test nw(l, CENTRAL_BANK)[1] == -2.0
        transfer!(l, flow("ADVANCE_INTEREST"), banks(1), central_bank(), 2.0)   # bank จ่ายดอกเบี้ย advances
        @test nw(l, CENTRAL_BANK)[1] == 0.0
        transfer!(l, flow("CB_PROFIT_TRANSFER"), central_bank(), government(), 0.0)
        check_all(l)
    end
    @testset "ทุนของ firm ใหม่เป็นการจ่ายจากครัวเรือน" begin
        l = make_ledger()
        transfer!(l, flow("CAPITAL_TRANSFER_ENTRY"), households(3), firms(2), 12.0)
        @test l.stocks.hh_deposit[3] == 88.0 && l.stocks.firm_deposit[2] == 212.0
        check_all(l)
    end
end

@testset "bail-out ขยับเงิน แต่ write-off และ bail-in ไม่ขยับ" begin
    l = make_ledger()
    r0 = reserves(l)
    transfer!(l, flow("CAPITAL_TRANSFER_BAILOUT"), government(), banks(1), 25.0)
    @test reserves(l)[1] == r0[1] + 25.0 && l.stocks.gov_account[1] == -125.0
    check_all(l)

    l = make_ledger()
    nw_bank, nw_firm, r0 = nw(l, BANK), nw(l, FIRM), reserves(l)
    write_off!(l, l.loans, [1], 50.0)
    @test nw(l, BANK)[1] ≈ nw_bank[1] - 50.0 && nw(l, FIRM)[1] ≈ nw_firm[1] + 50.0   # NW ย้ายจาก bank ไป firm
    @test reserves(l) == r0
    check_all(l)

    l = make_ledger()
    r0 = reserves(l)
    nw_bank, nw_h = nw(l, BANK), nw(l, HOUSEHOLD)
    bail_in!(l, households(1), 20.0)   # ตัด deposit ของผู้ฝาก (HH 1 ฝากที่ bank 1)
    @test reserves(l) == r0 && nw(l, BANK)[1] ≈ nw_bank[1] + 20.0 && nw(l, HOUSEHOLD)[1] ≈ nw_h[1] - 20.0
    @test l.stocks.hh_deposit[1] == 80.0
    check_all(l)
    @test rejects(() -> bail_in!(l, banks(1), 1.0), ValueError, l)

    l = make_ledger()
    nw_firm = nw(l, FIRM)
    write_off_inventory!(l, firms(1), 10.0)
    @test nw(l, FIRM)[1] ≈ nw_firm[1] - 10.0 && l.stocks.firm_inventory_value[1] == 90.0
    check_all(l)
end

@testset "inventory: ทุนหมุนเวียนไม่เปลี่ยน NW; ขายเกินมูลค่าที่มีไม่ได้" begin
    l = make_ledger()
    nw_firm = nw(l, FIRM)
    add_inventory_value!(l, [1], [20.0])
    transfer!(l, flow("WAGES"), firms(1), households(1), 20.0)   # จ่ายค่าจ้างแล้วบันทึกเป็นมูลค่า inventory
    @test nw(l, FIRM)[1] ≈ nw_firm[1] + 20.0 - 20.0
    remove_inventory_value!(l, [1], [20.0])
    @test l.stocks.firm_inventory_value[1] == 100.0
    @test rejects(() -> remove_inventory_value!(l, [1], [1e6]), Union{ValueError,InsufficientFundsError}, l)
end

@testset "overdraft และ atomicity" begin
    l = make_ledger()
    @test rejects(() -> transfer!(l, flow("CONSUMPTION"), households(1), firms(1), 100.5), InsufficientFundsError, l)
    transfer!(l, flow("CONSUMPTION"), households(1), firms(1), 100.0)   # จ่ายหมดเงินฝากได้
    @test l.stocks.hh_deposit[1] == 0.0
    l = make_ledger()
    # ผู้จ่ายซ้ำใน call เดียวตรวจกับยอดรวม
    @test rejects(() -> transfer!(l, flow("CONSUMPTION"), households([1, 1]), firms([1, 2]), [60.0, 60.0]),
                  InsufficientFundsError, l)
    # reserves ของ bank ติดลบได้ก่อน step สภาพคล่อง และ gov account ติดลบได้ที่ CB
    l = make_ledger()
    transfer!(l, flow("INCOME_TAX"), households(1), government(), 1.0)
    transfer!(l, flow("UNEMPLOYMENT_BENEFITS"), government(), households(1), 1000.0)
    @test l.stocks.gov_account[1] < 0
end

@testset "การตรวจ input" begin
    l = make_ledger()
    @test rejects(() -> transfer!(l, flow("WAGES"), households(1), firms(1), 1.0), ValueError, l)   # route ไม่มีใน TFM
    for bad in (-1.0, NaN, Inf)
        @test rejects(() -> transfer!(l, flow("CONSUMPTION"), households(1), firms(1), bad), ValueError, l)
    end
    @test rejects(() -> transfer!(l, flow("CONSUMPTION"), households(7), firms(1), 1.0), IndexError, l)
    @test rejects(() -> transfer!(l, flow("CONSUMPTION"), households(0), firms(1), 1.0), IndexError, l)
    transfer!(l, flow("CONSUMPTION"), households(Int[]), firms(Int[]), Float64[])   # ว่างไม่ทำอะไร
    @test rejects(() -> transfer!(l, flow("CONSUMPTION"), households([1, 2, 3]), firms([1, 2]), [1.0, 2.0]),
                  ValueError, l)
end

@testset "โอนหลายรายการพร้อมกัน = โอนทีละรายการ และ pooled = pairwise" begin
    a, b = make_ledger(), make_ledger()
    transfer!(a, flow("WAGES"), firms(1), households([1, 2, 3, 4]), [1.5, 2.5, 3.5, 4.5])
    for (i, v) in zip(1:4, [1.5, 2.5, 3.5, 4.5])
        transfer!(b, flow("WAGES"), firms(1), households(i), v)
    end
    @test a.stocks.hh_deposit ≈ b.stocks.hh_deposit && a.stocks.bank_reserves ≈ b.stocks.bank_reserves
    check_all(a)

    p = make_ledger()
    paid, got = [3.0, 5.0], [1.0, 2.0, 5.0]
    before = make_ledger()
    transfer_pooled!(p, flow("DIVIDENDS"), firms([1, 2]), paid, households([1, 2, 3]), got)
    @test p.stocks.firm_deposit[1:2] == before.stocks.firm_deposit[1:2] .- paid
    @test p.stocks.hh_deposit[1:3] == before.stocks.hh_deposit[1:3] .+ got
    @test sum(p.stocks.bank_reserves) == sum(before.stocks.bank_reserves)   # reserves ขยับระหว่าง bank เท่านั้น
    check_all(p)
    @test rejects(() -> transfer_pooled!(p, flow("DIVIDENDS"), firms([1]), [3.0], households([1]), [4.0]),
                  ValueError, p)
end

@testset "เปลี่ยน bank: deposit และ reserves ตามลูกค้า ไม่เปลี่ยน NW และ flow" begin
    l = make_ledger()
    nw_h, total_reserves = nw(l, HOUSEHOLD), sum(reserves(l))
    switch_bank!(l, HOUSEHOLD, [1], [2])
    @test l.hh_bank[1] == 2 && nw(l, HOUSEHOLD) == nw_h && sum(reserves(l)) == total_reserves
    @test reserves(l) == [200.0 - 100.0, 200.0 + 100.0]   # deposit 100 ของ HH1 ย้ายไป bank 2 พร้อม reserves
    transfer!(l, flow("CONSUMPTION"), households(1), firms(2), 10.0)      # ตอนนี้ HH1 กับ firm2 อยู่ bank เดียวกัน
    @test reserves(l) == [100.0, 300.0]
    check_all(l)
    @test rejects(() -> switch_bank!(l, GOVERNMENT, [1], [1]), ValueError, l)
    @test rejects(() -> switch_bank!(l, HOUSEHOLD, [1, 1], [2, 2]), ValueError, l)
    @test rejects(() -> switch_bank!(l, HOUSEHOLD, [1], [3]), IndexError, l)
end

@testset "balance เริ่มต้น" begin
    l = Ledger(CONTRACT; household_bank=[1, 2], firm_bank=[1], n_banks=2)
    @test rejects(() -> initialize_balance_sheet!(l; household_deposit=[1.0, 2.0, 3.0]), ValueError, l)  # ขนาดผิด
    @test rejects(() -> initialize_balance_sheet!(l; household_deposit=[-1.0, 2.0]), ValueError, l)       # ติดลบ
    @test rejects(() -> initialize_balance_sheet!(l; household_deposit=[NaN, 2.0]), ValueError, l)
    # ตั้ง NW_cb = 0 ไม่ได้ถ้าต้องถือพันธบัตรติดลบ (advances เกิน reserves)
    @test rejects(() -> initialize_balance_sheet!(l; bank_reserves=0.0, bank_advances=5.0), ValueError, l)
    @test_throws ValueError Ledger(CONTRACT; household_bank=[1, 3], firm_bank=[1], n_banks=2)
    initialize_balance_sheet!(l; household_deposit=10.0, bank_reserves=20.0, bank_bonds=5.0)
    check_all(l)
    @test l.stocks.cb_bonds[1] == 40.0 && l.stocks.gov_bonds[1] == 50.0   # CB ถือ plug = Σ reserves; รัฐออก = bank + CB
end

@testset "เงินกู้ครัวเรือนสร้าง deposit และหนี้ โดยไม่เปลี่ยน NW ของครัวเรือน" begin
    l = make_ledger()
    nw_h = nw(l, HOUSEHOLD)
    ids = originate!(l, l.household_loans, [2], [2], [40.0], [0.01], [8])
    @test l.stocks.hh_deposit[2] == 140.0 && l.stocks.hh_loans[2] == 40.0 && nw(l, HOUSEHOLD) == nw_h
    @test l.stocks.bank_loans[2] == 300.0 + 40.0
    check_all(l)
    repay!(l, l.household_loans, ids, [10.0])
    @test l.stocks.hh_loans[2] == 30.0 && l.stocks.hh_deposit[2] == 130.0
    transfer!(l, flow("LOAN_INTEREST"), households(2), banks(2), 1.0)   # ดอกเบี้ยเป็น flow ไปยัง bank ผู้ให้กู้
    write_off!(l, l.household_loans, ids, 30.0)
    @test l.stocks.hh_loans[2] == 0.0
    check_all(l)
end

@testset "เงินกู้ firm: originate/repay/write-off และ compact" begin
    l = make_ledger()
    ids = originate!(l, l.loans, [1], [1], [60.0], [0.02], [4])
    @test l.stocks.firm_loans[1] == 360.0 && l.stocks.firm_deposit[1] == 260.0
    repay!(l, l.loans, ids, [15.0])
    @test l.loans.remaining[ids[1]] == 45.0
    @test rejects(() -> repay!(l, l.loans, ids, [1e6]), Union{ValueError,InsufficientFundsError}, l)
    repay!(l, l.loans, ids, [45.0])
    @test !l.loans.active[ids[1]]
    before = copy(l.stocks.firm_loans)
    ABMEngine.compact!(l.loans)
    @test l.stocks.firm_loans == before && length(l.loans.borrower) == 3   # compact ไม่เปลี่ยน balance
    check_all(l)
end

@testset "พันธบัตรและ advances" begin
    l = make_ledger()
    issue_bonds!(l, banks(1), [20.0])
    @test l.stocks.bank_bonds[1] == 170.0
    r = reserves(l)
    @test r[1] == 180.0     # ซื้อพันธบัตรจ่ายด้วย reserves ของ bank ผู้ซื้อ รัฐได้เงินใน gov account
    redeem_bonds!(l, banks(1), [20.0])
    @test l.stocks.bank_bonds[1] == 150.0
    grant_advance!(l, [2], [30.0])
    @test l.stocks.bank_advances[2] == 40.0 && l.stocks.bank_reserves[2] == 230.0
    repay_advance!(l, [2], [30.0])
    @test l.stocks.bank_advances[2] == 10.0
    @test rejects(() -> repay_advance!(l, [2], [1e6]), Union{ValueError,InsufficientFundsError}, l)
    check_all(l)
end

@testset "ทุนแบบ batch: ค่าเสื่อมเส้นตรงจนครบอายุ ไม่ใช้งานใน period ที่ซื้อ" begin
    life = 4
    l = make_ledger()
    transfer!(l, flow("INVESTMENT"), firms(1), firms(3), 40.0)
    acquire!(l, l.capital, [1], [5.0], [40.0], 3, life)
    @test ABMEngine.units_in_service(l.capital, 3, 3)[1] == 0.0 && ABMEngine.units_in_service(l.capital, 4, 3)[1] == 5.0
    @test ABMEngine.depreciate!(l, l.capital, 3)[1] == 0.0
    values = Float64[]
    for period in 4:7
        @test ABMEngine.depreciate!(l, l.capital, period)[1] ≈ 10.0
        push!(values, l.stocks.firm_capital_value[1])
    end
    @test values ≈ [30.0, 20.0, 10.0, 0.0] atol = 1e-12
    @test isempty(ABMEngine.active_ids(l.capital))
    check_all(l)
    # หลาย vintage รวมต่อ firm
    l = make_ledger()
    transfer!(l, flow("INVESTMENT"), firms(1), firms(3), 40.0)
    acquire!(l, l.capital, [1], [5.0], [40.0], 0, life)
    transfer!(l, flow("INVESTMENT"), firms([1, 2]), firms([3, 3]), [8.0, 20.0])
    acquire!(l, l.capital, [1, 2], [2.0, 1.0], [8.0, 20.0], 1, life)
    @test ABMEngine.depreciate!(l, l.capital, 2) ≈ [10.0 + 2.0, 5.0, 0.0]
    @test ABMEngine.value_by_owner(l.capital, 3) ≈ l.stocks.firm_capital_value
    check_all(l)
end

@testset "SFC checker จับเงินรั่วทุกแบบ (mutation test: แก้ balance นอก gateway)" begin
    leaks = Dict(
        "deposit ของ HH เพิ่มลอยๆ" => l -> l.stocks.hh_deposit[1] += 1.0,
        "deposit liability ของ bank ไม่ตรงผู้ฝาก" => l -> l.stocks.bank_deposits_liab[1] += 1.0,
        "reserves ไม่ตรง liability ของ CB" => l -> l.stocks.bank_reserves[2] -= 1.0,
        "เงินกู้ในสมุดไม่ตรง stock" => l -> l.stocks.firm_loans[1] += 1.0,
        "พันธบัตรรัฐหายไป" => l -> l.stocks.gov_bonds[1] -= 1.0,
        "inventory เพิ่มโดยไม่มี flow" => l -> l.stocks.firm_inventory_value[2] += 1.0,
        "บัญชีรัฐที่ CB ไม่ตรง" => l -> l.stocks.gov_account[1] += 1.0,
    )
    for (name, mutate!) in leaks
        l = make_ledger()
        begin_period!(l)
        mutate!(l)
        # inventory เป็นสินทรัพย์จริง: ถูกจับโดย invariant ข้อ 5 (profit consistency) ซึ่งต้องส่งกำไรเชิงปฏิบัติการ
        kwargs = (; operating_profit=Dict(FIRM => zeros(3), BANK => zeros(2)))
        @test !isempty(find_violations(l; kwargs...)) || (@info "checker ไม่จับ" name; false)
        @test_throws SFCViolationError check_all(l; kwargs...)
    end
end

@testset "ธุรกรรมสุ่ม (seeded) ไม่ทำให้บัญชีพัง และ error ไม่เปลี่ยน state" begin
    g = ABMEngine.make_generator(2026, 99, 0)
    names = ["CONSUMPTION", "WAGES", "UNEMPLOYMENT_BENEFITS", "INCOME_TAX", "DIVIDENDS", "LOAN_INTEREST",
             "DEPOSIT_INTEREST", "CAPITAL_TRANSFER_ENTRY"]
    parties = Dict(HOUSEHOLD => 6, FIRM => 3, BANK => 2)
    n_ok = n_rejected = 0
    l = make_ledger()
    for _ in 1:400
        name = names[ABMEngine.integers!(g, 0, length(names), 1)[1]+1]
        f = flow(name)
        routes = [(p, q) for p in 1:6, q in 1:6 if CONTRACT.routes[f, p, q]]
        p, q = routes[ABMEngine.integers!(g, 0, length(routes), 1)[1]+1]
        np, nq = get(parties, p, 1), get(parties, q, 1)
        pi, qi = ABMEngine.integers!(g, 0, np, 1)[1] + 1, ABMEngine.integers!(g, 0, nq, 1)[1] + 1
        amount = ABMEngine.uniform!(g, 0.0, 60.0, 1)[1]
        before = state_digest(l)
        try
            transfer!(l, f, Party(p, [pi]), Party(q, [qi]), amount)
            n_ok += 1
        catch err
            err isa InsufficientFundsError || rethrow()
            n_rejected += 1
            @test state_digest(l) == before
        end
        isempty(find_violations(l)) || (@test false; break)
    end
    @test n_ok > 100 && n_rejected > 0
end

@testset "ตลาดหุ้นของ firm: revaluation ไม่ขยับเงินและรวมทุก sector เป็น 0 (Plan.md §5.19)" begin
    function equity_ledger()
        fresh = Ledger(CONTRACT; household_bank=[1, 2, 1, 2, 1, 2], firm_bank=[1, 2, 1], n_banks=2, equity=true)
        initialize_balance_sheet!(fresh; household_deposit=100.0, firm_deposit=200.0, firm_inventory_value=100.0,
                                  bank_reserves=200.0, bank_bonds=150.0, bank_advances=10.0,
                                  government_account=-100.0)
        load_initial!(fresh, fresh.loans, [1, 2, 3], [1, 2, 1], 300.0, 0.01, 8)
        return fresh
    end
    holding = [0.4, 0.1, 0.1, 0.1, 0.2, 0.1]
    l = equity_ledger()
    ABMEngine.initialize_equity!(l, holding, [50.0, 30.0, 20.0])
    begin_period!(l)
    check_all(l)
    @test sum(l.stocks.hh_equity) ≈ 100.0 && l.stocks.hh_equity[1] ≈ 40.0
    # NW ของ HH รวมหุ้น และ NW ของ firm เป็นส่วนเหลือ (หัก หนี้สินส่วนผู้ถือหุ้น) ผลรวม NW ยังเท่าสินทรัพย์จริง
    @test nw(l, FIRM) ≈ net_worth(equity_ledger().stocks)[FIRM] .- [50.0, 30.0, 20.0]

    deposits, reserves0 = copy(l.stocks.hh_deposit), reserves(l)
    ABMEngine.revalue_equity!(l, holding, [70.0, 20.0, 0.0])      # firm 3 ล้ม (ราคา 0) firm 1 ขึ้น
    check_all(l)                                                  # TFM: ΔNFA = reval (ไม่มี flow)
    @test l.stocks.hh_deposit == deposits && reserves(l) == reserves0   # ไม่มีเงินเคลื่อน
    @test sum(l.stocks.hh_equity) ≈ 90.0 && l.stocks.hh_equity[1] ≈ 36.0
    kind = ABMEngine.reval_index(CONTRACT, "EQUITY_REVALUATION")
    gain = sum(l.revaluations.data[HOUSEHOLD][kind, :])
    loss = sum(l.revaluations.data[FIRM][kind, :])
    @test gain ≈ -10.0 && loss ≈ 10.0                              # household เสีย 10 firm หนี้สินลด 10

    # mutation: แก้ stock หุ้นนอก gateway ต้องถูกจับ (instrument balance)
    l.stocks.hh_equity[2] += 1.0
    @test any(v -> occursin("equity", v.invariant), find_violations(l))

    # ตัวเลือกปิด: ใช้ไม่ได้ และ state ไม่เปลี่ยน
    off = make_ledger()
    @test rejects(() -> ABMEngine.revalue_equity!(off, holding, [1.0, 1.0, 1.0]), ValueError, off)
    # ราคาติดลบ/ไม่จำกัดถูกปฏิเสธ
    @test rejects(() -> ABMEngine.revalue_equity!(l, holding, [-1.0, 1.0, 1.0]), ValueError, l)
end
