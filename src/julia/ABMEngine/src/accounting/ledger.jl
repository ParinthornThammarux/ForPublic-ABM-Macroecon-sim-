# Stocks, Ledger และ book ของ instrument (src/abm/accounting/ledger.py, instruments.py: ส่วนโครงสร้างข้อมูล)
#
# แต่ละ instrument เก็บ **ทั้งสองฝั่งแยกกัน** (เช่น deposits ของ HH/firm กับ bank_deposits_liab) เพื่อให้ check
# จับโค้ดที่แก้ฝั่งเดียว (เงินรั่ว) ได้ (golden rule ข้อ 1): ทุกการเปลี่ยน balance ต้องผ่านฟังก์ชันใน accounting/
# เท่านั้น (`transfer!`, `LoanBook` ops, `revalue!` ฯลฯ) ห้ามแก้ `ledger.stocks.*` จากนอก package นี้
# (Python บังคับด้วย view แบบ read-only แต่ Julia บังคับด้วยธรรมเนียมนี้: M3 ต้องมี test จับการแก้ตรง)

"""balance ทั้งหมด (nominal) ลำดับ field เท่ากับ `Stocks` ของ Python (ใช้ใน digest) sector เดี่ยวมีเวกเตอร์ยาว 1"""
mutable struct Stocks
    hh_deposit::Vector{Float64}
    firm_deposit::Vector{Float64}
    firm_loans::Vector{Float64}
    hh_loans::Vector{Float64}
    firm_inventory_value::Vector{Float64}
    firm_capital_value::Vector{Float64}
    bank_deposits_liab::Vector{Float64}
    bank_reserves::Vector{Float64}
    bank_loans::Vector{Float64}
    bank_bonds::Vector{Float64}
    bank_advances::Vector{Float64}
    gov_account::Vector{Float64}
    gov_bonds::Vector{Float64}
    cb_bonds::Vector{Float64}
    cb_advances::Vector{Float64}
    cb_reserves_liab::Vector{Float64}
    cb_gov_account_liab::Vector{Float64}
    row_account::Vector{Float64}
    cb_row_account_liab::Vector{Float64}
    hh_equity::Vector{Float64}        # หุ้นของ firm ที่ HH ถือ ณ ราคาตลาด (§5.19; 0 ทั้งหมดเมื่อปิดตัวเลือก)
    firm_equity_liab::Vector{Float64} # ส่วนของผู้ถือหุ้นของ firm ณ ราคาตลาด (หนี้สินของ firm)
end

const STOCK_FIELDS = fieldnames(Stocks)
const EQUITY_STOCK_FIELDS = (:hh_equity, :firm_equity_liab)

"""field ของ stock ที่นับใน digest/dump: ตลาดหุ้นปิด = ไม่นับ field หุ้น (golden digest เดิมตรงทุกบิต)"""
digest_stock_fields(equity_enabled::Bool) =
    equity_enabled ? STOCK_FIELDS : Tuple(f for f in STOCK_FIELDS if !(f in EQUITY_STOCK_FIELDS))

function Stocks(n_households::Int, n_firms::Int, n_banks::Int)
    size_of = Dict(:hh_deposit => n_households, :firm_deposit => n_firms, :firm_loans => n_firms,
                   :hh_loans => n_households, :firm_inventory_value => n_firms,
                   :firm_capital_value => n_firms, :bank_deposits_liab => n_banks,
                   :bank_reserves => n_banks, :bank_loans => n_banks, :bank_bonds => n_banks,
                   :bank_advances => n_banks, :hh_equity => n_households, :firm_equity_liab => n_firms)
    return Stocks((zeros(get(size_of, f, 1)) for f in STOCK_FIELDS)...)
end

Base.copy(s::Stocks) = Stocks((copy(getfield(s, f)) for f in STOCK_FIELDS)...)

"""net financial assets ราย agent ของแต่ละ sector (ลำดับการบวกลบเหมือน Python ทุกตัว)"""
function net_financial_assets(s::Stocks)
    return [
        s.hh_deposit .- s.hh_loans .+ s.hh_equity,
        s.firm_deposit .- s.firm_loans .- s.firm_equity_liab,
        s.bank_reserves .+ s.bank_loans .+ s.bank_bonds .- s.bank_deposits_liab .- s.bank_advances,
        s.gov_account .- s.gov_bonds,
        s.cb_bonds .+ s.cb_advances .- s.cb_reserves_liab .- s.cb_gov_account_liab .-
        s.cb_row_account_liab,
        copy(s.row_account),
    ]
end

"""net worth = NFA + สินทรัพย์จริง (inventory + ทุน) ของ firm"""
function net_worth(s::Stocks)
    result = net_financial_assets(s)
    result[FIRM] = result[FIRM] .+ s.firm_inventory_value .+ s.firm_capital_value
    return result
end

"""ตารางเงินกู้ระดับรายการ (SoA) ผู้กู้เป็น firm หรือ household ตาม `borrower_sector` (id = ตำแหน่ง 1-based)"""
mutable struct LoanBook
    borrower_sector::Int
    borrower::Vector{Int}
    lender::Vector{Int}
    principal::Vector{Float64}
    rate::Vector{Float64}
    term::Vector{Int}
    remaining::Vector{Float64}
    active::Vector{Bool}
end

function LoanBook(borrower_sector::Int)
    borrower_sector in (FIRM, HOUSEHOLD) || throw(ValueError("ผู้กู้ต้องเป็น firm หรือ household"))
    return LoanBook(borrower_sector, Int[], Int[], Float64[], Float64[], Int[], Float64[], Bool[])
end

"""ทุนของ C-firm เป็น batch (vintage) ระดับรายการ (Plan.md §5.12)"""
mutable struct CapitalBook
    owner::Vector{Int}
    units::Vector{Float64}
    cost::Vector{Float64}
    value::Vector{Float64}
    bought_at::Vector{Int}
    life::Vector{Int}
    active::Vector{Bool}
end

CapitalBook() = CapitalBook(Int[], Float64[], Float64[], Float64[], Int[], Int[], Bool[])

"""ถือ balance, accumulator ของ TFM/revaluation และ instrument book ทั้งหมด (index ทุกตัว 1-based)"""
mutable struct Ledger
    contract::Contract
    hh_bank::Vector{Int}
    firm_bank::Vector{Int}
    sizes::NTuple{6,Int}
    stocks::Stocks
    snapshot::Stocks
    flows::SectorAccumulator
    revaluations::SectorAccumulator
    loans::LoanBook
    household_loans::LoanBook
    capital::CapitalBook
    equity_enabled::Bool   # ตลาดหุ้น (§5.19): ปิด = stock หุ้นเป็น 0 และไม่ถูกนับใน digest/dump
end

function Ledger(contract::Contract; household_bank::AbstractVector{<:Integer},
                firm_bank::AbstractVector{<:Integer}, n_banks::Int, equity::Bool=false)
    hh_bank, f_bank = collect(Int, household_bank), collect(Int, firm_bank)
    (n_banks < 1 || isempty(hh_bank) || isempty(f_bank)) &&
        throw(ValueError("ต้องมี HH, firm และ bank อย่างน้อยอย่างละ 1"))
    for (name, mapping) in (("household_bank", hh_bank), ("firm_bank", f_bank))
        (minimum(mapping) < 1 || maximum(mapping) > n_banks) &&
            throw(ValueError("$name ต้องอยู่ในช่วง 1..$n_banks"))
    end
    sizes = (length(hh_bank), length(f_bank), n_banks, 1, 1, 1)
    stocks = Stocks(sizes[HOUSEHOLD], sizes[FIRM], n_banks)
    return Ledger(contract, hh_bank, f_bank, sizes, stocks, copy(stocks),
                  SectorAccumulator(length(contract.flow_names), sizes),
                  SectorAccumulator(length(contract.reval_names), sizes),
                  LoanBook(FIRM), LoanBook(HOUSEHOLD), CapitalBook(), equity)
end

n_households(l::Ledger) = l.sizes[HOUSEHOLD]
n_firms(l::Ledger) = l.sizes[FIRM]
n_banks(l::Ledger) = l.sizes[BANK]

"""bank ที่ agent ฝากเงิน (Plan.md §3.3)"""
function bank_of(l::Ledger, sector::Int, index::AbstractVector{Int})
    sector == HOUSEHOLD && return l.hh_bank[index]
    sector == FIRM && return l.firm_bank[index]
    throw(ValueError("$(SECTOR_NAMES[sector]) ไม่ได้ฝากเงินกับ bank"))
end

function validate_index(l::Ledger, sector::Int, index::AbstractVector{Int})
    isempty(index) && return
    n = l.sizes[sector]
    lo, hi = extrema(index)
    if lo < 1 || hi > n
        hint = sector in SINGLE_AGENT_SECTORS ? " (มี agent ตัวเดียว index ต้องเป็น 1)" : ""
        throw(IndexError("index ของ $(SECTOR_NAMES[sector]) ต้องอยู่ในช่วง 1..$n$hint"))
    end
    return nothing
end

"""เริ่ม period: reset accumulator ของ TFM/revaluation และเก็บ snapshot ของ balance"""
function begin_period!(l::Ledger)
    reset!(l.flows)
    reset!(l.revaluations)
    l.snapshot = copy(l.stocks)
    return l
end
