# เส้นทางโอนเงิน firm → household ของ Ledger: port จาก src/abm/accounting/payments.py
# (`transfer` → `require_balance` → `_post` → บันทึก TFM) เฉพาะ sector HH/Firm ที่ใช้บ่อยที่สุด
# ตรรกะเหมือนกัน: ตรวจ amount, ตรวจเงินพอก่อนแก้ balance ใดๆ, รวมยอดต่อ bank แล้วบวก deposit
# liability และ reserves ด้วยเลขเดียวกัน, บันทึก flow ต่อ agent ทั้งสองฝั่ง

const BALANCE_RTOL = 1e-9

struct InsufficientFunds <: Exception
    msg::String
end

mutable struct Ledger
    hh_deposit::Vector{Float64}
    firm_deposit::Vector{Float64}
    hh_bank::Vector{Int}
    firm_bank::Vector{Int}
    bank_reserves::Vector{Float64}
    bank_deposits_liab::Vector{Float64}
    cb_reserves_liab::Vector{Float64}   # ยาว 1
    flows_hh::Matrix{Float64}           # (n_flow, n_hh)
    flows_firm::Matrix{Float64}         # (n_flow, n_firm)
    # พื้นที่ทำงานที่ใช้ซ้ำ (Python จอง array ใหม่ทุกครั้ง)
    total_firm::Vector{Float64}
    touched_firm::Vector{Bool}
    per_bank::Vector{Float64}
end

function Ledger(hh_deposit, firm_deposit, hh_bank, firm_bank, bank_reserves, bank_deposits_liab,
                cb_reserves_liab, n_flow)
    return Ledger(copy(hh_deposit), copy(firm_deposit), hh_bank, firm_bank, copy(bank_reserves),
                  copy(bank_deposits_liab), copy(cb_reserves_liab),
                  zeros(n_flow, length(hh_deposit)), zeros(n_flow, length(firm_deposit)),
                  zeros(length(firm_deposit)), zeros(Bool, length(firm_deposit)),
                  zeros(length(bank_reserves)))
end

"""ยอดรวมที่จะหักต่อ firm ต้องไม่เกินเงินฝาก (index ซ้ำรวมก่อนเทียบ) ก่อนแก้ balance ใดๆ"""
function require_balance!(l::Ledger, index::Vector{Int}, amount::Vector{Float64})
    fill!(l.total_firm, 0.0); fill!(l.touched_firm, false)
    @inbounds for k in eachindex(index)
        l.total_firm[index[k]] += amount[k]
        l.touched_firm[index[k]] = true
    end
    @inbounds for a in eachindex(l.total_firm)
        l.touched_firm[a] || continue
        avail = l.firm_deposit[a]
        if l.total_firm[a] - avail > BALANCE_RTOL * max(1.0, abs(avail))
            throw(InsufficientFunds("firm deposit $(a - 1): ต้องการ $(l.total_firm[a]) แต่มี $avail"))
        end
    end
end

function post_deposit!(l::Ledger, deposit::Vector{Float64}, bank_of::Vector{Int},
                       index::Vector{Int}, amount::Vector{Float64}, sign::Float64)
    fill!(l.per_bank, 0.0)
    total = 0.0
    @inbounds for k in eachindex(index)
        d = sign * amount[k]
        deposit[index[k]] += d
        l.per_bank[bank_of[index[k]]] += d
        total += d
    end
    l.bank_deposits_liab .+= l.per_bank
    l.bank_reserves .+= l.per_bank
    l.cb_reserves_liab[1] += total
end

"""โอนเงินจาก firm → household (flow ตัวเดียว) พร้อมบันทึก TFM; payer/payee/amount ยาวเท่ากัน"""
function transfer_firm_to_hh!(l::Ledger, flow::Int, payer::Vector{Int}, payee::Vector{Int},
                              amount::Vector{Float64})
    @inbounds for k in eachindex(amount)
        (isfinite(amount[k]) && amount[k] >= 0) || throw(ArgumentError("amount ไม่ถูกต้อง"))
        (1 <= payer[k] <= length(l.firm_deposit) && 1 <= payee[k] <= length(l.hh_deposit)) ||
            throw(BoundsError())
    end
    isempty(amount) && return
    require_balance!(l, payer, amount)
    post_deposit!(l, l.firm_deposit, l.firm_bank, payer, amount, -1.0)
    post_deposit!(l, l.hh_deposit, l.hh_bank, payee, amount, +1.0)
    @inbounds for k in eachindex(amount)
        l.flows_firm[flow, payer[k]] -= amount[k]
        l.flows_hh[flow, payee[k]] += amount[k]
    end
end
