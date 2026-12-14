# Gateway การชำระเงิน (src/abm/accounting/payments.py, Plan.md §3.3, §6.1 ข้อ 2)
#
# hierarchy of settlement: ชั้นลูกค้า (deposit) → ชั้น bank (reserves) → ชั้น CB (gov account, บัญชี F ของ RoW)
# ตรวจ route, index, amount และเงินพอ **ก่อน** แก้ balance ใดๆ ถ้า error state ไม่เปลี่ยน

"""ผู้จ่าย/ผู้รับ: sector และ index ของ agent (sector เดี่ยวใช้ index 1)"""
struct Party
    sector::Int
    index::Vector{Int}
end

households(index) = Party(HOUSEHOLD, asindex(index))
firms(index) = Party(FIRM, asindex(index))
banks(index) = Party(BANK, asindex(index))
government() = Party(GOVERNMENT, [1])
central_bank() = Party(CENTRAL_BANK, [1])
rest_of_world() = Party(REST_OF_WORLD, [1])

"""หัก/เพิ่มเงินใน settlement account ของ sector โดย mirror ฝั่ง CB พร้อมกัน (`_post` ใน Python)"""
function post!(l::Ledger, sector::Int, index::AbstractVector{Int}, amount::AbstractVector{Float64},
               sign::Float64)
    s = l.stocks
    delta = sign .* amount
    total = npsum(delta)
    if sector == HOUSEHOLD || sector == FIRM
        deposit = sector == HOUSEHOLD ? s.hh_deposit : s.firm_deposit
        label = sector == HOUSEHOLD ? "household deposit" : "firm deposit"
        sign < 0 && require_balance(deposit, index, amount, label)
        mapping = sector == HOUSEHOLD ? l.hh_bank : l.firm_bank  # bank ที่ลูกค้าฝากอยู่ (= `bank_of`)
        scatter_add!(deposit, index, delta)
        # รวมยอดต่อ bank ก่อน แล้วบวกเข้า deposit liability และ reserves ด้วยเลขเดียวกัน (เหตุผลใน payments.py)
        # loop เดียวตามลำดับ k = `bincount(bank_of(l, sector, index), delta, n_banks)` ทุกบิต แต่ไม่ gather `bank` เป็น array
        per_bank = zeros(length(s.bank_reserves))
        for k in eachindex(index)
            per_bank[mapping[index[k]]] += delta[k]
        end
        s.bank_deposits_liab .+= per_bank
        s.bank_reserves .+= per_bank
        s.cb_reserves_liab[1] += total
    elseif sector == BANK
        s.bank_reserves .+= bincount(index, delta, length(s.bank_reserves))
        s.cb_reserves_liab[1] += total
    elseif sector == GOVERNMENT
        s.gov_account[1] += total
        s.cb_gov_account_liab[1] += total
    elseif sector == REST_OF_WORLD
        s.row_account[1] += total
        s.cb_row_account_liab[1] += total
    elseif sector == CENTRAL_BANK
        # ผู้ออกสูงสุด: net worth ของ CB เปลี่ยนเองจากการที่ liability เพิ่ม/ลด
    else
        throw(ValueError("ไม่รู้จัก sector $sector"))
    end
    return nothing
end

debit_settlement!(l::Ledger, sector::Int, index, amount) = post!(l, sector, index, amount, -1.0)
credit_settlement!(l::Ledger, sector::Int, index, amount) = post!(l, sector, index, amount, +1.0)

function check_route(l::Ledger, flow::Int, payer::Party, payee::Party)
    if !l.contract.routes[flow, payer.sector, payee.sector]
        throw(ValueError("$(l.contract.flow_names[flow]) ไม่อนุญาตให้ $(SECTOR_NAMES[payer.sector]) " *
                         "จ่ายให้ $(SECTOR_NAMES[payee.sector]) (ดู FLOW_ROUTES และ Plan.md §3.2)"))
    end
end

"""โอนเงิน 1 รายการหรือหลายรายการพร้อมบันทึกลง TFM; payer/payee/amount broadcast กันได้"""
function transfer!(l::Ledger, flow::Int, payer::Party, payee::Party, amount)
    check_route(l, flow, payer, payee)
    pidx, qidx, values = broadcast_1d(payer.index, payee.index, as_amount(amount))
    validate_index(l, payer.sector, pidx)
    validate_index(l, payee.sector, qidx)
    isempty(values) && return nothing
    debit_settlement!(l, payer.sector, pidx, values)
    credit_settlement!(l, payee.sector, qidx, values)
    add!(l.flows, flow, payer.sector, pidx, -values)
    add!(l.flows, flow, payee.sector, qidx, values)
    return nothing
end

"""โอนหลายผู้จ่าย → หลายผู้รับด้วยยอดรวมต่อ agent (ผลทางบัญชีเท่ากับโอนทุกคู่: ดู `transfer_pooled`)"""
function transfer_pooled!(l::Ledger, flow::Int, payer::Party, paid, payee::Party, received)
    check_route(l, flow, payer, payee)
    pidx, paid_values = broadcast_1d(payer.index, as_amount(paid))
    qidx, received_values = broadcast_1d(payee.index, as_amount(received))
    validate_index(l, payer.sector, pidx)
    validate_index(l, payee.sector, qidx)
    total_paid, total_received = npsum(paid_values), npsum(received_values)
    if abs(total_paid - total_received) > BALANCE_RTOL * npmax(1.0, total_paid)
        throw(ValueError("$(l.contract.flow_names[flow]): ยอดที่ผู้จ่ายจ่ายรวม $total_paid " *
                         "ไม่เท่ายอดที่ผู้รับได้รวม $total_received"))
    end
    (isempty(paid_values) && isempty(received_values)) && return nothing
    debit_settlement!(l, payer.sector, pidx, paid_values)
    credit_settlement!(l, payee.sector, qidx, received_values)
    add!(l.flows, flow, payer.sector, pidx, -paid_values)
    add!(l.flows, flow, payee.sector, qidx, received_values)
    return nothing
end
