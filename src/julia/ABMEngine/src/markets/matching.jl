# ตลาดแบบ search-and-match (src/abm/markets/matching.py: reference implementation)
#
# เลขสุ่มทุกตัวมาจากผู้เรียกเป็น array ขนาดคงที่ (CRN: Plan.md §6.1 ข้อ 7) index เป็น 1-based และ array
# 2 มิติเป็น (Z, n) (column-major: ตัวเลือกของ agent เดียวกันอยู่ติดกัน) ตรงกับ shape (n, Z) ของ numpy ที่ดึงเป็น C-order

"""household/firm ซื้อสินค้าทีละราย (Plan.md §5.2): อาจย้าย supplier แล้วซื้อจากถูกไปแพงจนงบหมด

คืน (buyer, seller, quantity, new_supplier) ของรายการซื้อขาย และ supplier ใหม่ของทุกคน
"""
function match_goods(buyers::Vector{Int}, budget::Vector{Float64}, supplier::Vector{Int},
                     candidates::Matrix{Int}, switch_draw::Vector{Float64},
                     price::Vector{Float64}, stock::Vector{Float64}, intensity::Float64)
    available = copy(stock)
    new_supplier = copy(supplier)
    n_cand = size(candidates, 1)
    max_trades = length(buyers) * (n_cand + 1)
    trade_buyer = Vector{Int}(undef, max_trades)
    trade_seller = Vector{Int}(undef, max_trades)
    trade_quantity = Vector{Float64}(undef, max_trades)
    order = Vector{Int}(undef, n_cand + 1)  # ใช้ซ้ำทุกราย: อ่านเฉพาะ n_order ตัวแรก
    n_trades = 0
    @inbounds for k in eachindex(buyers)
        h = buyers[k]
        current = new_supplier[h]
        # 1) เลือกว่าจะย้าย supplier ไหม: รายที่ถูกที่สุดในกลุ่มที่สุ่มได้ (เจอก่อนชนะเมื่อราคาเท่ากัน)
        cheapest = 0
        cheapest_price = Inf
        for c in 1:n_cand
            firm = candidates[c, h]
            if price[firm] < cheapest_price
                cheapest = firm
                cheapest_price = price[firm]
            end
        end
        if cheapest > 0 && cheapest_price < price[current]
            probability = 1.0 - exp(intensity * (cheapest_price - price[current]) / cheapest_price)
            if switch_draw[h] < probability
                current = cheapest
                new_supplier[h] = cheapest
            end
        end
        # 2) ซื้อจาก supplier ก่อน แล้วรายที่เหลือเรียงจากถูกไปแพง (insertion sort บน ≤ Z−1 ตัว ไม่ซ้ำ)
        n_order = 1
        order[1] = current
        for c in 1:n_cand
            firm = candidates[c, h]
            duplicate = false
            for i in 1:n_order
                if order[i] == firm
                    duplicate = true
                    break
                end
            end
            duplicate && continue
            position = n_order + 1
            while position > 2 && price[order[position-1]] > price[firm]
                order[position] = order[position-1]
                position -= 1
            end
            order[position] = firm
            n_order += 1
        end
        remaining = budget[h]
        for i in 1:n_order
            remaining <= 0.0 && break
            firm = order[i]
            quantity = min(remaining / price[firm], available[firm])
            if quantity > 0.0
                available[firm] -= quantity
                remaining -= min(quantity * price[firm], remaining)
                n_trades += 1
                trade_buyer[n_trades] = h
                trade_seller[n_trades] = firm
                trade_quantity[n_trades] = quantity
            end
        end
    end
    return (resize!(trade_buyer, n_trades), resize!(trade_seller, n_trades),
            resize!(trade_quantity, n_trades), new_supplier)
end

"""ค่าต่ำกว่าแบบ `min(a, b)` ของ Python: เลือก b เมื่อ b < a เท่านั้น"""
pymin(a::Float64, b::Float64) = b < a ? b : a

"""firm ขอกู้ทีละราย (ตามลำดับ) จาก bank ที่สุ่มเจอ เริ่มที่ bank ที่เสนอดอกเบี้ยต่ำสุด (Plan.md §4 step 3)

วงเงินที่ bank หนึ่งให้ firm หนึ่งได้ = min(ที่ยังขาด, ที่ว่างด้าน leverage, ที่ว่างด้าน DSCR, วงเงินที่ bank
เหลือ) ถ้าไม่ครบ ขอ bank ถัดไปในกลุ่มที่สุ่มเจอ เงินกู้ใหม่ x ที่อัตรา r ใช้ที่ว่างด้านภาระหนี้ไป x (r + 1/η)
และใช้ที่ว่างด้าน leverage ไป x ทั้งสองคิดสะสมข้ามหลาย bank

`candidates` และ `offer` เป็นเมทริกซ์ (Z, n_firms) คืน (firm, bank, amount, rate) ของเงินกู้ที่อนุมัติแต่ละรายการ
"""
function match_credit(borrowers::Vector{Int}, need::Vector{Float64}, candidates::Matrix{Int},
                      offer::Matrix{Float64}, service_room::Vector{Float64},
                      leverage_room::Vector{Float64}, capacity::Vector{Float64},
                      share::Vector{Float64})
    room = copy(capacity)
    n_cand = size(candidates, 1)
    max_loans = length(borrowers) * n_cand
    loan_firm = Vector{Int}(undef, max_loans)
    loan_bank = Vector{Int}(undef, max_loans)
    loan_amount = Vector{Float64}(undef, max_loans)
    loan_rate = Vector{Float64}(undef, max_loans)
    order = Vector{Int}(undef, n_cand)
    n_loans = 0
    tiny = 1e-12
    @inbounds for j in eachindex(borrowers)
        firm = borrowers[j]
        # ลำดับการขอ: bank ที่สุ่มเจอ เรียงจากดอกเบี้ยต่ำไปสูง ไม่ขอซ้ำ (insertion sort บน ≤ Z ตัว)
        n_order = 0
        for z in 1:n_cand
            duplicate = false
            for i in 1:n_order
                if candidates[order[i], firm] == candidates[z, firm]
                    duplicate = true
                    break
                end
            end
            duplicate && continue
            position = n_order + 1
            while position > 1 && offer[order[position-1], firm] > offer[z, firm]
                order[position] = order[position-1]
                position -= 1
            end
            order[position] = z
            n_order += 1
        end
        remaining = need[firm]
        lev_room = leverage_room[firm]
        svc_room = service_room[firm]
        firm_share = share[firm]
        for i in 1:n_order
            remaining <= tiny && break
            z = order[i]
            bank = candidates[z, firm]
            rate = offer[z, firm]
            amount = pymin(pymin(remaining, lev_room), room[bank])
            isfinite(svc_room) && (amount = pymin(amount, svc_room / (rate + firm_share)))
            if amount > tiny
                room[bank] -= amount
                remaining -= amount
                lev_room -= amount
                svc_room -= amount * (rate + firm_share)
                n_loans += 1
                loan_firm[n_loans] = firm
                loan_bank[n_loans] = bank
                loan_amount[n_loans] = amount
                loan_rate[n_loans] = rate
            end
        end
    end
    return loan_firm[1:n_loans], loan_bank[1:n_loans], loan_amount[1:n_loans], loan_rate[1:n_loans]
end
