# ตลาดแบบ search-and-match: port จาก src/abm/markets/matching.py (reference implementation)
# index ใน Julia เป็น 1-based; array 2 มิติเป็น (Z, n) เพื่อให้ column-major ติดกันต่อ agent
# ผลที่คืนใช้ 0 แทน "ไม่ได้งาน" (Python ใช้ −1)

"""คนว่างงานแต่ละคน (ตามลำดับ) รับข้อเสนอค่าจ้างสูงสุดที่ ≥ reservation ในกลุ่มที่สุ่มได้ (Plan.md §5.2)"""
function match_labor(searchers::Vector{Int}, sampled::Matrix{Int}, reservation::Vector{Float64},
                     offer::Vector{Float64}, vacancies::Vector{Int})
    open_slots = copy(vacancies)
    hired = zeros(Int, length(searchers))
    @inbounds for j in eachindex(searchers)
        res = reservation[searchers[j]]
        best = 0
        best_wage = -Inf
        for z in axes(sampled, 1)
            firm = sampled[z, j]
            w = offer[firm]
            if open_slots[firm] > 0 && w >= res && w > best_wage
                best = firm
                best_wage = w
            end
        end
        if best > 0
            hired[j] = best
            open_slots[best] -= 1
        end
    end
    return hired
end

"""household ซื้อสินค้าทีละคน: อาจย้าย supplier แล้วซื้อจากถูกไปแพงจนงบหมด (Plan.md §5.2)"""
function match_goods(buyers::Vector{Int}, budget::Vector{Float64}, supplier::Vector{Int},
                     candidates::Matrix{Int}, switch_draw::Vector{Float64},
                     price::Vector{Float64}, stock::Vector{Float64}, intensity::Float64)
    available = copy(stock)
    new_supplier = copy(supplier)
    n_cand = size(candidates, 1)
    max_trades = length(buyers) * (n_cand + 1)
    tb = Vector{Int}(undef, max_trades)
    ts = Vector{Int}(undef, max_trades)
    tq = Vector{Float64}(undef, max_trades)
    order = Vector{Int}(undef, n_cand + 1)  # ใช้ซ้ำทุกคน (numba เวอร์ชัน Python จอง array ใหม่ต่อคน)
    n_trades = 0
    @inbounds for k in eachindex(buyers)
        h = buyers[k]
        current = new_supplier[h]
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
            p = 1.0 - exp(intensity * (cheapest_price - price[current]) / cheapest_price)
            if switch_draw[h] < p
                current = cheapest
                new_supplier[h] = cheapest
            end
        end
        n_order = 1
        order[1] = current
        for c in 1:n_cand
            firm = candidates[c, h]
            dup = false
            for i in 1:n_order
                if order[i] == firm
                    dup = true
                    break
                end
            end
            dup && continue
            pos = n_order + 1
            while pos > 2 && price[order[pos-1]] > price[firm]
                order[pos] = order[pos-1]
                pos -= 1
            end
            order[pos] = firm
            n_order += 1
        end
        remaining = budget[h]
        for i in 1:n_order
            remaining <= 0.0 && break
            firm = order[i]
            q = min(remaining / price[firm], available[firm])
            if q > 0.0
                available[firm] -= q
                remaining -= min(q * price[firm], remaining)
                n_trades += 1
                tb[n_trades] = h
                ts[n_trades] = firm
                tq[n_trades] = q
            end
        end
    end
    return resize!(tb, n_trades), resize!(ts, n_trades), resize!(tq, n_trades), new_supplier
end

"""firm ขอกู้ทีละราย จาก bank ที่สุ่มเจอ เริ่มที่ดอกเบี้ยต่ำสุด (Plan.md §5.3)"""
function match_credit(borrowers::Vector{Int}, need::Vector{Float64}, candidates::Matrix{Int},
                      rates::Matrix{Float64}, service_room::Vector{Float64},
                      leverage_room::Vector{Float64}, capacity::Vector{Float64},
                      share::Vector{Float64})
    room = copy(capacity)
    n_cand = size(candidates, 1)
    max_loans = length(borrowers) * n_cand
    lf = Vector{Int}(undef, max_loans)
    lb = Vector{Int}(undef, max_loans)
    la = Vector{Float64}(undef, max_loans)
    lr = Vector{Float64}(undef, max_loans)
    order = Vector{Int}(undef, n_cand)
    n_loans = 0
    tiny = 1e-12
    @inbounds for j in eachindex(borrowers)
        firm = borrowers[j]
        n_order = 0
        for z in 1:n_cand
            dup = false
            for i in 1:n_order
                if candidates[order[i], firm] == candidates[z, firm]
                    dup = true
                    break
                end
            end
            dup && continue
            pos = n_order + 1
            while pos > 1 && rates[order[pos-1], firm] > rates[z, firm]
                order[pos] = order[pos-1]
                pos -= 1
            end
            order[pos] = z
            n_order += 1
        end
        remaining = need[firm]
        lev = leverage_room[firm]
        svc = service_room[firm]
        fshare = share[firm]
        for i in 1:n_order
            remaining <= tiny && break
            z = order[i]
            bank = candidates[z, firm]
            rate = rates[z, firm]
            amount = min(remaining, lev, room[bank])
            isfinite(svc) && (amount = min(amount, svc / (rate + fshare)))
            if amount > tiny
                room[bank] -= amount
                remaining -= amount
                lev -= amount
                svc -= amount * (rate + fshare)
                n_loans += 1
                lf[n_loans] = firm
                lb[n_loans] = bank
                la[n_loans] = amount
                lr[n_loans] = rate
            end
        end
    end
    return resize!(lf, n_loans), resize!(lb, n_loans), resize!(la, n_loans), resize!(lr, n_loans)
end
