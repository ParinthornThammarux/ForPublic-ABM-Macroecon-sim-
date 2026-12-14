# ตลาดเงินฝาก (src/abm/markets/deposit.py, Plan.md §4 step 11) และตลาด bill รัฐบาล (markets/bonds.py, step 12)

"""แต่ละ agent สุ่มดู bank หลายแห่ง ถ้ารายที่ให้ดอกเบี้ยสูงสุดสูงกว่า bank เดิม ย้ายด้วยความน่าจะเป็น
1 − exp(ε (r_old − r_new) / r_new) (ไม่ย้ายไปรายที่ให้น้อยกว่าหรือเท่ากัน)

`candidates` เป็นเมทริกซ์ (Z, n_agents) ของ bank 1-based รายที่ดอกเบี้ยสูงสุดเท่ากันเลือกรายที่สุ่มเจอก่อน
(= `np.argmax`) คืน bank ใหม่ของทุก agent
"""
function choose_deposit_bank(current::Vector{Int}, candidates::Matrix{Int}, switch_draw::Vector{Float64},
                             deposit_rate::Vector{Float64}, intensity::Float64)
    chosen = copy(current)
    for agent in eachindex(current)
        best_bank = candidates[1, agent]
        best_rate = deposit_rate[best_bank]
        for c in 2:size(candidates, 1)
            rate = deposit_rate[candidates[c, agent]]
            if rate > best_rate
                best_bank, best_rate = candidates[c, agent], rate
            end
        end
        old_rate = deposit_rate[current[agent]]
        best_rate > old_rate || continue
        probability = 1.0 - exp(intensity * (old_rate - best_rate) / best_rate)
        switch_draw[agent] < probability && (chosen[agent] = best_bank)
    end
    return chosen
end

"""แบ่ง bill ที่รัฐออก: bank ซื้อก่อนตามความต้องการ (pro rata ถ้าเกินที่ออก) CB ซื้อส่วนที่เหลือ"""
function allocate_bills(issue::Float64, bank_demand::Vector{Float64})
    issue < 0 && throw(ValueError("issue ต้องไม่ติดลบ ได้ $issue"))
    demand = npmax.(bank_demand, 0.0)
    total = npsum(demand)
    total <= issue && return demand, issue - total
    return demand .* (issue / total), 0.0
end
