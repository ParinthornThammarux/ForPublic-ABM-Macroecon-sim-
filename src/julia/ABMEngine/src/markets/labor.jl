# ตลาดแรงงาน (src/abm/markets/labor.py, matching.py `match_labor_reference`, Plan.md §4 step 4, §5.2)

"""จำนวนพนักงานของแต่ละ firm (ไม่นับข้าราชการและคนว่างงาน)"""
private_workforce(employer::Vector{Int}, n_firms::Int) = bincount(filter(>=(1), employer), n_firms)

"""firm ที่มีพนักงานเกิน N^d ปลดส่วนเกินโดยสุ่มเลือก: ภายในแต่ละ firm คนที่ priority สูงสุดถูกปลดก่อน

`cost`/`budget` (§5.18.6, ไม่บังคับ): ค่าจ้างรายคนและวงเงินค่าจ้างรวมของ firm คนที่ทำให้ค่าจ้างรวมเกินวงเงินถูกปลดด้วย

เรียงตาม (firm, priority) แบบเสถียร (= `np.lexsort`) แล้วหาอันดับของแต่ละคนใน firm เดียวกัน คืน mask ของ HH
"""
function select_workers_to_fire(employer::Vector{Int}, labor_demand::Vector{Int},
                                priority::Vector{Float64};
                                cost::Union{Nothing,Vector{Float64}}=nothing,
                                budget::Union{Nothing,Vector{Float64}}=nothing)
    fired = falses(length(employer))
    workers = findall(>=(1), employer)
    isempty(workers) && return fired
    sorted = workers[sortperm(workers; by=w -> (employer[w], priority[w]), alg=MergeSort)]
    first_of_firm = 1
    kept, payroll = 0, 0.0
    for k in eachindex(sorted)
        firm = employer[sorted[k]]
        k > 1 && employer[sorted[k-1]] != firm && (first_of_firm = k; kept = 0; payroll = 0.0)
        if kept >= labor_demand[firm]
            fired[sorted[k]] = true
        elseif cost !== nothing && payroll + cost[sorted[k]] > budget[firm]
            fired[sorted[k]] = true  # จ่ายค่าจ้างคนนี้ไม่ไหว (§5.18.6) ข้ามไปดูคนถัดไปที่อาจถูกกว่า
        else
            kept += 1
            cost === nothing || (payroll += cost[sorted[k]])
        end
    end
    return fired
end

"""คนว่างงานแต่ละคน (ตามลำดับ) รับข้อเสนอค่าจ้างสูงสุดที่ ≥ reservation wage ในกลุ่มที่สุ่มได้

`samples` คือเมทริกซ์ (Z, n_households) ของ firm ที่แต่ละคนสุ่มดู ค่าจ้างเท่ากันเลือกตัวที่สุ่มได้ก่อน
คืน firm ที่จ้างแต่ละคน (0 = ไม่ได้งาน) ไม่แก้ `vacancies`

`skill` (§5.18.6): ค่าจ้างที่คนนั้นได้ = ข้อเสนอ × ทักษะ จึงรับข้อเสนอเมื่อ offer·s ≥ reservation แต่ยังเลือก firm
ที่ข้อเสนอสูงสุด (ลำดับเหมือนกันทุกคน) `nothing` = ทุกคนมีทักษะ 1 เหมือนเดิมทุกบิต
`payroll_room` (§5.18.6): วงเงินค่าจ้างที่เหลือของแต่ละ firm: ไม่จ้างคนที่แพงเกินวงเงิน (บันทึก firm ที่ติดเพดานใน `blocked`)
"""
function match_labor(searchers::Vector{Int}, samples::Matrix{Int}, reservation_wage::Vector{Float64},
                     wage_offer::Vector{Float64}, vacancies::Vector{Int};
                     skill::Union{Nothing,Vector{Float64}}=nothing,
                     payroll_room::Union{Nothing,Vector{Float64}}=nothing,
                     blocked::Union{Nothing,Vector{Bool}}=nothing)
    open_slots = copy(vacancies)
    room = payroll_room === nothing ? nothing : copy(payroll_room)
    hired = zeros(Int, length(searchers))
    @inbounds for j in eachindex(searchers)
        h = searchers[j]
        reservation = reservation_wage[h]
        own_skill = skill === nothing ? 1.0 : skill[h]  # ทักษะ (§5.18.6): ค่าจ้างที่ได้ = ข้อเสนอ × ทักษะ
        best = 0
        best_wage = -Inf
        for z in 1:size(samples, 1)
            firm = samples[z, h]
            offer = wage_offer[firm]
            if open_slots[firm] > 0 && offer * own_skill >= reservation && offer > best_wage
                if room !== nothing && offer * own_skill > room[firm]
                    blocked === nothing || (blocked[firm] = true)  # firm จ่ายคนนี้ไม่ไหว (§5.18.6)
                    continue
                end
                best = firm
                best_wage = offer
            end
        end
        if best > 0
            hired[j] = best
            open_slots[best] -= 1
            room === nothing || (room[best] -= best_wage * own_skill)
        end
    end
    return hired
end

"""หน่วยทักษะที่แต่ละ firm ใช้จริง Σ s_h ของลูกจ้างเอกชน (§5.18.6) ไม่มีทักษะ = จำนวนพนักงาน"""
effective_workers(employer::Vector{Int}, ::Nothing, n_workers::Vector{Int}) = Float64.(n_workers)
function effective_workers(employer::Vector{Int}, skill::Vector{Float64}, n_workers::Vector{Int})
    private = findall(>=(1), employer)
    return bincount(employer[private], skill[private], length(n_workers))
end

"""ทักษะเฉลี่ยของพนักงานแต่ละ firm (§5.18.6): firm ใช้วางแผนจำนวนหัวที่ต้องจ้างและต้นทุนต่อหัว
firm ที่ไม่มีพนักงานใช้ 1 (ค่าเฉลี่ยของประชากร) คืน `nothing` เมื่อไม่มีทักษะ (เหมือนเดิมทุกบิต)"""
mean_skill_by_firm(employer::Vector{Int}, ::Nothing, n_workers::Vector{Int}) = nothing
function mean_skill_by_firm(employer::Vector{Int}, skill::Vector{Float64}, n_workers::Vector{Int})
    units = effective_workers(employer, skill, n_workers)
    return [n > 0 ? u / n : 1.0 for (u, n) in zip(units, n_workers)]
end
