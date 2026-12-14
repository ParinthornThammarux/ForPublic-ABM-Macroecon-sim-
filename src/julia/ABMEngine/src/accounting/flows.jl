# Sector, FlowType, RevaluationType และ accumulator (src/abm/accounting/flows.py, Plan.md §3.2)
#
# Sector เป็นโครงสร้างตายตัวของโมเดล (ค่าเท่ากับ Python + 1) ส่วน FlowType / route / RevaluationType
# **อ่านจาก contract ที่ Python ส่งออก** (`contract.txt`) ไม่พิมพ์ซ้ำในโค้ด Julia (golden rule ข้อ 2, 6)

const HOUSEHOLD = 1
const FIRM = 2
const BANK = 3
const GOVERNMENT = 4
const CENTRAL_BANK = 5
const REST_OF_WORLD = 6
const N_SECTORS = 6
const SECTOR_NAMES = ("HOUSEHOLD", "FIRM", "BANK", "GOVERNMENT", "CENTRAL_BANK", "REST_OF_WORLD")
const SECTOR_LABELS = ("Households", "Firms", "Banks", "Government", "Central Bank", "Rest of World")
const SINGLE_AGENT_SECTORS = (GOVERNMENT, CENTRAL_BANK, REST_OF_WORLD)

"""flow, route และ revaluation ที่ Python กำหนด (`FlowType`, `FLOW_ROUTES`, `RevaluationType`)"""
struct Contract
    flow_names::Vector{String}
    flow_labels::Vector{String}
    routes::Array{Bool,3}          # [flow, ผู้จ่าย, ผู้รับ]
    reval_names::Vector{String}
    reval_financial::Vector{Bool}
end

flow_index(c::Contract, name::AbstractString) = findfirst(==(name), c.flow_names)::Int
reval_index(c::Contract, name::AbstractString) = findfirst(==(name), c.reval_names)::Int

"""อ่าน contract จากไฟล์ (รูปแบบบรรทัด: ดู `parse_contract`)"""
load_contract(path::AbstractString) = parse_contract(read(path, String))

"""แปลง contract จากข้อความ (บรรทัด: `sector|i|NAME|Label`, `flow|i|NAME|Label|p>q,p>q`, `reval|i|NAME|0/1`)"""
function parse_contract(text::AbstractString)
    sectors = String[]
    flows = Tuple{String,String,Vector{Tuple{Int,Int}}}[]
    revals = Tuple{String,Bool}[]
    for line in split(text, '\n')
        isempty(strip(line)) && continue
        f = split(line, '|')
        if f[1] == "sector"
            push!(sectors, f[3])
        elseif f[1] == "flow"
            pairs = isempty(f[5]) ? Tuple{Int,Int}[] :
                    [(parse(Int, p[1]) + 1, parse(Int, p[2]) + 1) for p in split.(split(f[5], ','), '>')]
            push!(flows, (f[3], f[4], pairs))
        elseif f[1] == "reval"
            push!(revals, (f[3], f[4] == "1"))
        end
    end
    sectors == collect(SECTOR_NAMES) ||
        error("sector ใน contract ไม่ตรงกับ Julia: $sectors (เพิ่ม sector ต่อท้ายทั้งสองฝั่งพร้อมกัน)")
    routes = falses(length(flows), N_SECTORS, N_SECTORS)
    for (i, (_, _, pairs)) in enumerate(flows), (p, q) in pairs
        routes[i, p, q] = true
    end
    return Contract(first.(flows), getindex.(flows, 2), Array{Bool,3}(routes),
                    first.(revals), last.(revals))
end

"""ยอดสะสมต่อ period แยกตามประเภท (flow/revaluation) และราย agent ของแต่ละ sector: data[sector][kind, agent]"""
struct SectorAccumulator
    n_kinds::Int
    data::Vector{Matrix{Float64}}
end

SectorAccumulator(n_kinds::Int, sizes) = SectorAccumulator(n_kinds, [zeros(n_kinds, n) for n in sizes])

"""บวก amount (มีเครื่องหมาย) เข้า (kind, agent) ตามลำดับ k"""
function add!(acc::SectorAccumulator, kind::Int, sector::Int, index::AbstractVector{Int},
              amount::AbstractVector{Float64})
    m = acc.data[sector]
    isempty(index) && return acc
    lo, hi = extrema(index)
    (lo < 1 || hi > size(m, 2)) && throw(IndexError("index อยู่นอกช่วง 1..$(size(m, 2))"))
    @inbounds for k in eachindex(index)
        m[kind, index[k]] += amount[k]
    end
    return acc
end

reset!(acc::SectorAccumulator) = (foreach(m -> fill!(m, 0.0), acc.data); acc)
