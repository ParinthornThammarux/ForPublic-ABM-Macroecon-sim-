# ตัวช่วยร่วมของ step (src/abm/steps.py)

"""ส่วนของโมเดลที่ Julia ยังไม่ port (Plan.md §1.5 M6) ชนิดเฉพาะเพื่อให้ worker รายงานเป็น "unsupported" แยกจาก
ข้อผิดพลาดอื่น (ผู้เรียกที่ใช้ engine ได้ทั้งสองแบบ เช่น experiments, ตัดสินใจกลับไปใช้ Python ได้)"""
struct UnsupportedFeature <: Exception
    message::String
end

Base.showerror(io::IO, e::UnsupportedFeature) = print(io, e.message)

"""ส่วนของโมเดลที่ Julia ยังไม่ port: ต้อง fail ชัดเจน ห้ามรันต่อโดยผลผิด (Plan.md §1.5 M6)"""
unsupported(feature::AbstractString, milestone::AbstractString="M6") =
    throw(UnsupportedFeature("ยังไม่ได้ port: $feature (Plan.md §1.5 $milestone)"))

"""id ของ flow ตามชื่อ (contract ที่ Python ส่งมา)"""
flow(m, name::Symbol) = flow_index(m.ledger.contract, String(name))

everyone(n::Int) = collect(1:n)

"""ลำดับ index ที่เรียงตามค่า (เสถียร: ค่าเท่ากันคงลำดับเดิม) = `np.argsort(x, kind="stable")`"""
stable_argsort(x::AbstractVector{Float64}) = sortperm(x; alg=MergeSort)

"""ชุดตัวเลือกคู่ค้าที่สุ่ม: numpy `rng.integers(low, high, (n, z))` (C-order) เป็นเมทริกซ์ (z, n) ของ index 1-based"""
function draw_candidates(g, low::Int, high::Int, n::Int, z::Int)
    return reshape(integers!(g, low, high, n * z) .+ 1, z, n)
end
