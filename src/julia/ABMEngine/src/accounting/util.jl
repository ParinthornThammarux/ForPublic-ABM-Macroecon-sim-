# ตัวช่วยพื้นฐานของ accounting: exception, การ broadcast/ตรวจ input และ primitive การบวกแบบเดียวกับ numpy
# (`np.bincount`, `np.add.at`, `np.maximum/minimum`) ทุกอันบวกตามลำดับ index เหมือน numpy จึงได้ทุกบิตเท่ากัน
# index ของ agent/loan ใน Julia เป็น 1-based (Python เป็น 0-based: แปลงที่ขอบเขต test/engine เท่านั้น)

"""ชนิดของ error ตรงกับชื่อ class ของ Python (`ValueError`, `IndexError`, `InsufficientFundsError`)
เพื่อให้ test เทียบ "พังด้วยเหตุผลเดียวกัน" ได้ และ state ต้องไม่เปลี่ยนเมื่อ error (atomic)"""
struct ValueError <: Exception
    msg::String
end
struct IndexError <: Exception
    msg::String
end
struct InsufficientFundsError <: Exception
    msg::String
end
for T in (:ValueError, :IndexError, :InsufficientFundsError)
    @eval Base.showerror(io::IO, e::$T) = print(io, $(string(T)), ": ", e.msg)
end

"""ยอมให้ยอดคงเหลือติดลบได้ไม่เกินความคลาดเคลื่อนของ float64 (ค่าคงที่เชิงตัวเลข = BALANCE_RTOL ของ Python)"""
const BALANCE_RTOL = 1e-9

# numpy: maximum(x, y) = (x >= y || isnan(x)) ? x : y  (ต่างจาก Julia ตรงที่เลขศูนย์มีเครื่องหมาย)
npmax(x::Float64, y::Float64) = (x >= y || isnan(x)) ? x : y
npmin(x::Float64, y::Float64) = (x <= y || isnan(x)) ? x : y

"""`np.bincount(index, weights, minlength=n)`: บวกตามลำดับ k (ไม่ใช่ pairwise)"""
function bincount(index::AbstractVector{Int}, weights::AbstractVector{Float64}, n::Int)
    out = zeros(n)
    @inbounds for k in eachindex(index)
        out[index[k]] += weights[k]
    end
    return out
end

"""`np.bincount(index, minlength=n)` แบบนับจำนวน (ชนิดจำนวนเต็ม)"""
function bincount(index::AbstractVector{Int}, n::Int)
    out = zeros(Int, n)
    @inbounds for k in eachindex(index)
        out[index[k]] += 1
    end
    return out
end

"""`target[index[k]] += values[k]` ตามลำดับ k (`np.add.at` / `scatter_add`) ตรวจ index ก่อนแก้ target"""
function scatter_add!(target::AbstractVector{Float64}, index::AbstractVector{Int},
                      values::AbstractVector{Float64})
    isempty(index) && return target
    lo, hi = extrema(index)
    (lo < 1 || hi > length(target)) &&
        throw(IndexError("index อยู่นอกช่วง 1..$(length(target)) (ได้ $lo..$hi)"))
    @inbounds for k in eachindex(index)
        target[index[k]] += values[k]
    end
    return target
end

"""แปลง input เป็นเวกเตอร์ Int (index 1-based) รับ scalar ได้"""
asindex(x::Integer) = Int[x]
asindex(x::AbstractVector{<:Integer}) = collect(Int, x)

"""จำนวนเงิน float64 finite และไม่ติดลบ (`allow_zero=false` = ต้อง > 0)"""
function as_amount(amount::AbstractVector{Float64}; allow_zero::Bool=true)
    all(isfinite, amount) || throw(ValueError("amount ต้องเป็นจำนวนจำกัด (ห้าม NaN/inf)"))
    if any(<(0.0), amount) || (!allow_zero && any(==(0.0), amount))
        throw(ValueError("amount ต้อง" * (allow_zero ? "ไม่ติดลบ" : "มากกว่า 0")))
    end
    return amount
end
as_amount(x::Real; allow_zero::Bool=true) = as_amount(Float64[x]; allow_zero)

"""`broadcast_1d`: ขนาด 1 ขยายเป็นขนาดของตัวอื่น ขนาดที่ไม่ใช่ 1 ต้องเท่ากัน (ขนาด 0 กับ 1 → 0)

array ที่เป็น `Vector` และขนาดตรงอยู่แล้วคืนตัวเดิมไม่ copy (ผู้เรียกทุกตัวใน accounting/ อ่านผลอย่างเดียว ไม่แก้ในที่เดิม:
`transfer!` `repay!` `originate!` ฯลฯ) ชนิดอื่น (view, range) ยัง `collect` เป็น `Vector` เหมือนเดิม: สมุดเงินกู้ครัวเรือนมี
~100,000 แถว การ copy 3 ตัวต่อครั้งต่อ call × หลาย call ต่อไตรมาสเป็น allocation หลักของ step 8"""
function broadcast_1d(arrays::AbstractVector...)
    sizes = unique(filter(!=(1), collect(length.(arrays))))
    length(sizes) > 1 && throw(ValueError("ขนาดอาร์เรย์ broadcast กันไม่ได้: $(collect(length.(arrays)))"))
    n = isempty(sizes) ? 1 : sizes[1]
    return map(a -> length(a) == n ? (a isa Vector ? a : collect(a)) : fill(a[1], n), arrays)
end

"""index เรียงจากน้อยไปมากแบบเข้มงวด (จึงไม่ซ้ำ) หรือไม่: loop เดียว ไม่สร้าง array"""
function strictly_increasing(index::AbstractVector{Int})
    @inbounds for k in 2:length(index)
        index[k-1] < index[k] || return false
    end
    return true
end

"""ยอดรวมที่จะหักต่อ agent ต้องไม่เกินยอดคงเหลือ (index ซ้ำรวมก่อนเทียบ) ไม่แก้ balance ใดๆ

ทางลัด: index เรียงเข้มงวด (เช่น `active_ids` ของสมุดเงินกู้) = ไม่ซ้ำ ยอดต่อ agent คือ `0.0 + amount[k]` ตรงๆ
(`bincount` เริ่มจาก 0.0) ได้ผลและ agent ที่รายงานเหมือนเดิมทุกกรณี (เดินตามลำดับ agent เหมือนกัน เสมอกันเลือกตัวแรก)
โดยไม่ต้องสร้าง `total`/`touched` ยาวเท่าจำนวน agent"""
function require_balance(balance::AbstractVector{Float64}, index::AbstractVector{Int},
                         amount::AbstractVector{Float64}, label::AbstractString)
    isempty(index) && return
    if strictly_increasing(index)
        worst, worst_gap, worst_total = 0, -Inf, 0.0
        @inbounds for k in eachindex(index)
            a = index[k]
            available = balance[a]
            total_a = 0.0 + amount[k]
            shortfall = total_a - available
            limit = BALANCE_RTOL * npmax(1.0, abs(available))
            if shortfall > limit && shortfall - limit > worst_gap
                worst, worst_gap, worst_total = a, shortfall - limit, total_a
            end
        end
        worst > 0 && throw(InsufficientFundsError(
            "$label $(worst - 1): ต้องการ $worst_total แต่มี $(balance[worst])"))
        return nothing
    end
    total = zeros(length(balance))
    touched = falses(length(balance))
    @inbounds for k in eachindex(index)
        a = index[k]
        total[a] += amount[k]
        touched[a] = true
    end
    worst = 0
    worst_gap = -Inf
    @inbounds for a in 1:length(balance)
        touched[a] || continue
        available = balance[a]
        shortfall = total[a] - available
        limit = BALANCE_RTOL * npmax(1.0, abs(available))
        if shortfall > limit && shortfall - limit > worst_gap
            worst, worst_gap = a, shortfall - limit
        end
    end
    worst > 0 && throw(InsufficientFundsError(
        "$label $(worst - 1): ต้องการ $(total[worst]) แต่มี $(balance[worst])"))
    return nothing
end

"""`np.mean(a)` ของเวกเตอร์ float64: ผลรวมแบบ pairwise หารด้วยจำนวนสมาชิก"""
npmean(a::AbstractVector{Float64}) = npsum(a) / length(a)

"""`np.median(a)` ของเวกเตอร์ float64 ที่ไม่มี NaN: คี่ = ค่ากลาง, คู่ = ค่าเฉลี่ยของสองค่ากลาง"""
function npmedian(a::AbstractVector{Float64})
    n = length(a)
    n == 0 && return NaN
    sorted = sort(a)
    isodd(n) && return sorted[(n + 1) ÷ 2]
    return npsum([sorted[n ÷ 2], sorted[n ÷ 2 + 1]]) / 2
end
