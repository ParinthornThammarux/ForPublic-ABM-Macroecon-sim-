"""RNG ที่ให้เลขเดียวกับ `np.random.Generator(np.random.PCG64(SeedSequence(seed, spawn_key=key)))`

ทำไมต้องตรงทุกบิต: core ของ Python ผูกเลขสุ่มกับ (component, period, agent) ผ่าน `SeedSequence`
(`src/abm/rng.py`, Plan.md §6.1 ข้อ 7) ถ้า Julia ได้เลขเดียวกัน การ port แต่ละ step ตรวจได้ว่า "ผลต่าง = 0"
แทนที่จะต้องเทียบเชิงสถิติ และ common random numbers ระหว่าง baseline กับ scenario ยังใช้ได้เหมือนเดิม

รองรับเฉพาะเมธอดที่ core ใช้: `random`, `uniform`, `integers` (int64, ปลายบนไม่รวม), `permutation`
(`normal` ใช้ที่ init เท่านั้น ซึ่งยังอยู่ที่ Python) อ้างอิงอัลกอริทึมจาก numpy 2.5 (`bit_generator.pyx`,
`pcg64.c`, `distributions.c`) และถูกตรึงด้วย test เทียบกับ numpy จริง (`test/runtests.jl`)
numpy ไม่รับประกัน stream ข้ามเวอร์ชัน (NEP 19): `uv.lock` pin เวอร์ชันและ test จะพังถ้าเปลี่ยน
"""
module NumpyRNG

export PCG64, seed_sequence_pool, make_generator, next_uint64!, next_uint32!, next_double!,
       random!, uniform!, normals!, integers!, permutation!

# ---------- SeedSequence (uint32 ทั้งหมด wrap-around) ----------

const INIT_A = 0x43b0d7e5
const MULT_A = 0x931e8875
const INIT_B = 0x8b51f9dd
const MULT_B = 0x58f38ded
const MIX_MULT_L = 0xca01f9dd
const MIX_MULT_R = 0x4973f715
const XSHIFT = 16
const POOL_SIZE = 4

"""จำนวนเต็มไม่ติดลบ → คำ uint32 แบบ little-endian (0 → [0]) ตาม `_coerce_to_uint32_array`"""
function coerce_uint32(x::Integer)
    x >= 0 || throw(ArgumentError("ต้องไม่ติดลบ"))
    v = UInt128(x)
    words = UInt32[]
    while v > 0
        push!(words, UInt32(v & 0xffffffff))
        v >>= 32
    end
    isempty(words) && push!(words, 0x00000000)
    return words
end

mutable struct HashConst
    value::UInt32
end

function hashmix(value::UInt32, hc::HashConst)
    value ⊻= hc.value
    hc.value *= MULT_A
    value *= hc.value
    value ⊻= value >> XSHIFT
    return value
end

function mix(x::UInt32, y::UInt32)
    r = MIX_MULT_L * x - MIX_MULT_R * y
    r ⊻= r >> XSHIFT
    return r
end

"""pool 4 คำของ `SeedSequence(seed, spawn_key=spawn_key)` (pool_size = 4)"""
function seed_sequence_pool(seed::Integer, spawn_key::Tuple=())
    run_entropy = coerce_uint32(seed)
    spawn_entropy = UInt32[]
    for k in spawn_key
        append!(spawn_entropy, coerce_uint32(k))
    end
    if !isempty(spawn_entropy) && length(run_entropy) < POOL_SIZE
        append!(run_entropy, zeros(UInt32, POOL_SIZE - length(run_entropy)))
    end
    entropy = vcat(run_entropy, spawn_entropy)
    mixer = zeros(UInt32, POOL_SIZE)
    hc = HashConst(INIT_A)
    for i in 1:POOL_SIZE
        mixer[i] = hashmix(i <= length(entropy) ? entropy[i] : 0x00000000, hc)
    end
    for i_src in 1:POOL_SIZE, i_dst in 1:POOL_SIZE
        i_src == i_dst && continue
        mixer[i_dst] = mix(mixer[i_dst], hashmix(mixer[i_src], hc))
    end
    for i_src in (POOL_SIZE + 1):length(entropy), i_dst in 1:POOL_SIZE
        mixer[i_dst] = mix(mixer[i_dst], hashmix(entropy[i_src], hc))
    end
    return mixer
end

"""`generate_state(n_words, np.uint64)`: คำ uint32 สองคำต่อหนึ่งคำ uint64 (คำต่ำก่อน)"""
function generate_state_uint64(pool::Vector{UInt32}, n_words::Int)
    n32 = 2 * n_words
    hc = HashConst(INIT_B)
    state32 = Vector{UInt32}(undef, n32)
    for i in 1:n32
        data = pool[mod1(i, POOL_SIZE)]
        data ⊻= hc.value
        hc.value *= MULT_B
        data *= hc.value
        data ⊻= data >> XSHIFT
        state32[i] = data
    end
    return [UInt64(state32[2i-1]) | (UInt64(state32[2i]) << 32) for i in 1:n_words]
end

# ---------- PCG64 (XSL-RR 128/64) ----------

const PCG_MULT = (UInt128(0x2360ED051FC65DA4) << 64) | UInt128(0x4385DF649FCCF645)

mutable struct PCG64
    state::UInt128
    inc::UInt128
    has_uint32::Bool
    uinteger::UInt32
end

step!(g::PCG64) = (g.state = g.state * PCG_MULT + g.inc; nothing)

function PCG64(seed::Integer, spawn_key::Tuple=())
    val = generate_state_uint64(seed_sequence_pool(seed, spawn_key), 4)
    initstate = (UInt128(val[1]) << 64) | UInt128(val[2])
    initseq = (UInt128(val[3]) << 64) | UInt128(val[4])
    g = PCG64(UInt128(0), (initseq << 1) | UInt128(1), false, 0x00000000)
    step!(g)
    g.state += initstate
    step!(g)
    return g
end

"""generator ของ (stream, period[, agent]) เหมือน `RngStreams.generator` (`src/abm/rng.py`)"""
function make_generator(seed::Integer, stream::Integer, period::Integer, agent=nothing)
    key = agent === nothing ? (stream, period) : (stream, period, agent)
    return PCG64(seed, key)
end

function next_uint64!(g::PCG64)
    step!(g)
    s = g.state
    value = UInt64(s >> 64) ⊻ UInt64(s & typemax(UInt64))
    rot = UInt64(s >> 122)
    return (value >> rot) | (value << ((-rot) & 63))
end

function next_uint32!(g::PCG64)
    if g.has_uint32
        g.has_uint32 = false
        return g.uinteger
    end
    next = next_uint64!(g)
    g.has_uint32 = true
    g.uinteger = UInt32(next >> 32)
    return UInt32(next & 0xffffffff)
end

next_double!(g::PCG64) = Float64(next_uint64!(g) >> 11) * (1.0 / 9007199254740992.0)

# ---------- เมธอดของ Generator ----------

"""`rng.random(size)`: ผลเป็น Array ที่ลำดับ C-order ของ numpy (คืนเวกเตอร์ยาว prod(size) เรียงตามลำดับที่ดึง)"""
random!(g::PCG64, n::Integer) = [next_double!(g) for _ in 1:n]

"""`rng.uniform(low, high, size)` = low + (high − low) · random()"""
function uniform!(g::PCG64, low::Real, high::Real, n::Integer)
    range = Float64(high) - Float64(low)
    return [Float64(low) + range * next_double!(g) for _ in 1:n]
end

function bounded_lemire_uint32!(g::PCG64, rng::UInt32)
    rng_excl = UInt64(rng) + 1
    m = UInt64(next_uint32!(g)) * rng_excl
    leftover = m & 0xffffffff
    if leftover < rng_excl
        threshold = (UInt64(typemax(UInt32)) - UInt64(rng)) % rng_excl
        while leftover < threshold
            m = UInt64(next_uint32!(g)) * rng_excl
            leftover = m & 0xffffffff
        end
    end
    return UInt32(m >> 32)
end

function bounded_lemire_uint64!(g::PCG64, rng::UInt64)
    rng_excl = rng + 1
    m = UInt128(next_uint64!(g)) * UInt128(rng_excl)
    leftover = UInt64(m & typemax(UInt64))
    if leftover < rng_excl
        threshold = (typemax(UInt64) - rng) % rng_excl
        while leftover < threshold
            m = UInt128(next_uint64!(g)) * UInt128(rng_excl)
            leftover = UInt64(m & typemax(UInt64))
        end
    end
    return UInt64(m >> 64)
end

"""`rng.integers(low, high, size)` (int64, ปลายบนไม่รวม) ช่วงกว้าง 1 ไม่ดึงเลขสุ่มเลย"""
function integers!(g::PCG64, low::Integer, high::Integer, n::Integer)
    high > low || throw(ArgumentError("high ต้องมากกว่า low"))
    rng = UInt64(high - low - 1)
    out = Vector{Int64}(undef, n)
    if rng == 0
        fill!(out, Int64(low))
    elseif rng <= 0xffffffff
        r32 = UInt32(rng)
        for i in 1:n
            out[i] = Int64(low) + Int64(bounded_lemire_uint32!(g, r32))
        end
    else
        for i in 1:n
            out[i] = Int64(low) + Int64(bounded_lemire_uint64!(g, rng))
        end
    end
    return out
end

"""`random_interval(max)`: สุ่ม [0, max] ด้วย mask + rejection (ใช้ใน shuffle)"""
function random_interval!(g::PCG64, max::UInt64)
    max == 0 && return UInt64(0)
    mask = max
    mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4
    mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32
    if max <= 0xffffffff
        value = UInt64(next_uint32!(g)) & mask
        while value > max
            value = UInt64(next_uint32!(g)) & mask
        end
    else
        value = next_uint64!(g) & mask
        while value > max
            value = next_uint64!(g) & mask
        end
    end
    return value
end

"""N(0, 1) ด้วย Box–Muller จาก `random!` (**ไม่ตรง numpy**: ใช้กับตัวเลือก sub-agent ที่เพิ่มหลัง freeze เท่านั้น
ซึ่งไม่มี golden ของ Python core) ดึง 2 ค่าต่อ 1 ผล เสมอ เพื่อให้จำนวนเลขที่ใช้คงที่ต่อ agent (CRN)"""
function normals!(g::PCG64, n::Integer)
    out = Vector{Float64}(undef, n)
    for i in 1:n
        u1 = next_double!(g)
        u2 = next_double!(g)
        out[i] = sqrt(-2.0 * log(1.0 - u1)) * cos(2.0 * pi * u2)  # 1 − u1 ∈ (0, 1] กัน log(0)
    end
    return out
end

"""`rng.permutation(n)`: Fisher–Yates ถอยหลัง ค่าเป็น 0-based ตาม numpy (บวก 1 เองเมื่อใช้เป็น index)"""
function permutation!(g::PCG64, n::Integer)
    x = collect(Int64, 0:(n - 1))
    for i in (n - 1):-1:1
        j = Int(random_interval!(g, UInt64(i)))
        i == j && continue
        x[i + 1], x[j + 1] = x[j + 1], x[i + 1]
    end
    return x
end

end # module
