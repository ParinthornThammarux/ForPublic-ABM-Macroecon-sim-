# ModelState → dump แบบแบน (ชื่อ → array/ค่าเดี่ยว) และ digest ของ dump
#
# รูปแบบ digest ตรึงโดย golden fixture (`tests/engine/golden_python_core/runs/*.digests` สร้างจาก Python core ที่ tag
# `python-core-final`) และ test ค่าตรึงใน test/runtests.jl อย่าเปลี่ยนรูปแบบ byte:
# - array ของ index ลบ 1 กลับเป็นค่าแบบ Python; array หลายมิติเขียนแบบ C-order (row-major)
# - SHA-256 ของรายการเรียงตามชื่อ: ชื่อ, 0x00, ชนิด, ข้อมูล
#   array: "F"/"I"/"B", ndim (1 byte), แต่ละมิติ (int64), ข้อมูล
#   ค่าเดี่ยว: "f"+float64 | "i"+int64 | "b"+1 byte | "s"+ความยาว(int64)+UTF-8 | "n"
# - float: −0.0 → 0.0 และ NaN ทุกแบบ → NaN แบบเดียว (เครื่องหมายของศูนย์และ NaN ไม่มีผลต่อโมเดล)

struct Flat
    arrays::Dict{String,Array}
    scalars::Dict{String,Tuple{String,Any}}   # ชื่อ → (tag, ค่า)
end

Flat() = Flat(Dict{String,Array}(), Dict{String,Tuple{String,Any}}())

scalar_tag(::Nothing) = "none"
scalar_tag(::Bool) = "b1"
scalar_tag(::Integer) = "i8"
scalar_tag(::AbstractFloat) = "f8"
scalar_tag(::AbstractString) = "str"

function flat_scalar!(flat::Flat, name::AbstractString, value)
    (haskey(flat.arrays, name) || haskey(flat.scalars, name)) && error("ชื่อ $name ซ้ำใน dump")
    flat.scalars[String(name)] = (scalar_tag(value), value)
end

function flat_array!(flat::Flat, name::AbstractString, data::AbstractArray)
    (haskey(flat.arrays, name) || haskey(flat.scalars, name)) && error("ชื่อ $name ซ้ำใน dump")
    flat.arrays[String(name)] = name in INDEX_ARRAYS ? data .- 1 : copy(data)
end

"""field ที่เพิ่มหลัง freeze (sub-agent: Plan.md §5.18) ไม่อยู่ใน golden digest ของ Python core: ไม่ dump เมื่อเป็น
`nothing` (ตัวเลือกปิด) เพื่อให้ digest เดิมตรงทุกบิต เปิดเมื่อไหร่ค่าอยู่ใน dump ตามปกติ"""
const POST_FREEZE_FIELDS = Set(["banks.loan_spread_offset", "households.skill", "households.skill_base", "firms.payroll_budget",
                                "firms.equity_q", "firms.equity_premium", "firms.dividend_expected",
                                "firms.loss_streak"])

"""เพิ่มทุก field ของ struct ภายใต้ชื่อ `prefix.<field>` (field ที่เป็น `nothing` = ค่าเดี่ยว None)"""
function flat_struct!(flat::Flat, prefix::AbstractString, obj)
    for name in fieldnames(typeof(obj))
        value = getfield(obj, name)
        full = "$prefix.$name"
        value === nothing && full in POST_FREEZE_FIELDS && continue
        value isa AbstractArray ? flat_array!(flat, full, value) : flat_scalar!(flat, full, value)
    end
end

function flat_config!(flat::Flat, prefix::AbstractString, config, interventions)
    for section in keys(config), field in keys(config[section])
        flat_scalar!(flat, "$prefix.$section.$field", config[section][field])
    end
    flat_scalar!(flat, "$prefix.interventions.n", length(interventions))
    for (i, item) in enumerate(interventions)  # Python นับจาก 0
        flat_scalar!(flat, "$prefix.interventions.$(i - 1).parameter", item.parameter)
        flat_scalar!(flat, "$prefix.interventions.$(i - 1).start", item.start)
        flat_scalar!(flat, "$prefix.interventions.$(i - 1).end", item.stop)
        flat_scalar!(flat, "$prefix.interventions.$(i - 1).value", item.value)
    end
end

function flat_ledger!(flat::Flat, l::Ledger)
    for (label, stocks) in (("stocks", l.stocks), ("snapshot", l.snapshot)), f in digest_stock_fields(l.equity_enabled)
        flat_array!(flat, "ledger.$label.$f", getfield(stocks, f))
    end
    flat_array!(flat, "ledger.hh_bank", l.hh_bank)
    flat_array!(flat, "ledger.firm_bank", l.firm_bank)
    flat_scalar!(flat, "ledger.n_banks", n_banks(l))
    for (label, acc) in (("flows", l.flows), ("revaluations", l.revaluations)), s in 1:N_SECTORS
        flat_array!(flat, "ledger.$label.$(s - 1)", acc.data[s])
    end
    for (prefix, book) in (("ledger.loans", l.loans), ("ledger.household_loans", l.household_loans),
                           ("ledger.capital", l.capital))
        for name in fieldnames(typeof(book))
            name === :borrower_sector && continue
            flat_array!(flat, "$prefix.$name", getfield(book, name))
        end
    end
end

"""metric ที่คำนวณผ่าน log/pow ของ numpy (SIMD ตามรุ่น CPU: ต่างจาก libm ได้ 1 ulp) ปัดเป็น 10 หลักนัยสำคัญ
ใน dump/digest เหมือน `APPROXIMATE_METRICS` ใน `abm/engine/export.py`"""
const APPROXIMATE_METRICS = ("firm_growth_kurtosis",)

function canonical_metric(name::AbstractString, value::Float64)
    (name in APPROXIMATE_METRICS && isfinite(value)) || return value
    return parse(Float64, Printf.format(Printf.Format("%.9e"), value))
end

"""dump ทั้งโมเดลเป็นชื่อ → array/ค่าเดี่ยว (ชื่อและชนิดเหมือน `flatten_model` ของ Python)"""
function flatten_state(m::ModelState)
    flat = Flat()
    flat_config!(flat, "config", m.config, m.interventions)
    flat_config!(flat, "base_config", m.base_config, m.interventions)
    for name in MODEL_SCALAR_FIELDS
        flat_scalar!(flat, "model.$name", getfield(m, name))
    end
    # z_t ของ shock ร่วม (§5.22) เพิ่มหลัง freeze: ลง dump/digest เฉพาะเมื่อเปิด (golden digest เดิมไม่เปลี่ยน)
    consumption_shock_enabled(m.config) && flat_scalar!(flat, "model.aggregate_shock", m.aggregate_shock)
    investment_shock_enabled(m.config) && flat_scalar!(flat, "model.investment_shock", m.investment_shock)
    flat_array!(flat, "model.cpi_history", m.cpi_history)
    flat_array!(flat, "model.price_history", m.price_history)
    flat_array!(flat, "model.active_interventions", m.active_interventions)
    if m.last_metrics === nothing
        flat_scalar!(flat, "model.last_metrics", nothing)
    else
        names = sort!(collect(keys(m.last_metrics)))
        flat_scalar!(flat, "model.last_metrics", join(names, ","))
        flat_array!(flat, "model.last_metrics.values",
                    [canonical_metric(n, m.last_metrics[n]) for n in names])
    end
    flat_ledger!(flat, m.ledger)
    flat_struct!(flat, "households", m.households)
    flat_struct!(flat, "firms", m.firms)
    flat_struct!(flat, "government", m.government)
    flat_struct!(flat, "banks", m.banks)
    flat_struct!(flat, "central_bank", m.central_bank)
    m.rest_of_world === nothing ? flat_scalar!(flat, "rest_of_world", nothing) :
                                  flat_struct!(flat, "rest_of_world", m.rest_of_world)
    return flat
end

put_float(io, x::Real) = (v = Float64(x); write(io, isnan(v) ? NaN : v + 0.0))

array_mark(::AbstractArray{Float64}) = UInt8('F')
array_mark(::AbstractArray{Int}) = UInt8('I')
array_mark(::AbstractArray{Bool}) = UInt8('B')

function put_array(io, a::AbstractArray)
    write(io, array_mark(a), UInt8(ndims(a)))
    foreach(n -> write(io, Int64(n)), size(a))
    ndims(a) <= 2 || error("flatten: รองรับ array ไม่เกิน 2 มิติ")
    # C-order: ดัชนีสุดท้ายเปลี่ยนเร็วที่สุด
    items = ndims(a) == 2 ? (a[i, j] for i in axes(a, 1) for j in axes(a, 2)) : a
    for v in items
        v isa Float64 ? put_float(io, v) : v isa Bool ? write(io, UInt8(v)) : write(io, Int64(v))
    end
end

function put_scalar(io, (tag, value))
    if tag == "f8"
        write(io, UInt8('f')); put_float(io, value)
    elseif tag == "i8"
        write(io, UInt8('i'), Int64(value))
    elseif tag == "b1"
        write(io, UInt8('b'), UInt8(value))
    elseif tag == "str"
        bytes = codeunits(String(value))
        write(io, UInt8('s'), Int64(length(bytes)), bytes)
    elseif tag == "none"
        write(io, UInt8('n'))
    else
        error("tag ไม่รู้จัก $tag")
    end
end

function flat_digest(flat::Flat)
    names = sort!(collect(union(keys(flat.arrays), keys(flat.scalars))))
    length(names) == length(flat.arrays) + length(flat.scalars) ||
        error("มีชื่อซ้ำระหว่าง array กับค่าเดี่ยว")
    io = IOBuffer()
    for name in names
        write(io, codeunits(name), UInt8(0))
        haskey(flat.arrays, name) ? put_array(io, flat.arrays[name]) :
                                    put_scalar(io, flat.scalars[name])
    end
    return bytes2hex(sha256(take!(io)))
end

model_digest(m::ModelState) = flat_digest(flatten_state(m))
