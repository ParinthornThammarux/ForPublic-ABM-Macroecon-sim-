# Config ที่ Python ส่งมา (src/abm/engine/export.py) → NamedTuple ที่ type-stable
#
# Julia ไม่มีชื่อหรือค่า parameter ของตัวเอง (golden rule ข้อ 6): ทุก section/field/ชนิดมาจาก schema ที่
# Python ส่ง และค่าที่ derive (เช่น `banks.loan_spread` รายไตรมาส) ก็คำนวณที่ `config.py` จุดเดียว
# ชนิดของ NamedTuple ขึ้นกับ schema เท่านั้น ไม่ขึ้นกับค่า (field ที่เป็น None ได้ใช้ Union{Nothing,T} เสมอ)
# ทุก config จึงใช้ method ที่ compile แล้วชุดเดียวกัน (ไม่ compile ซ้ำต่อ scenario)

const SCALAR_TYPES = Dict("f8" => Float64, "i8" => Int, "b1" => Bool, "str" => String)

"""ชนิด Julia ของ tag ใน schema (`f8`, `i8`, `b1`, `str`; ต่อท้าย `?` = เป็น None ได้)"""
function julia_type(tag::AbstractString)
    if endswith(tag, "?")
        return Union{Nothing,julia_type(tag[1:end-1])}
    end
    haskey(SCALAR_TYPES, tag) || error("schema มี tag ที่ไม่รู้จัก: $tag")
    return SCALAR_TYPES[tag]
end

"""แปลงค่า JSON เป็นชนิดที่ schema ระบุ โดยไม่ปัดหรือเดา (ชนิดไม่ตรง = error)"""
function decode_value(x, ::Type{T}, where::AbstractString) where {T}
    if Nothing <: T
        x === nothing && return nothing
        return decode_value(x, Base.nonnothingtype(T), where)
    end
    if T === Float64
        x isa Float64 && return x
        if x isa AbstractDict && haskey(x, "\$f")  # inf และ nan ที่ JSON เขียนตรงๆ ไม่ได้
            special = x["\$f"]
            special == "inf" && return Inf
            special == "-inf" && return -Inf
            special == "nan" && return NaN
        end
    elseif T === Int
        x isa Integer && !(x isa Bool) && return Int(x)
    elseif T === Bool
        x isa Bool && return x
    elseif T === String
        x isa AbstractString && return String(x)
    end
    error("$where: ค่า $(repr(x)) ($(typeof(x))) ไม่ตรงชนิด $T")
end

"""สร้าง config เป็น NamedTuple ของ section (แต่ละ section เป็น NamedTuple ของ field)

schema กับค่าต้องมี section และ field ชุดเดียวกันทุกตัว (ขาดหรือเกิน = error)
"""
function load_config(schema, values, where::AbstractString="config")
    Set(keys(schema)) == Set(keys(values)) ||
        error("$where: section ของค่าไม่ตรงกับ schema: $(symdiff(Set(keys(schema)), Set(keys(values))))")
    sections = Any[]
    for (section, fields) in schema
        section_values = values[section]
        Set(keys(fields)) == Set(keys(section_values)) ||
            error("$where.$section: field ของค่าไม่ตรงกับ schema: " *
                  "$(symdiff(Set(keys(fields)), Set(keys(section_values))))")
        names = Tuple(Symbol(k) for k in keys(fields))
        types = [julia_type(tag) for tag in Base.values(fields)]
        decoded = Tuple(decode_value(section_values[k], julia_type(tag), "$where.$section.$k")
                        for (k, tag) in fields)
        push!(sections, NamedTuple{names,Tuple{types...}}(decoded))
    end
    return NamedTuple{Tuple(Symbol(k) for k in keys(schema)),
                      Tuple{typeof.(sections)...}}(Tuple(sections))
end

"""การเปลี่ยน parameter ตามเวลา (Plan.md §5.11): `parameter` = `value` ตั้งแต่ไตรมาส `start` ถึงก่อน `stop`"""
struct Intervention
    parameter::String
    start::Int
    stop::Union{Nothing,Int}   # "end" ใน Python
    value::Any                 # bool | int | float | str ตามที่ config ระบุ
end

function load_interventions(items)
    return Intervention[
        Intervention(item["parameter"], decode_value(item["start"], Int, "interventions.start"),
                     decode_value(item["end"], Union{Nothing,Int}, "interventions.end"), item["value"])
        for item in items]
end

"""ตาราง config ที่ใช้จริงของแต่ละชุด intervention ที่ active (index 1-based) Python คำนวณให้เพราะค่าที่ derive
(เช่น รายไตรมาส) อยู่ใน `config.py`; `current` ใช้อ้างชนิดของ config"""
function load_config_table(header, current)
    return [Vector{Int}(item["active"]) .+ 1 => load_config(header["schema"], item["values"], "config_table")
            for item in header["config_table"]]
end
