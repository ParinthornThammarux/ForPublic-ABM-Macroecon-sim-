# อ่านไฟล์ bundle ที่ Python เขียน (src/abm/engine/bundle.py) และเขียน bundle ผลลัพธ์กลับ (M4): header JSON + บล็อกไบนารีของ array
#
#   "ABMBND01" | uint64 header_length | header JSON (UTF-8, เติมช่องว่างให้ยาวเป็นพหุคูณของ 8) | blob
#
# `header["arrays"][name] = {dtype: f8|i8|b1, shape, offset}` ข้อมูลเป็น C-order little-endian
# array หลายมิติถูกแปลงเป็น column-major ของ Julia ที่ [i, j, ...] ตรงกับ numpy a[i, j, ...]

using JSON

const BUNDLE_MAGIC = b"ABMBND01"

struct Bundle
    header::Any                        # JSON object (รวมคีย์ "arrays" ที่ใช้อ่านแล้ว)
    arrays::Dict{String,Array}         # ตามที่ Python เขียน: index ยังนับจาก 0
end

const BUNDLE_ELTYPES = Dict("f8" => Float64, "i8" => Int64, "b1" => UInt8)

function read_bundle(path::AbstractString)
    ENDIAN_BOM == 0x04030201 || error("bundle เป็น little-endian แต่เครื่องนี้ไม่ใช่")
    open(path, "r") do io
        read(io, length(BUNDLE_MAGIC)) == BUNDLE_MAGIC || error("$path ไม่ใช่ bundle (magic ไม่ตรง)")
        header_length = read(io, UInt64)
        header = JSON.parse(String(read(io, header_length)))
        blob = position(io)
        arrays = Dict{String,Array}()
        for (name, spec) in header["arrays"]
            haskey(BUNDLE_ELTYPES, spec["dtype"]) || error("$name: dtype ไม่รู้จัก $(spec["dtype"])")
            T = BUNDLE_ELTYPES[spec["dtype"]]
            shape = Int.(spec["shape"])
            seek(io, blob + spec["offset"])
            data = Array{T}(undef, reverse(shape)...)
            read!(io, data)
            ndims(data) > 1 && (data = permutedims(data, ndims(data):-1:1))
            arrays[String(name)] = spec["dtype"] == "b1" ? data .!= 0 : data
        end
        return Bundle(header, arrays)
    end
end

const BUNDLE_TAGS = Dict(Float64 => "f8", Int64 => "i8", Bool => "b1")

"""ไบต์ของ array แบบ C-order little-endian (Bool = 1 byte)"""
function bundle_payload(data::AbstractArray)
    flat = vec(ndims(data) == 2 ? permutedims(data) : data)
    return collect(reinterpret(UInt8, eltype(data) === Bool ? UInt8.(flat) : flat))
end

"""เขียน bundle (รูปแบบเดียวกับ `write_bundle` ใน Python) `arrays` เรียงตามลำดับที่ให้มา

array หลายมิติเขียนแบบ C-order ตามที่ `a[i, j]` ของ Julia ตรงกับ numpy: array 2 มิติแปลงด้วย `permutedims`
ก่อนเขียน index ไม่ถูกแปลง (ผู้เรียกให้ค่าตามที่ Python จะอ่านเอง)"""
function write_bundle(path::AbstractString, header::AbstractDict, arrays::AbstractVector{<:Pair})
    haskey(header, "arrays") && error("header[\"arrays\"] สงวนไว้ให้ตัวเขียน")
    index = Dict{String,Any}()
    chunks = Vector{Vector{UInt8}}()
    offset = 0
    for (name, data) in arrays
        T = eltype(data)
        haskey(BUNDLE_TAGS, T) || error("bundle รับเฉพาะ Float64/Int64/Bool ได้ $T ($name)")
        ndims(data) <= 2 || error("bundle เขียน array ไม่เกิน 2 มิติ ($name)")
        payload = bundle_payload(data)
        index[String(name)] = Dict("dtype" => BUNDLE_TAGS[T], "shape" => collect(size(data)), "offset" => offset)
        pad = mod(-length(payload), 8)
        push!(chunks, vcat(payload, zeros(UInt8, pad)))
        offset += length(payload) + pad
    end
    text = JSON.json(merge(Dict{String,Any}(header), Dict("arrays" => index)))
    encoded = Vector{UInt8}(codeunits(text))
    append!(encoded, fill(UInt8(' '), mod(-length(encoded), 8)))
    open(path, "w") do io
        write(io, BUNDLE_MAGIC)
        write(io, UInt64(length(encoded)))
        write(io, encoded)
        foreach(chunk -> write(io, chunk), chunks)
    end
    return path
end
