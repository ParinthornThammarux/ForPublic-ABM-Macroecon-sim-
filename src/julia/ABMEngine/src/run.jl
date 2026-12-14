# รันโมเดลทั้ง run จาก state เริ่มต้นที่ Python ส่งมา แล้วเขียนผลกลับเป็น bundle (Plan.md §1.5 M4)
#
# ผลลัพธ์ (รูปแบบเดียวกับ bundle ของ state: state/bundle.jl):
#   header: format, engine, julia_version, seed, periods, columns (ลำดับคอลัมน์ของ macro), final_digest,
#           elapsed_seconds (เฉพาะ loop ของโมเดล ไม่รวมการอ่าน state และ JIT ของ process)
#   arrays: macro (periods × columns, C-order) = metric ราย period ตรงกับ `macro.parquet` ของ Python
#           final.firms.units_sold, final.firms.is_capital_firm = ภาคตัดขวางของ firm ณ ไตรมาสสุดท้าย
#           (stylized facts และ docking ใช้ขนาด firm ตอนจบ)

const RESULT_FORMAT = 1
const WARMUP_PERIODS = 60   # ไตรมาสที่รันตอน precompile (state จาก `warmup/state.bundle`: ดู ABMEngine.jl)

# กฎนโยบายที่ Julia port แล้ว (ชื่อในนี้ต้องตรงกับ registry ใน src/abm/policy/rules.py)
const SUPPORTED_MONETARY_RULES = ("fixed", "taylor")
const SUPPORTED_FISCAL_RULES = ("none", "debt_target", "deficit_cap")
const SUPPORTED_RESOLUTION_RULES = ("bail_out", "bail_in")

"""ตัวเลือกใน `config` ที่ Julia ยังไม่ port (รายการข้อความ: ว่าง = รันได้)"""
function unsupported_options(config)
    found = String[]
    config.central_bank.rule in SUPPORTED_MONETARY_RULES ||
        push!(found, "central_bank.rule = $(config.central_bank.rule)")
    config.government.fiscal_rule in SUPPORTED_FISCAL_RULES ||
        push!(found, "government.fiscal_rule = $(config.government.fiscal_rule)")
    config.banks.resolution in SUPPORTED_RESOLUTION_RULES ||
        push!(found, "banks.resolution = $(config.banks.resolution)")
    return found
end

"""ตรวจทุก config ที่จะถูกใช้ระหว่าง run (base และทุกชุด intervention) ก่อนเริ่ม: error เดียวบอกครบทุกข้อ"""
function check_supported(m::ModelState)
    found = unsupported_options(m.base_config)
    for (_, config) in m.config_table
        union!(found, unsupported_options(config))
    end
    isempty(found) || unsupported(join(unique(found), ", "))
    return nothing
end

struct RunOutput
    columns::Vector{String}
    macro_values::Matrix{Float64}   # (periods × columns)
    seconds::Float64
end

"""รันต่อจนถึงไตรมาส `periods` (ค่าเริ่มต้น `base_config.simulation.periods`; เริ่มจาก `m.t`) คืนตัวชี้วัดทุกไตรมาสที่รัน

SFC invariants ถูกตรวจใน step 15 ตาม `simulation.check_sfc_invariants` (ละเมิด = throw `SFCViolationError`)"""
function run_model!(m::ModelState; periods::Int=m.base_config.simulation.periods)
    check_supported(m)
    columns = String[]
    rows = Vector{Vector{Float64}}()
    started = time_ns()
    while m.t < periods
        run_period!(m)
        if isempty(columns)
            columns = copy(m.metric_names)
        elseif m.metric_names != columns
            error("ชุด metric เปลี่ยนระหว่าง run (ไตรมาส $(m.t)): ผลลัพธ์ต้องมีคอลัมน์เดิมทุกไตรมาส")
        end
        push!(rows, [m.last_metrics[name] for name in columns])
    end
    seconds = (time_ns() - started) / 1e9
    values = isempty(rows) ? zeros(Float64, 0, length(columns)) : permutedims(reduce(hcat, rows))
    return RunOutput(columns, values, seconds)
end

"""state ณ ไตรมาสสุดท้ายเป็นชื่อ → array (ใช้ใน test และ analysis ที่ต้องดูภายในโมเดล): ชื่อและ index แบบเดียวกับ
`flatten_state` (index นับจาก 0, UNEMPLOYED = −1, PUBLIC = −2); ค่าเดี่ยวตัวเลข/บูลเป็น array ยาว 1 และชื่ออยู่ใน
`state_scalars`; ค่าเดี่ยวที่เป็นข้อความ/None อยู่ใน `state_text` (config ไม่รวม: Python มีอยู่แล้ว)"""
function state_arrays(m::ModelState)
    flat = flatten_state(m)
    arrays = Pair{String,Any}[]
    scalars = String[]
    text = Dict{String,Any}()
    for name in sort!(collect(keys(flat.arrays)))
        push!(arrays, "state.$name" => flat.arrays[name])
    end
    for name in sort!(collect(keys(flat.scalars)))
        (startswith(name, "config.") || startswith(name, "base_config.")) && continue
        tag, value = flat.scalars[name]
        if tag in ("f8", "i8", "b1")
            push!(arrays, "state.$name" => [value])
            push!(scalars, name)
        else
            text[name] = value
        end
    end
    return arrays, scalars, text
end

"""เขียนผลของ run ที่เสร็จแล้วลง bundle (`m` = state ณ ไตรมาสสุดท้าย; `dump_state` = แนบ state ทั้งโมเดลด้วย)"""
function write_result(path::AbstractString, m::ModelState, out::RunOutput; dump_state::Bool=false)
    header = Dict{String,Any}(
        "format" => RESULT_FORMAT, "kind" => "run", "engine" => "julia",
        "julia_version" => string(VERSION), "seed" => m.seed, "periods" => size(out.macro_values, 1),
        "columns" => out.columns, "final_digest" => model_digest(m), "elapsed_seconds" => out.seconds)
    firms = m.firms
    arrays = Pair{String,Any}[
        "macro" => out.macro_values,
        "final.firms.units_sold" => firms.units_sold,
        "final.firms.is_capital_firm" => firms.is_capital_firm]
    if dump_state
        state, scalars, text = state_arrays(m)
        append!(arrays, state)
        header["state_scalars"] = scalars
        header["state_text"] = text
    end
    return write_bundle(path, header, arrays)
end

"""สร้าง state ของ run จาก job bundle (`kind = "job"`: config + seed จาก Python, Julia สร้าง state เริ่มต้นเอง)"""
function load_job(path::AbstractString)
    bundle = read_bundle(path)
    get(bundle.header, "kind", nothing) == "job" ||
        error("bundle ไม่ใช่ job (kind = $(get(bundle.header, "kind", nothing)))")
    bundle.header["format"] == 1 || error("รูปแบบ job เวอร์ชัน $(bundle.header["format"]) ที่ engine ยังไม่รองรับ")
    return build_initial_state(bundle.header, Int(bundle.header["seed"])), get(bundle.header, "dump_state", false) === true
end

"""อ่าน job (`input`) รันทั้ง run แล้วเขียนผลลง `output`"""
function run_job(input::AbstractString, output::AbstractString; periods::Union{Nothing,Int}=nothing)
    m, dump_state = load_job(input)
    out = periods === nothing ? run_model!(m) : run_model!(m; periods)
    write_result(output, m, out; dump_state)
    return out
end

"""ชนิดของข้อผิดพลาดที่ worker รายงานให้ Python: `unsupported` (ตัวเลือกที่ยังไม่ port), `sfc` (invariant พัง:
Python ผู้เรียกบางราย เช่น calibration ถือเป็นจุดใช้ไม่ได้), `error` (อื่นๆ)"""
error_kind(::UnsupportedFeature) = "unsupported"
error_kind(::InitError) = "init"
error_kind(::SFCViolationError) = "sfc"
error_kind(::Exception) = "error"

const REPLY_PREFIX = "ABM-REPLY "

"""worker ค้างอยู่ (Plan.md §1.5 M5): อ่านคำสั่ง JSON ทีละบรรทัดจาก `input` ตอบทีละบรรทัดที่ `output`

    {"cmd": "run", "job": <job bundle>, "result": <ที่เขียนผลลัพธ์>}   → ตอบ ok หรือ error
    {"cmd": "init", "job": <job bundle>}                                         → ตอบ ok ถ้าเริ่มต้นเศรษฐกิจได้
    {"cmd": "quit"}                                                         → จบ

คำตอบขึ้นต้นด้วย `ABM-REPLY ` เพื่อไม่ปนกับข้อความอื่นบน stdout run หนึ่งพังไม่ทำให้ worker หยุด (JIT และ cache
ของ process อยู่ต่อ): ตอบ `error` พร้อมชนิดและข้อความแล้วรอคำสั่งถัดไป"""
function serve(input::IO, output::IO)
    reply(payload) = (println(output, REPLY_PREFIX, JSON.json(payload)); flush(output))
    reply(Dict("status" => "ready", "julia" => string(VERSION)))
    for line in eachline(input)
        isempty(strip(line)) && continue
        request = JSON.parse(line)
        command = get(request, "cmd", "")
        command == "quit" && break
        try
            if command == "init"   # ตรวจว่าเศรษฐกิจเริ่มต้นได้ (ไม่รัน): robustness กรอง variant ที่เป็นไปไม่ได้
                load_job(request["job"])
                reply(Dict("status" => "ok", "seconds" => 0.0))
                continue
            end
            command == "run" || error("คำสั่งไม่รู้จัก: $command")
            out = run_job(request["job"], request["result"])
            reply(Dict("status" => "ok", "seconds" => out.seconds))
        catch err
            reply(Dict("status" => "error", "kind" => error_kind(err), "message" => sprint(showerror, err)))
        end
    end
    return nothing
end
