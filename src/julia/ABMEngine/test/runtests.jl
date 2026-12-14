using Test
using ABMEngine
using ABMEngine.NumpyRNG
using JSON

const FIXTURES = joinpath(@__DIR__, "fixtures")

"""อ่าน rng_cases.txt → [(seed, stream, period, agent, [(kind, args, expected)])]"""
function read_cases(path)
    cases = []
    current = nothing
    for line in eachline(path)
        if startswith(line, "case ")
            _, seed, stream, period, agent = split(line)
            current = (seed = parse(BigInt, seed), stream = parse(Int, stream),
                       period = parse(Int, period),
                       agent = agent == "-" ? nothing : parse(Int, agent), ops = [])
        elseif line == "end"
            push!(cases, current)
        else
            head, vals = split(line, " => ")
            kind, args... = split(head)
            push!(current.ops, (kind, args, vals))
        end
    end
    return cases
end

parse_values(kind, s) =
    isempty(strip(s)) ? Float64[] :
    kind in ("random", "uniform") ? parse.(Float64, split(s)) : parse.(Int64, split(s))

function run_op(g, kind, args)
    kind == "random" && return random!(g, parse(Int, args[1]))
    kind == "uniform" && return uniform!(g, parse(Float64, args[1]), parse(Float64, args[2]), parse(Int, args[3]))
    kind == "integers" && return integers!(g, parse(Int128, args[1]), parse(Int128, args[2]), parse(Int, args[3]))
    kind == "permutation" && return permutation!(g, parse(Int, args[1]))
    error("op ไม่รู้จัก: $kind")
end

@testset "NumpyRNG ตรงกับ numpy ทุกบิต" begin
    cases = read_cases(joinpath(FIXTURES, "rng_cases.txt"))
    @test length(cases) > 70
    for c in cases
        g = make_generator(c.seed, c.stream, c.period, c.agent)
        for (kind, args, vals) in c.ops
            got = run_op(g, kind, args)
            want = parse_values(kind, vals)
            @test got == want  # เทียบทุกค่า (ไม่ใช้ ≈)
        end
    end
end

@testset "generator ใหม่จาก key เดิมเริ่มจุดเดียวกัน" begin
    a = random!(make_generator(5, 3, 10), 4)
    b = random!(make_generator(5, 3, 10), 4)
    c = random!(make_generator(5, 3, 11), 4)
    @test a == b
    @test a != c
end

@testset "npsum ตรงกับ np.sum ทุกบิต" begin
    n_cases = 0
    for line in eachline(joinpath(FIXTURES, "sum_cases.txt"))
        head, values, expected = split(line, " => ")
        a = isempty(strip(values)) ? Float64[] : parse.(Float64, split(values))
        @test length(a) == parse(Int, split(head)[2])
        @test ABMEngine.NumpySum.npsum(a) == parse(Float64, expected)
        n_cases += 1
    end
    @test n_cases > 150
end

const LIBM_FILE = get(ENV, "ABM_LIBM_FIXTURES", joinpath(FIXTURES, "libm_cases.txt"))

if !isfile(LIBM_FILE)
    @warn "ข้าม libm: ไม่พบ $LIBM_FILE (สร้างด้วย `uv run python src/julia/ABMEngine/test/make_libm_fixtures.py`)"
else
    @testset "python_pow, libm_exp, libm_log ตรงกับ Python ทุกบิต (ต่างจาก ^, exp, log ของ Julia บางค่า)" begin
        base = Dict("pow" => (x, y) -> x^y, "exp" => (x,) -> exp(x), "log" => (x,) -> log(x))
        ours = Dict("pow" => ABMEngine.python_pow, "exp" => ABMEngine.libm_exp, "log" => ABMEngine.libm_log)
        n_cases = Dict("pow" => 0, "exp" => 0, "log" => 0)
        base_differs = Dict("pow" => 0, "exp" => 0, "log" => 0)
        for line in eachline(LIBM_FILE)
            args, expected = split(line, " => ")
            name, rest = split(args, ' '; limit=2)
            x = parse.(Float64, split(rest))
            want = parse(Float64, expected)
            @test ours[name](x...) === want
            base_differs[name] += (base[name](x...) !== want)
            n_cases[name] += 1
        end
        @test all(>(3000), values(n_cases))
        # fixture นี้ไว: ถ้า Base ตรงกับ Python ทุกตัว test นี้แยกไม่ออกว่าเรียก libm จริงหรือไม่
        # (log ของ Julia ตรงกับ glibc ในตัวอย่างนี้ทั้งหมด จึงตรวจเฉพาะ pow กับ exp)
        @test base_differs["pow"] > 0 && base_differs["exp"] > 0
        @info "libm" n_cases base_differs
    end
end

include("ledger_parity.jl")

@testset "Ledger ตรงกับ Python ทุกบิต (ลำดับธุรกรรมสุ่ม)" begin
    n_ops, mismatches = replay_all(joinpath(FIXTURES, "ledger_cases.txt"),
                                   joinpath(FIXTURES, "contract_python_core.txt"))  # contract ก่อน EQUITY_REVALUATION (Python core เดิม: ห้ามแก้)
    @test n_ops > 900
    for m in mismatches
        @info "ไม่ตรง" m.case m.op_no m.op expected=m.expected got=m.got
    end
    @test isempty(mismatches)
end

# ---------------------------------------------------------------------------
# digest ของ dump (golden regression ใช้ digest ของ state ทั้งโมเดล)
# ---------------------------------------------------------------------------

@testset "digest ของ dump: NaN, −0.0, inf, 2 มิติ, ว่าง, UTF-8 (ค่าตรึงจาก Python)" begin
    function sample(zero, nan)
        flat = ABMEngine.Flat()
        ABMEngine.flat_array!(flat, "a.f", [zero, nan, Inf, -Inf, 1.5])
        ABMEngine.flat_array!(flat, "a.i", [-2, 0, 7])
        ABMEngine.flat_array!(flat, "a.b", [true, false])
        ABMEngine.flat_array!(flat, "a.m", [1.0 2.0 3.0; 4.0 5.0 6.0])
        ABMEngine.flat_array!(flat, "a.empty", Float64[])
        ABMEngine.flat_scalar!(flat, "s.f", zero); ABMEngine.flat_scalar!(flat, "s.i", -5)
        ABMEngine.flat_scalar!(flat, "s.b", true); ABMEngine.flat_scalar!(flat, "s.s", "ไทย")
        ABMEngine.flat_scalar!(flat, "s.n", nothing); ABMEngine.flat_scalar!(flat, "config.x.y", 0.1)
        return ABMEngine.flat_digest(flat)
    end
    pinned = "4f338faa7075950272ad77f84aec487b2c79357102a7c15d6634ac93bbe91190"
    @test sample(-0.0, NaN) == pinned
    @test sample(0.0, reinterpret(Float64, 0xFFF8000000000000)) == pinned  # NaN คนละ bit
end

# ---------------------------------------------------------------------------
# helper ของ step และ RNG stream
# ---------------------------------------------------------------------------

@testset "ตัวช่วยของ step ตรงกับ numpy (ค่าซ้ำ, shape ของตัวเลือกคู่ค้า)" begin
    # np.argsort([.3, .1, .3, .1, .2], kind="stable") = [1, 3, 4, 0, 2] (0-based): ค่าเท่ากันคงลำดับเดิม
    @test ABMEngine.stable_argsort([0.3, 0.1, 0.3, 0.1, 0.2]) == [2, 4, 5, 1, 3]
    @test ABMEngine.stable_argsort(fill(0.5, 6)) == collect(1:6)
    # rng.integers(0, n, (units, z)) แจกเลขแบบ C-order: คอลัมน์ j ของเมทริกซ์ (z, n) คือผู้ซื้อรายที่ j
    g1, g2 = make_generator(9, 4, 3), make_generator(9, 4, 3)
    flat = integers!(g1, 0, 7, 12) .+ 1
    @test ABMEngine.draw_candidates(g2, 0, 7, 4, 3) == reshape(flat, 3, 4)
    @test size(ABMEngine.draw_candidates(make_generator(9, 4, 3), 0, 7, 5, 0)) == (0, 5)
end

@testset "ตาราง stream: เลขไม่ซ้ำและเรียงต่อกันจาก 0 (เลขเดิมห้ามเปลี่ยน)" begin
    @test !haskey(ABMEngine.STEP_FUNCTIONS, 99)
    ids = collect(values(ABMEngine.STREAM_IDS))
    @test sort(ids) == collect(0:length(ids)-1)
end

# ---------------------------------------------------------------------------
# accounting, กฎพฤติกรรม, ตลาด, กฎนโยบาย (M7: test ที่ย้ายมาจาก Python core)
# ---------------------------------------------------------------------------

include("accounting_tests.jl")
include("loan_book_fastpath_tests.jl")
include("rules_tests.jl")

# ---------------------------------------------------------------------------
# golden regression: trajectory ทั้ง run ตรง Python core ก่อนถูกลบ (tag python-core-final) ทุกบิตทุกไตรมาส
# ---------------------------------------------------------------------------

include("run_parity.jl")
const GOLDEN_DIR = joinpath(@__DIR__, "..", "..", "..", "..", "tests", "engine", "golden_python_core", "runs")

@testset "trajectory ทั้ง run ตรง Python core ทุกบิตทุกไตรมาส (state เริ่มต้นสร้างใน Julia) และผ่าน SFC invariants" begin
    quarters, mismatches = replay_runs(GOLDEN_DIR)
    @test quarters >= 1000
    for (name, k) in mismatches
        @info "ไม่ตรง" name quarter = k
    end
    @test isempty(mismatches)
end

@testset "state เริ่มต้น: ผ่าน SFC ทุกข้อ, NW ของ CB = 0, ทำซ้ำได้ และ seed ต่างกันได้ state ต่างกัน" begin
    for name in ("calibrated", "baseline", "open_economy", "household_credit", "pd", "owners", "no_capital")
        path = joinpath(GOLDEN_DIR, name * ".job")
        m, _ = ABMEngine.load_job(path)
        @test isempty(find_violations(m.ledger))
        @test ABMEngine.net_worth(m.ledger.stocks)[ABMEngine.CENTRAL_BANK][1] == 0.0
        @test ABMEngine.model_digest(m) == ABMEngine.model_digest(ABMEngine.load_job(path)[1])
        @test m.t == 0 && m.firm_failures == 0 && m.last_metrics === nothing
        n_f = length(m.firms.price)
        @test count(m.firms.is_capital_firm) == m.config.population.n_kfirms
        @test length(m.households.employer) == m.config.population.n_households
        # ทุกคนมีงานที่ firm ที่มีอยู่จริง หรือว่างงาน หรือเป็นข้าราชการ
        @test all(e -> e == ABMEngine.UNEMPLOYED || e == ABMEngine.PUBLIC || 1 <= e <= n_f, m.households.employer)
        @test all(m.firms.markup[.!m.firms.is_capital_firm] .> 0.0)
        # ตลาดสินค้า clear ที่ steady state: รายรับ = งบบริโภคของ HH (ΣYD^e) ภายในเศษ float
        c = .!m.firms.is_capital_firm
        revenue = sum((m.firms.price .* m.firms.sales)[c])
        @test isapprox(revenue, sum(m.households.yd_expected); rtol = 1e-6) ||
              m.config.open_economy.enabled || m.config.household_credit.enabled
    end
    config = ABMEngine.load_job(joinpath(GOLDEN_DIR, "calibrated.job"))[1]
    header = ABMEngine.read_bundle(joinpath(GOLDEN_DIR, "calibrated.job")).header
    other = ABMEngine.build_initial_state(header, header["seed"] + 1)
    @test ABMEngine.model_digest(other) != ABMEngine.model_digest(config)
end

@testset "เศรษฐกิจเริ่มต้นไม่ได้ = InitError (ไม่ใช่ crash) พร้อมเหตุผล" begin
    header = ABMEngine.read_bundle(joinpath(GOLDEN_DIR, "calibrated.job")).header
    bad = deepcopy(header)
    bad["config"]["initial"]["unemployment_rate"] = 0.9      # คนทำงานภาคเอกชนน้อยกว่าจำนวน firm
    bad["base_config"] = bad["config"]
    err = try ABMEngine.build_initial_state(bad, 1); nothing catch e; e end
    @test err isa ABMEngine.InitError
    @test ABMEngine.error_kind(err) == "init"
end

# ---------------------------------------------------------------------------
# M4: ผลลัพธ์ของ run
# ---------------------------------------------------------------------------

@testset "write_bundle: เขียนแล้ว read_bundle อ่านกลับได้ตรงทุกบิต (NaN, ±Inf, −0.0, 2 มิติ, ว่าง)" begin
    path = tempname()
    floats = [1.5, NaN, Inf, -Inf, -0.0]
    matrix = [1.0 2.0 3.0; 4.0 NaN 6.0]          # 2 × 3: เขียน C-order แล้วอ่านกลับเป็น 2 × 3 เดิม
    ints = [-3, 0, 7]
    flags = [true, false, true, true]
    ABMEngine.write_bundle(path, Dict("kind" => "t", "n" => 3), [
        "floats" => floats, "matrix" => matrix, "ints" => ints, "flags" => flags,
        "empty" => Float64[], "wide" => zeros(0, 4)])
    bundle = ABMEngine.read_bundle(path)
    @test bundle.header["kind"] == "t" && bundle.header["n"] == 3
    @test isequal(bundle.arrays["floats"], floats)
    @test reinterpret(UInt64, bundle.arrays["floats"]) == reinterpret(UInt64, floats)  # −0.0 ไม่หาย
    @test isequal(bundle.arrays["matrix"], matrix)
    @test bundle.arrays["ints"] == ints && bundle.arrays["flags"] == flags
    @test isempty(bundle.arrays["empty"]) && size(bundle.arrays["wide"]) == (0, 4)
    @test filesize(path) % 8 == 0
    @test_throws ErrorException ABMEngine.write_bundle(path, Dict("arrays" => 1), Pair{String,Any}[])
    @test_throws ErrorException ABMEngine.write_bundle(path, Dict(), ["x" => Int32[1]])
    rm(path)
end

@testset "serve: คำสั่ง JSON ทีละบรรทัด ตอบ ok/error ตามชนิด และ error ไม่ทำให้ worker หยุด" begin
    input = IOBuffer(join([
        """{"cmd": "run", "job": "/ไม่มีไฟล์นี้", "result": "/tmp/x"}""",
        """{"cmd": "แปลก"}""",
        "",
        """{"cmd": "quit"}""",
        """{"cmd": "run", "job": "ไม่ถึง", "result": "ไม่ถึง"}"""], "\n"))
    output = IOBuffer()
    ABMEngine.serve(input, output)
    replies = [JSON.parse(chopprefix(l, ABMEngine.REPLY_PREFIX)) for l in eachline(IOBuffer(take!(output)))]
    @test length(replies) == 3                       # ready + error ของไฟล์หาย + error ของคำสั่งแปลก (quit หยุดก่อนบรรทัดสุดท้าย)
    @test replies[1]["status"] == "ready"
    @test all(r -> r["status"] == "error" && r["kind"] == "error", replies[2:3])
    @test occursin("คำสั่งไม่รู้จัก", replies[3]["message"])
    @test ABMEngine.error_kind(ABMEngine.UnsupportedFeature("x")) == "unsupported"
    @test ABMEngine.error_kind(ABMEngine.SFCViolationError(ABMEngine.Violation[])) == "sfc"
end

@testset "ลำดับ step และ STEP_FUNCTIONS ครบทุก step" begin
    @test Set(keys(ABMEngine.STEP_FUNCTIONS)) == Set(ABMEngine.STEP_ORDER)
    @test collect(ABMEngine.STEP_ORDER) == sort(collect(ABMEngine.STEP_ORDER))
end
