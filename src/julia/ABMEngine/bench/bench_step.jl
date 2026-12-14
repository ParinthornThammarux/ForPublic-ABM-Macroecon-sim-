# จุดวัดผลกลางของ M3: เวลาของ step เดียวบน Julia จาก state เดียวกับที่ bench_step.py วัดบน Python
using ABMEngine, Statistics, Printf

dir = ARGS[1]
reps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 30
println("threads: ", Threads.nthreads())
println(rpad("case", 28), lpad("python ms (med)", 16), lpad("julia ms (med)", 16), lpad("เร็วขึ้น (med)", 16),
        lpad("เร็วขึ้น (min)", 16))
ratios_med, ratios_min = Float64[], Float64[]
for line in eachline(joinpath(dir, "python_times.txt"))
    name, t, py_med, py_min = split(line, '|')
    step = parse(Int, match(r"_s(\d+)$", name).captures[1])
    path = joinpath(dir, name * ".bundle")
    ABMEngine.run_step!(ABMEngine.load_state(path), step)  # อุ่นเครื่อง: compile ครั้งแรกไม่นับ
    times = Float64[]
    for _ in 1:reps
        state = ABMEngine.load_state(path)
        push!(times, @elapsed ABMEngine.run_step!(state, step))
    end
    jl_med, jl_min = median(times), minimum(times)
    push!(ratios_med, parse(Float64, py_med) / jl_med); push!(ratios_min, parse(Float64, py_min) / jl_min)
    @printf("%-28s%16.3f%16.3f%15.2fx%15.2fx\n", name, 1000 * parse(Float64, py_med), 1000 * jl_med,
            ratios_med[end], ratios_min[end])
end
@printf("\nเฉลี่ยเรขาคณิต: %.2fx (median), %.2fx (min)\n", exp(mean(log.(ratios_med))), exp(mean(log.(ratios_min))))
