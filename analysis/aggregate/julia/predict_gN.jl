# ทดสอบนอกตัวอย่าง: closure ที่ประมาณที่ g_N เดิม ทำนาย steady state เมื่อ g_N เปลี่ยนได้ไหม
#   julia --project=analysis/aggregate/julia predict_gN.jl base_closures.json  g1 params1 closures1  g2 params2 closures2 ...
include(joinpath(@__DIR__, "src", "AggregateModel.jl"))
using .AggregateModel, JSON

base = load_closures(ARGS[1])
println(rpad("g_N", 6), rpad("ABM μ", 9), rpad("ABM u", 9), rpad("out-of-sample μ", 17), rpad("u", 9),
    rpad("in-sample μ", 13), "u")
for i in 2:3:length(ARGS)-2
    g, params, closures = ARGS[i], ARGS[i+1], ARGS[i+2]
    p = load_params(params)
    est = JSON.parsefile(closures)["estimates"]
    out = steady_state_closed(p, base)
    inn = steady_state_closed(p, load_closures(closures))
    println(rpad(g, 6), rpad(round(est["markup_mean"]; digits = 4), 9), rpad(round(est["unemployment"]; digits = 4), 9),
        rpad(round(out.mu; digits = 4), 17), rpad(round(out.u; digits = 4), 9),
        rpad(round(inn.mu; digits = 4), 13), round(inn.u; digits = 4))
end
