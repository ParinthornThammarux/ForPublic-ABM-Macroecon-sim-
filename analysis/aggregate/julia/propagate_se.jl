# propagate ความไม่แน่นอนของ closure (bootstrap ข้าม seed) ไปที่ steady state ของ Julia
#   julia --project=analysis/aggregate/julia propagate_se.jl params.json closures.json
include(joinpath(@__DIR__, "src", "AggregateModel.jl"))
using .AggregateModel, JSON, Statistics

p = load_params(ARGS[1])
raw = JSON.parsefile(ARGS[2])
est, se = raw["estimates"], raw["se"]
solve_for(c) = steady_state_closed(p, Closures(c["kappa"], c["u_f"], c["theta"], get(c, "pi_w", 0.0)))

point = solve_for(est)
results = []
for c in raw["draws"]
    try
        push!(results, solve_for(c))
    catch
        # draw ที่ Newton ไม่ลู่เข้าไม่ถูกทิ้งเงียบๆ: นับและรายงานข้างล่าง
    end
end
n_fail = length(raw["draws"]) - length(results)
q(f, lv) = quantile(f.(results), lv)
println("draws = ", length(raw["draws"]), "  Newton ไม่ลู่เข้า = ", n_fail)
for (name, f, abm, abm_se) in (
    ("μ*", r -> r.mu, est["markup_mean"], se["markup_mean"]),
    ("u*", r -> r.u, est["unemployment"], se["unemployment"]),
    ("d*", r -> r.x[5], est["deposits_per_wage"], se["deposits_per_wage"]),
)
    vals = f.(results)
    println(rpad(name, 4), " จุด = ", round(f(point); digits = 5), "  bootstrap sd = ", round(std(vals); digits = 5),
        "  90% = [", round(q(f, 0.05); digits = 5), ", ", round(q(f, 0.95); digits = 5), "]",
        "   ABM = ", round(abm; digits = 5), " ± ", round(abm_se; digits = 5))
end
