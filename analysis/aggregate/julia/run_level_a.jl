# ใช้: julia --project=analysis/aggregate/julia analysis/aggregate/julia/run_level_a.jl params.json
include(joinpath(@__DIR__, "src", "AggregateModel.jl"))
using .AggregateModel, LinearAlgebra

p = load_params(ARGS[1])
mu0 = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.15
ss = steady_state(p, mu0)
println("m_eff = ", ss.m_eff, "   e_p (Newton) = ", ss.e_p,
    "   e_p (รูปปิด) = ", employment_from_markup(p, ss.m_eff), "   |F(x)−x| = ", ss.residual)
println("x* = ", NamedTuple{Tuple(Symbol.(STATE_NAMES))}(Tuple(ss.x)))
J = jacobian_at(p, ss.x)
λ = eigvals(J)
println("eigenvalues (|λ| เรียงลด):")
for l in sort(λ, by = abs, rev = true)
    println("  ", round(l; digits = 6), "   |λ| = ", round(abs(l); digits = 6))
end
