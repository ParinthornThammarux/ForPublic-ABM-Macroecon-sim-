# steady state และ eigenvalue เมื่อใส่ closure ที่ประมาณจาก ABM
#   julia --project=analysis/aggregate/julia run_closed.jl params.json closures.json
include(joinpath(@__DIR__, "src", "AggregateModel.jl"))
using .AggregateModel, JSON, LinearAlgebra

p = load_params(ARGS[1])
cl = load_closures(ARGS[2])
est = JSON.parsefile(ARGS[2])["estimates"]
println("closure: κ = ", cl.kappa, "  u_f = ", cl.u_f, "  θ = ", cl.theta, "  π_w = ", cl.pi_w)

ss = steady_state_closed(p, cl)  # เริ่มจากคำตอบโมเดล identity ไม่ใช่ค่าของ ABM
println("\nทำนายจาก Julia (ไม่ได้ป้อนค่าที่ ABM วัดได้ยกเว้นผ่าน closure ทั้งสามตัว):")
println("  μ* = ", ss.mu, "   ABM (markup_mean) = ", est["markup_mean"])
println("  e_p* = ", ss.e_p, "   ABM = ", est["employment_private"])
println("  u* = ", ss.u, "   ABM = ", est["unemployment"])
println("  inv/s* = ", ss.inv_over_s, "   ABM = ", est["inventory_to_sales"])
println("  d* (หน่วยค่าจ้าง) = ", ss.x[5], "   ABM = ", est["deposits_per_wage"])
println("  |F(x)−x| = ", ss.residual)
λ = sort(eigvals(jacobian_at(p, ss.x, cl)), by = abs, rev = true)
println("\neigenvalue (|λ| เรียงลด):")
foreach(l -> println("  ", round(l; digits = 6), "   |λ| = ", round(abs(l); digits = 6)), λ)
slow = abs(λ[1])
println("\nตัวช้าสุด |λ| = ", slow, "  ครึ่งชีวิต = ", log(0.5) / log(slow), " ไตรมาส")
