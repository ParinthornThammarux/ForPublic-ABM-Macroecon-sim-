# อ่านไฟล์ parameter หลายไฟล์ (JSON จาก export_params.py) แก้ steady state ที่ μ ที่ระบุ แล้วเขียน JSON ผลลัพธ์
#   julia --project=analysis/aggregate/julia solve_points.jl out.json mu in1.json in2.json ...
include(joinpath(@__DIR__, "src", "AggregateModel.jl"))
using .AggregateModel, JSON, LinearAlgebra

out, mu = ARGS[1], parse(Float64, ARGS[2])
results = map(ARGS[3:end]) do path
    p = load_params(path)
    ss = steady_state(p, mu)
    eig = eigvals(jacobian_at(p, ss.x))
    Dict(
        "file" => path, "m_eff" => ss.m_eff, "e_p" => ss.e_p, "residual" => ss.residual,
        "n_unit_eigenvalues" => count(l -> abs(abs(l) - 1) < 1e-8, eig),
        "max_modulus_other" => maximum(abs(l) for l in eig if abs(abs(l) - 1) >= 1e-8),
    )
end
write(out, JSON.json(results, 2))
