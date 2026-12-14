# เทียบ kernel Julia กับ numba บน input ชุดเดียวกัน
#   julia -O3 --project=. bench_kernels.jl      (หลังรัน export_inputs.py)
# เขียนผลลัพธ์ลง data/julia_*.bin ให้ bench_kernels.py ตรวจว่าตรงกับ numba ทุกตัวเลข

include("kernels.jl")

const DATA = joinpath(@__DIR__, "data")
const INDEX_ARRAYS = Set(["lab_searchers", "lab_sampled", "gd_buyers", "gd_supplier",
                          "gd_candidates", "cr_borrowers", "cr_candidates"])

function load_all()
    arrays = Dict{String,Any}()
    for line in eachline(joinpath(DATA, "manifest.txt"))
        name, dtype, dims... = split(line)
        T = dtype == "int64" ? Int64 : Float64
        shape = parse.(Int, dims)
        a = Array{T}(undef, reverse(shape)...)  # C-order (n, Z) → Julia (Z, n)
        read!(joinpath(DATA, name * ".bin"), a)
        name in INDEX_ARRAYS && (a .+= 1)
        arrays[name] = ndims(a) == 1 ? vec(a) : a
    end
    return arrays
end

best_time(f, reps) = minimum(begin; t = time_ns(); f(); (time_ns() - t) / 1e3; end for _ in 1:reps)

function main()
    d = load_all()
    labor() = match_labor(d["lab_searchers"], d["lab_sampled"], d["lab_reservation"],
                          d["lab_offer"], d["lab_vacancies"])
    goods() = match_goods(d["gd_buyers"], d["gd_budget"], d["gd_supplier"], d["gd_candidates"],
                          d["gd_switch"], d["gd_price"], d["gd_stock"], 0.5)
    credit() = match_credit(d["cr_borrowers"], d["cr_need"], d["cr_candidates"], d["cr_quote"],
                            d["cr_service"], d["cr_leverage"], d["cr_capacity"], d["cr_share"])
    hired = labor(); trades = goods(); loans = credit()  # compile
    println("trade count: goods=", length(trades[1]), " loans=", length(loans[1]),
            " hired=", count(>(0), hired))
    for (name, f) in (("labor", labor), ("goods", goods), ("credit", credit))
        println(rpad(name, 8), round(best_time(f, 2000); digits = 1), " µs")
    end
    # ผลลัพธ์ → 0-based (−1 = ไม่ได้งาน) ให้ตรงกับ Python
    write(joinpath(DATA, "julia_labor.bin"), Int64.(hired .- 1))
    write(joinpath(DATA, "julia_goods_buyer.bin"), Int64.(trades[1] .- 1))
    write(joinpath(DATA, "julia_goods_seller.bin"), Int64.(trades[2] .- 1))
    write(joinpath(DATA, "julia_goods_qty.bin"), trades[3])
    write(joinpath(DATA, "julia_goods_supplier.bin"), Int64.(trades[4] .- 1))
    write(joinpath(DATA, "julia_credit_firm.bin"), Int64.(loans[1] .- 1))
    write(joinpath(DATA, "julia_credit_bank.bin"), Int64.(loans[2] .- 1))
    write(joinpath(DATA, "julia_credit_amount.bin"), loans[3])
    write(joinpath(DATA, "julia_credit_rate.bin"), loans[4])
end
main()
