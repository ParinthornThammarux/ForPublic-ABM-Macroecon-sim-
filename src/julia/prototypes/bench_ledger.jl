# ดู bench_ledger.py: อ่าน state/รายการโอนเดียวกัน โอน 1 ครั้งเพื่อเทียบผล แล้ววัดเวลา
include("ledger.jl")
const DATA = joinpath(@__DIR__, "data")

readvec(name, T) = (n = filesize(joinpath(DATA, name * ".bin")) ÷ sizeof(T);
                    read!(joinpath(DATA, name * ".bin"), Vector{T}(undef, n)))

function main()
    n_h, n_f, n_b, n_flow, wages = parse.(Int, split(readline(joinpath(DATA, "ledger_meta.txt"))))
    mk() = Ledger(readvec("led_hh_deposit", Float64), readvec("led_firm_deposit", Float64),
                  readvec("led_hh_bank", Int) .+ 1, readvec("led_firm_bank", Int) .+ 1,
                  readvec("led_bank_reserves", Float64), readvec("led_bank_dep_liab", Float64),
                  readvec("led_cb_res_liab", Float64), n_flow)
    firm = readvec("pay_firm", Int) .+ 1
    hh = readvec("pay_hh", Int) .+ 1
    amount = readvec("pay_amount", Float64)
    w = wages + 1
    l = mk()
    transfer_firm_to_hh!(l, w, firm, hh, amount)
    write(joinpath(DATA, "julia_hh_deposit.bin"), l.hh_deposit)
    write(joinpath(DATA, "julia_firm_deposit.bin"), l.firm_deposit)
    write(joinpath(DATA, "julia_bank_reserves.bin"), l.bank_reserves)
    write(joinpath(DATA, "julia_bank_dep_liab.bin"), l.bank_deposits_liab)
    write(joinpath(DATA, "julia_cb_res_liab.bin"), l.cb_reserves_liab)
    write(joinpath(DATA, "julia_flows_hh.bin"), l.flows_hh[w, :])
    write(joinpath(DATA, "julia_flows_firm.bin"), l.flows_firm[w, :])
    ts = Float64[]
    for _ in 1:2000
        t = time_ns()
        transfer_firm_to_hh!(l, w, firm, hh, amount)
        push!(ts, (time_ns() - t) / 1e3)
    end
    sort!(ts)
    println("transfer ", length(amount), " รายการ (Julia): ", round(ts[1]; digits = 1), " µs (min), ",
            round(ts[length(ts) ÷ 2]; digits = 1), " µs (median)")
end
main()
