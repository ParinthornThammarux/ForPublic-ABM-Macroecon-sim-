# เล่นซ้ำลำดับธุรกรรมสุ่มที่ Python สร้าง (make_ledger_fixtures.py) บน Ledger ของ Julia แล้วเทียบทุกบิต:
#   digest ของ state หลังทุก op (รวม op ที่ error: state ต้องไม่เปลี่ยน), ชนิด error, รายการ invariant ที่พัง

using ABMEngine
using ABMEngine: Ledger, load_contract, flow_index, Party, transfer!, transfer_pooled!, originate!,
    repay!, write_off!, reprice!, compact!, issue_bonds!, redeem_bonds!, grant_advance!, repay_advance!,
    acquire!, depreciate!, add_inventory_value!, remove_inventory_value!, bail_in!, write_off_inventory!,
    write_down_capital!, switch_bank!, begin_period!, initialize_balance_sheet!, load_initial!,
    find_violations, state_digest, STOCK_FIELDS, SECTOR_NAMES, FIRM, BANK, HOUSEHOLD

const SECTOR_BY_NAME = Dict(name => i for (i, name) in enumerate(SECTOR_NAMES))
# argument ที่เป็น index ของ agent/loan (0-based ในไฟล์ → 1-based ใน Julia)
const INDEX_KEYS = Set(["pidx", "qidx", "index", "borrower", "lender", "loan_ids", "bank", "firm",
                        "owner", "new_bank", "hhbank", "firmbank"])

ints(s) = isempty(s) ? Int[] : parse.(Int, split(s, ','))
floats(s) = isempty(s) ? Float64[] : parse.(Float64, split(s, ','))

function parse_args(parts)
    args = Dict{String,String}()
    for p in parts
        k, v = split(p, '='; limit=2)
        args[k] = v
    end
    return args
end

idx(args, key) = ints(args[key]) .+ 1
party(args, skey, ikey) = Party(SECTOR_BY_NAME[args[skey]], idx(args, ikey))
book(l::Ledger, args) = args["book"] == "firm" ? l.loans : l.household_loans

"""รัน op หนึ่งรายการ คืน operating_profit สำหรับ op `profit` (ไม่ใช่ → nothing)"""
function apply_op!(l::Ledger, kind::AbstractString, a::Dict{String,String})
    c = l.contract
    if kind == "transfer"
        transfer!(l, flow_index(c, a["flow"]), party(a, "psec", "pidx"), party(a, "qsec", "qidx"),
                  floats(a["amount"]))
    elseif kind == "transfer_pooled"
        transfer_pooled!(l, flow_index(c, a["flow"]), party(a, "psec", "pidx"), floats(a["paid"]),
                         party(a, "qsec", "qidx"), floats(a["received"]))
    elseif kind == "originate"
        originate!(l, book(l, a), idx(a, "borrower"), idx(a, "lender"), floats(a["amount"]),
                   floats(a["rate"]), ints(a["term"]))
    elseif kind == "repay"
        repay!(l, book(l, a), idx(a, "loan_ids"), floats(a["amount"]))
    elseif kind == "write_off"
        write_off!(l, book(l, a), idx(a, "loan_ids"), haskey(a, "amount") ? floats(a["amount"]) : nothing)
    elseif kind == "reprice"
        reprice!(book(l, a), idx(a, "loan_ids"), parse(Float64, a["delta"]))
    elseif kind == "loans_compact"
        compact!(book(l, a))
    elseif kind == "issue_bonds"
        issue_bonds!(l, party(a, "sec", "index"), floats(a["amount"]))
    elseif kind == "redeem_bonds"
        redeem_bonds!(l, party(a, "sec", "index"), floats(a["amount"]))
    elseif kind == "grant_advance"
        grant_advance!(l, idx(a, "bank"), floats(a["amount"]))
    elseif kind == "repay_advance"
        repay_advance!(l, idx(a, "bank"), floats(a["amount"]))
    elseif kind == "acquire"
        acquire!(l, l.capital, idx(a, "owner"), floats(a["units"]), floats(a["cost"]),
                 parse(Int, a["period"]), parse(Int, a["life"]))
    elseif kind == "depreciate"
        depreciate!(l, l.capital, parse(Int, a["period"]))
    elseif kind == "capital_compact"
        compact!(l.capital)
    elseif kind == "add_inventory"
        add_inventory_value!(l, idx(a, "firm"), floats(a["value"]))
    elseif kind == "remove_inventory"
        remove_inventory_value!(l, idx(a, "firm"), floats(a["value"]))
    elseif kind == "bail_in"
        bail_in!(l, party(a, "sec", "index"), floats(a["amount"]))
    elseif kind == "inventory_write_off"
        write_off_inventory!(l, Party(FIRM, idx(a, "index")), floats(a["amount"]))
    elseif kind == "capital_write_down"
        write_down_capital!(l, Party(FIRM, idx(a, "index")), floats(a["amount"]))
    elseif kind == "switch_bank"
        switch_bank!(l, SECTOR_BY_NAME[a["sec"]], idx(a, "index"), idx(a, "new_bank"))
    elseif kind == "begin_period"
        begin_period!(l)
    elseif kind == "corrupt"
        getfield(l.stocks, Symbol(a["field"]))[parse(Int, a["index"]) + 1] += parse(Float64, a["delta"])
    elseif kind == "profit"
        return Dict{Int,Vector{Float64}}(FIRM => floats(a["firm"]), BANK => floats(a["bank"]))
    else
        error("op ไม่รู้จัก: $kind")
    end
    return nothing
end

"""อ่านไฟล์ case แล้วเล่นซ้ำ คืนรายการ (case, ลำดับ op, บรรทัด op, ผลที่คาด, ผลที่ได้) ที่ไม่ตรง"""
function replay_all(path::AbstractString, contract_path::AbstractString)
    contract = load_contract(contract_path)
    mismatches = NamedTuple[]
    n_ops = 0
    ledger = nothing
    name = ""
    op_no = 0
    last_op = ""
    failed = false
    for raw in eachline(path)
        parts = split(raw)
        kind = parts[1]
        if kind == "case"
            name, ledger, op_no, failed = parts[2], nothing, 0, false
        elseif kind == "setup"
            a = parse_args(parts[2:end])
            ledger = Ledger(contract; household_bank=idx(a, "hhbank"), firm_bank=idx(a, "firmbank"),
                            n_banks=parse(Int, a["nb"]))
        elseif kind == "init"
            a = parse_args(parts[2:end])
            initialize_balance_sheet!(ledger; household_deposit=floats(a["hh_deposit"]),
                firm_deposit=floats(a["firm_deposit"]), firm_inventory_value=floats(a["inventory"]),
                bank_reserves=floats(a["reserves"]), bank_bonds=floats(a["bonds"]),
                bank_advances=floats(a["advances"]), government_account=parse(Float64, a["gov"]))
        elseif kind == "load_loans"
            a = parse_args(parts[2:end])
            load_initial!(ledger, book(ledger, a), idx(a, "borrower"), idx(a, "lender"),
                          floats(a["remaining"]), floats(a["rate"]), ints(a["term"]);
                          principal=floats(a["principal"]))
        elseif kind == "load_capital"
            a = parse_args(parts[2:end])
            load_initial!(ledger, ledger.capital, idx(a, "owner"), floats(a["units"]), floats(a["cost"]),
                          floats(a["value"]), ints(a["bought_at"]), parse(Int, a["life"]))
        elseif kind == "op"
            op_no += 1
            n_ops += 1
            last_op = raw
            failed && continue
            a = parse_args(parts[2:end])
            kind_name = a["op"]
            err = "ok"
            profit = nothing
            try
                profit = apply_op!(ledger, kind_name, a)
            catch e
                err = string(nameof(typeof(e)))
            end
            viol = find_violations(ledger; require_cb_net_worth_zero=false, operating_profit=profit)
            global pending_result = (err, state_digest(ledger),
                                     join(("$(v.invariant)@@$(v.where_)" for v in viol), ";;"))
        elseif kind == "res"
            failed && continue
            m = match(r"^res err=(\S+) digest=(\S+) viol=(.*)$", raw)
            expected = (m[1], m[2], m[3])
            got = op_no == 0 ? ("ok", state_digest(ledger), "") : pending_result
            if got != expected
                failed = true
                push!(mismatches, (case=name, op_no=op_no, op=op_no == 0 ? "(initial state)" : last_op,
                                   expected=expected, got=got))
            end
        end
    end
    return n_ops, mismatches
end
