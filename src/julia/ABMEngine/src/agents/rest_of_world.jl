# Rest of World: ภาคต่างประเทศแบบ aggregate (src/abm/agents/rest_of_world.py, Plan.md §5.8)
# state อยู่ใน `RestOfWorld` (state/types.jl) ส่วนไฟล์นี้มีเฉพาะกฎ (pure function)

"""q_t = e_t p*_t / p̄_{t−1}  (สูงขึ้น = ค่าเงินในประเทศอ่อนลงเชิงแท้จริง: Plan.md §5.8)"""
real_exchange_rate(exchange_rate::Float64, foreign_price::Float64, domestic_price::Float64) =
    exchange_rate * foreign_price / domestic_price

"""X^d_t = X̄ q_t^{η_x}  (หน่วยสินค้า: Plan.md §5.8)"""
export_demand(export_scale::Float64, q::Float64, elasticity::Float64) =
    export_scale * python_pow(q, elasticity)

"""m_t = min(m^max, m̄ q_t^{−η_m})  สัดส่วนของงบบริโภคของ HH ที่ใช้ซื้อสินค้านำเข้า (§5.8)"""
import_share(base::Float64, cap::Float64, q::Float64, elasticity::Float64) =
    pymin(cap, base * python_pow(q, -elasticity))

"""p^m_t = e_t p*_t ราคาสินค้านำเข้าในสกุลเงินในประเทศ"""
import_price(row::RestOfWorld) = row.exchange_rate * row.foreign_price

"""CPI แบบ chain-weighted: CPI_t = CPI_{t−1} [(1−w) p̄_t/p̄_{t−1} + w p^m_t/p^m_{t−1}] (Plan.md §5.8)"""
function chain_cpi(previous_cpi::Float64, domestic_price::Float64, previous_domestic_price::Float64,
                   import_price::Float64, previous_import_price::Float64, import_weight::Float64)
    domestic_relative = domestic_price / previous_domestic_price
    import_relative = import_price / previous_import_price
    return previous_cpi * ((1.0 - import_weight) * domestic_relative + import_weight * import_relative)
end
