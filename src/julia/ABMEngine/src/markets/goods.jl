# ตลาดสินค้า (src/abm/markets/goods.py)

"""ยอดขาย (หน่วยจริง) และรายรับ (nominal) ของแต่ละ firm จากรายการซื้อขาย (บวกตามลำดับรายการ)"""
function sales_by_firm(seller::Vector{Int}, quantity::Vector{Float64}, price::Vector{Float64})
    n_firms = length(price)
    return bincount(seller, quantity, n_firms),
           bincount(seller, quantity .* price[seller], n_firms)
end
