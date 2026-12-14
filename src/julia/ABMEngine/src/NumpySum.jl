"""ผลรวมแบบเดียวกับ `np.sum` ทุกบิต (pairwise summation ของ numpy)

`np.sum` ของ float64 ไม่ได้บวกตามลำดับ: อาร์เรย์ยาว < 8 บวกตรง ๆ, ≤ 128 ใช้ 8 accumulator แล้วรวมเป็นต้นไม้,
ยาวกว่านั้นแบ่งครึ่ง (ปัดให้เป็นพหุคูณของ 8) ตัวแปรสะสมเริ่มที่ 0 แล้วบวกผล pairwise ของ **ทั้งอาร์เรย์** (ตรวจแล้วกับ numpy 2.5.5 ที่ 330 ขนาด/ชุดข้อมูล:
การเริ่มที่สมาชิกตัวแรกแล้ว pairwise ที่เหลือให้ผลต่างที่ n = 5, 8, 9, 11… ซึ่งไม่ใช่สิ่งที่ numpy ทำ) ผลรวมที่ต่างกันแค่ 1 ulp ก็ทำให้ stock ของ ledger
(`cb_reserves_liab += delta.sum()`) ต่างกันและสะสมข้าม period จึงต้องตรงทุกบิต (Plan.md §1.5 เกณฑ์ 2)
`np.bincount` / `np.add.at` บวกตามลำดับ index ไม่ใช่ pairwise: ใช้ลูปธรรมดาได้
"""
module NumpySum

export npsum

const PW_BLOCKSIZE = 128

function pairwise(a::AbstractVector{Float64}, lo::Int, n::Int)
    if n < 8
        res = 0.0
        @inbounds for i in 0:(n - 1)
            res += a[lo + i]
        end
        return res
    elseif n <= PW_BLOCKSIZE
        r1 = a[lo]; r2 = a[lo + 1]; r3 = a[lo + 2]; r4 = a[lo + 3]
        r5 = a[lo + 4]; r6 = a[lo + 5]; r7 = a[lo + 6]; r8 = a[lo + 7]
        i = 8
        stop = n - (n % 8)
        @inbounds while i < stop
            r1 += a[lo + i]; r2 += a[lo + i + 1]; r3 += a[lo + i + 2]; r4 += a[lo + i + 3]
            r5 += a[lo + i + 4]; r6 += a[lo + i + 5]; r7 += a[lo + i + 6]; r8 += a[lo + i + 7]
            i += 8
        end
        res = ((r1 + r2) + (r3 + r4)) + ((r5 + r6) + (r7 + r8))
        @inbounds while i < n
            res += a[lo + i]
            i += 1
        end
        return res
    else
        n2 = n ÷ 2
        n2 -= n2 % 8
        return pairwise(a, lo, n2) + pairwise(a, lo + n2, n - n2)
    end
end

"""`np.sum(a)` สำหรับเวกเตอร์ float64 (ว่าง = 0.0)"""
npsum(a::AbstractVector{Float64}) = pairwise(a, firstindex(a), length(a))

end # module
