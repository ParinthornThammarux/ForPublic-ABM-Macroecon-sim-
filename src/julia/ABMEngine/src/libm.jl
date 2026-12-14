# ฟังก์ชันทรานเซนเดนทัลที่ตรงกับ Python ทุกบิต: เรียก libm ของระบบตัวเดียวกับที่ CPython ใช้
#
# `float.__pow__`, `math.exp`, `math.log` ของ Python เรียก `pow`/`exp`/`log` ของ libm ของเครื่องตรงๆ ส่วน Julia
# ใช้ implementation ของตัวเอง (`^`, `exp`, `log` ใน Base) ซึ่งต่างจาก glibc 1 ulp เป็นบางค่า (`^` ราว 1% ของค่าสุ่ม
# ที่วัดแล้ว) จึงเรียก libm ของระบบ ส่วน `np.exp`/`np.log` แบบ array ใช้ SIMD ของ CPU ที่ต่างจาก libm 1 ulp
# (exp 4.6%, log 0.01% ที่เครื่อง AVX-512) Python จึงเปลี่ยนไปใช้ `abm._libm` (ผ่าน `math`) ในจุดที่ต้องตรงกับ Julia
# ระบบที่ไม่ใช่ Linux ใช้ Base (ไม่รับประกัน bit parity: ไม่มี fixture ยืนยัน)

@static if Sys.islinux()
    python_pow(x::Float64, y::Float64) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, y)
    libm_exp(x::Float64) = ccall((:exp, "libm.so.6"), Float64, (Float64,), x)
    libm_log(x::Float64) = ccall((:log, "libm.so.6"), Float64, (Float64,), x)
else
    python_pow(x::Float64, y::Float64) = x^y
    libm_exp(x::Float64) = exp(x)
    libm_log(x::Float64) = log(x)
end
