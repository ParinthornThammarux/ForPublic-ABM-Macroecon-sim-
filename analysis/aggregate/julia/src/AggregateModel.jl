"""
โมเดล aggregate ระดับ A (Plan.md §10.1): เศรษฐกิจปิด ไม่มีทุน/สินเชื่อ/ดอกเบี้ย

เครื่องมือวินิจฉัยนอก model core: ไม่ import อะไรจาก src/abm/ และไม่มีเลขสุ่ม parameter มาจาก
`export_params.py` (ModelConfig จริงของ ABM) ไม่ได้ copy ค่าไว้ในไฟล์นี้ สมการเป็นข้อ 2 ของ §10.1
(ลำดับคำนวณ 2 → 6 → 1 → 4 → 3 → 5) ใช้ w = 1 เป็น numéraire

Closure ของระดับนี้ยังเป็น identity (C1: จ้างงาน = ที่ต้องการ ตัดที่เพดาน 1 − g_N, C3: ไม่มี rationing,
C6: π⁺ = π) และ C2 ใช้ representative firm ตามที่ §10.1 ข้อ 6 ระบุ การประมาณ closure จริงจาก ABM ยังไม่ได้ทำ
"""
module AggregateModel

using ForwardDiff
using JSON
using LinearAlgebra
using NonlinearSolve

export Params, Closures, IDENTITY_CLOSURES, load_params, load_closures, step, effective_markup,
    employment_from_markup, steady_state, steady_state_closed, jacobian_at, STATE_NAMES

"""สถานะปลายไตรมาส t−1 (8 ตัว) ใช้ lag ของ s และ YD เพราะข้อ 2 (ยอดขายที่คาด) และ markup ใช้ s_{t−1}
ส่วน e_p คือจ้างงานเอกชนต่อหัวของไตรมาสก่อน (C1 เป็นการปรับตัวบางส่วนจึงต้องมี lag)"""
const STATE_NAMES = ("s_e", "s", "inv", "mu", "d", "yd_e", "YD", "e_p")

struct Params
    a::Float64
    chi::Float64
    r_L::Float64
    r_D::Float64
    nu::Float64
    lambda::Float64
    delta_mu::Float64
    gap_floor::Float64
    rho_f::Float64
    alpha_10::Float64
    iota::Float64
    alpha_2::Float64
    xi::Float64
    tau_w::Float64
    tau_pi::Float64
    beta::Float64
    g_N::Float64
end

"""
Closure ที่ประมาณจาก ABM (Plan.md §10.1 ข้อ 3; ประมาณโดย `analysis/aggregate/closures_fit.py`)

- `kappa` (C2): ḡ_μ = g(inv/s) + κ โดย g คือ g ของ representative firm
- `u_f`, `theta` (C1 + C5): จ้างงานเป้าหมาย e* = min(e^d, 1 − g_N − u_f) โดย e^d = y^d / a ต่อหัว และ
  e_p,t = e_p,t−1 + θ (e* − e_p,t−1) u_f คือการว่างงานเชิงเสียดทานที่ตลาดแรงงานติดเพดาน (ใน ABM
  ตำแหน่งว่างที่เติมไม่ได้มีเสมอ จึงเป็น regime ที่อุปทานแรงงานจำกัด: ดู docs/validation/aggregate_closures.md §7)
  และ θ คือความเร็วที่การว่างงานดึงกลับเข้า u_f ส่วนการปัดขึ้น (C5) รวมอยู่ใน e^d − e_p ที่เป็นผลลัพธ์
- `pi_w` (C4): การเปลี่ยนค่าจ้างเฉลี่ยต่อไตรมาส ตัวแปรทุกตัวอยู่ในหน่วย w ของไตรมาสนั้น ๆ จึงต้องแปลงสต็อก
  และค่าที่ lag (d, yd^e, benefit และค่าจ้างรัฐที่อิง w̄_{t−1}) ด้วย 1/(1+π_w) ส่วนผลต่อ WAC (ต้นทุนสต็อก
  ตามหลัง ~ν ไตรมาส) เล็กกว่าอีกสองอันดับ จึงไม่ใส่

`IDENTITY_CLOSURES` (κ = 0, u_f = 0, θ = 1, π_w = 0) คือโมเดลที่ใช้ตรวจเกณฑ์ 6.1
"""
struct Closures
    kappa::Float64
    u_f::Float64
    theta::Float64
    pi_w::Float64
end

# u_f = 0 + e* = min(e^d, 1 − g_N): ไม่มีแรงเสียดทาน (ไม่ใช่ identity ของ e_p = e^d เมื่อ e^d เกินเพดาน แต่ที่
# steady state ของ 6.1 e^d < 1 − g_N จึงเทียบเท่า)
const IDENTITY_CLOSURES = Closures(0.0, 0.0, 1.0, 0.0)

"""อ่านค่าประมาณจาก `closures.json` ของ `aggregate_closures_fit.py`"""
function load_closures(path::AbstractString)
    est = JSON.parsefile(path)["estimates"]
    return Closures(est["kappa"], est["u_f"], est["theta"], get(est, "pi_w", 0.0))
end

"""อ่าน parameter ที่ `export_params.py` สร้าง และปฏิเสธ config ที่ไม่ใช่ระดับ A"""
function load_params(path::AbstractString)
    raw = JSON.parsefile(path)
    raw["markup_rule"] == "gap" ||
        error("ระดับ A รองรับเฉพาะ markup_rule = \"gap\" (ได้ $(raw["markup_rule"]))")
    raw["n_kfirms"] == 0 || error("ระดับ A ต้องไม่มี K-firm")
    raw["wage_indexation"] == 0 || error("ระดับ A ต้อง wage_indexation = 0 (nominal growth อยู่ระดับ B)")
    raw["policy_rate"] == 0 || error("ระดับ A ต้อง policy rate = 0 (พจน์ดอกเบี้ยอยู่ระดับ B)")
    raw["rho_f"] == 1 || error("ระดับ A ต้อง ρ_f = 1 (ระดับ B ขึ้นไปจึงมี d_f สะสม)")
    raw["wage"] == 1 || error("ใช้ w = 1 เป็นหน่วยวัด")
    return Params((Float64(raw[string(k)]) for k in fieldnames(Params))...)
end

"""m_eff = (1+μ)(1+χ r^L) − 1: markup ที่มีผลต่อราคา (`unit_price`)"""
effective_markup(p::Params, mu) = (1 + mu) * (1 + p.chi * p.r_L) - 1

clip(x, lo, hi) = min(max(x, lo), hi)

"""
    step(x, p, cl = IDENTITY_CLOSURES) -> x′

หนึ่งไตรมาสของข้อ 2 (Plan.md §10.1) x = (s_e, s, inv, μ, d, yd_e, YD) ของไตรมาสก่อนหน้า
"""
function step(x::AbstractVector, p::Params, cl::Closures = IDENTITY_CLOSURES)
    s_e, s, inv, mu, d_raw, yd_e_raw, yd_prev, e_prev = x
    deflator = 1 + cl.pi_w  # w_t / w_{t−1}: แปลงค่าที่เก็บเป็นหน่วย w_{t−1} ให้เป็นหน่วย w_t
    d = d_raw / deflator
    # ข้อ 2: ยอดขายที่คาด (และ yd^e ของข้อ 3: ทั้งคู่คำนวณต้นไตรมาสจากค่า lag)
    s_e′ = s_e + p.lambda * (s - s_e)
    yd_e′ = (yd_e_raw + p.xi * (yd_prev - yd_e_raw)) / deflator
    # ข้อ 6: markup (กฎ gap) ใช้ g ของ representative firm (closure C2) และตัวคูณ δ_μ/2
    g = clip((p.nu * s - inv) / (p.nu * s), p.gap_floor, 1.0) + cl.kappa
    mu′ = mu * (1 + p.delta_mu / 2 * g)
    m = effective_markup(p, mu′)
    # ข้อ 1: การผลิตและจ้างงาน (closure C1 = identity ตัดที่เพดาน 1 − g_N)
    y_desired = max(0.0, s_e′ * (1 + p.nu) - inv)
    e_target = min(y_desired / p.a, 1 - p.g_N - cl.u_f)
    e_p = e_prev + cl.theta * (e_target - e_prev)
    y = p.a * e_p
    # ข้อ 4: งบบริโภคและยอดขายจริง (ไม่มี rationing: C3 = identity)
    alpha_1 = clip(p.alpha_10 - p.iota * p.r_D, 0.0, 1.0)
    c_budget = alpha_1 * yd_e′ + p.alpha_2 * d
    s′ = min(p.a * c_budget / (1 + m), y + inv)
    # ข้อ 3: รายได้ HH (กำไรตามยอดขาย ไม่ใช่ผลผลิต; C6: π⁺ = π)
    profit = m / p.a * s′
    u = 1 - e_p - p.g_N
    yd = (1 - p.tau_w) * (e_p + p.g_N / deflator + p.rho_f * (1 - p.tau_pi) * profit) +
         p.beta / deflator * u
    # ข้อ 5: สต็อกและเงินฝาก HH (รายจ่ายจริง)
    inv′ = inv + y - s′
    d′ = d + yd - (1 + m) / p.a * s′
    return [s_e′, s′, inv′, mu′, d′, yd_e′, yd, e_p]
end

"""
    employment_from_markup(p, m) -> e_p

จ้างงานเอกชนต่อหัวที่ตลาดสินค้า clear ที่ markup m_eff (รูปปิดจากข้อ 3–5 ที่ steady state:
C = YD = (1+m) e_p) ใช้เป็นคำตอบอิสระเทียบกับ `steady_state` (ที่แก้ทั้งระบบด้วย Newton)
"""
function employment_from_markup(p::Params, m)
    keep = 1 - p.tau_w
    denominator = (1 + m) - keep * (1 + p.rho_f * (1 - p.tau_pi) * m) + p.beta
    return (keep * p.g_N + p.beta * (1 - p.g_N)) / denominator
end

"""
    steady_state(p, mu) -> NamedTuple

แก้ F(x) = x ด้วย Newton ที่ μ คงที่ (ตัวแปรอื่นอีก 7 ตัวเป็นไม่ทราบค่า) markup ไม่ถูกแก้เพราะที่ g = 0
ทิศ μ เป็นทิศเป็นกลางอยู่แล้ว (H0: steady state เป็นเส้น) จึงต้องกำหนดเอง
"""
function steady_state(p::Params, mu; tol = 1e-13)
    m = effective_markup(p, mu)
    e_guess = employment_from_markup(p, m)
    s0 = p.a * e_guess
    yd0 = (1 + m) * e_guess
    d0 = (1 - p.alpha_10) * yd0 / p.alpha_2
    guess = [s0, s0, p.nu * s0, d0, yd0, yd0, e_guess] .* (1 + 1e-3) # ไม่เริ่มที่คำตอบ เพื่อให้ Newton ทำงานจริง
    unpack(z) = [z[1], z[2], z[3], mu, z[4], z[5], z[6], z[7]]
    residual(z, _) = (step(unpack(z), p) .- unpack(z))[[1, 2, 3, 5, 6, 7, 8]]
    sol = solve(NonlinearProblem(residual, guess), NewtonRaphson(); abstol = tol)
    SciMLBase.successful_retcode(sol) || error("Newton ไม่ลู่เข้า: $(sol.retcode)")
    x = unpack(sol.u)
    return (x = x, e_p = x[2] / p.a, m_eff = m, residual = maximum(abs, step(x, p) .- x))
end

"""
    steady_state_closed(p, cl, guess) -> NamedTuple

แก้ F(x) = x ครบทั้ง 8 ตัวแปรรวม μ (ใช้เมื่อ closure ทำให้ทิศ μ มีแรงดึงกลับ: ถ้า κ = 0 และ c = identity
ระบบเป็นเส้นของ steady state และ Jacobian เอกพจน์ ใช้ `steady_state` ที่ตรึง μ แทน)
"""
function steady_state_closed(p::Params, cl::Closures, guess::AbstractVector; tol = 1e-13)
    residual(z, _) = step(z, p, cl) .- z
    sol = solve(NonlinearProblem(residual, collect(guess)), NewtonRaphson(); abstol = tol)
    SciMLBase.successful_retcode(sol) || error("Newton ไม่ลู่เข้า: $(sol.retcode)")
    x = sol.u
    m = effective_markup(p, x[4])
    return (x = x, mu = x[4], m_eff = m, e_p = x[2] / p.a, u = 1 - x[2] / p.a - p.g_N,
        inv_over_s = x[3] / x[2], residual = maximum(abs, step(x, p, cl) .- x))
end

"""
    steady_state_closed(p, cl) -> NamedTuple

เหมือนข้างบน แต่เริ่ม Newton จากคำตอบของโมเดล identity ที่ μ ต่างๆ (0.02, 0.04, … 0.50) ตามลำดับ จนกว่า
จะได้คำตอบที่ residual < 1e-10 (ไม่ใช้ค่าที่ ABM วัดได้เป็นจุดเริ่ม) ถ้าไม่มีจุดเริ่มไหนลู่เข้าจะ error
"""
function steady_state_closed(p::Params, cl::Closures)
    for mu in 0.02:0.02:0.5
        try
            guess = steady_state(p, mu).x
            ss = steady_state_closed(p, cl, guess)
            ss.residual < 1e-10 && return ss
        catch
        end
    end
    error("ไม่พบ steady state จากจุดเริ่มใด ๆ ใน μ ∈ [0.02, 0.5]")
end

"""Jacobian ของ F ที่ x (ForwardDiff) ในทิศของ 8 ตัวแปรสถานะ"""
jacobian_at(p::Params, x, cl::Closures = IDENTITY_CLOSURES) =
    ForwardDiff.jacobian(z -> step(z, p, cl), x)

end # module
