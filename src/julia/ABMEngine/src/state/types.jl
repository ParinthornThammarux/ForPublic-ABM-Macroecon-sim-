# state ของ agent และของโมเดล (SoA: src/abm/agents/*.py, model.py)
#
# ชื่อ field ตรงกับ Python ทุกตัว: loader เทียบชุดชื่อแบบเข้มงวด (ขาดหรือเกินฝั่งไหนก็ error) จึงรู้ทันทีเมื่อ
# Python เพิ่ม/เปลี่ยน state ข้อมูลที่เป็น index นับจาก 1 (Python นับจาก 0): ดู `INDEX_ARRAYS`
# household.employer: firm = 1..N, UNEMPLOYED = 0, PUBLIC = -1 (Python: 0..N-1, -1, -2: บวก 1 ทุกค่า)

# ลำดับ step ต่อ period (src/abm/schedule.py `STEPS`: เลขเรียงตามลำดับรัน) Python ส่งลำดับของตัวเองใน header และ
# Julia ตรวจว่าตรงกัน (golden rule ข้อ 7: ลำดับแก้ที่ `schedule.py` ที่เดียว)
const STEP_ORDER = Tuple(1:15)

const UNEMPLOYED = 0
const PUBLIC = -1

"""array ที่เก็บ index (นับจาก 0 ใน Python → บวก 1 ตอนอ่าน ลบ 1 ตอนเขียนกลับ) ต้องตรงกับ `index_arrays` ใน header"""
const INDEX_ARRAYS = Set([
    "households.employer", "households.supplier", "firms.capital_supplier",
    "government.purchase_supplier", "rest_of_world.export_supplier",
    "ledger.hh_bank", "ledger.firm_bank",
    "ledger.loans.borrower", "ledger.loans.lender",
    "ledger.household_loans.borrower", "ledger.household_loans.lender",
    "ledger.capital.owner", "model.active_interventions",
])

mutable struct Households
    employer::Vector{Int}
    wage::Vector{Float64}
    reservation_wage::Vector{Float64}
    unemployment_duration::Vector{Int}
    yd_expected::Vector{Float64}
    yd_last::Vector{Float64}
    supplier::Vector{Int}
    arrears::Vector{Int}
    loan_proceeds::Vector{Float64}
    equity_weight::Union{Nothing,Vector{Float64}}
    mpc_scale::Union{Nothing,Vector{Float64}}
    skill::Union{Nothing,Vector{Float64}}  # ทักษะรายคน (§5.18.6): ค่าจ้างและผลผลิต ∝ ทักษะ; nothing = ทุกคน 1
    skill_base::Union{Nothing,Vector{Float64}}  # ทักษะตั้งต้นของแต่ละคน (§5.21): nothing = ทักษะไม่เสื่อม (δ_k = 0)
end

mutable struct Firms
    price::Vector{Float64}
    markup::Vector{Float64}
    wage_offer::Vector{Float64}
    inventory::Vector{Float64}
    sales::Vector{Float64}
    sales_expected::Vector{Float64}
    labor_demand::Vector{Int}
    n_workers::Vector{Int}
    unfilled_vacancies::Vector{Int}
    fired::Vector{Int}
    production::Vector{Float64}
    stock_for_sale::Vector{Float64}
    units_sold_previous::Vector{Float64}
    units_sold::Vector{Float64}
    revenue::Vector{Float64}
    cogs::Vector{Float64}
    profit::Vector{Float64}
    profit_tax::Vector{Float64}
    dividends::Vector{Float64}
    loan_interest_paid::Vector{Float64}
    principal_paid::Vector{Float64}
    deposit_interest_received::Vector{Float64}
    credit_demand::Vector{Float64}
    credit_granted::Vector{Float64}
    illiquid::Vector{Bool}
    loan_rate::Vector{Float64}
    productivity::Vector{Float64}
    is_capital_firm::Vector{Bool}
    capital_units::Vector{Float64}
    capacity::Vector{Float64}
    utilization::Vector{Float64}
    depreciation::Vector{Float64}
    profit_rate::Vector{Float64}
    operating_cash_flow::Vector{Float64}
    credit_default_probability::Vector{Float64}
    investment_units::Vector{Float64}
    investment_demand::Vector{Float64}
    investment_spent::Vector{Float64}
    investment_bought::Vector{Float64}
    capital_supplier::Vector{Int}
    target_profit_rate::Float64
    pd_risk_aversion_consumption::Float64
    pd_risk_aversion_capital::Float64
    markup_anchor_consumption::Float64
    markup_anchor_capital::Float64
    reference_loan_rate::Float64
    relative_capital_price::Float64
    equity_q::Union{Nothing,Float64}              # ตลาดหุ้น (§5.19): ราคาตลาด ÷ มูลค่าตามบัญชี (q) ร่วมของทุก firm
    equity_premium::Union{Nothing,Float64}        # ρ รายไตรมาส (NaN จนกว่าจะตั้งตอนไตรมาสแรกที่ปันผล > 0)
    dividend_expected::Union{Nothing,Float64}     # ปันผลรวมของ firm ที่คาดไว้ (ปรับเรียบ; NaN จนกว่าจะตั้งค่าแรก)
    payroll_budget::Union{Nothing,Vector{Float64}}  # วงเงินจ่ายค่าจ้างรวมของไตรมาส (§5.18.6: เมื่อมีทักษะ); nothing = ไม่ใช้
    loss_streak::Union{Nothing,Vector{Int}}       # จำนวนไตรมาสที่ขาดทุนติดกัน (§5.23: เมื่อ exit_loss_quarters > 0); nothing = ปิด
end

mutable struct Government
    purchase_supplier::Vector{Int}
    reference_wage::Float64
    public_wage::Float64
    benefit::Float64
    public_share::Float64
    reference_output::Float64
    bill_rate::Float64
    public_wage_bill::Float64
    purchases_value::Float64
    purchases_units::Float64
end

mutable struct Banks
    deposit_rate::Vector{Float64}
    profit::Vector{Float64}
    profit_tax::Vector{Float64}
    dividends::Vector{Float64}
    loan_losses::Vector{Float64}
    loss_carryforward::Vector{Float64}
    failed::Vector{Bool}
    after_tax_profit::Vector{Float64}
    deposit_interest_paid::Vector{Float64}
    loan_spread_offset::Union{Nothing,Vector{Float64}}  # sub-agent (§5.18.4): ส่วนต่างอัตราเงินกู้ของแต่ละ bank
end

mutable struct CentralBank
    policy_rate::Float64
end

mutable struct RestOfWorld
    export_supplier::Vector{Int}
    exchange_rate::Float64
    foreign_price::Float64
    export_scale::Float64
    previous_import_price::Float64
    real_exchange_rate::Float64
    import_share::Float64
    exports_value::Float64
    exports_units::Float64
    imports_value::Float64
    imports_units::Float64
end

"""state ทั้งโมเดล ณ จุดหนึ่งของเวลา (`Model` ของ Python) `C` คือชนิดของ config (NamedTuple จาก schema)"""
mutable struct ModelState{C}
    config::C                       # ค่าที่ใช้จริงใน period นี้ (base + intervention ที่ active)
    base_config::C
    config_table::Vector{Pair{Vector{Int},C}}  # config ที่ใช้จริงของแต่ละชุด intervention ที่ active (ไม่อยู่ใน dump)
    interventions::Vector{Intervention}
    active_interventions::Vector{Int}
    seed::Int
    t::Int
    ledger::Ledger
    households::Households
    firms::Firms
    government::Government
    banks::Banks
    central_bank::CentralBank
    rest_of_world::Union{Nothing,RestOfWorld}
    deposit_rate_pivot::Float64
    firm_failures::Int
    household_defaults::Int
    household_default_loss::Float64
    household_debt_service::Float64
    fire_sale_book_value::Float64
    fire_sale_proceeds::Float64
    firm_failures_consumption::Int
    firm_failures_illiquid::Int
    firm_default_exposure::Float64
    firm_default_loss::Float64
    firm_exits::Int                 # firm ที่เลิกกิจการเองในไตรมาสนี้ (§5.23): ไม่อยู่ใน dump
    firm_exit_loss::Float64         # loss ของ bank จาก firm ที่เลิกเอง (§5.23): ไม่อยู่ใน dump
    last_metrics::Union{Nothing,Dict{String,Float64}}
    metric_names::Vector{String}    # ลำดับคอลัมน์ของ metrics ใน period ล่าสุด (ไม่อยู่ใน dump: ใช้ตอนบันทึกผล)
    cpi_history::Vector{Float64}
    price_history::Vector{Float64}
    aggregate_shock::Float64        # z_t ของ shock ร่วมของการบริโภค (§5.22): 0 เสมอเมื่อปิด และไม่อยู่ใน dump
    investment_shock::Float64       # ζ_t ของ shock ของแผนลงทุน (§5.22.1): 0 เสมอเมื่อปิด และไม่อยู่ใน dump
end

"""field ค่าเดี่ยวของ `ModelState` ที่ dump เป็น `model.<ชื่อ>` (ที่เหลือมีที่เก็บเฉพาะ)"""
const MODEL_SCALAR_FIELDS = (:t, :seed, :deposit_rate_pivot, :firm_failures, :household_defaults,
                             :household_default_loss, :household_debt_service,
                             :fire_sale_book_value, :fire_sale_proceeds, :firm_failures_consumption,
                             :firm_failures_illiquid, :firm_default_exposure, :firm_default_loss)
