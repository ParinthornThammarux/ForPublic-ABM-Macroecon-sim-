"""ข้อความภาษาคนของ dashboard: ชื่อและคำอธิบาย parameter, หมวด, หน่วย, ชื่อ metric และช่วงเวลา

ชื่อใน schema (`config.py`) เป็นสัญลักษณ์ของสมการ ผู้ใช้ที่ไม่ได้อ่าน Plan.md อ่านไม่ออก ไฟล์นี้เป็นที่เดียวที่
เก็บข้อความภาษาคน (Plan.md §7.8) ทุก parameter ที่ intervention แก้ได้ **ต้องมีข้อความ** ที่นี่
(`tests/app/test_glossary.py` ตรวจกับ `parameter_catalog` เมื่อเพิ่ม parameter ใหม่ต้องเพิ่มข้อความด้วย)
คำอธิบายบอกว่า parameter ทำอะไรและค่ามากขึ้นแปลว่าอะไร ไม่ทำนายผลของนโยบาย (ผลมาจากการรันเท่านั้น)
"""

# หมวด = section ใน schema: (ชื่อที่ผู้ใช้เห็น, อธิบายหนึ่งบรรทัด)
SECTION_TEXT: dict[str, tuple[str, str]] = {
    "government": ("Government: taxes, benefits, employment and fiscal rules", "Fiscal policy"),
    "central_bank": ("Central bank: policy interest rate", "Monetary policy"),
    "banks": ("Commercial banks: lending, capital and interest rates", "Financial system"),
    "firms": ("Firms: prices, wages, dividends and investment", "Business sector behavior"),
    "households": ("Households: consumption, saving and job search", "Household behavior"),
    "open_economy": (
        "Rest of world: exchange rate, exports and imports",
        "Simplified foreign sector",
    ),
    "household_credit": (
        "Household credit",
        "Households borrow to consume, subject to a debt-service-to-income cap",
    ),
}

# path → (ชื่อสั้น, คำอธิบาย) เรียงตามความสำคัญเชิงนโยบายก่อนในแต่ละหมวด
PARAMETER_TEXT: dict[str, tuple[str, str]] = {
    # ---- รัฐบาล ----
    "government.income_tax_rate": (
        "Income tax rate",
        "Share of income (wages, dividends, interest) that households pay as tax",
    ),
    "government.income_tax_top_surcharge": (
        "Top-bracket wage tax (added to the normal rate)",
        "The part of a wage above the threshold (below) is taxed at this extra rate, so the tax is "
        "progressive: high earners pay a higher average rate. 0 = one flat rate for everyone",
    ),
    "government.income_tax_threshold": (
        "Wage threshold for the top-bracket tax (multiple of the average wage)",
        "Wages above this multiple of the average wage pay the top-bracket tax. The threshold "
        "moves "
        "with the average wage. Used only when the top-bracket tax is above 0",
    ),
    "government.capital_income_tax_premium": (
        "Capital income tax above the wage rate (percentage points)",
        "Dividends and deposit interest are taxed this much higher than the wage income tax rate. "
        "0 = same rate as wages",
    ),
    "government.profit_tax_rate": (
        "Profit tax rate (firms and banks)",
        "Share of profit that firms and banks pay as tax",
    ),
    "government.benefit_replacement_rate": (
        "Unemployment benefit (share of the average wage)",
        "Unemployed people receive this share of the average wage as benefit",
    ),
    "government.public_employment_share": (
        "Public employees (share of the labor force)",
        "The government employs this share of the whole labor force and pays wages from its budget",
    ),
    "government.purchases_share": (
        "Government purchases from private firms (share of output)",
        "Budget the government spends buying goods from private firms, relative to initial private "
        "output (0 = the government buys nothing)",
    ),
    "government.fiscal_rule": (
        "Fiscal rule",
        "none = no rule · debt_target = adjust public employment to hit a debt/GDP target · "
        "deficit_cap = adjust public employment to keep the deficit under a cap",
    ),
    "government.deficit_cap_ratio": (
        "Budget deficit/GDP cap (when using the deficit_cap rule)",
        "The annual deficit should not exceed this share of GDP. Can be negative (= a surplus "
        "target). Used when the fiscal rule is deficit_cap",
    ),
    "government.debt_target_ratio": (
        "Public debt/GDP target (when using the debt_target rule)",
        "Used when the fiscal rule is debt_target. Caution: on the current base this rule produces "
        "very high unemployment",
    ),
    "government.fiscal_adjustment_speed": (
        "Speed of public-employment adjustment under the fiscal rule",
        "Higher = the government hires or cuts public employees more aggressively when it breaks "
        "the fiscal rule",
    ),
    "government.public_employment_max_share": (
        "Public employment ceiling (share of the labor force)",
        "The fiscal rule may not raise public employment above this share",
    ),
    "government.procurement_units": (
        "Number of government procurement units",
        "How many units the government's purchasing budget is split into. More units = spread over "
        "more sellers (model detail)",
    ),
    # ---- ธนาคารกลาง ----
    "central_bank.policy_rate_annual": (
        "Policy interest rate (per year)",
        "The reference rate of the system. Banks set loan and deposit rates from it (used when the "
        "rate rule is fixed)",
    ),
    "central_bank.rule": (
        "Interest rate rule",
        "fixed = constant at the set value · taylor = adjusts to inflation and unemployment",
    ),
    "central_bank.inflation_target_annual": (
        "Inflation target (per year)",
        "Used when the rate rule is taylor: raise the rate when inflation is above target",
    ),
    "central_bank.natural_unemployment": (
        "Natural unemployment rate",
        "Used when the rate rule is taylor: cut the rate when unemployment is above this level",
    ),
    "central_bank.natural_rate_annual": (
        "Natural interest rate (per year)",
        "The rate treated as neutral in the taylor rule",
    ),
    "central_bank.taylor_inflation_weight": (
        "Weight on inflation in the taylor rule",
        "Higher = the central bank raises the rate harder when inflation is above target",
    ),
    "central_bank.taylor_unemployment_weight": (
        "Weight on unemployment in the taylor rule",
        "Higher = the central bank cuts the rate harder when unemployment is high",
    ),
    "central_bank.smoothing": (
        "Interest rate smoothing (taylor rule)",
        "Closer to 1 = the rate moves slowly; closer to 0 = it follows the rule immediately",
    ),
    "central_bank.reserve_spread_annual": (
        "Reserve interest below the policy rate (per year)",
        "Commercial banks earn the policy rate minus this on reserves held at the central bank",
    ),
    "central_bank.advance_spread_annual": (
        "Emergency loan rate above the policy rate (per year)",
        "Banks short of reserves borrow from the central bank at the policy rate plus this",
    ),
    "central_bank.bond_spread_annual": (
        "Government bond rate above the policy rate (per year)",
        "The interest the government pays when issuing bonds is the policy rate plus this",
    ),
    # ---- ธนาคารพาณิชย์ ----
    "banks.capital_ratio_min": (
        "Minimum bank capital ratio",
        "Minimum capital to risk-weighted assets. A bank cannot lend more when below it "
        "(bank capital is around 0.22 against the default requirement of 0.08, so it only binds "
        "once the requirement is raised to 0.20 or more)",
    ),
    "banks.capital_ratio_target": (
        "Bank capital target",
        "Banks pay dividends only when capital is at least this target, and the government "
        "recapitalizes a failed bank up to it",
    ),
    "banks.dscr_min": (
        "Minimum debt service coverage ratio (DSCR)",
        "Banks lend only when a firm's income is at least this many times its debt service. "
        "0 = this test is not used (on the current base this test rejects about half of loans)",
    ),
    "banks.max_firm_leverage": (
        "Ceiling on firm debt to assets",
        "Banks do not lend to a firm whose debt exceeds this share of (debt + equity)",
    ),
    "banks.credit_rationing": (
        "How banks ration credit",
        "leverage = reject when a firm's debt exceeds the leverage ceiling (the original rule) · "
        "pd = the bank estimates default probability from the firm's cash flow and lends as "
        "long as "
        "expected return is not negative (Caiani-style, with no leverage ceiling). If not set, the "
        "risk aversion is derived from the model's initial state",
    ),
    "banks.pd_steady_state_probability": (
        "Initial default probability of the representative firm in pd rationing",
        "Used to set the banks' risk aversion from the model's initial state. Lower = banks accept "
        "firms with thinner cash flow than before (only used with pd rationing)",
    ),
    "banks.pd_ocf_slope": (
        "Sensitivity of default probability to cash flow in pd rationing",
        "1 = Caiani's equation exactly. Higher = banks distinguish firms with different cash flows "
        "more sharply and are not overly sensitive to the interest rate (only used with pd "
        "rationing)",
    ),
    "banks.pd_capital_expected_cash_flow": (
        "Banks assess capital-good producers on expected cash flow",
        "On = capital-good producers' default probability is assessed from the profit expected "
        "from "
        "orders already received, instead of last quarter's cash flow (only used with pd "
        "rationing)",
    ),
    "banks.pd_ocf_excludes_deposit_interest": (
        "Banks exclude firms' deposit interest from cash flow when deciding on credit",
        "On = the bank removes interest earned on a firm's deposits before judging whether the "
        "firm "
        "can service debt. A firm holding lots of cash but with thin sales profit will not get "
        "more "
        "credit just because rates rose (off = interest is counted in cash flow, so these firms "
        "can "
        "borrow more after a rate hike). Only used with pd rationing",
    ),
    "banks.pd_leverage_weight": (
        "Weight of firm indebtedness in the bank's default-probability check",
        "0 = banks judge a loan only on the firm's cash flow (Caiani's rule). Higher = the bank "
        "also counts how indebted the firm would be after the loan, so heavily indebted firms get "
        "less and lightly indebted firms more. The average firm starts with the same chance of "
        "default either way. Only used with pd rationing",
    ),
    "banks.leverage_includes_capital": (
        "Banks count firms' machinery as equity",
        "On = when judging whether a firm is over its debt ceiling, the bank counts the firm's "
        "machinery as an asset (off = not counted, so a firm that borrowed heavily to buy "
        "machinery "
        "is refused all new loans)",
    ),
    "banks.dividend_payout": (
        "Share of profit that banks pay as dividends",
        "The rest is kept as capital. The more is paid out, the thinner bank capital becomes",
    ),
    "banks.loan_spread_annual": (
        "Loan rate above the policy rate (per year)",
        "Banks charge loan rate = policy rate + this (before the risk premia are added)",
    ),
    "banks.deposit_spread_annual": (
        "Deposit rate below the policy rate (per year)",
        "Banks pay deposit rate = policy rate − this",
    ),
    "banks.deposit_rate_beta": (
        "How closely the deposit rate follows the policy rate (0–1)",
        "1 = moves one-for-one (the original value). Lower = the deposit rate moves less than the "
        "policy rate, e.g. euro-area corporate deposits move about 0.2–0.5 of the policy move "
        "(the initial level is unchanged; only the response when the policy rate departs from its "
        "initial value changes)",
    ),
    "banks.floating_rate_share": (
        "Share of firm loans with a rate that floats with the policy rate (0–1)",
        "0 = fixed rate for the life of the contract (the original value) · 1 = fully floating: "
        "when "
        "the policy rate rises 1 point, old debt also becomes 1 point more expensive immediately. "
        "A middle value is the system's average share of floating debt (the initial level is "
        "unchanged; it matters only when the policy rate changes; not applied to household debt)",
    ),
    "banks.loan_term": (
        "Maturity of wage-financing loans",
        "Number of quarters over which the principal is repaid (equal installments)",
    ),
    "banks.investment_loan_term": (
        "Maturity of investment loans",
        "Number of quarters over which the investment part of the loan is repaid",
    ),
    "banks.resolution": (
        "How failed banks are resolved",
        "bail_out = the government recapitalizes · bail_in = deposits above the insured limit are "
        "written down",
    ),
    "banks.insured_deposit_limit": (
        "Deposit insurance limit per depositor (under bail_in)",
        "Deposits above this are written down when a bank fails under bail_in",
    ),
    "banks.reserve_requirement": (
        "Minimum reserves (share of deposits)",
        "Banks must hold at least this share of deposits as reserves",
    ),
    "banks.liquidity_target": (
        "Bank liquidity target (reserves/deposits)",
        "Below this, banks raise loan rates to cut lending",
    ),
    "banks.capital_shortfall_premium_annual": (
        "Rate premium when capital is below target",
        "Higher = banks raise loan rates more sharply as capital gets thin (model detail)",
    ),
    "banks.leverage_premium_annual": (
        "Rate premium for firm debt",
        "Higher = highly indebted firms pay more interest (model detail)",
    ),
    "banks.liquidity_premium_annual": (
        "Rate premium when liquidity is below target",
        "Higher = banks raise loan rates more sharply when reserves are tight (model detail)",
    ),
    "banks.credit_search_partners": (
        "Number of banks a firm compares when borrowing",
        "A firm samples this many banks and compares their rates. More = more competition",
    ),
    "banks.deposit_search_partners": (
        "Number of banks a depositor compares",
        "A depositor samples this many banks and compares deposit rates when considering a move",
    ),
    "banks.deposit_choice_intensity": (
        "Depositors' sensitivity to rate differences",
        "Higher = depositors move to a bank paying a higher rate more readily",
    ),
    # ---- บริษัท ----
    "firms.dividend_payout": (
        "Share of profit that firms pay as dividends",
        "Share of after-tax profit paid to households; the rest builds up as the firm's deposits "
        "(on the current base, setting it to 1 makes the economy collapse: unemployment about 69%)",
    ),
    "firms.wage_indexation_annual": (
        "Wage growth per year",
        "Offered wages rise automatically by this much every year. This sets the growth of GDP at "
        "current prices",
    ),
    "firms.wage_rule": (
        "Firm wage adjustment rule",
        "vacancy = raise when the firm cannot fill vacancies, cut when it has to lay off · "
        "threshold = raise when overall unemployment is below a threshold (Caiani-style)",
    ),
    "firms.idle_wage_cut": (
        "Firms with no employees cut their offered wage",
        "On = a firm with no staff and no vacancy posted cuts its offered wage a little at a time "
        "until its price is competitive, then hires again (off = it stays stuck at a high price "
        "that "
        "nobody can buy for a long time)",
    ),
    "firms.liquidity_payout": (
        "Share of excess cash that firms pay out as dividends (per quarter)",
        "A firm whose deposits exceed the level it needs pays this share of the excess to its "
        "owners "
        "every quarter, which forces continual borrowing from banks (0 = no payout, deposits can "
        "accumulate without limit)",
    ),
    "firms.liquidity_target": (
        "Cash a firm may hold (multiple of the quarterly wage bill)",
        "Deposits above this level are paid out as dividends at the share above",
    ),
    "firms.markup_rule": (
        "Markup adjustment rule",
        "shortage = raise or cut by the full step depending on whether goods are short or in "
        "excess · "
        "gap = adjust in proportion to the inventory gap (barely moves near target, and does not "
        "drift upward when shortages occur in more than half of cases)",
    ),
    "firms.markup_gap_floor": (
        "Lower bound of the inventory gap in the gap markup rule",
        "The more negative, the harder a firm with large inventories cuts its price (only used "
        "when "
        "the markup rule is gap)",
    ),
    "firms.markup_reversion": (
        "Pull of the price markup back to its initial value",
        "Share of the markup pulled back toward its initial level each quarter. 0 = no pull (the "
        "markup follows a free random walk). Used to stop the markup from climbing without "
        "limit when "
        "goods are short across the whole economy",
    ),
    "firms.price_adjust_probability": (
        "Probability that a firm adjusts its price in a given quarter",
        "Each firm draws whether to adjust its price (and markup) this quarter; the rest keep the "
        "old price. 1 = adjust every quarter as before; real prices change about every 8–11 months "
        "(≈ 0.25–0.32 per quarter). This value is not yet fitted to data: it lowers GDP volatility "
        "but also changes the model's credit structure",
    ),
    "firms.wage_adjust_probability": (
        "Probability that a firm adjusts its offered wage in a given quarter",
        "Like prices, but for the offered wage. 1 = adjust every quarter as before; studies find "
        "individual wages change 5–18% per quarter. This value is not yet fitted to data",
    ),
    "firms.calvo_wage_trend_indexation": (
        "Firms that do not adjust wages still move with the underlying inflation target",
        "Used together with wage adjustment that does not happen every quarter. Off = a firm that "
        "does not adjust keeps its old wage, so wages and inflation grow more slowly than "
        "target and "
        "financial ratios (credit, government debt, bank capital) drift. On = every firm moves "
        "with "
        "the target, and the firms that do adjust still respond to the labor market as before",
    ),
    "firms.investment_interest_multiplier": (
        "Sensitivity of investment to the loan interest rate",
        "Multiplier on the part of investment that interest rates suppress. 1 = the original "
        "formula "
        "(interest suppresses investment very little). Higher = more sensitive to interest. This "
        "value is used to test sensitivity and is not yet fitted to data",
    ),
    "firms.investment_excludes_deposit_interest": (
        "Deposit interest does not count as cash flow for investment",
        "On = the cash flow a firm uses to decide how much to invest leaves out the interest it "
        "earns on its deposits. A firm that holds more deposits than debt then does not invest "
        "more just because interest rates went up. Off = the original formula",
    ),
    "firms.investment_leverage_interest_weight": (
        "Extra investment cut at indebted firms when interest rates rise",
        "0 = off. Above 0 = when the loan rate rises, a firm cuts investment more the larger its "
        "debt is relative to its capital, because the extra interest eats into its own funds. "
        "Firms without debt are not affected. This value is used to test sensitivity and is not "
        "yet fitted to data",
    ),
    "firms.investment_debt_share": (
        "Share of planned investment always paid with a loan",
        "0 = off: a firm pays for new machines from its deposits first and borrows only what it "
        "is short of. Above 0 = a firm borrows this share of its planned investment even when it "
        "has enough cash, so its debt follows its investment plans rather than its cash "
        "shortfalls. Not yet fitted to data",
    ),
    "firms.fire_sale": (
        "Failed firms sell their capital in a fire sale",
        "On = a failed firm's capital is sold to new owners below book value, and the proceeds "
        "repay "
        "banks first; the loss on the sale is a real loss (off = capital passes to the new firm at "
        "full value, and banks recover little)",
    ),
    "firms.fire_sale_haircut": (
        "Discount on fire-sale capital",
        "Share of book value lost on sale (0.5 = sells for only half). Used when fire sales are on",
    ),
    "firms.fire_sale_wealth_cap": (
        "Cap on household money used to buy fire-sale capital",
        "Maximum share of total household deposits spent buying failed firms' capital in one "
        "quarter. Above this the sale price is cut proportionally",
    ),
    "firms.fire_sale_depth_impact": (
        "How much the fire-sale discount deepens when many firms fail at once",
        "0 = off (the discount stays fixed). Above 0 = when the capital sold in one quarter is "
        "large compared with household deposits, buyers can only absorb so much and the sale "
        "price falls further, so banks lose more in bad times. Used when fire sales are on. This "
        "value is used to test sensitivity and is not fitted to data",
    ),
    "firms.fire_sale_depth_normal": (
        "Fire-sale volume the market absorbs at the normal discount",
        "Share of total household deposits. Capital sold up to this amount in a quarter fetches "
        "the normal discount; only the part above it pushes the price down. Used when the depth "
        "effect above is on",
    ),
    "firms.fire_sale_haircut_max": (
        "Largest possible fire-sale discount",
        "Upper limit on the share of book value lost on a fire sale, so the price never falls to "
        "zero. Used when the depth effect is on",
    ),
    "firms.minimum_wage": (
        "Minimum wage (per person per quarter)",
        "A firm cannot offer a wage below this (0 = no minimum wage)",
    ),
    "firms.wage_unemployment_threshold": (
        "Unemployment threshold of the threshold wage rule",
        "Used when the wage rule is threshold: firms raise wages only when unemployment is "
        "below this",
    ),
    "firms.cost_channel_share": (
        "Share of wages that must be prepaid with loans (interest cost channel)",
        "Higher = interest passes through to goods prices more. 0 = this channel is off (part "
        "of the "
        "effect of interest rate policy relies on this value, and it has no reference source yet)",
    ),
    "firms.liquidity_buffer": (
        "Firm cash buffer (multiple of the quarterly wage bill)",
        "Deposits a firm sets aside on top of the wages it must pay. Firms borrow to hold this too",
    ),
    "firms.labor_productivity": (
        "Labor productivity",
        "Goods one worker produces per quarter. Higher = more total output",
    ),
    "firms.target_utilization": (
        "Target capacity utilization",
        "Firms invest more when utilization is above this share",
    ),
    "firms.investment_profit_weight": (
        "Weight of profit rate in investment",
        "Higher = more profitable firms increase investment more strongly",
    ),
    "firms.investment_utilization_weight": (
        "Weight of capacity utilization in investment",
        "Higher = firms running near full capacity increase investment more strongly",
    ),
    "firms.capital_duration": (
        "Machinery lifetime (quarters)",
        "Capital can be used for this long and then the whole batch expires",
    ),
    "firms.capital_labor_ratio": (
        "Capital per worker",
        "Higher = more capital is needed per job",
    ),
    "firms.capital_good_productivity": (
        "Labor productivity of capital-good producers",
        "Capital goods one worker at a K-firm produces per quarter",
    ),
    "firms.capital_firm_markup": (
        "Initial markup of capital-good producers",
        "How far the capital-good price is above cost at the start",
    ),
    "firms.inventory_target": (
        "Target inventory",
        "Share of expected sales that a firm wants to hold as inventory. Below this it raises "
        "prices; above it, it cuts prices",
    ),
    "firms.expectation_speed": (
        "Speed of sales expectation adjustment",
        "How fast a firm moves its expected sales toward actual sales each quarter "
        "(0 = no adjustment, 1 = follow the latest immediately)",
    ),
    "firms.markup_shock_max": (
        "Maximum price adjustment per quarter",
        "A firm changes its profit markup by at most this share at a time. Higher = more volatile "
        "prices",
    ),
    "firms.wage_shock_max": (
        "Maximum wage adjustment per quarter",
        "A firm changes its offered wage by at most this share at a time. Higher = more volatile "
        "wages",
    ),
    "firms.capital_search_partners": (
        "Number of capital-good sellers a firm compares",
        "Model detail: more = more competition among capital-good sellers",
    ),
    "firms.capital_choice_intensity": (
        "Price sensitivity when choosing a capital-good seller",
        "Model detail: higher = firms switch to cheaper sellers more readily",
    ),
    "firms.capital_extinction_floor": (
        "Minimum capital before investment is forced",
        "Model detail: when capital falls below this share of what is needed, the firm invests up "
        "to what it needs",
    ),
    "firms.entry_capital_to_wage_bill": (
        "Starting capital of a new firm (multiple of the average wage bill)",
        "A firm entering to replace a failed one receives this much capital from households",
    ),
    "firms.entry_size_ratio": (
        "Size of a new firm (relative to existing firms)",
        "A new firm's expected sales relative to the average of the firms still operating",
    ),
    # ---- ครัวเรือน ----
    "households.propensity_to_consume_income": (
        "Share of income that households spend",
        "Higher = households spend more of the income they receive (the rest is saved)",
    ),
    "households.propensity_to_consume_wealth": (
        "Share of wealth spent per quarter",
        "Households spend this much of accumulated savings each quarter on top of income",
    ),
    "households.saving_interest_sensitivity": (
        "Sensitivity of saving to the deposit rate",
        "Higher = when the deposit rate rises, households save more and spend less (the short-run "
        "effect of interest rate policy on GDP relies almost entirely on this value, and it has no "
        "reference source yet)",
    ),
    "households.income_expectation_speed": (
        "Speed of income expectation adjustment",
        "How fast households move expected income toward actual income each quarter",
    ),
    "households.skill_recovery_rate": (
        "Speed at which skills recover on returning to work",
        "In every quarter employed, decayed skill recovers this share of what was lost. Used only "
        "when the skill-decay-while-unemployed option is on",
    ),
    "households.skill_floor": (
        "Lowest level skills can decay to (share of initial skill)",
        "However long unemployment lasts, skill does not fall below this share of initial skill. "
        "Used only when the skill-decay-while-unemployed option is on",
    ),
    "households.reservation_wage_shock_max": (
        "Size of the cut in the unemployed's acceptable wage",
        "A long-term unemployed person lowers their acceptable wage by at most this share at a "
        "time",
    ),
    "households.reservation_wage_patience": (
        "Quarters of unemployment before accepting a lower wage",
        "Only after unemployment lasts longer than this do people start cutting their minimum "
        "acceptable wage",
    ),
    "households.goods_search_partners": (
        "Number of shops a household compares when buying",
        "Higher = households find cheaper shops more easily, so price competition is stronger",
    ),
    "households.labor_search_partners": (
        "Number of firms an unemployed person applies to per quarter",
        "Higher = people find jobs faster",
    ),
    "households.goods_choice_intensity": (
        "Buyers' sensitivity to price differences",
        "Higher = households switch to cheaper shops more readily",
    ),
    # ---- สินเชื่อครัวเรือน (เมื่อเปิด household_credit) ----
    "household_credit.target_debt_to_income": (
        "Household target debt (multiple of quarterly income)",
        "Households want debt equal to this multiple of expected after-tax income "
        "(4 = one year of income)",
    ),
    "household_credit.adjustment_speed": (
        "Speed of borrowing toward target debt",
        "Share of the gap between target debt and actual debt that households borrow each quarter",
    ),
    "household_credit.max_service_to_income": (
        "Debt-service-to-income (DSTI) cap",
        "Highest debt service (principal and interest) per quarter relative to income that banks "
        "allow. Lower this to simulate a tightening of household credit",
    ),
    "household_credit.loan_term": (
        "Household loan maturity (quarters)",
        "Principal is repaid in equal installments over this term. Shorter = higher payment per "
        "installment",
    ),
    "household_credit.spread_annual": (
        "Household loan rate spread per year",
        "Household loan rates are this much above corporate loan rates",
    ),
    "household_credit.spending_share": (
        "Share of a new loan that is spent immediately",
        "The rest of the new loan is kept as savings (1 = spent in full in the quarter borrowed)",
    ),
    "household_credit.default_after": (
        "Consecutive quarters of missed payments before a loan is written off",
        "A household that misses payments this many quarters in a row: the bank takes the whole "
        "loss",
    ),
    # ---- ต่างประเทศ (เมื่อเปิด open_economy) ----
    "open_economy.exchange_rate_index": (
        "Domestic currency depreciation (index, relative to initial)",
        "1.0 = unchanged exchange rate; above 1 = domestic currency weaker (more domestic money "
        "per "
        "unit of foreign currency). Exports become cheaper to foreigners, exports rise, and "
        "imports "
        "get more expensive",
    ),
    "open_economy.foreign_inflation_annual": (
        "Foreign inflation",
        "Foreign prices grow this much a year. If it is below domestic inflation, domestic goods "
        "become more expensive relative to foreign ones, so exports keep falling and imports keep "
        "rising",
    ),
    "open_economy.export_price_elasticity": (
        "Sensitivity of exports to relative prices",
        "Higher = exports respond more strongly when domestic goods become cheaper or dearer "
        "relative to foreign ones",
    ),
    "open_economy.import_price_elasticity": (
        "Sensitivity of imports to relative prices",
        "Higher = households switch more between domestic and imported goods when relative prices "
        "change",
    ),
    "open_economy.import_share": (
        "Share of consumption spent on imports (at equal prices)",
        "Share of the consumption budget spent on imports when domestic prices equal foreign "
        "prices. Higher = more money leaks abroad, so the fiscal multiplier is lower",
    ),
    "open_economy.import_share_max": (
        "Ceiling on the import share",
        "Maximum import share even if imports are much cheaper",
    ),
    "open_economy.export_buyers": (
        "Number of foreign buyers (purchasing units)",
        "How many equal units the foreign sector splits its purchasing budget into. More = spread "
        "over more firms",
    ),
}

# หน่วยใน schema (อังกฤษ) → ข้อความภาษาคน ไม่อยู่ในตาราง = แสดงตามเดิม
UNIT_TEXT: dict[str, str] = {
    "fraction": "fraction (0–1)",
    "fraction/quarter": "fraction per quarter",
    "per year": "per year (0.03 = 3%)",
    "quarters": "quarters",
    "share of average wage": "share of the average wage",
    "share of labor force": "share of the labor force",
    "share of initial private output": "share of initial private output",
    "share of wage bill": "share of the total wage bill",
    "share of after-tax profit": "share of after-tax profit",
    "share of expected sales": "share of expected sales",
    "share of capacity": "share of capacity",
    "share of deposits": "share of deposits",
    "debt / annual GDP": "debt ÷ annual GDP",
    "annual deficit / annual GDP": "annual deficit ÷ annual GDP",
    "goods/worker/quarter": "goods per worker per quarter",
    "dimensionless": "no unit",
    "rule name": "choose a rule",
    "times": "times",
    "firms": "firms",
    "banks": "banks",
    "buyers": "purchasing units",
    "ratio to e₀": "multiple of the initial value",
    "share of household consumption budget": "share of the household consumption budget",
}

# หน่วยที่ค่า 0–1 อ่านเป็นเปอร์เซ็นต์ได้ตรง ๆ (แสดง "= 20.5%" ข้างค่า)
PERCENT_UNITS = frozenset(
    {
        "fraction",
        "fraction/quarter",
        "per year",
        "share of average wage",
        "share of labor force",
        "share of initial private output",
        "share of wage bill",
        "share of after-tax profit",
        "share of expected sales",
        "share of capacity",
        "share of deposits",
        "share of household consumption budget",
    }
)

# ชื่อ metric ที่ผู้ใช้เห็นในหน้าผล (ไม่อยู่ในตาราง = ใช้ชื่อเดิมจาก report.STANDARD_METRICS)
METRIC_TEXT: dict[str, str] = {
    "gdp_real": "Real GDP",
    "consumption_real": "Consumption (real)",
    "investment_real": "Investment (real)",
    "unemployment_rate": "Unemployment rate",
    "inflation_yoy": "Inflation (year over year)",
    "real_wage": "Real wage",
    "loans_to_gdp": "Credit/GDP",
    "government_debt_to_gdp": "Public debt/GDP",
    "government_deficit_to_gdp": "Budget balance/GDP",
    "firm_failure_rate": "Firm failure rate",
    "bank_capital_ratio_min": "Bank capital ratio (lowest)",
    "income_gini": "Income inequality (Gini)",
    # เศรษฐกิจเปิด (Phase 6): แสดงเมื่อเปิด RoW เท่านั้น
    "cpi": "Consumer prices (CPI incl. imports)",
    "exports_real": "Exports (real)",
    "imports_real": "Imports (real)",
    "trade_balance_to_gdp": "Trade balance/GDP",
    "real_exchange_rate": "Real exchange rate (high = weaker currency)",
    "import_share": "Import share of consumption",
}

# วิธีอ่านผล: (คำศัพท์, ความหมาย) แสดงในกล่อง "How to read this page"
READING_GUIDE: tuple[tuple[str, str], ...] = (
    (
        "baseline (the no-policy case)",
        "The same simulated economy with nothing changed, using the same random numbers as the "
        "scenario so the two can be compared directly. Every number on this page is scenario minus "
        "baseline",
    ),
    (
        "Quarter / year",
        "1 quarter = 3 months. Quarter 0 is the first quarter the policy takes effect "
        "(Q4–11 = years 2–3 after the start)",
    ),
    (
        "% and pp (percentage points)",
        "Variables that are levels (GDP, wages) are shown as the % difference from baseline. "
        "Variables that are rates (unemployment, inflation, debt/GDP) are shown in percentage "
        "points, e.g. unemployment going from 6% to 5% = −1 pp",
    ),
    (
        "95% confidence interval (CI) and the ✱ mark",
        "Results come from many simulation runs (seeds). ✱ = in that window the confidence "
        "interval "
        "does not cross 0 in any quarter, so the effect is unlikely to be chance. A faded color = "
        "cannot tell whether there is an effect",
    ),
    (
        "Reliability labels 🟢🟡🔴",
        "🟢 can be interpreted · 🟡 use with care (look at differences only, not levels) · "
        "🔴 unreliable (the model's credit and financial-stability side is still far from the real "
        "economy)",
    ),
    (
        "These results show direction, not a forecast",
        "The model is not fitted to any country's data. Use it to see which way a policy pushes "
        "and "
        "through which mechanism, not as numbers that will actually happen",
    ),
)


def section_title(section: str) -> str:
    return SECTION_TEXT[section][0] if section in SECTION_TEXT else section


def parameter_label(path: str) -> str:
    """ชื่อภาษาคนของ parameter (ไม่มีในตาราง = ชื่อดิบ)"""
    return PARAMETER_TEXT[path][0] if path in PARAMETER_TEXT else path


def parameter_help(path: str) -> str:
    return PARAMETER_TEXT[path][1] if path in PARAMETER_TEXT else ""


def unit_text(unit: str) -> str:
    return UNIT_TEXT.get(unit, unit)


def percent_text(value: object, unit: str) -> str:
    """ "= 20.5%" สำหรับค่า 0–1 ที่หน่วยเป็นสัดส่วน ไม่งั้นข้อความว่าง"""
    if unit not in PERCENT_UNITS or isinstance(value, bool) or not isinstance(value, int | float):
        return ""
    return f"= {value * 100:.4g}%"


def metric_text(metric: str, fallback: str | None = None) -> str:
    return METRIC_TEXT.get(metric, fallback if fallback is not None else metric)


def years_text(lo: int, hi: int) -> str:
    """ช่วงไตรมาส [lo, hi) หลังเริ่มนโยบายเป็นปี: "Year 1", "Years 2–3", …"""
    first, last = lo // 4 + 1, (hi - 1) // 4 + 1
    return f"Year {first}" if first == last else f"Years {first}–{last}"


def window_text(lo: int, hi: int) -> str:
    """ "Years 2–3 (quarters 4–11)" ช่วงเวลาหลังเริ่มนโยบายที่อ่านเข้าใจได้"""
    return f"{years_text(lo, hi)} (quarters {lo}–{hi - 1})"
