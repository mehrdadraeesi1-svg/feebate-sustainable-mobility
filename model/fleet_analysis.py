
import numpy as np
from car_model_optimized import Car
from copy import deepcopy

def compute_gov_income_for_each_vehicle(cars, annual_increase_rate, discount_rate, j, battery_price_df):
    """
    محاسبه درآمد دولت در صورت جایگزینی هر خودرو با یک خودروی بنزینی یارانه‌ای.
    """
    # خودروی مرجع: بنزینی با یارانه بالا
    base_car = deepcopy(cars[0])
    base_car.fuel_subsidy = 0.94

    base_income = base_car.discounted_cash_flow_cost(
        j, annual_increase_rate, discount_rate,
        battery_price_df, cumulative_distance=base_car.annual_vkt, type_cal=2
    )

    gov_income = {}
    for car in cars:
        # توجه: این خودروها subsidy متفاوت (مثلاً 0) دارند
        income = car.discounted_cash_flow_cost(
            j, annual_increase_rate, discount_rate,
            battery_price_df, cumulative_distance=car.annual_vkt, type_cal=2
        )
        
        delta_income = income - base_income
        gov_income[car.name] = delta_income
        
        # print(f'{car.name} = {delta_income}' )
    return gov_income
# ---------------
def compute_discounted_gov_income(cars, annual_increase_rate, discount_rate, years, battery_price_df):
    """
    محاسبه کل درآمد دولت در سال‌های آتی برای هر خودرو به صورت تنزیل‌شده (NPV)
    خروجی: dict شامل NPV درآمد برای هر خودرو
    """
    # Work on a copy: the previous implementation changed cars[0] in place,
    # which silently changed the baseline vehicle used later in the same year.
    base_car = deepcopy(cars[0])
    base_car.fuel_subsidy = 0.95

    income_dict = {car.name: 0.0 for car in cars}
    for j in range(years):
        base_income = base_car.discounted_cash_flow_cost(j, annual_increase_rate, discount_rate,
                                                         battery_price_df, cumulative_distance=0, type_cal=2)
        for car in cars:
            income = car.discounted_cash_flow_cost(j, annual_increase_rate, discount_rate,
                                                   battery_price_df, cumulative_distance=car.annual_vkt, type_cal=2)
            # discounted_cash_flow_cost() has already applied (1+r)^-j.
            # Dividing delta_income again caused an unintended double discount.
            # With type_cal=2 both values are negative subsidy outlays, so
            # income - base_income is the positive saving relative to the
            # 95%-subsidised gasoline baseline.
            delta_income = income - base_income
            income_dict[car.name] += delta_income
    return income_dict


def compute_fuel_subsidy_outlay(cars, annual_increase_rate, discount_rate,
                                years, battery_price_df):
    """Return lifetime NPV fuel-subsidy outlay per vehicle (USD/vehicle).

    The returned values are already discounted to the vehicle purchase year.
    A fleet-level accountant may discount a later purchase cohort once more to
    the common policy base year, but must not discount the within-life flows a
    second time.
    """
    return {
        car.name: sum(car.cash_flow(
            years, annual_increase_rate, discount_rate,
            battery_price_df, type_cal=1
        ))
        for car in cars
    }

def compute_vehicle_SCI_old(car, baseline_TCO, baseline_TCE, I_gov, alpha, beta, E_imp,
                        annual_increase_rate, emission_increase_rate, discount_rate,
                        years=15, battery_price_df=None, type_cal=0,report_print=False):
    """
    محاسبه شاخص انتخاب پایدار (SCI) برای یک خودرو.
    """
    if battery_price_df is None:
        battery_price_df = Car.battery_price_data

    tco = car.calculate_tco(years, annual_increase_rate, discount_rate, battery_price_df, type_cal)[-1]
    tce, _ = car.calculate_tce(years, discount_rate, emission_increase_rate,
                               V_m3=4.3e15, population=1_000_000, exposure_hours=2000, PPP_factor=4)

    deltaTCO = tco - baseline_TCO
    deltaTCE = tce[-1] - baseline_TCE
    if report_print:
        print(f'{car.name} deltaTCO: {deltaTCO} deltaTCE: {deltaTCE} fuel_subsidy: {car.fuel_subsidy}')

    A = I_gov - E_imp * deltaTCE
    SCI = 1 / (1 + np.exp(-beta * (alpha * A - (1 - alpha) * deltaTCO)))
    return SCI


def compute_vehicle_SCI_v1(
    car,
    baseline_TCO,
    baseline_TCE,
    baseline_I_gov,
    I_gov,
    alpha,
    beta,
    E_imp,
    annual_increase_rate,
    emission_increase_rate,
    discount_rate,
    years=15,
    battery_price_df=None,
    type_cal=0,
    report_print=False
):
    """
    محاسبه شاخص پایدار (SCI) به‌صورت نرمال‌شده نسبت به خودرو پایه.
    """

    if battery_price_df is None:
        battery_price_df = Car.battery_price_data

    # محاسبه TCO و TCE برای خودرو مورد بررسی
    tco = car.calculate_tco(years, annual_increase_rate, discount_rate, battery_price_df, type_cal)[-1]
    tce, _ = car.calculate_tce(years, discount_rate, emission_increase_rate,
                               V_m3=4.3e15, population=1_000_000, exposure_hours=2000, PPP_factor=4)

    # محاسبه نسبت‌های نرمال‌شده
    tco_ratio = tco / baseline_TCO
    tce_ratio = baseline_TCE/tce[-1] 
    gov_ratio = I_gov / baseline_I_gov if baseline_I_gov != 0 else 1.0  # اجتناب از تقسیم بر صفر

    # ترکیب در فرمول SCI جدید
    A = gov_ratio - E_imp * tce_ratio

    expr = alpha * A - (1 - alpha) * tco_ratio
    SCI = 1 / (1 + np.exp(-beta * expr))

    if report_print:
        print(f'{car.name} | TCO ratio: {tco_ratio:.3f} | TCE ratio: {tce_ratio:.3f} | Gov ratio: {gov_ratio:.3f} | SCI: {SCI:.4f} | Base Igov/Igov : {baseline_I_gov:.3f}/ {I_gov:0.3f}')

    return SCI

# def compute_vehicle_SCI_new(
#     car,
#     baseline_TCO,
#     baseline_TCE,
#     baseline_I_gov,
#     I_gov,
#     alpha_t=0.4,
#     alpha_e=0.4,
#     alpha_g=0.2,
#     beta=5.0,
#     annual_increase_rate=0.0,
#     emission_increase_rate=0.0,
#     discount_rate=0.1,
#     years=15,
#     battery_price_df=None,
#     type_cal=0,
#     report_print=False
# ):
#     """
#     محاسبه نسخه جدید شاخص SCI با تفکیک وزنی بین TCO, TCE و درآمد دولت.
#     """
#     if battery_price_df is None:
#         battery_price_df = Car.battery_price_data
        

#     tco = car.calculate_tco(years, annual_increase_rate, discount_rate, battery_price_df, type_cal)[-1]
#     tce, _ = car.calculate_tce(years, discount_rate, emission_increase_rate,
#                                V_m3=4.3e15, population=1_000_000, exposure_hours=2000, PPP_factor=4)

#     tco_ratio = tco / baseline_TCO
#     tce_ratio = tce[-1] / baseline_TCE
#     gov_ratio = I_gov / baseline_I_gov if baseline_I_gov != 0 else 1.0

#     expr = alpha_t * (1 - tco_ratio) + alpha_e * (1 - tce_ratio) + alpha_g * (gov_ratio - 1)
#     SCI = 1 / (1 + np.exp(-beta * expr))

#     if report_print:
#         print(f'{car.name} | TCO: {tco_ratio:.3f} | TCE: {tce_ratio:.3f} | Gov: {gov_ratio:.3f} | SCI: {SCI:.4f}')
    
#     return SCI
def compute_vehicle_SCI_new(
    car, baseline_TCO, baseline_TCE, baseline_Igov, I_gov,
    alpha_t, alpha_e, alpha_g, beta,
    annual_increase_rate, emission_increase_rate,
    discount_rate, years, battery_price_data
):
    """
    محاسبه شاخص انتخاب پایدار (SCI) برای یک خودرو.
    **اصلاح کلیدی: تابع سیگموئید بهینه شده و جلوگیری از تقسیم بر صفر.**
    """
    TCO = car.calculate_tco(years, annual_increase_rate, discount_rate)[-1]
    TCE, _ = car.calculate_tce(
        years, discount_rate, emission_increase_rate,
        V_m3=4.3e15, population=1_000_000,
        exposure_hours=2000, PPP_factor=3.99
    )
    TCE_final = TCE[-1]

    # **اصلاح جدید و کلیدی: مدیریت حالت تقسیم بر صفر**
    # اگر درآمد دولت از خودروی مبنا نزدیک به صفر باشد، این بخش از شاخص بی‌معنی است
    # و باید صفر در نظر گرفته شود تا از بی‌نهایت شدن نتیجه جلوگیری شود.
    if np.isclose(baseline_Igov, 0):
        gov_term = 0.0
    else:
        gov_term = alpha_g * (I_gov / baseline_Igov)

    # محاسبه عبارت داخل تابع سیگموئید
    expr = (
        alpha_t * (1 - TCO / baseline_TCO) +
        alpha_e * (1 - TCE_final / baseline_TCE) +
        gov_term
    )
    
    # **اصلاح کلیدی: استفاده از یک تابع سیگموئید پایدار از نظر عددی**
    # این روش از بروز خطای سرریز (overflow) جلوگیری می‌کند
    # وقتی ورودی بسیار بزرگ یا بسیار کوچک است.
    beta_expr = beta * expr
    if beta_expr >= 0:
        SCI = 1 / (1 + np.exp(-beta_expr))
    else:
        # استفاده از این فرمول برای اعداد منفی بزرگ پایدارتر است
        exp_val = np.exp(beta_expr)
        SCI = exp_val / (1 + exp_val)
        
    return SCI
