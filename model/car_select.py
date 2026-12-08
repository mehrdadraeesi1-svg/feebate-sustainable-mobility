from typing import List, Tuple
from car_model_optimized import Car
import numpy as np
import pandas as pd
import json
from typing import Optional, Union


def consumer_choice_logit(cars: List[Car], 
                          years: int,
                          annual_increase_rate: float, 
                          discount_rate: float,
                          battery_price_df: Optional[pd.DataFrame] = None,
                          lambda_param: float = 0.1,
                          base_year_tco_only: bool = True
                          ) -> Tuple[pd.DataFrame, pd.Series]:
    """
    محاسبه احتمال انتخاب و سهم بازار برای لیستی از خودروها در یک سال معین بر اساس مدل لاجیت چندجمله‌ای

    Args:
        cars: لیستی از اشیای Car
        years: دوره مالکیت (برای محاسبه TCO)
        annual_increase_rate: نرخ رشد سالانه هزینه‌ها
        discount_rate: نرخ تنزیل
        battery_price_df: دیتافریم قیمت باتری در طول سال‌ها
        lambda_param: پارامتر حساسیت به هزینه (λ)
        base_year_tco_only: اگر True، فقط TCO سال اول را در نظر می‌گیرد (برای تصمیم لحظه‌ای خرید)

    Returns:
        - دیتافریم شامل نام، مدل، فناوری، TCO و احتمال انتخاب
        - سهم بازار هر فناوری (مجموع احتمالات مدل‌های متعلق به آن)
    """
    records = []

    for car in cars:
        tco_series = car.calculate_tco(years, annual_increase_rate, discount_rate, battery_price_df)
        tco_value = tco_series[1] if base_year_tco_only else tco_series[-1]  # فقط سال اول یا کل دوره؟
        records.append({
            'name': car.name,
            'model': car.model,
            'fuel_type': car.fuel_type,
            'TCO': tco_value
        })

    df = pd.DataFrame(records)

    # محاسبه احتمال انتخاب با مدل لاجیت
    df['utility'] = -lambda_param * df['TCO']
    df['exp_utility'] = np.exp(df['utility'] - df['utility'].max())  # نرمال‌سازی برای جلوگیری از overflow
    df['probability'] = df['exp_utility'] / df['exp_utility'].sum()

    # محاسبه سهم بازار هر فناوری
    market_share_by_fuel = df.groupby('fuel_type')['probability'].sum()

    return df[['name', 'model', 'fuel_type', 'TCO', 'probability']], market_share_by_fuel


# ---------------------------------------

def consumer_choice_logit_sci(sci_data, lambda_param=15.0, return_dataframe=False):
    """
    محاسبه سهم انتخاب مصرف‌کننده بر اساس SCI با مدل لاجیت.

    Parameters:
        sci_data: list of dicts with keys: 'model', 'fuel_type', 'SCI'
        lambda_param: حساسیت انتخاب نسبت به SCI
        return_dataframe: اگر True باشد، خروجی DataFrame خواهد بود

    Returns:
        dict (model → P_choice) یا DataFrame شامل سهم انتخاب
    """
    df = pd.DataFrame(sci_data)
    df["exp_lambda_SCI"] = np.exp(lambda_param * df["SCI"])
    df["P_choice"] = df["exp_lambda_SCI"] / df["exp_lambda_SCI"].sum()

    if return_dataframe:
        return df[["model", "fuel_type", "SCI", "P_choice"]]
    else:
        return dict(zip(df["model"], df["P_choice"]))
