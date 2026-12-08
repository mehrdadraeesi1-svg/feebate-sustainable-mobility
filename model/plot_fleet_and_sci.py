import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from fiscal_accounting import compute_net_cost_to_government
import matplotlib.ticker as mtick
import numpy as np
import os

# --- Setup for Saving Plots ---
# ایجاد پوشه خروجی در صورت عدم وجود
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# --- Professional Plotting Style Setup ---
plt.style.use('seaborn-v0_8-whitegrid')
font_settings = {
    'font.family': 'serif', 'font.serif': ['Times New Roman'], 'axes.labelsize': 12,
    'axes.titlesize': 14, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'legend.title_fontsize': 12
}
plt.rcParams.update(font_settings)

# --- **تعریف پالت رنگ ثابت برای مدل‌های خودرو** ---
MODEL_COLORS = {
    'ICE': '#0072B2', 'ICE_CNG': '#009E73', 'HEV': '#D55E00',
    'HEV_CNG': '#E69F00', 'PHEV': '#CC79A7', 'EV': '#56B4E9',
    'FCV': '#F0E442', 'LPG': '#882255','FCHEV': '#F0E442', 
}

# --- Helper functions ---
def print_summary_header(title):
    """Helper function to print a formatted header for statistical summaries."""
    print("\n" + "="*60)
    print(f"تحلیل آماری برای: {title}")
    print("="*60)

def add_bar_labels(ax):
    """
    **NEW** Helper function to add labels on top of bar charts for better readability.
    """
    for bar in ax.patches:
        yval = bar.get_height()
        
        # Format label to be more readable (e.g., K for thousands, M for millions)
        if abs(yval) >= 1_000_000:
            label = f"${yval/1_000_000:.1f}M"
        elif abs(yval) >= 1000:
            label = f"${yval/1000:.1f}K"
        else:
            label = f"${yval:,.0f}"
            
        # Adjust vertical offset for label placement
        y_offset = 5
        if yval < 0:
            y_offset = -12
        
        ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, yval),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha='center', va='bottom' if yval >= 0 else 'top',
            fontsize=8,
            fontweight='bold'
        )
    
    # Adjust y-axis limits to make space for labels
    if ax.get_ylim()[1] > 0:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    if ax.get_ylim()[0] < 0:
        ax.set_ylim(bottom=ax.get_ylim()[0] * 1.15)


# --- Plotting Functions ---

def plot_fleet_composition(fleet_df):
    """Plots the annual fleet composition and saves it to the output folder."""
    print_summary_header("ترکیب سالانه ناوگان")
    final_year = fleet_df['year'].max()
    final_year_fleet = fleet_df[fleet_df['year'] == final_year]
    total_vehicles_final_year = final_year_fleet['vehicles'].sum()
    if total_vehicles_final_year > 0:
        final_year_fleet['share'] = (final_year_fleet['vehicles'] / total_vehicles_final_year) * 100
        print(f"تحلیل برای سال پایانی ({final_year}):")
        print(f"- مجموع خودروهای جدید: {total_vehicles_final_year:,}")
        print("- سهم بازار مدل‌های برتر:")
        print(final_year_fleet.sort_values('share', ascending=False)[['model', 'share']].to_string(index=False, float_format="%.2f%%"))
    else:
        print(f"هیچ خودرویی در سال پایانی ({final_year}) ثبت نشده است.")

    pivot = fleet_df.pivot_table(index='year', columns='model', values='vehicles', aggfunc='sum').fillna(0)
    color_ordered = [MODEL_COLORS.get(col, '#999999') for col in pivot.columns]

    fig, ax = plt.subplots(figsize=(12, 7))
    pivot.plot(kind='bar', stacked=True, color=color_ordered, width=0.85, edgecolor='black', linewidth=0.5, ax=ax)
    
    ax.set_title("Annual Fleet Composition by Vehicle Model")
    ax.set_ylabel("Number of New Vehicles")
    ax.set_xlabel("Year")
    plt.xticks(rotation=45, ha='right')
    ax.legend(title="Vehicle Model", bbox_to_anchor=(1.05, 1.0), loc='upper left')
    sns.despine(ax=ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fleet_composition.png"), dpi=300)
    plt.show()

def plot_annual_sci(sci_df):
    """Plot the unweighted mean across technology alternatives.

    Use fleet_df and vehicle weights for any reported fleet-average SCI.
    """
    print_summary_header("شاخص انتخاب پایدار (SCI) سالانه")
    avg_sci_per_year = sci_df.groupby("year")["SCI"].mean()
    print("خلاصه آمار کلی SCI:")
    print(avg_sci_per_year.describe().to_string())
    print(f"\n- سال با بیشترین میانگین SCI: {avg_sci_per_year.idxmax()} (مقدار: {avg_sci_per_year.max():.3f})")
    print(f"- سال با کمترین میانگین SCI: {avg_sci_per_year.idxmin()} (مقدار: {avg_sci_per_year.min():.3f})")

    fig, ax = plt.subplots(figsize=(10, 5))
    avg_sci_per_year.plot(marker='o', color='darkblue', linestyle='-', ax=ax)
    ax.set_title("Annual Mean Technology SCI (Unweighted)")
    ax.set_ylabel("Sustainable Choice Index (SCI)")
    ax.set_xlabel("Year")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylim(0, 1)
    sns.despine(ax=ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "annual_sci.png"), dpi=300)
    plt.show()

def compare_fleet_shares(fleet_base_df, fleet_market_df):
    base_share = fleet_base_df.pivot_table(index='year', columns='model', values='vehicles', aggfunc='sum')
    base_share = base_share.div(base_share.sum(axis=1), axis=0).reset_index().melt(id_vars='year', value_name='share')
    base_share['scenario'] = "Feebate vs. Baseline"

    market_share = fleet_market_df.pivot_table(index='year', columns='model', values='vehicles', aggfunc='sum')
    market_share = market_share.div(market_share.sum(axis=1), axis=0).reset_index().melt(id_vars='year', value_name='share')
    market_share['scenario'] = "Feebate vs. Market Average"
    
    return pd.concat([base_share, market_share], ignore_index=True)

def plot_area_share_by_scenario(combined_df):
    """Plots stacked area charts for each scenario and saves it."""
    print_summary_header("مقایسه سهم بازار در سناریوها (نمودار سطحی)")
    final_year = combined_df['year'].max()
    final_year_shares = combined_df[combined_df['year'] == final_year]
    print(f"سهم بازار مدل‌ها در سال پایانی ({final_year}):")
    print(final_year_shares.pivot_table(index='model', columns='scenario', values='share').to_string(float_format="{:.2%}".format))

    scenario_names = combined_df["scenario"].unique()
    num_scenarios = len(scenario_names)
    fig, axes = plt.subplots(nrows=1, ncols=num_scenarios, figsize=(7 * num_scenarios, 6), sharey=True)
    if num_scenarios == 1:
        axes = [axes]
    for ax, scenario in zip(axes, scenario_names):
        df_scenario = combined_df[combined_df["scenario"] == scenario]
        pivot = df_scenario.pivot_table(index='year', columns='model', values='share', aggfunc='mean').fillna(0)
        color_ordered = [MODEL_COLORS.get(col, '#999999') for col in pivot.columns]
        pivot.plot.area(ax=ax, color=color_ordered, stacked=True, linewidth=0.5)
        ax.set_title(f"Scenario: {scenario}")
        ax.set_xlabel("Year")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.get_legend().remove()
    axes[0].set_ylabel("Market Share")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title='Vehicle Model', loc='center right', bbox_to_anchor=(1.0, 0.5))
    plt.suptitle("Fleet Composition by Scenario", fontsize=16, y=1.02)
    
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.savefig(os.path.join(output_dir, "area_share_by_scenario.png"), dpi=300)
    plt.show()

def plot_total_subsidy_per_year(subsidy_df):
    """Plots the total subsidy per year with labels and saves it."""
    df = subsidy_df.copy()
    df['subsidy'] = (
        df['initial_subsidy_usd'] + df['fuel_subsidy_outlay_usd']
    )
        
    print_summary_header("مجموع کل یارانه پرداختی دولت در هر سال (اولیه + سوخت)")
    total_subsidy_per_year = df.groupby("year")["subsidy"].sum()
    print(f"مجموع کل یارانه‌های پرداختی در تمام سال‌ها: $ {total_subsidy_per_year.sum():,.0f}")
    print(f"سال با بیشترین یارانه: {total_subsidy_per_year.idxmax()} (مقدار: $ {total_subsidy_per_year.max():,.0f})")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=total_subsidy_per_year.reset_index(), x="year", y="subsidy", color="steelblue", edgecolor='black', ax=ax)
    ax.set_title("Total Annual Subsidy Allocated by Government (Initial + Fuel)")
    ax.set_ylabel("Total Subsidy (USD)")
    ax.set_xlabel("Year")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.xticks(rotation=45, ha='right')
    sns.despine(ax=ax)
    
    add_bar_labels(ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "total_subsidy_per_year.png"), dpi=300)
    plt.show()

def plot_total_penalty_per_year(penalty_df):
    """Plots the total penalty per year with labels and saves it."""
    print_summary_header("مجموع جریمه دریافتی دولت در هر سال")
    total_penalty_per_year = penalty_df.groupby("year")["penalty_usd"].sum()
    if total_penalty_per_year.sum() == 0:
        print("هیچ جریمه‌ای در طول دوره جمع‌آوری نشده است.")
        return
    print(f"مجموع کل جریمه‌های دریافتی در تمام سال‌ها: $ {total_penalty_per_year.sum():,.0f}")
    print(f"سال با بیشترین جریمه: {total_penalty_per_year.idxmax()} (مقدار: $ {total_penalty_per_year.max():,.0f})")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=total_penalty_per_year.reset_index(), x="year", y="penalty_usd", color="firebrick", edgecolor='black', ax=ax)
    ax.set_title("Total Annual Penalty Collected by Government")
    ax.set_ylabel("Total Penalty (USD)")
    ax.set_xlabel("Year")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.xticks(rotation=45, ha='right')
    sns.despine(ax=ax)

    add_bar_labels(ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "total_penalty_per_year.png"), dpi=300)
    plt.show()

def plot_total_government_income(government_income_df):
    """Plots the total government income per year with labels and saves it."""
    df = government_income_df.copy()
    print_summary_header("مجموع درآمد دولت از اصلاح یارانه سوخت")
    total_income_per_year = df.groupby("year")["Igov_usd"].sum()
    print(f"مجموع کل درآمد در تمام سال‌ها: $ {total_income_per_year.sum():,.0f}")
    print(f"سال با بیشترین درآمد: {total_income_per_year.idxmax()} (مقدار: $ {total_income_per_year.max():,.0f})")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=total_income_per_year.reset_index(), x="year", y="Igov_usd", color="seagreen", edgecolor='black', ax=ax)
    ax.set_title("Total Government Income from Fuel Subsidy Reform")
    ax.set_ylabel("Government Income (USD)")
    ax.set_xlabel("Year")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.xticks(rotation=45, ha='right')
    sns.despine(ax=ax)

    add_bar_labels(ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "total_government_income.png"), dpi=300)
    plt.show()

def _legacy_compute_net_cost_to_government_removed(subsidy_df, gov_income_df, penalty_df):
    """Reconcile discounted fleet-level fiscal flows by policy year.

    Net cost is incremental to the 95%-subsidised gasoline baseline:
        upfront rebates - avoided baseline fuel subsidy - penalties.

    ``Igov_usd`` is the avoided fuel-subsidy outlay (baseline minus actual),
    not a second independent tax receipt.  The actual fuel-subsidy outlay is
    retained as a reported gross flow but is not added again to net cost.
    """
    required = {
        "subsidy": {"year", "initial_subsidy_usd", "fuel_subsidy_outlay_usd"},
        "government income": {"year", "Igov_usd"},
        "penalty": {"year", "penalty_usd"},
    }
    for label, columns in required.items():
        frame = {"subsidy": subsidy_df, "government income": gov_income_df,
                 "penalty": penalty_df}[label]
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing {label} columns: {sorted(missing)}")

    subsidy_total = subsidy_df.groupby("year", as_index=False).agg(
        total_initial_rebates_usd=("initial_subsidy_usd", "sum"),
        total_fuel_subsidy_outlay_usd=("fuel_subsidy_outlay_usd", "sum"),
    )
    gov_income_total = gov_income_df.groupby("year")["Igov_usd"].sum().reset_index(name="total_avoided_fuel_subsidy_usd")
    penalty_total = penalty_df.groupby("year")["penalty_usd"].sum().reset_index(name="total_penalty_usd")
    
    merged = pd.merge(subsidy_total, gov_income_total, on="year", how="outer")
    merged = pd.merge(merged, penalty_total, on="year", how="outer").fillna(0)
    merged["counterfactual_baseline_fuel_subsidy_usd"] = (
        merged["total_fuel_subsidy_outlay_usd"]
        + merged["total_avoided_fuel_subsidy_usd"]
    )
    merged["net_cost_usd"] = (
        merged["total_initial_rebates_usd"]
        - merged["total_avoided_fuel_subsidy_usd"]
        - merged["total_penalty_usd"]
    )
    return merged

def plot_net_cost_to_government(net_cost_df):
    """Plots the net fiscal cost to the government with labels and saves it."""
    print_summary_header("هزینه/درآمد خالص نهایی برای دولت")
    total_net_cost = net_cost_df['net_cost_usd'].sum()
    if total_net_cost < 0:
        print(f"مجموع کل: درآمد خالص $ {-total_net_cost:,.0f} برای دولت.")
    else:
        print(f"مجموع کل: هزینه خالص $ {total_net_cost:,.0f} برای دولت.")
    
    years_with_cost = len(net_cost_df[net_cost_df['net_cost_usd'] > 0])
    years_with_surplus = len(net_cost_df[net_cost_df['net_cost_usd'] <= 0])
    print(f"- تعداد سال‌های با هزینه خالص برای دولت: {years_with_cost}")
    print(f"- تعداد سال‌های با درآمد خالص (یا سربه‌سر) برای دولت: {years_with_surplus}")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=net_cost_df, x="year", y="net_cost_usd", color="indianred", edgecolor='black', ax=ax)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("Net Fiscal Impact to Government per Year")
    ax.set_ylabel("Net Cost (USD)")
    ax.set_xlabel("Year")
    plt.xticks(rotation=45, ha='right')
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    sns.despine(ax=ax)

    add_bar_labels(ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "net_cost_to_government.png"), dpi=300)
    plt.show()

# --- توابع دیگر (با تغییرات جزئی برای ذخیره‌سازی) ---

def plot_initial_subsidy_trend(subsidy_df, models_to_plot=None):
    print_summary_header(f"روند یارانه اولیه (برای {models_to_plot or 'همه مدل‌ها'})")
    total_initial_subsidy = subsidy_df.groupby('model')['initial_subsidy_usd'].sum().sort_values(ascending=False)
    print("مجموع یارانه اولیه دریافتی هر مدل در کل دوره:")
    print(total_initial_subsidy.to_string(float_format="$ {:,.0f}".format))
    
    df = subsidy_df.copy()
    if models_to_plot:
        df = df[df["model"].isin(models_to_plot)]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=df, x="year", y="initial_subsidy_usd", hue="model", marker="o", palette=MODEL_COLORS, ax=ax)
    ax.set_title("Annual Assigned Initial Subsidy per Vehicle Model")
    ax.set_ylabel("Initial Subsidy (USD)")
    ax.set_xlabel("Year")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Vehicle Model")
    sns.despine(ax=ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "initial_subsidy_trend.png"), dpi=300)
    plt.show()

def plot_fuel_subsidy_trend(subsidy_df, models_to_plot=None):
    print_summary_header(f"روند یارانه سوخت (برای {models_to_plot or 'همه مدل‌ها'})")
    total_fuel_subsidy = subsidy_df.groupby('model')['fuel_subsidy_outlay_usd'].sum().sort_values(ascending=False)
    print("مجموع یارانه سوخت دریافتی هر مدل در کل دوره:")
    print(total_fuel_subsidy.to_string(float_format="$ {:,.2f}".format))
    
    df = subsidy_df.copy()
    if models_to_plot:
        df = df[df["model"].isin(models_to_plot)]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=df, x="year", y="fuel_subsidy_outlay_usd", hue="model", marker="o", palette=MODEL_COLORS, ax=ax)
    ax.set_title("Annual Assigned Fuel Subsidy per Vehicle Model")
    ax.set_ylabel("Fuel Subsidy (USD)")
    ax.set_xlabel("Year")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Vehicle Model")
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fuel_subsidy_trend.png"), dpi=300)
    plt.show()

def plot_subsidy_trend(subsidy_df, models_to_plot=None):
    df = subsidy_df.copy()
    df['subsidy'] = (
        df['initial_subsidy_usd'] + df['fuel_subsidy_outlay_usd']
    )
    
    print_summary_header(f"روند یارانه کل (برای {models_to_plot or 'همه مدل‌ها'})")
    total_subsidy_per_model = df.groupby('model')['subsidy'].sum().sort_values(ascending=False)
    print("مجموع کل یارانه دریافتی هر مدل در کل دوره:")
    print(total_subsidy_per_model.to_string(float_format="$ {:,.0f}".format))

    if models_to_plot:
        df = df[df["model"].isin(models_to_plot)]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=df, x="year", y="subsidy", hue="model", marker="o", palette=MODEL_COLORS, ax=ax)
    ax.set_title("Annual Assigned Total Subsidy per Vehicle Model")
    ax.set_ylabel("Total Subsidy (USD)")
    ax.set_xlabel("Year")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Vehicle Model")
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "total_subsidy_trend.png"), dpi=300)
    plt.show()

def plot_penalty_trend(penalty_df, models_to_plot=None):
    df = penalty_df.copy()
    if models_to_plot:
        df = df[df["model"].isin(models_to_plot)]

    models_with_penalties = df.groupby('model')['penalty_usd'].sum()
    models_with_penalties = models_with_penalties[models_with_penalties > 0].index
    df = df[df['model'].isin(models_with_penalties)]

    print_summary_header(f"روند جریمه مدل‌ها (برای {models_to_plot or 'همه مدل‌ها'})")
    if df.empty:
        print("هیچ جریمه‌ای برای مدل‌های انتخاب شده اعمال نشده است.")
        return
        
    total_penalty_per_model = df.groupby('model')['penalty_usd'].sum().sort_values(ascending=False)
    print("مجموع جریمه پرداختی هر مدل در کل دوره:")
    print(total_penalty_per_model.to_string(float_format="$ {:,.0f}".format))

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=df, x="year", y="penalty_usd", hue="model", marker="o", palette=MODEL_COLORS, ax=ax)
    ax.set_title("Annual Penalty per Vehicle Model")
    ax.set_ylabel("Penalty (USD)")
    ax.set_xlabel("Year")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Vehicle Model")
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "penalty_trend.png"), dpi=300)
    plt.show()

def plot_model_share_comparison(combined_df, model_filter="EV"):
    """Plots a comparison of a specific model's share under two scenarios."""
    df_filtered = combined_df[combined_df["model"] == model_filter]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df_filtered, x="year", y="share", hue="scenario", marker="o", palette="colorblind", ax=ax)
    ax.set_title(f"Market Share Comparison for {model_filter}")
    ax.set_ylabel("Market Share")
    ax.set_xlabel("Year")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(title="Feebate Strategy")
    sns.despine(ax=ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"share_comparison_{model_filter}.png"), dpi=300)
    plt.show()

def plot_all_models_share_comparison(combined_df, selected_models=None):
    """Plots market share for all (or selected) models across two scenarios."""
    if selected_models:
        df_filtered = combined_df[combined_df["model"].isin(selected_models)]
    else:
        df_filtered = combined_df.copy()
    g = sns.FacetGrid(df_filtered, col="model", col_wrap=3, height=3.5, aspect=1.2, sharey=False)
    g.map_dataframe(sns.lineplot, x="year", y="share", hue="scenario", marker="o", palette="colorblind")
    g.set_titles("{col_name} Model")
    g.set_axis_labels("Year", "Market Share")
    g.add_legend(title="Scenario")
    for ax in g.axes.flat:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))
    
    plt.tight_layout()
    g.savefig(os.path.join(output_dir, "all_models_share_comparison.png"), dpi=300)
    plt.show()
