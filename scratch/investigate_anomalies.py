import os
import pandas as pd
import numpy as np

FILE_PATH = "clean_data/master_reconciliation_15min.csv"
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"Cannot find {FILE_PATH}. Run build_reconciliation_dataset.py first!")

df = pd.read_csv(FILE_PATH, index_col=0, parse_dates=True)

print("=" * 70)
print("🔍 AUDIT 1: HEMO OPERATING PROFILE BY DAY OF THE WEEK (SEPTEMBER)")
print("=" * 70)

# Filter for active HEMO window in September
sept = df.loc["2026-09-01":"2026-09-30"].dropna(subset=["hemo_kw_avg"]).copy()
sept["day_name"] = sept.index.strftime("%A")
sept["day_of_week"] = sept.index.dayofweek

days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Summarize HEMO usage by day
day_summary = sept.groupby("day_name").agg(
    intervals_logged=("hemo_kw_avg", "count"),
    mean_kw=("hemo_kw_avg", "mean"),
    peak_kw=("hemo_kw_avg", "max"),
    active_intervals_gt_20kw=("hemo_kw_avg", lambda s: (s > 20.0).sum())
).reindex(days_order)

print(day_summary.to_string())

print("\n--- Weekend Intervals with High HEMO Load (> 20 kW) ---")
weekend_hemo = sept[(sept["day_of_week"] >= 5) & (sept["hemo_kw_avg"] > 20.0)]
if not weekend_hemo.empty:
    cols = ["hemo_kw_avg", "site_equipment_kw", "grid_supply_kw"]
    print(weekend_hemo[cols].head(10).to_string())
    print(f"\nTotal weekend intervals claiming HEMO > 20 kW: {len(weekend_hemo)}")
else:
    print("No high-load weekend HEMO intervals found.")

print("\n" + "=" * 70)
print("🔍 AUDIT 2: ROOT-CAUSE ANALYSIS OF NEGATIVE TOTAL KW")
print("=" * 70)

neg_mask = df["site_equipment_kw"] < -0.1
neg_df = df[neg_mask].copy()

total_neg = len(neg_df)
pct_neg = (total_neg / len(df)) * 100
print(f"Total intervals with negative site_equipment_kw: {total_neg} ({pct_neg:.2f}% of all intervals)")

if total_neg > 0:
    print(f"  • Minimum value recorded: {neg_df['site_equipment_kw'].min():.2f} kW")
    print(f"  • Median negative value:  {neg_df['site_equipment_kw'].median():.2f} kW")

    # Group by severity
    minor_noise = (neg_df["site_equipment_kw"] >= -5.0).sum()
    major_error = (neg_df["site_equipment_kw"] < -5.0).sum()
    print(f"  • Minor sensor noise (-0.1 to -5.0 kW): {minor_noise} intervals")
    print(f"  • Major balance discrepancy (< -5.0 kW):  {major_error} intervals")

    # Inspect top 10 most negative intervals
    inspect_cols = [
        "site_equipment_kw", "grid_supply_kw", "grid_export_kw",
        "solar_pv_kw", "batt_discharge_kw", "batt_charge_kw"
    ]
    avail_cols = [c for c in inspect_cols if c in df.columns]
    
    print("\n--- Top 10 Most Severe Negative Intervals ---")
    worst_neg = neg_df.sort_values(by="site_equipment_kw").head(10)
    print(worst_neg[avail_cols].to_string())

print("=" * 70)
