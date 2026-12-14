import os
import numpy as np
import pandas as pd

print("--- Step 1: Loading Clean Master Datasets ---")

def load_master_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}. Run cleaning scripts first!")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Europe/Amsterdam").tz_localize(None)
    return df

df_ovens_1m = load_master_csv("clean_data/oven_master_1min.csv")
df_vac_1m = load_master_csv("clean_data/vacuum_master_1min.csv")
df_hemo_15m = load_master_csv("clean_data/hemo_master_15min.csv")
df_site_15m = load_master_csv("clean_data/site_energy_master_15min.csv")

print(f"Loaded oven data:       {len(df_ovens_1m):,} 1-minute rows")
print(f"Loaded vacuum data:     {len(df_vac_1m):,} 1-minute rows")
print(f"Loaded HEMO data:       {len(df_hemo_15m):,} 15-minute rows")
print(f"Loaded site energy:     {len(df_site_15m):,} 15-minute rows")

# -----------------------------------------------------------------------------
# Step 2: Feature Engineering (Ovens & Vacuum Furnace)
# -----------------------------------------------------------------------------
print("\n--- Step 2: Computing Thermal Features (ΔT+ and Q_loss) ---")

T_ROOM = 20.0  # Ambient baseline in Celsius

features_15m = pd.DataFrame(index=df_site_15m.index)

def extract_thermal_features(series_1m, prefix):
    """Calculates 15-minute positive heating ramp and holding heat loss."""
    diff_1m = series_1m.diff()
    pos_ramp_1m = diff_1m.clip(lower=0.0)
    
    ramp_15m = pos_ramp_1m.resample("15min").sum(min_count=1)   # all-missing quarter -> NaN, not 0
    mean_temp_15m = series_1m.resample("15min").mean()
    loss_15m = ((mean_temp_15m - T_ROOM).clip(lower=0.0)) * 0.25
    
    return ramp_15m.round(2), loss_15m.round(2), mean_temp_15m.round(2)

# A. Process all standard ovens
oven_cols = [c for c in df_ovens_1m.columns if c.startswith("gem oven ")]
print(f"Processing features across {len(oven_cols)} standard ovens...")

for col in oven_cols:
    oven_name = col.replace("gem oven ", "oven_").replace(" ", "_")
    ramp, loss, _ = extract_thermal_features(df_ovens_1m[col], oven_name)
    features_15m[f"{oven_name}_deltaT_pos"] = ramp
    features_15m[f"{oven_name}_heat_loss"] = loss

# B. Process Vacuum Furnace (using primary load sensor vac_temp_1)
print("Processing features for Vacuum Furnace...")
if "vac_temp_1" in df_vac_1m.columns:
    vac_ramp, vac_loss, vac_mean = extract_thermal_features(df_vac_1m["vac_temp_1"], "vac_furnace")
    features_15m["vac_furnace_deltaT_pos"] = vac_ramp
    features_15m["vac_furnace_heat_loss"] = vac_loss
    features_15m["vac_furnace_temp_avg"] = vac_mean

# -----------------------------------------------------------------------------
# Step 3: Merge All Streams into Master Reconciliation DataFrame
# -----------------------------------------------------------------------------
print("\n--- Step 3: Merging onto Unified 15-Minute Clock Grid ---")
master_reconciliation = (
    features_15m
    .join(df_hemo_15m, how="left")
    .join(df_site_15m, how="inner")
)

# Keep gaps as NaN: missing oven/HEMO data is NOT 'oven off' / 'HEMO off'.
# Filter with clean_data/anomaly_flags_15min.csv (exclude_buffered) before fitting.
master_reconciliation = master_reconciliation.round(2)
coverage = master_reconciliation.notna().mean()
print("Columns with gaps (share of quarters present):")
print(coverage[coverage < 1].round(3).sort_values().head(10).to_string())

# -----------------------------------------------------------------------------
# Step 4: Save Master File
# -----------------------------------------------------------------------------
os.makedirs("clean_data", exist_ok=True)
output_path = "clean_data/master_reconciliation_15min.csv"
master_reconciliation.to_csv(output_path)

print(f"\n Master reconciliation dataset successfully created at: {output_path}")
print(f"Total aligned intervals: {len(master_reconciliation):,}")
print(f"Total features:          {master_reconciliation.shape[1]} columns")
print(f"Timeline span:           {master_reconciliation.index.min()} to {master_reconciliation.index.max()}")
