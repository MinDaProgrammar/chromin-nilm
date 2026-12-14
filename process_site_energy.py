import glob
import os
import pandas as pd

# Locate the export file
excel_files = sorted(glob.glob("raw_data/total_kw/*.xlsx")) or sorted(
    glob.glob("raw_data/*.xlsx")
)
if not excel_files:
    raise FileNotFoundError("No .xlsx file found in raw_data/total_kw/ or raw_data/")

file_path = excel_files[0]
print(f"Reading site energy from: {file_path}")
xl = pd.ExcelFile(file_path)

extracted_series = {}

# Process each tab
for sheet in xl.sheet_names:
    df = pd.read_excel(file_path, sheet_name=sheet)

    # Skip empty tabs
    if df.empty or "Date" not in df.columns or "Value" not in df.columns:
        print(f"  Skipping empty/unformatted sheet: {sheet}")
        continue

    # Identify stream based on Path or Import code
    path_str = str(df["Path"].dropna().iloc[0]).lower() if "Path" in df.columns and not df["Path"].dropna().empty else ""
    code_str = str(df["Import code"].dropna().iloc[0]).upper() if "Import code" in df.columns and not df["Import code"].dropna().empty else ""

    if "leveren" in path_str and "terugleveren" not in path_str and "batterij" not in path_str:
        metric_name = "grid_import"
    elif "terugleveren" in path_str and "batterij" not in path_str:
        metric_name = "grid_export"
    elif "productie" in path_str or "GEN" in code_str:
        metric_name = "solar_pv"
    # CORRECTED BATTERY DIRECTION:
    # ELCLA on battery submeter = Delivery into factory installation (Discharge)
    # ELCOA on battery submeter = Feed from installation into battery (Charge)
    elif "EOS1_ELCLA" in code_str or "48723" in sheet:
        metric_name = "batt_discharge"
    elif "EOS1_ELCOA" in code_str or "48724" in sheet:
        metric_name = "batt_charge"
    else:
        print(f"  Unrecognized stream in sheet '{sheet}'. Path: {path_str[:60]}")
        continue

    print(f"  Loaded '{metric_name}' from sheet: {sheet}")

    # Clean timestamps and normalize to naive local time
    df["timestamp"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_convert("Europe/Amsterdam").dt.tz_localize(None)

    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    df[metric_name] = pd.to_numeric(df["Value"], errors="coerce").fillna(0.0)

    # Remove interval duplicates (warn: after 25 Oct the naive local times repeat one hour at the DST change)
    n_dup = df.index.duplicated().sum()
    if n_dup:
        print(f"  WARNING: {n_dup} duplicate timestamps in '{sheet}' (DST change?) - one copy dropped")
    df = df[~df.index.duplicated(keep="last")]
    extracted_series[metric_name] = df[[metric_name]]

# Align all streams on a complete 15-minute grid (missing quarters become visible rows)
all_idx = set().union(*[df.index for df in extracted_series.values()])
full_index = pd.date_range(min(all_idx), max(all_idx), freq="15min")
site_master = pd.DataFrame(index=full_index)
site_master.index.name = "timestamp"

for metric_name, df in extracted_series.items():
    site_master = site_master.join(df, how="left")

# Keep missing quarters as NaN (a meter outage is not 0 kW); detect_anomalies.py flags them
n_missing = site_master.isna().any(axis=1).sum()
if n_missing:
    print(f"  WARNING: {n_missing} quarter(s) with a missing value in at least one stream")

# Convert interval kWh to average kW (kWh * 4.0 = kW)
for col in list(extracted_series.keys()):
    site_master[f"{col}_kw"] = (site_master[col] * 4.0).round(2)

# 1. Main Contract Grid Cap Series (Strict 574 kW limit)
site_master["grid_supply_kw"] = site_master.get("grid_import_kw", 0.0).round(2)

# 2. True Plant Equipment Power (For Layer 1 thermal physics regression)
# P_equipment = Grid_Import - Grid_Export + Solar_PV + Battery_Discharge - Battery_Charge
raw_equipment_kw = (
    site_master.get("grid_import_kw", 0.0)
    - site_master.get("grid_export_kw", 0.0)
    + site_master.get("solar_pv_kw", 0.0)
    + site_master.get("batt_discharge_kw", 0.0)
    - site_master.get("batt_charge_kw", 0.0)
)

# No clipping: negative values mean a data error and must stay visible for detect_anomalies.py
site_master["site_equipment_kw"] = raw_equipment_kw.round(2)

os.makedirs("clean_data", exist_ok=True)
output_path = "clean_data/site_energy_master_15min.csv"
site_master.to_csv(output_path)

print(f"\nSaved consolidated site energy dataset to: {output_path}")
print(f"Date range: {site_master.index.min()} to {site_master.index.max()}")
print(f"Total 15-minute intervals: {len(site_master):,}")
print(f"Grid Import (PAP) Peak: {site_master['grid_supply_kw'].max():.2f} kW (Contract: 574 kW)")
print(f"True Equipment Peak:    {site_master['site_equipment_kw'].max():.2f} kW")
