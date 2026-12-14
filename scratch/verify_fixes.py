import glob
import pandas as pd

# 1. Check Battery Sheets in the Excel file
excel_files = sorted(glob.glob("raw_data/total_kw/*.xlsx")) or sorted(glob.glob("raw_data/*.xlsx"))
if excel_files:
    xl = pd.ExcelFile(excel_files[0])
    print("--- Battery Sheets in Excel ---")
    for s in xl.sheet_names:
        if "EOS" in s or "batterij" in s.lower():
            df_s = pd.read_excel(excel_files[0], sheet_name=s, nrows=2)
            path_val = df_s["Path"].iloc[0] if "Path" in df_s.columns else "N/A"
            code_val = df_s["Import code"].iloc[0] if "Import code" in df_s.columns else "N/A"
            print(f"Sheet: {s}")
            print(f"  Code: {code_val}")
            print(f"  Path: {path_val}\n")

# 2. Test shifting HEMO by -1 Day on Saturday Sept 19
df = pd.read_csv("clean_data/master_reconciliation_15min.csv", index_col=0, parse_dates=True)
hemo = pd.read_csv("clean_data/hemo_master_15min.csv", index_col=0, parse_dates=True)

# Shift HEMO back 1 day: Tuesday becomes Monday, Saturday becomes Friday
hemo_shifted = hemo.copy()
hemo_shifted.index = hemo_shifted.index - pd.Timedelta(days=1)

print("--- Check Friday Sept 18 with Shifted HEMO ---")
check_fri = df.loc["2026-09-18 07:00:00":"2026-09-18 08:00:00", ["site_equipment_kw", "grid_supply_kw"]].copy()
check_fri["hemo_shifted"] = hemo_shifted.loc["2026-09-18 07:00:00":"2026-09-18 08:00:00", "hemo_kw_avg"]
print(check_fri)
