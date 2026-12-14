import glob
import os
import pandas as pd

input_folder = "raw_data/hemo" if os.path.exists("raw_data/hemo") else "hemo"
output_file = "clean_data/hemo_master_15min.csv"

hemo_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))
print(f"Found {len(hemo_files)} Hemo file(s) to process.")

cleaned_chunks = []

for file_path in hemo_files:
    filename = os.path.basename(file_path)
    print(f"Processing: {filename}...")

    try:
        # 1. Read header at row 2, using the local timestamp column
        df = pd.read_csv(
            file_path,
            skiprows=2,
            usecols=[
                "Timestamp latest period",
                "Average Active Power Import (W)",
                "Maximum Active Power (W)",
            ],
        )

        # 2. Rename columns
        df = df.rename(
            columns={
                "Timestamp latest period": "timestamp",
                "Average Active Power Import (W)": "hemo_kw_avg",
                "Maximum Active Power (W)": "hemo_kw_max",
            }
        )

        # 3. Parse timestamp directly as Dutch local time (DD/MM/YYYY HH:MM:SS)
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
        )
        df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()

        # 4. FIX: Correct the meter clock (Date/Time Synchronized Flag = 0 -> clock not synced)
        # -1 day: real Monday was logged as Tuesday, real Friday as Saturday
        # -2 h:   'Timestamp latest period' runs 2 h ahead of the ISO column
        # -15 min: 'latest period' = END of the interval; Fudura labels the START
        # Calibrated against site-meter steps (detect_anomalies.py reports the residual lag;
        # re-check after every new export, the offset changes if the clock is ever fixed)
        HEMO_CLOCK_CORRECTION = pd.Timedelta(days=1, hours=2, minutes=15)
        df.index = df.index - HEMO_CLOCK_CORRECTION

        # 5. Convert Watts to kW and round to 2 decimal places
        df["hemo_kw_avg"] = (
            pd.to_numeric(df["hemo_kw_avg"], errors="coerce") / 1000.0
        ).round(2)
        df["hemo_kw_max"] = (
            pd.to_numeric(df["hemo_kw_max"], errors="coerce") / 1000.0
        ).round(2)

        # 6. Remove interval duplicates
        df = df[~df.index.duplicated(keep="last")]

        cleaned_chunks.append(df[["hemo_kw_avg", "hemo_kw_max"]])

    except Exception as e:
        print(f"  Error reading {filename}: {e}")

if cleaned_chunks:
    master_hemo = pd.concat(cleaned_chunks).sort_index()
    master_hemo = master_hemo[~master_hemo.index.duplicated(keep="last")]
    master_hemo = master_hemo.round(2)

    os.makedirs("clean_data", exist_ok=True)
    master_hemo.to_csv(output_file)

    print(f"\nSuccess! Saved native 15-minute Hemo data to: {output_file}")
    print(f"Date range: {master_hemo.index.min()} to {master_hemo.index.max()}")
    print(f"Total 15-minute rows: {len(master_hemo):,}")
    print(
        f"Average kW: min={master_hemo['hemo_kw_avg'].min():.2f},"
        f" max={master_hemo['hemo_kw_avg'].max():.2f}"
    )
    print(
        f"Maximum kW: min={master_hemo['hemo_kw_max'].min():.2f},"
        f" peak={master_hemo['hemo_kw_max'].max():.2f}"
    )
else:
    print("No data processed. Please check file paths.")
