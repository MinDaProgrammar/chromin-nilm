import glob
import os
import pandas as pd

input_folder = "raw_data/vacuum" if os.path.exists("raw_data/vacuum") else "vacuum"
output_file = "clean_data/vacuum_master_1min.csv"

# Find all CSV files in the vacuum directory
vacuum_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))
print(f"Found {len(vacuum_files)} vacuum file(s) to process.")

resampled_chunks = []

for file_path in vacuum_files:
    filename = os.path.basename(file_path)
    print(f"Processing: {filename}...")

    try:
        # 1. Read with 'utf-8-sig' to automatically strip BOM (ï»¿) and cleanly parse °C
        # Fallback to latin1/cp1252 if needed
        df = None
        for enc in ["utf-8-sig", "utf-8", "cp1252", "latin1"]:
            try:
                try:  # fast C parser for the usual comma-separated export
                    df = pd.read_csv(file_path, sep=",", encoding=enc)
                    if df.shape[1] < 2:
                        raise ValueError("not comma-separated")
                except ValueError:  # fall back to delimiter sniffing (slow)
                    df = pd.read_csv(file_path, sep=None, engine="python", encoding=enc)
                break
            except Exception:
                continue

        if df is None:
            raise ValueError(f"Could not decode {filename}")

        # Clean column names (strip whitespace and hidden BOM characters)
        df.columns = df.columns.str.replace("\ufeff", "").str.strip()

        # 2. Identify the Timestamp column
        time_col = next(
            (c for c in df.columns if any(k in c.lower() for k in ["date", "time", "tijd"])),
            df.columns[0]
        )

        # 3. Identify Temperature columns (TC Load 1/2 or WSP)
        temp_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ["wsp", "tc", "temp", "load"]) and c != time_col
        ]

        if not temp_cols:
            raise KeyError(f"No temperature columns found in {filename}. Columns: {list(df.columns)}")

        # Build clean dataframe
        clean_df = pd.DataFrame()
        # Fast path for the usual US-style export ('8/1/2026 12:01:00 AM'); fall back to mixed parsing
        clean_df["timestamp"] = pd.to_datetime(df[time_col], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
        if clean_df["timestamp"].isna().mean() > 0.01:
            clean_df["timestamp"] = pd.to_datetime(df[time_col], format="mixed", errors="coerce")

        if len(temp_cols) >= 2:
            # File has both TC1 and TC2 (e.g., August_v1.csv)
            clean_df["vac_temp_1"] = pd.to_numeric(df[temp_cols[0]], errors="coerce")
            clean_df["vac_temp_2"] = pd.to_numeric(df[temp_cols[1]], errors="coerce")
        else:
            # File has single WSP workpiece temperature (e.g., 24-8-2026_vacuumfurnace.csv)
            clean_df["vac_temp_1"] = pd.to_numeric(df[temp_cols[0]], errors="coerce")
            clean_df["vac_temp_2"] = float("nan")  # no 2nd sensor in this file -> leave empty (don't copy TC1)

        # 4. Standardize to naive local time
        if clean_df["timestamp"].dt.tz is not None:
            clean_df["timestamp"] = clean_df["timestamp"].dt.tz_convert("Europe/Amsterdam").dt.tz_localize(None)

        clean_df = clean_df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()

        # 5. Remove duplicate seconds and resample to 1-minute averages
        clean_df = clean_df[~clean_df.index.duplicated(keep="last")]
        df_1min = clean_df.resample("1min").mean().round(2)

        resampled_chunks.append(df_1min)
        print(f"  Successfully processed {len(df_1min):,} 1-minute rows.")

    except Exception as e:
        print(f"  Error reading {filename}: {e}")

# 6. Combine all periods
if resampled_chunks:
    print("\nConcatenating and sorting all vacuum timelines...")
    master_vacuum = pd.concat(resampled_chunks).sort_index()

    # Deduplicate overlaps across file boundaries (e.g. Aug 24 overlap)
    master_vacuum = master_vacuum[~master_vacuum.index.duplicated(keep="last")]
    master_vacuum = master_vacuum.round(2)

    os.makedirs("clean_data", exist_ok=True)
    master_vacuum.to_csv(output_file)

    print(f"\nSuccess! Saved master vacuum data to: {output_file}")
    print(f"Date range: {master_vacuum.index.min()} to {master_vacuum.index.max()}")
    print(f"Total 1-minute rows: {len(master_vacuum):,}")
    print(f"Columns: {list(master_vacuum.columns)}")
else:
    print("No data processed. Check file paths and column names.")
