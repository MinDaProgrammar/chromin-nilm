import glob
import os
import pandas as pd

# Check raw_data/oven first, fall back to oven/
input_folder = "raw_data/oven" if os.path.exists("raw_data/oven") else "oven"
output_file = "clean_data/oven_master_1min.csv"

# Find all oven CSV files
oven_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))
print(f"Found {len(oven_files)} oven files to process.")

cleaned_chunks = []

for file_path in oven_files:
    filename = os.path.basename(file_path)
    print(f"Processing: {filename}...")

    try:
        # 1. Find the header row ('Date;Time;...', normally row 220) and skip the units row after it
        # cp1252 handles degree symbols; delimiter is semicolon; decimal is comma
        with open(file_path, encoding="cp1252", errors="replace") as fh:
            header_row = next(i for i, line in enumerate(fh) if line.startswith("Date;Time"))
        df = pd.read_csv(
            file_path,
            sep=";",
            skiprows=[i for i in range(header_row)] + [header_row + 1],
            encoding="cp1252",
            decimal=",",
            low_memory=False,
        )

        # Clean whitespace in column headers; make 'Gem oven 21' -> 'gem oven 21' (raw file uses a capital G)
        df.columns = df.columns.str.strip()
        df.columns = [("gem" + c[3:]) if c.lower().startswith("gem oven ") else c for c in df.columns]

        # 2. Select only Date, Time, and 'gem oven' (mean temperature) columns
        # Exclude empty oven markers ('leeg')
        target_temp_cols = [
            c
            for c in df.columns
            if c.startswith("gem oven ") and not c.startswith("gem oven leeg")
        ]

        selected_cols = ["Date", "Time"] + target_temp_cols
        df = df[[c for c in selected_cols if c in df.columns]]

        # 3. Create a unified Timestamp column (Format: Day-Month-Year)
        df["timestamp"] = pd.to_datetime(
            df["Date"] + " " + df["Time"],
            format="%d-%m-%Y %H:%M:%S",
            errors="coerce",
        )
        if df["timestamp"].dt.tz is not None:
            df["timestamp"] = df["timestamp"].dt.tz_convert("Europe/Amsterdam").dt.tz_localize(None)

        # 4. Clean index and convert all temperature values to float
        df = df.dropna(subset=["timestamp"])
        df = df.drop(columns=["Date", "Time"])
        df = df.set_index("timestamp")

        for col in target_temp_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

        # 5. Remove any duplicate minute records within the file
        df = df[~df.index.duplicated(keep="last")]

        cleaned_chunks.append(df)

    except Exception as e:
        print(f"  Error reading {filename}: {e}")

# 6. Concatenate and sort all daily files into a single master timeline
if cleaned_chunks:
    print("\nConcatenating and sorting all oven files...")
    master_oven = pd.concat(cleaned_chunks).sort_index()

    # Remove duplicate minute timestamps across file boundaries
    master_oven = master_oven[~master_oven.index.duplicated(keep="last")]
    master_oven = master_oven.round(2)

    # Save final output
    os.makedirs("clean_data", exist_ok=True)
    master_oven.to_csv(output_file)

    print(f"\nSuccess! Saved consolidated file to: {output_file}")
    print(f"Date range: {master_oven.index.min()} to {master_oven.index.max()}")
    print(f"Total 1-minute rows: {len(master_oven):,}")
    print(f"Total tracked ovens: {len(master_oven.columns)}")
else:
    print("No data processed. Please check file paths.")
