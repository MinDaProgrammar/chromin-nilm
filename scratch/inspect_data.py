import glob
import os

hemo_files = sorted(glob.glob("raw_data/hemo/total_HEMO.csv"))

if not hemo_files:
  print("No CSV files found in raw_data/hemo/! Check the folder.")
else:
  target_file = hemo_files[0]
  print(f"--- First 15 lines of {target_file} ---")
  with open(target_file, "r", encoding="utf-8", errors="replace") as f:
    for idx in range(15):
      line = f.readline()
      if not line:
        break
      print(f"Row {idx}: {line.strip()[:140]}")
