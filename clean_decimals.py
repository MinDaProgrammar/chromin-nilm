import glob
import os
import pandas as pd

clean_folder = "clean_data"

if not os.path.exists(clean_folder):
  print(f"Directory '{clean_folder}' does not exist.")
  exit()

csv_files = sorted(glob.glob(os.path.join(clean_folder, "*.csv")))
print(f"Found {len(csv_files)} files in {clean_folder}/ to clean:\n")

for file_path in csv_files:
  filename = os.path.basename(file_path)
  print(f"Rounding {filename}...")

  # Load dataset keeping index as timestamp
  df = pd.read_csv(file_path, index_col=0)

  # Round all numeric columns to 2 decimal places
  df = df.round(2)

  # Overwrite file with clean numbers
  df.to_csv(file_path)
  print(f"  Done: {filename} cleaned (rows: {len(df):,}, cols: {df.shape[1]})")

print("\nAll datasets in clean_data/ successfully rounded to 2 decimal places!")
