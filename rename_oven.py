import os
import re

# Folder containing your oven files
folder_path = "raw_data/oven"

# Pattern to capture the date part: YYYY-MM-DD
pattern = re.compile(r"SchedulerSingleFile(\d{4}-\d{2}-\d{2})")

renamed_count = 0

for filename in os.listdir(folder_path):
  if not filename.endswith(".csv"):
    continue

  match = pattern.search(filename)
  if match:
    date_str = match.group(1)
    new_filename = f"oven {date_str}.csv"
    old_path = os.path.join(folder_path, filename)
    new_path = os.path.join(folder_path, new_filename)

    # Prevent overwriting if multiple files share the exact same date
    counter = 1
    base_name = f"oven {date_str}"
    while os.path.exists(new_path) and new_path != old_path:
      new_filename = f"{base_name}_{counter}.csv"
      new_path = os.path.join(folder_path, new_filename)
      counter += 1

    if old_path != new_path:
      os.rename(old_path, new_path)
      print(f"Renamed: '{filename}' -> '{new_filename}'")
      renamed_count += 1

print(f"\nFinished! Total files renamed: {renamed_count}")
