import pandas as pd

df = pd.read_csv("clean_data/master_reconciliation_15min.csv", index_col=0, parse_dates=True)
hemo = pd.read_csv("clean_data/hemo_master_15min.csv", index_col=0, parse_dates=True)

sept = df.loc["2026-09-01":"2026-09-30"].copy()

# Test 1: Current setup (Day shift only)
mismatches_base = (sept["hemo_kw_avg"] > (sept["site_equipment_kw"] + 0.5)).sum()

# Test 2: Add -15 min period-end shift
sept_15m = sept.copy()
hemo_15m = hemo.copy()
hemo_15m.index = hemo_15m.index - pd.Timedelta(minutes=15)
sept_15m["hemo_test"] = hemo_15m["hemo_kw_avg"]
mismatches_15m = (sept_15m["hemo_test"] > (sept_15m["site_equipment_kw"] + 0.5)).sum()

# Test 3: Add Claude's -2h 15min shift
sept_2h15m = sept.copy()
hemo_2h15m = hemo.copy()
hemo_2h15m.index = hemo_2h15m.index - pd.Timedelta(hours=2, minutes=15)
sept_2h15m["hemo_test"] = hemo_2h15m["hemo_kw_avg"]
mismatches_2h15m = (sept_2h15m["hemo_test"] > (sept_2h15m["site_equipment_kw"] + 0.5)).sum()

print(f"Base setup mismatches:               {mismatches_base} intervals (1.4%)")
print(f"With -15 min shift:                  {mismatches_15m} intervals")
print(f"With Claude's -2h 15min shift:       {mismatches_2h15m} intervals")
