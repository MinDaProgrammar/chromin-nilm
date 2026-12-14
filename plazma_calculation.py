from pathlib import Path
import pandas as pd

RAW = Path("Plazma Furnace")
rows = []

for f in sorted(RAW.glob("#*.CSV")):
    df = pd.read_csv(f, encoding="latin-1", skiprows=[1])        # skip the units row
    df.columns = df.columns.str.strip()

    num = df.select_dtypes("number").columns.drop("No.")
    df[num] = df[num].mask(df[num] <= -1e9)                      # -10,000,000,000 = no reading
    df = df.dropna(subset=num, how="all")

    t = pd.to_datetime(df["Datum"] + " " + df["Tijd"], format="%d-%b-%y %I:%M:%S %p")
    dt_h = t.diff().dt.total_seconds().fillna(30) / 3600        # hours per row (30 s = 1/120 h)

    p_kw = df["voltage"] * df["current average"] / 1000          # average plasma power in kW

    rows.append({
        "batch":      int(f.stem.lstrip("#")),
        "start":      t.min(),
        "end":        t.max(),
        "hours":      round((t.max() - t.min()).total_seconds() / 3600, 1),
        "plasma_kWh": round((p_kw * dt_h).sum(), 1),
    })

kwh_per_batch = pd.DataFrame(rows).set_index("batch")
print(kwh_per_batch)