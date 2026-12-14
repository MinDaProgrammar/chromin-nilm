"""
detect_anomalies.py — find data-quality anomalies in the Chromin datasets.

Reads   clean_data/*.csv  (outputs of the process_*.py scripts)
        raw_data/oven/*.csv       (for the extra OVEN X / Alarm / Max channels)
        raw_data/hemo/total_HEMO.csv (for the meter status columns)

Writes  clean_data/anomaly_flags_15min.csv  one row per quarter-hour, one True/False column
                                             per (severity | source | item | reason), plus
                                             summary columns exclude_any / exclude_buffered /
                                             review_any -> use exclude_buffered as the
                                             regression mask
        clean_data/anomaly_events.csv        one row per anomaly episode (start, end, reason,
                                             value range) at native resolution -> for eda_viewer
                                             shading and for manual review
        clean_data/anomaly_report.txt        diagnostics (systematic problems such as clock
                                             offsets or swapped labels) + summary tables

Severity levels
  exclude : the data is wrong -> drop these quarters from the regression
  review  : unusual but possibly real -> look at it before deciding
  info    : real events worth knowing (e.g. cap exceedances) - never exclude these

Systematic problems (battery labels, clock offsets, dropped columns) are NOT flagged per
row; they are reported in the DIAGNOSTICS section because they must be fixed in the
cleaning scripts.

Run:  python detect_anomalies.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURATION — tune thresholds here
# =============================================================================
CLEAN_DIR = "clean_data"
RAW_OVEN_DIR = "raw_data/oven"
RAW_HEMO_FILE = "raw_data/hemo/total_HEMO.csv"

# Must match the shift applied in process_hemo.py (used to align the raw status columns)
HEMO_SHIFT_USED_IN_CLEANING = pd.Timedelta(days=1, hours=2, minutes=15)

CAP_KW = 574.0
BATTERY_KW = 105.0          # CESS 105 kW / 215 kWh
BATTERY_KWH = 215.0
BATTERY_EFF_ONE_WAY = 0.94
SOLAR_KWP = None            # set when known (kWp of the PV installation); None = skip check

# Oven temperature checks (1-minute data)
OVEN_HOT_C = 100.0               # above this an oven counts as "in use"
OVEN_MIN_C = -10.0               # small negative offsets on cold ovens are normal
OVEN_PHYSICAL_MAX_C = 1150.0     # hard limit -> exclude
OVEN_LIMIT_MARGIN_C = 30.0       # T > "Max oven X" (controller alarm setting) + margin -> review
JITTER_JUMP_C = 50.0             # a 1-minute change bigger than this is a "jump"
JITTER_WINDOW_MIN = 15
JITTER_MIN_EACH_DIRECTION = 2    # jitter = >= this many up-jumps AND down-jumps in the window
SPIKE_DEV_C = 100.0              # deviation from 5-minute rolling median
CHANNEL_MISMATCH_C = 20.0        # |OVEN X - gem oven X|
CHANNEL_MISMATCH_MIN = 3         # ...sustained this many minutes
STUCK_MIN = 30                   # identical value for this many minutes while hot
ZONE_SPREAD_C = 150.0            # zones of the same oven disagree (while hot), review only
VAC_LIMIT_C = 1350.0
VAC_TC_MISMATCH_C = 50.0
VAC_TC_MISMATCH_MIN = 10

# Site / HEMO checks (15-minute data)
SITE_STUCK_Q = 8                 # identical non-zero meter value for 2 h
SPIKE_Z = 6.0                    # robust z-score of the quarter-to-quarter change
DAY_Z = 3.5                      # unusual daily energy vs same weekday
UNEXPLAINED_MARGIN_KW = 40.0     # site above base load while everything known is off

# Combining
MIN_VALID_MIN_PER_Q = 14         # a quarter needs >= 14 of 15 valid minutes
BUFFER_Q = 1                     # widen exclusions by this many quarters each side

Q = pd.Timedelta("15min")
M = pd.Timedelta("1min")

# =============================================================================
# Helpers
# =============================================================================
FLAGS = []      # each: dict(sev, src, item, reason, mask, step, values, agg)
REPORT = []


def log(msg=""):
    print(msg)
    REPORT.append(str(msg))


def add_flag(sev, src, item, reason, mask, step, values=None, agg="any"):
    mask = mask.fillna(False).astype(bool)
    if mask.any():
        FLAGS.append(dict(sev=sev, src=src, item=item, reason=reason, mask=mask,
                          step=step, values=values, agg=agg))


def load_clean(name):
    path = os.path.join(CLEAN_DIR, name)
    if not os.path.exists(path):
        log(f"  [skip] {path} not found")
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    n_dup = df.index.duplicated().sum()
    if n_dup:
        log(f"  [diag] {name}: {n_dup} duplicate timestamps (kept last)")
    return df[~df.index.duplicated(keep="last")].sort_index()


def full_grid(df, freq):
    return df.reindex(pd.date_range(df.index.min(), df.index.max(), freq=freq))


def flatline(s, n):
    """True for every point of a run of >= n identical consecutive values."""
    same = s.diff().eq(0)
    grp = (~same).cumsum()
    run_len = same.groupby(grp).transform("sum") + 1
    return (run_len >= n) & s.notna()


def robust_z(s, window):
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median()
    return (s - med) / (1.4826 * mad + 1e-9)


def sustained(mask, n):
    """True only where mask is True for >= n consecutive steps (whole run marked)."""
    grp = (~mask).cumsum()
    run_len = mask.groupby(grp).transform("sum")
    return mask & (run_len >= n)


def norm_key(col):
    """'gem oven 33     3/9' / 'OVEN 33   3/9' / 'Alarm oven 33 3/9' -> 'oven 33 3/9'"""
    c = re.sub(r"\s+", " ", col.strip().lower())
    c = re.sub(r"^(gem|alarm|max) ", "", c)
    return c


def edge_lag_scan(power, site_eq, thresh, lags_h=4.0):
    """Event-triggered average of site steps around switch-on/off edges of `power`.
    Returns (best_lag_hours, score_at_best, score_at_zero)."""
    on = (power > thresh).astype(int).diff()
    ups, downs = power.index[on == 1], power.index[on == -1]
    ds = site_eq.diff()
    best = (None, -np.inf)
    score0 = np.nan
    for k in range(int(-lags_h * 4), int(lags_h * 4) + 1):
        lag = k * Q
        s = np.nanmean(np.r_[ds.reindex(ups + lag).values, -ds.reindex(downs + lag).values])
        if k == 0:
            score0 = s
        if s > best[1]:
            best = (k / 4, s)
    return best[0], best[1], score0, len(ups) + len(downs)


# =============================================================================
# 1. SITE ENERGY (15-min)
# =============================================================================
log("=" * 78)
log("LOADING")
log("=" * 78)
site = load_clean("site_energy_master_15min.csv")
hemo = load_clean("hemo_master_15min.csv")
oven_clean = load_clean("oven_master_1min.csv")
vac = load_clean("vacuum_master_1min.csv")

DIAG = []   # (title, text) collected for the diagnostics section

if site is not None:
    sf = full_grid(site, "15min")
    eq = sf["site_equipment_kw"]

    for col in ["grid_import_kw", "grid_export_kw", "solar_pv_kw",
                "batt_charge_kw", "batt_discharge_kw"]:
        if col in sf:
            add_flag("exclude", "site", col, "missing_quarter", sf[col].isna(), Q)

    per_day = site.groupby(site.index.date).size()
    odd_days = per_day[per_day != 96]
    if len(odd_days):
        add_flag("review", "site", "all", "day_not_96_quarters",
                 pd.Series(sf.index.date, index=sf.index).isin(odd_days.index), Q)
        DIAG.append(("Site: days without 96 quarters (DST / gaps)", odd_days.to_string()))

    add_flag("exclude", "site", "site_equipment_kw", "negative_load", eq < -0.5, Q, eq)
    imp = sf["grid_import_kw"]
    add_flag("exclude", "site", "grid_import_kw", "stuck_meter",
             flatline(imp, SITE_STUCK_Q) & (imp > 0), Q, imp)

    hr = sf.index.hour
    if "solar_pv_kw" in sf:
        add_flag("review", "site", "solar_pv_kw", "solar_at_night",
                 (sf["solar_pv_kw"] > 0.5) & ((hr >= 22) | (hr < 5)), Q, sf["solar_pv_kw"])
        if SOLAR_KWP:
            add_flag("exclude", "site", "solar_pv_kw", "above_kwp",
                     sf["solar_pv_kw"] > SOLAR_KWP * 1.05, Q, sf["solar_pv_kw"])
        add_flag("exclude", "site", "grid_export_kw", "export_exceeds_sources",
                 sf["grid_export_kw"] > sf["solar_pv_kw"] + sf.get("batt_discharge_kw", 0) + 2,
                 Q, sf["grid_export_kw"])

    for col in ["batt_charge_kw", "batt_discharge_kw"]:
        if col in sf:
            add_flag("exclude", "site", col, "above_battery_rating",
                     sf[col] > BATTERY_KW * 1.05, Q, sf[col])
    if {"batt_charge_kw", "batt_discharge_kw"} <= set(sf):
        add_flag("review", "site", "battery", "charge_and_discharge_same_quarter",
                 (sf["batt_charge_kw"] > 20) & (sf["batt_discharge_kw"] > 20), Q)

    add_flag("review", "site", "site_equipment_kw", "spike",
             robust_z(eq.diff(), 97).abs() > SPIKE_Z, Q, eq)
    add_flag("info", "site", "grid_supply_kw", "cap_exceedance",
             sf["grid_supply_kw"] > CAP_KW, Q, sf["grid_supply_kw"])

    daily = eq.resample("D").mean()
    z = pd.Series(index=daily.index, dtype=float)
    for dow, d in daily.groupby(daily.index.dayofweek):
        med, mad = d.median(), (d - d.median()).abs().median()
        z[d.index] = (d - med) / (1.4826 * mad + 1e-9)
    odd = z[z.abs() > DAY_Z]
    add_flag("review", "site", "site_equipment_kw", "unusual_day",
             pd.Series(sf.index.normalize(), index=sf.index).isin(odd.index), Q, eq)
    if len(odd):
        DIAG.append(("Site: unusual days (mean kW vs same weekday; holidays/shutdowns?)",
                     pd.DataFrame({"mean_kw": daily[odd.index].round(1),
                                   "z": odd.round(1)}).to_string()))

    # --- systematic: battery labels -------------------------------------------
    if {"batt_charge", "batt_discharge"} <= set(site):
        ch, dis = site["batt_charge"].sum(), site["batt_discharge"].sum()
        peak_ch = site.groupby(site.index.hour)["batt_charge_kw"].mean().idxmax()
        peak_dis = site.groupby(site.index.hour)["batt_discharge_kw"].mean().idxmax()
        ok = ch >= dis
        txt = (f"total charge {ch:,.0f} kWh, discharge {dis:,.0f} kWh "
               f"(round-trip {dis / ch:.0%}); mean charge peaks at {peak_ch}h, "
               f"discharge at {peak_dis}h -> {'OK' if ok else 'LABELS LOOK SWAPPED'}")
        DIAG.append(("Battery label check", txt))
        net = (site["batt_charge_kw"] * BATTERY_EFF_ONE_WAY
               - site["batt_discharge_kw"] / BATTERY_EFF_ONE_WAY) * 0.25
        swing = net.groupby(site.index.date).apply(lambda x: x.cumsum().max() - x.cumsum().min())
        bad_swing = swing[swing > BATTERY_KWH * 1.2]
        DIAG.append(("Battery implied state-of-charge swing per day",
                     f"max {swing.max():.0f} kWh (capacity {BATTERY_KWH:.0f}); "
                     f"{len(bad_swing)} day(s) > 120% of capacity"))

# =============================================================================
# 2. HEMO (15-min)
# =============================================================================
if hemo is not None:
    hf = full_grid(hemo, "15min")
    add_flag("exclude", "hemo", "hemo", "missing_quarter", hf["hemo_kw_avg"].isna(), Q)
    if "hemo_kw_max" in hf:
        add_flag("exclude", "hemo", "hemo", "avg_above_max",
                 hf["hemo_kw_avg"] > hf["hemo_kw_max"] + 0.05, Q, hf["hemo_kw_avg"])

    if os.path.exists(RAW_HEMO_FILE):
        r = pd.read_csv(RAW_HEMO_FILE, skiprows=2)
        r.index = pd.to_datetime(r["Timestamp latest period"], format="%d/%m/%Y %H:%M:%S",
                                 errors="coerce") - HEMO_SHIFT_USED_IN_CLEANING
        r = r[r.index.notna()]
        r = r[~r.index.duplicated(keep="last")]
        match = (r["Average Active Power Import (W)"].div(1000).round(2)
                 .sub(hemo["hemo_kw_avg"].reindex(r.index)).abs() < 0.02).mean()
        if match < 0.95:
            DIAG.append(("HEMO raw/clean alignment",
                         f"only {match:.0%} of raw rows match the clean file -> "
                         f"update HEMO_SHIFT_USED_IN_CLEANING to the shift in process_hemo.py"))
        r = r.reindex(hf.index)
        for col in ["Measured Period Too Short", "Wrong Subperiod", "Overload"]:
            if col in r:
                add_flag("exclude", "hemo", "hemo", f"meter_flag:{col}", r[col] == 1, Q)
        if "Profile Period Length (ms)" in r:
            add_flag("exclude", "hemo", "hemo", "partial_period",
                     (r["Profile Period Length (ms)"] - 900000).abs() > 9000, Q)
        if "Date/Time Synchronized Flag" in r:
            share = (r["Date/Time Synchronized Flag"] == 0).mean()
            if share > 0:
                DIAG.append(("HEMO meter clock",
                             f"Date/Time Synchronized Flag = 0 on {share:.0%} of rows "
                             f"(clock not synced -> offsets can drift)"))

    if site is not None:
        j = pd.concat([hf["hemo_kw_avg"], sf["site_equipment_kw"]], axis=1, join="inner")
        add_flag("exclude", "hemo", "hemo", "exceeds_site_load",
                 j["hemo_kw_avg"] > j["site_equipment_kw"] + 1, Q, j["hemo_kw_avg"])
        lag, sc, sc0, n = edge_lag_scan(hf["hemo_kw_avg"], sf["site_equipment_kw"], 20)
        verdict = "aligned" if lag == 0 else f"shift HEMO by {lag:+.2f} h"
        DIAG.append(("HEMO clock alignment (site step around HEMO on/off edges)",
                     f"{n} edges; best lag {lag:+.2f} h (avg site step {sc:.1f} kW) vs "
                     f"{sc0:.1f} kW at lag 0 -> {verdict}"))
        wk = hf["hemo_kw_avg"][hf.index.dayofweek >= 5]
        if (wk > 20).any():
            DIAG.append(("HEMO weekend use", f"{(wk > 20).sum()} weekend quarters with HEMO > 20 kW"))

# =============================================================================
# 3. OVENS (1-min, from raw files for the extra channels)
# =============================================================================
raw_files = sorted(glob.glob(os.path.join(RAW_OVEN_DIR, "*.csv")))
G_active = None
if raw_files:
    log(f"  reading {len(raw_files)} raw oven files ...")
    parts = []
    for f in raw_files:
        with open(f, encoding="cp1252", errors="replace") as fh:
            header_row = next(i for i, line in enumerate(fh) if line.startswith("Date;Time"))
        d = pd.read_csv(f, sep=";", skiprows=list(range(header_row)) + [header_row + 1],
                        encoding="cp1252", decimal=",", low_memory=False)
        d.columns = d.columns.str.strip()
        d.index = pd.to_datetime(d["Date"].astype(str).str.strip() + " " +
                                 d["Time"].astype(str).str.strip(),
                                 format="%d-%m-%Y %H:%M:%S", errors="coerce")
        parts.append(d[d.index.notna()])
    raw = pd.concat(parts)
    dup = raw.index.duplicated(keep=False)
    if dup.any():
        num_cols = [c for c in raw.columns if c not in ("Date", "Time")]
        differing = raw[dup].groupby(level=0)[num_cols].nunique().gt(1).any(axis=1).sum()
        DIAG.append(("Oven raw files overlap",
                     f"{raw.index.duplicated().sum()} duplicate minutes across files; "
                     f"{differing} with differing values"))
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    raw = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="1min"))
    to_num = lambda c: pd.to_numeric(raw[c], errors="coerce")

    gem_cols = [c for c in raw.columns
                if c.lower().startswith("gem oven") and "leeg" not in c.lower()]
    by_key = {norm_key(c): c for c in raw.columns}
    inst = {norm_key(c): c for c in raw.columns if re.match(r"^OVEN \S", c) and "leeg" not in c}
    alarm = {norm_key(c): c for c in raw.columns if c.lower().startswith("alarm oven")}
    limit = {norm_key(c): c for c in raw.columns if c.lower().startswith("max oven")}

    if oven_clean is not None:
        clean_keys = {norm_key(c) for c in oven_clean.columns}
        dropped = [c for c in gem_cols if norm_key(c) not in clean_keys]
        if dropped:
            DIAG.append(("Oven channels in raw files but missing from oven_master_1min.csv",
                         ", ".join(dropped) + "  (check the column filter in process_oven.py)"))

    inactive, active = [], {}
    for c in gem_cols:
        T = to_num(c)
        if T.max() < OVEN_HOT_C or T.nunique() <= 2:
            inactive.append(c)
            continue
        active[c] = T
        key, d = norm_key(c), T.diff()

        add_flag("exclude", "oven", c, "out_of_range",
                 (T < OVEN_MIN_C) | (T > OVEN_PHYSICAL_MAX_C), M, T)
        if key in limit:   # "Max oven X" is an adjustable alarm setting, not a physical limit
            add_flag("review", "oven", c, "above_controller_max",
                     T > to_num(limit[key]) + OVEN_LIMIT_MARGIN_C, M, T)
        up = (d > JITTER_JUMP_C).rolling(JITTER_WINDOW_MIN, center=True, min_periods=1).sum()
        dn = (d < -JITTER_JUMP_C).rolling(JITTER_WINDOW_MIN, center=True, min_periods=1).sum()
        add_flag("exclude", "oven", c, "jitter",
                 (up >= JITTER_MIN_EACH_DIRECTION) & (dn >= JITTER_MIN_EACH_DIRECTION), M, T)
        add_flag("exclude", "oven", c, "spike",
                 (T - T.rolling(5, center=True, min_periods=1).median()).abs() > SPIKE_DEV_C, M, T)
        add_flag("exclude", "oven", c, "stuck", flatline(T, STUCK_MIN) & (T > OVEN_HOT_C), M, T)
        add_flag("exclude", "oven", c, "missing_minute", T.isna(), M, agg="count")
        if key in inst and inst[key] != c:
            diff = (to_num(inst[key]) - T).abs()
            add_flag("exclude", "oven", c, "channel_mismatch",
                     sustained(diff > CHANNEL_MISMATCH_C, CHANNEL_MISMATCH_MIN), M, diff)
        if key in alarm:
            add_flag("review", "oven", c, "controller_alarm", to_num(alarm[key]).fillna(0) != 0, M, T)

    # zones of the same oven
    groups = {}
    for c in active:
        num = re.search(r"oven (\d+)", c.lower())
        if num:
            groups.setdefault(num.group(1), []).append(c)
    for num, cols in groups.items():
        if len(cols) > 1:
            Z = pd.concat([active[c] for c in cols], axis=1)
            spread = Z.max(axis=1) - Z.min(axis=1)
            add_flag("review", "oven", f"oven {num} zones", "zone_disagreement",
                     sustained((spread > ZONE_SPREAD_C) & (Z.mean(axis=1) > 500), 5), M, spread)

    if inactive:
        DIAG.append(("Inactive oven channels (never above 100 °C or constant) - drop from regression",
                     ", ".join(inactive)))
    G_active = pd.DataFrame(active)

# =============================================================================
# 4. VACUUM FURNACE (1-min)
# =============================================================================
if vac is not None:
    vf = full_grid(vac, "1min")
    for c in [c for c in ["vac_temp_1", "vac_temp_2"] if c in vf]:
        T, d = vf[c], vf[c].diff()
        add_flag("exclude", "vacuum", c, "out_of_range", (T < OVEN_MIN_C) | (T > VAC_LIMIT_C), M, T)
        add_flag("exclude", "vacuum", c, "stuck", flatline(T, STUCK_MIN) & (T > OVEN_HOT_C), M, T)
        up = (d > JITTER_JUMP_C).rolling(JITTER_WINDOW_MIN, center=True, min_periods=1).sum()
        dn = (d < -JITTER_JUMP_C).rolling(JITTER_WINDOW_MIN, center=True, min_periods=1).sum()
        add_flag("exclude", "vacuum", c, "jitter",
                 (up >= JITTER_MIN_EACH_DIRECTION) & (dn >= JITTER_MIN_EACH_DIRECTION), M, T)
        add_flag("exclude", "vacuum", c, "spike",
                 (T - T.rolling(5, center=True, min_periods=1).median()).abs() > SPIKE_DEV_C, M, T)
        add_flag("exclude", "vacuum", c, "missing_minute", T.isna(), M, agg="count")
    if {"vac_temp_1", "vac_temp_2"} <= set(vf):
        diff = (vf["vac_temp_1"] - vf["vac_temp_2"]).abs()
        add_flag("review", "vacuum", "TC1 vs TC2", "thermocouple_mismatch",
                 sustained((diff > VAC_TC_MISMATCH_C) & (vf["vac_temp_1"] > 300),
                           VAC_TC_MISMATCH_MIN), M, diff)
        same = (vf["vac_temp_1"] == vf["vac_temp_2"]).groupby(vf.index.to_period("M")).mean()
        if (same > 0.99).any():
            DIAG.append(("Vacuum TC2 is a copy of TC1 in some months (no real 2nd sensor)",
                         same[same > 0.99].round(3).to_string()))

# =============================================================================
# 5. COMBINE TO 15-MIN GRID
# =============================================================================
starts = [x.index.min() for x in (site, hemo, vac) if x is not None]
ends = [x.index.max() for x in (site, hemo, vac) if x is not None]
if G_active is not None:
    starts.append(G_active.index.min()); ends.append(G_active.index.max())
GRID = pd.date_range(min(starts).floor("15min"), max(ends).floor("15min"), freq="15min")


def to_quarters(f):
    m = f["mask"].astype(float)
    if f["step"] == Q:
        q = m > 0
    elif f["agg"] == "count":
        q = m.resample("15min").sum() > (15 - MIN_VALID_MIN_PER_Q)
    else:
        q = m.resample("15min").max() > 0
    return q.reindex(GRID, fill_value=False).astype(bool)


# coverage: quarters where a whole source has no data at all
def coverage_flag(src, idx):
    add_flag("exclude", src, "all", "no_data", ~pd.Series(GRID.isin(idx.floor("15min")), index=GRID), Q)


if hemo is not None:
    coverage_flag("hemo", hemo.index)
if G_active is not None:
    coverage_flag("oven", G_active.dropna(how="all").index)
if vac is not None:
    coverage_flag("vacuum", vac.dropna(how="all").index)
if site is not None:
    coverage_flag("site", site.index)

# cross-source: load that nothing explains (night / weekend, everything off)
if site is not None and G_active is not None:
    eqg = sf["site_equipment_kw"].reindex(GRID)
    oven_hot = G_active.resample("15min").mean().max(axis=1).reindex(GRID) > OVEN_HOT_C
    vac_hot = (vac["vac_temp_1"].resample("15min").mean().reindex(GRID) > OVEN_HOT_C) if vac is not None else False
    hemo_on = (hemo["hemo_kw_avg"].reindex(GRID) > 5) if hemo is not None else False
    quiet = (GRID.hour < 5) | (GRID.dayofweek >= 5)
    base = eqg.quantile(0.05)
    add_flag("review", "cross", "site", "unexplained_load",
             pd.Series(quiet, index=GRID) & ~oven_hot & ~vac_hot & ~hemo_on
             & (eqg > base + UNEXPLAINED_MARGIN_KW), Q, eqg)

    # oven clock alignment: site step around oven heat-up starts
    Gc = G_active.copy()
    for f in FLAGS:
        if f["src"] == "oven" and f["sev"] == "exclude" and f["item"] in Gc:
            Gc.loc[f["mask"].reindex(Gc.index, fill_value=False), f["item"]] = np.nan
    ramp_q = Gc.diff().clip(lower=0).resample("15min").sum(min_count=10)
    starts_q = ((ramp_q > 40) & (ramp_q.shift(1) < 5))
    ev = starts_q.index.repeat(starts_q.sum(axis=1).values)
    ds = sf["site_equipment_kw"].diff()
    scores = {k / 4: np.nanmean(ds.reindex(ev + k * Q).values) for k in range(-12, 13)}
    best = max(scores, key=scores.get)
    DIAG.append(("Oven clock alignment (site step around oven heat-up starts)",
                 f"{len(ev)} heat-up starts; best lag {best:+.2f} h (avg site step "
                 f"{scores[best]:.1f} kW) vs {scores[0]:.1f} kW at lag 0 -> "
                 f"{'aligned' if best == 0 else 'check profiSignal clock'}"))

# build flag table
cols = {}
for f in FLAGS:
    name = f"{f['sev']}|{f['src']}|{f['item']}|{f['reason']}"
    q = to_quarters(f)
    cols[name] = cols[name] | q if name in cols else q
flags_q = pd.DataFrame(cols, index=GRID)
flags_q.index.name = "timestamp"

sev_of = lambda c: c.split("|")[0]
excl_cols = [c for c in flags_q if sev_of(c) == "exclude"]
flags_q["exclude_any"] = flags_q[excl_cols].any(axis=1)
buf = flags_q["exclude_any"].copy()
for k in range(1, BUFFER_Q + 1):
    buf |= flags_q["exclude_any"].shift(k, fill_value=False) | flags_q["exclude_any"].shift(-k, fill_value=False)
flags_q["exclude_buffered"] = buf
flags_q["review_any"] = flags_q[[c for c in flags_q if sev_of(c) == "review"]].any(axis=1)

# events at native resolution
events = []
for f in FLAGS:
    m = f["mask"]
    idx = m.index[m]
    if len(idx) == 0:
        continue
    tol = 5 * f["step"] if f["step"] == M else f["step"]
    grp = (idx.to_series().diff() > tol + f["step"]).cumsum()
    for _, g in idx.to_series().groupby(grp.values):
        t0, t1 = g.iloc[0], g.iloc[-1]
        row = dict(severity=f["sev"], source=f["src"], item=f["item"], reason=f["reason"],
                   start=t0, end=t1 + f["step"],
                   duration_min=round((t1 + f["step"] - t0).total_seconds() / 60),
                   n_points=len(g))
        if f["values"] is not None:
            v = f["values"].reindex(g.values)
            row.update(value_min=round(v.min(), 2), value_max=round(v.max(), 2))
        events.append(row)
events = pd.DataFrame(events).sort_values(["severity", "source", "item", "start"])

os.makedirs(CLEAN_DIR, exist_ok=True)
flags_q.to_csv(os.path.join(CLEAN_DIR, "anomaly_flags_15min.csv"))
events.to_csv(os.path.join(CLEAN_DIR, "anomaly_events.csv"), index=False)

# =============================================================================
# 6. REPORT
# =============================================================================
log("\n" + "=" * 78)
log("DIAGNOSTICS — systematic issues to fix in the cleaning scripts")
log("=" * 78)
for title, text in DIAG:
    log(f"\n* {title}\n  " + text.replace("\n", "\n  "))

log("\n" + "=" * 78)
log("EVENTS BY SEVERITY / SOURCE / REASON")
log("=" * 78)
if len(events):
    summ = (events.groupby(["severity", "source", "reason"])
            .agg(episodes=("start", "size"), items=("item", "nunique"),
                 total_hours=("duration_min", lambda x: round(x.sum() / 60, 1))))
    log(summ.to_string())

log("\n" + "=" * 78)
log("SHARE OF QUARTERS FLAGGED (exclude-level reasons, top 25)")
log("=" * 78)
share = flags_q[excl_cols].mean().sort_values(ascending=False).head(25)
log((share * 100).round(2).astype(str).add(" %").to_string())

n = len(flags_q)
log(f"\nTotal quarters: {n:,}")
log(f"  exclude_any:      {flags_q['exclude_any'].sum():6,} ({flags_q['exclude_any'].mean():.1%})")
log(f"  exclude_buffered: {flags_q['exclude_buffered'].sum():6,} ({flags_q['exclude_buffered'].mean():.1%})")
log(f"  review_any:       {flags_q['review_any'].sum():6,} ({flags_q['review_any'].mean():.1%})")

no_cov = [c for c in excl_cols if c.endswith("|no_data")]
data_excl = flags_q[[c for c in excl_cols if c not in no_cov]].any(axis=1)
has_all = ~flags_q[no_cov].any(axis=1) if no_cov else pd.Series(True, index=GRID)
log(f"\nWithin quarters where ALL sources have data ({has_all.sum():,}): "
    f"{data_excl[has_all].mean():.1%} excluded for data-quality reasons")
log("\nExcluded share by hour of day (check you are not removing one time of day):")
log((flags_q["exclude_buffered"][has_all].groupby(GRID[has_all].hour).mean() * 100)
    .round(0).astype(int).to_frame("excl_%").T.to_string())

log("\nSaved: clean_data/anomaly_flags_15min.csv, clean_data/anomaly_events.csv, "
    "clean_data/anomaly_report.txt")
with open(os.path.join(CLEAN_DIR, "anomaly_report.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(REPORT))
