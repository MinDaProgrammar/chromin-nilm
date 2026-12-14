import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------------------------------------------
# Configuration & Page Setup
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Chromin EDA Viewer", layout="wide")

st.title("🔬 Chromin EDA: Pure 1-Min vs. 15-Min Reconciled")

DATA_DIR = "clean_data"

# -----------------------------------------------------------------------------
# Colours that stay readable on a DARK background (and still work on light)
# -----------------------------------------------------------------------------
# Chart background is set here (not by Streamlit's chart theme), so these colours are always used as written.
DARK = st.sidebar.toggle("Dark chart background", value=True)
INK = "#f0efec" if DARK else "#0b0b0b"                    # main "actual" line: near-white on dark, near-black on light
LINE_574 = "#ff6b6b"                                     # bright red for the 574 kW limit
COLORWAY = ["#5fa8ff", "#ff9f43", "#2ee6a6", "#ff7eb6", "#b197fc", "#c0eb75",
            "#99e9f2", "#ffa8a8", "#74c0fc", "#ffc078", "#e599f7", "#63e6be"]   # bright, distinct series colours (no yellow: reserved for the model)
MODEL_COLOR = "#ffd43b"                                  # model prediction: bright yellow

# -----------------------------------------------------------------------------
# Cached Data Loader (With Timezone Safeguard)
# -----------------------------------------------------------------------------
@st.cache_data
def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)

    # Standardize to naive local time
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Europe/Amsterdam").tz_localize(None)

    return df

with st.spinner("Loading clean datasets..."):
    df_oven_1m = load_csv("oven_master_1min.csv")
    df_vac_1m = load_csv("vacuum_master_1min.csv")
    df_plasma_1m = load_csv("plasma_master_1min.csv")   # from plasma_cleaning.ipynb
    df_hemo_15m = load_csv("hemo_master_15min.csv")
    df_site_15m = load_csv("site_energy_master_15min.csv")
    df_recon_15m = load_csv("master_reconciliation_15min.csv")
    df_resid_15m = load_csv("model_residuals_15min.csv")  # out-of-sample predictions from NILM_Steps_1-9.ipynb (Step 8)
    df_parts_15m = load_csv("model_oven_power_15min.csv")  # the same predictions split per oven (kW)

# One fixed colour per machine, used for BOTH its temperature and its predicted power
def machine_key(col):
    """'gem oven 33     3/9' -> '33', 'gem oven 13' -> '13', 'vac_temp_1' -> 'vacuum'"""
    if col.startswith("vac_temp"):
        return "vacuum"
    if col.startswith("gem oven "):
        return col.replace("gem oven ", "").split()[0]
    return col
MACHINE_COLOR = {}   # filled after the sidebar, from the machines actually shown (so they all get different colours)
OTHER_COLOR = {"site_equipment_kw": "#ced4da", "grid_supply_kw": "#868e96", "solar_pv_kw": "#c5f6fa",
               "batt_discharge_kw": "#66d9e8", "hemo_kw_avg": "#e9ecef", "hemo_kw_max": "#adb5bd"}   # greys: not machines

# -----------------------------------------------------------------------------
# Sidebar: Controls & Date Filters
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Sidebar: jump to a weird moment (the model's biggest errors)
# -----------------------------------------------------------------------------
moment = None
if df_resid_15m is not None:
    st.sidebar.header("🔍 Investigate a moment")
    investigate = st.sidebar.checkbox("Jump to a big model error", value=False)
    if investigate:
        kind = st.sidebar.radio("Which errors?", ["Under-predicted (actual > model)", "Over-predicted (model > actual)"])
        only_night = st.sidebar.checkbox("Only 16:00–07:30 (advisor window)", value=True)
        r = df_resid_15m.copy()
        if only_night and "night" in r.columns:
            r = r[r["night"].astype(str).str.lower() == "true"]
        r = r.sort_values("residual_kw", ascending=kind.startswith("Over")).head(30)
        labels = [f"{t:%a %d %b %H:%M}  |  {v:+.0f} kW" for t, v in zip(r.index, r["residual_kw"])]
        pick = st.sidebar.selectbox("Moment (biggest first):", range(len(r)), format_func=lambda i: labels[i])
        moment = r.index[pick]
        hours = st.sidebar.slider("Hours shown on each side", 1, 12, 4)
        st.sidebar.caption(f"Quarter {moment:%H:%M}–{moment + pd.Timedelta(minutes=15):%H:%M}: "
                           f"actual {r['actual_kw'].iloc[pick]:.0f} kW, model {r['predicted_kw'].iloc[pick]:.0f} kW")
    st.sidebar.markdown("---")

st.sidebar.header("⏱️ Date Range")

available_dfs = [df for df in [df_oven_1m, df_vac_1m, df_plasma_1m, df_hemo_15m, df_site_15m, df_recon_15m] if df is not None]
if not available_dfs:
    st.error("No clean data files found in `clean_data/`. Please run your cleaning scripts first!")
    st.stop()

min_date = min(df.index.min() for df in available_dfs).date()
max_date = max(df.index.max() for df in available_dfs).date()

default_start = min(min_date + pd.Timedelta(days=60), max_date - pd.Timedelta(days=3))
default_end = default_start + pd.Timedelta(days=3)

start_date = st.sidebar.date_input("Start Date", value=default_start, min_value=min_date, max_value=max_date)
end_date = st.sidebar.date_input("End Date", value=default_end, min_value=min_date, max_value=max_date)

if start_date > end_date:
    st.sidebar.error("Error: End Date must fall after Start Date.")
    st.stop()

start_ts = pd.Timestamp(start_date)
end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

if moment is not None:                       # investigating: the moment decides the time window
    start_ts = moment - pd.Timedelta(hours=hours)
    end_ts = moment + pd.Timedelta(hours=hours)
    start_date, end_date = start_ts.date(), end_ts.date()
    st.sidebar.caption("Date inputs are ignored while investigating a moment.")

def hot_in_window(df, cols, lo=-10, hi=1150):
    """columns that are above 100 °C at some point in the shown period (impossible values ignored)"""
    if df is None:
        return []
    w = df.loc[(df.index >= start_ts) & (df.index <= end_ts), cols]
    w = w.where((w > lo) & (w < hi))
    return [c for c in cols if (w[c] > 100).any()]

st.sidebar.markdown("---")
st.sidebar.header("📁 Channels")

# 1. 1-Minute Raw Streams
show_oven_1m = st.sidebar.checkbox("Ovens (1-min)", value=True)
selected_ovens = []
if show_oven_1m and df_oven_1m is not None:
    oven_cols = [c for c in df_oven_1m.columns if c.startswith("gem oven")]
    default_ovens = oven_cols[:2] if len(oven_cols) >= 2 else oven_cols
    only_hot = st.sidebar.checkbox("Only ovens hot (>100 °C) in the shown period", value=moment is not None)
    if only_hot:
        oven_cols = hot_in_window(df_oven_1m, oven_cols)
        default_ovens = oven_cols
        st.sidebar.caption(f"{len(oven_cols)} oven sensor(s) hot in this period")
    selected_ovens = st.sidebar.multiselect("Select Ovens:", oven_cols, default=default_ovens)

vac_hot = moment is not None and len(hot_in_window(df_vac_1m, ["vac_temp_1"], hi=1350)) > 0
show_vac_1m = st.sidebar.checkbox("Vacuums (1-min)", value=vac_hot)
selected_vacs = []
if show_vac_1m and df_vac_1m is not None:
    selected_vacs = st.sidebar.multiselect("Select Vacuums:", df_vac_1m.columns.tolist(), default=df_vac_1m.columns.tolist()[:1])

# Plasma furnace (only logged during batches; see plasma_cleaning.ipynb)
plasma_hot = (moment is not None and df_plasma_1m is not None and "temp_wall" in df_plasma_1m.columns
              and len(hot_in_window(df_plasma_1m, ["temp_wall"])) > 0)
show_plasma = st.sidebar.checkbox("Plasma furnace (1-min)", value=plasma_hot)
selected_plasma_temps = []
show_plasma_kw = False
shade_plasma_unknown = False
if show_plasma and df_plasma_1m is not None:
    plasma_temp_cols = [c for c in ["temp_wall", "heating z1 V1", "heating z2 V1", "heating z3 V1",
                                    "charge 1 V1", "charge 2 V1", "charge 3 V1", "setvalue charge"]
                        if c in df_plasma_1m.columns]
    selected_plasma_temps = st.sidebar.multiselect("Plasma temperatures:", plasma_temp_cols,
                                                   default=[c for c in ["temp_wall", "charge 1 V1"] if c in plasma_temp_cols])
    show_plasma_kw = st.sidebar.checkbox("Plasma power V×I_avg (kW, bottom)", value=True)
    shade_plasma_unknown = st.sidebar.checkbox("Shade plasma 'unknown' periods (grey)", value=True)
elif show_plasma:
    st.sidebar.warning("clean_data/plasma_master_1min.csv not found - run plasma_cleaning.ipynb first.")

# 2. 15-Minute Reconciled Streams
show_model = df_resid_15m is not None and st.sidebar.checkbox("Model: predicted vs actual (kW)", value=moment is not None)
show_parts = df_parts_15m is not None and st.sidebar.checkbox("Predicted power per oven (kW), own panel", value=moment is not None)
parts_bg = show_parts and st.sidebar.checkbox("…also show background (base + daytime hours)", value=False)
show_resid = df_resid_15m is not None and st.sidebar.checkbox("Residuals: actual − model (kW), own panel", value=moment is not None)
show_power = st.sidebar.checkbox("Power Flows (kW)", value=True)
selected_power_cols = []
if show_power and df_site_15m is not None:
    p_cols = [c for c in ["site_equipment_kw", "grid_supply_kw", "solar_pv_kw", "batt_discharge_kw"] if c in df_site_15m.columns]
    selected_power_cols = st.sidebar.multiselect("Site Power:", p_cols, default=["site_equipment_kw", "grid_supply_kw"])

show_hemo = st.sidebar.checkbox("HEMO Meter (kW)", value=True)
selected_hemo_cols = []
if show_hemo and df_hemo_15m is not None:
    selected_hemo_cols = st.sidebar.multiselect("HEMO:", df_hemo_15m.columns.tolist(), default=["hemo_kw_avg"])

show_recon_features = st.sidebar.checkbox("Oven Features (ΔT+ / Q_loss)", value=True)
selected_recon_cols = []
if show_recon_features and df_recon_15m is not None:
    r_cols = [c for c in df_recon_15m.columns if "deltaT_pos" in c or "heat_loss" in c]
    default_r = [c for c in r_cols if "deltaT_pos" in c][:2]
    selected_recon_cols = st.sidebar.multiselect("Features (Right Axis):", r_cols, default=default_r)

# -----------------------------------------------------------------------------
# Data Slicing
# -----------------------------------------------------------------------------
def slice_df(df):
    if df is None:
        return None
    return df.loc[(df.index >= start_ts) & (df.index <= end_ts)]

s_oven_1m = slice_df(df_oven_1m)
s_vac_1m = slice_df(df_vac_1m)
s_plasma_1m = slice_df(df_plasma_1m)
s_site_15m = slice_df(df_site_15m)
s_hemo_15m = slice_df(df_hemo_15m)
s_recon_15m = slice_df(df_recon_15m)

# -----------------------------------------------------------------------------
# Plotly Synchronized Visualization
# -----------------------------------------------------------------------------
# colours: every machine shown gets its own colour, the same in every panel
def feature_key(col):                       # 'oven_21_deltaT_pos' -> '21', 'vac_furnace_heat_loss' -> 'vacuum'
    return "vacuum" if col.startswith("vac_") else col.split("_")[1]
_view = []
if show_oven_1m:
    _view += [machine_key(c) for c in selected_ovens]
if show_vac_1m and selected_vacs:
    _view.append("vacuum")
if show_plasma:
    _view.append("plasma")
_view += [feature_key(c) for c in selected_recon_cols]
MACHINE_COLOR = {k: COLORWAY[i % len(COLORWAY)] for i, k in enumerate(dict.fromkeys(_view))}

panels = ["temp", "power"] + (["parts"] if show_parts else []) + (["resid"] if show_resid else [])
ROW = {name: i + 1 for i, name in enumerate(panels)}
n_rows = len(panels)
_titles = {"temp": f"<b>1-Minute Temperatures</b> ({start_date} to {end_date})",
           "power": "<b>15-Minute Power & Engineered Features</b>",
           "parts": "<b>Predicted power per oven</b> (same colour as its temperature above)",
           "resid": "<b>Model residual: actual − prediction</b> (above 0 = model too LOW, the risky side)"}
_heights = {"temp": 0.34, "power": 0.30, "parts": 0.20, "resid": 0.16}
fig = make_subplots(
    rows=n_rows, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06 if n_rows > 2 else 0.08,
    specs=[[{"secondary_y": p == "power"}] for p in panels],
    subplot_titles=[_titles[p] for p in panels],
    row_heights=[_heights[p] for p in panels],
)

# === TOP SUBPLOT: 1-MINUTE RAW TEMPERATURES ===
if show_oven_1m and s_oven_1m is not None and selected_ovens:
    for col in selected_ovens:
        fig.add_trace(
            go.Scatter(x=s_oven_1m.index, y=s_oven_1m[col], mode="lines", name=f"{col}",
                       line=dict(color=MACHINE_COLOR.get(machine_key(col))), legendgroup=machine_key(col)),
            row=1, col=1
        )

if show_vac_1m and s_vac_1m is not None and selected_vacs:
    for col in selected_vacs:
        fig.add_trace(
            go.Scatter(x=s_vac_1m.index, y=s_vac_1m[col], mode="lines", name=f"{col}",
                       line=dict(dash="dot", color=MACHINE_COLOR["vacuum"]), legendgroup="vacuum"),
            row=1, col=1
        )

if show_plasma and s_plasma_1m is not None and selected_plasma_temps:
    for col in selected_plasma_temps:
        fig.add_trace(
            go.Scatter(x=s_plasma_1m.index, y=s_plasma_1m[col], mode="lines",
                       line=dict(dash="dashdot", color=MACHINE_COLOR.get("plasma")), legendgroup="plasma",
                       name=f"plasma: {col}"),
            row=1, col=1
        )

# === BOTTOM SUBPLOT: 15-MINUTE POWER & RECONCILIATION ===
# 574 kW contract reference line
fig.add_hline(
    y=574.0, line_dash="dash", line_color=LINE_574,
    annotation_text="574 kW Cap", annotation_position="top right",
    row=2, col=1, secondary_y=False
)

# Power channels (Left Y-Axis: kW)
if show_power and s_site_15m is not None and selected_power_cols:
    for col in selected_power_cols:
        fig.add_trace(
            go.Scatter(x=s_site_15m.index, y=s_site_15m[col], mode="lines+markers", marker=dict(size=3), name=f"{col}",
                       line=dict(color=OTHER_COLOR.get(col))),
            row=2, col=1, secondary_y=False
        )

if show_hemo and s_hemo_15m is not None and selected_hemo_cols:
    for col in selected_hemo_cols:
        fig.add_trace(
            go.Scatter(x=s_hemo_15m.index, y=s_hemo_15m[col], mode="lines", name=f"{col}",
                       line=dict(color=OTHER_COLOR.get(col), dash="dashdot")),
            row=2, col=1, secondary_y=False
        )

# Plasma power (1-min, V x I_avg) - only the plasma generator's output, not the wall heaters
if show_plasma_kw and s_plasma_1m is not None and "plasma_kw" in s_plasma_1m.columns:
    fig.add_trace(
        go.Scatter(x=s_plasma_1m.index, y=s_plasma_1m["plasma_kw"], mode="lines",
                   line=dict(dash="dashdot", color=MACHINE_COLOR.get("plasma")), legendgroup="plasma",
                   name="plasma kW (V×I_avg)"),
        row=2, col=1, secondary_y=False
    )

# Model prediction vs actual (out-of-sample, site − HEMO)
if show_model:
    s_res = df_resid_15m.loc[(df_resid_15m.index >= start_ts) & (df_resid_15m.index <= end_ts)]
    fig.add_trace(go.Scatter(x=s_res.index, y=s_res["actual_kw"], mode="lines", line=dict(shape="hv", width=2.2, color=INK),
                             name="actual (site − HEMO)"), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=s_res.index, y=s_res["predicted_kw"], mode="lines", line=dict(shape="hv", width=2.2, dash="dash", color=MODEL_COLOR),
                             name="model prediction"), row=2, col=1, secondary_y=False)

# Predicted power per oven: one line per machine shown in the temperature panel, same colour
if show_parts:
    s_p = df_parts_15m.loc[(df_parts_15m.index >= start_ts) & (df_parts_15m.index <= end_ts)]
    keys = []
    if show_oven_1m:
        keys += [machine_key(c) for c in selected_ovens]
    if show_vac_1m and selected_vacs:
        keys.append("vacuum")
    for k in dict.fromkeys(keys):                      # unique, keeps order
        if k in s_p.columns:
            fig.add_trace(go.Scatter(x=s_p.index, y=s_p[k], mode="lines",
                                     line=dict(shape="hv", width=2, color=MACHINE_COLOR.get(k)),
                                     name=f"{'vacuum' if k == 'vacuum' else 'oven ' + k} predicted kW", legendgroup=k),
                          row=ROW["parts"], col=1)
    if parts_bg and "background" in s_p.columns:
        fig.add_trace(go.Scatter(x=s_p.index, y=s_p["background"], mode="lines",
                                 line=dict(shape="hv", width=2, color="#adb5bd", dash="dot"),
                                 name="background predicted kW"), row=ROW["parts"], col=1)
    fig.update_yaxes(title_text="kW", row=ROW["parts"], col=1)

# Residual panel: bars per quarter, orange = model too low, blue = model too high
if show_resid:
    s_r = df_resid_15m.loc[(df_resid_15m.index >= start_ts) & (df_resid_15m.index <= end_ts), "residual_kw"]
    fig.add_trace(go.Bar(x=s_r.index + pd.Timedelta(minutes=7.5), y=s_r.values, width=15 * 60 * 1000 * 0.9,
                         marker_color=["#ff9f43" if v > 0 else "#5fa8ff" for v in s_r.values],
                         name="residual (actual − model)", showlegend=True), row=ROW["resid"], col=1)
    fig.add_hline(y=0, line_color=INK, line_width=1, row=ROW["resid"], col=1)
    night_r = df_resid_15m["residual_kw"][df_resid_15m["night"].astype(str).str.lower() == "true"] \
        if "night" in df_resid_15m.columns else df_resid_15m["residual_kw"]
    for q, dash in [(0.95, "dot"), (0.99, "dash")]:
        v = night_r.quantile(q)
        fig.add_hline(y=v, line_dash=dash, line_color=LINE_574, line_width=1, row=ROW["resid"], col=1,
                      annotation_text=f"night P{int(q*100)} = {v:.0f} kW", annotation_position="top left",
                      annotation_font_color=INK)

# Engineered thermal features (Right Y-Axis: °C or °C·h)
if show_recon_features and s_recon_15m is not None and selected_recon_cols:
    for col in selected_recon_cols:
        fig.add_trace(
            go.Scatter(
                x=s_recon_15m.index, y=s_recon_15m[col],
                mode="lines", line=dict(dash="dash", color=MACHINE_COLOR.get(feature_key(col))), legendgroup=feature_key(col),
                name=f"{col}"
            ),
            row=2, col=1, secondary_y=True
        )

# Clean, responsive layout
fig.update_layout(
    colorway=COLORWAY,
    template="plotly_dark" if DARK else "plotly_white",
    paper_bgcolor="#0e1117" if DARK else "#ffffff",     # same as Streamlit's dark background
    plot_bgcolor="#0e1117" if DARK else "#ffffff",
    font=dict(color=INK),
    height={2: 800, 3: 1000, 4: 1200}[n_rows],
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    margin=dict(l=40, r=40, t=60, b=40)
)
fig.update_yaxes(title_text="Temp (°C)", row=1, col=1)
fig.update_yaxes(title_text="Power (kW)", row=2, col=1, secondary_y=False)
fig.update_yaxes(title_text="ΔT+ / Q_loss", row=2, col=1, secondary_y=True)
fig.update_xaxes(title_text="Timestamp", row=n_rows, col=1)
if show_resid:
    fig.update_yaxes(title_text="kW", row=ROW["resid"], col=1)

# Anomaly shading from detect_anomalies.py (red = exclude, orange = review)
events_path = os.path.join(DATA_DIR, "anomaly_events.csv")
show_anom = st.sidebar.checkbox("Shade anomalies (detect_anomalies.py)", value=False)
if show_anom and os.path.exists(events_path):
    ev = pd.read_csv(events_path, parse_dates=["start", "end"])
    levels = st.sidebar.multiselect("Anomaly levels:", ["exclude", "review", "info"], default=["exclude"])
    ev = ev[ev.severity.isin(levels) & (ev.reason != "no_data")
            & (ev.end >= start_ts) & (ev.start <= end_ts)]
    colors = {"exclude": "#ff6b6b", "review": "#ffa94d", "info": "#74c0fc"}   # bright enough for a dark background
    for _, e in ev.iterrows():
        fig.add_vrect(x0=e.start, x1=e.end, fillcolor=colors[e.severity], opacity=0.2 if DARK else 0.12,
                      line_width=0, row="all", col=1)
    if len(ev):
        st.sidebar.caption(f"{len(ev)} anomaly period(s) in range")
        with st.expander(f"Anomalies in selected range ({len(ev)})"):
            st.dataframe(ev[["severity", "source", "item", "reason", "start", "end",
                             "duration_min", "value_min", "value_max"]], use_container_width=True)

# Plasma status shading: 'unknown' = batches missing from the logs (e.g. #163/#164).
# Time outside the plasma table (before the first / after the last batch file) is unknown too.
if show_plasma and shade_plasma_unknown and df_plasma_1m is not None and "status" in df_plasma_1m.columns:
    unknown = (s_plasma_1m["status"] == "unknown") if s_plasma_1m is not None else pd.Series(dtype=bool)
    run_start = unknown & ~unknown.shift(1, fill_value=False)
    run_end = unknown & ~unknown.shift(-1, fill_value=False)
    for t0, t1 in zip(unknown.index[run_start.to_numpy()], unknown.index[run_end.to_numpy()]):
        fig.add_vrect(x0=t0, x1=t1 + pd.Timedelta(minutes=1), fillcolor="#adb5bd", opacity=0.22 if DARK else 0.15,
                      line_width=0, row="all", col=1)
    covered_from, covered_to = df_plasma_1m.index.min(), df_plasma_1m.index.max()
    if start_ts < covered_from or end_ts > covered_to:
        st.sidebar.caption(f"Plasma table covers {covered_from:%d %b %H:%M} - {covered_to:%d %b %H:%M}; "
                           "outside that the plasma state is unknown.")

if moment is not None:     # highlight the selected quarter
    fig.add_vrect(x0=moment, x1=moment + pd.Timedelta(minutes=15), fillcolor="gold", opacity=0.35,
                  line_width=0, row="all", col=1)

st.plotly_chart(fig, use_container_width=True, theme=None)   # theme=None: keep OUR colours (Streamlit's chart theme can override them)

# What was hot in the selected quarter, and was it rising or falling?
if moment is not None:
    q0, q1 = moment, moment + pd.Timedelta(minutes=14)
    rows = []
    def add_rows(df, cols, name_fn, hi=1150):
        if df is None:
            return
        w = df.loc[q0 - pd.Timedelta(minutes=60):q1, cols]
        w = w.where((w > -10) & (w < hi))
        for c in cols:
            q = w[c].loc[q0:q1]
            if q.max() > 100:
                rows.append({"machine": name_fn(c), "temp at start (°C)": round(q.iloc[0]), "temp at end (°C)": round(q.iloc[-1]),
                             "change in quarter (°C)": round(q.iloc[-1] - q.iloc[0], 1),
                             "change over last hour (°C)": round(q.iloc[-1] - w[c].iloc[0], 1)})
    if df_oven_1m is not None:
        add_rows(df_oven_1m, [c for c in df_oven_1m.columns if c.startswith("gem oven")], lambda c: c.replace("gem oven ", "oven "))
    add_rows(df_vac_1m, ["vac_temp_1"], lambda c: "vacuum (TC1)", hi=1350)
    if df_plasma_1m is not None and "temp_wall" in df_plasma_1m.columns:
        add_rows(df_plasma_1m, ["temp_wall"], lambda c: "plasma (wall)")
    st.subheader(f"🔍 Hot machines in {q0:%a %d %b %H:%M}–{q1 + pd.Timedelta(minutes=1):%H:%M}")
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("change in quarter (°C)", ascending=False), use_container_width=True)
    else:
        st.write("No logged machine above 100 °C in this quarter — the extra load must come from something without a temperature log.")
    if df_plasma_1m is not None and "status" in df_plasma_1m.columns:
        ps = df_plasma_1m["status"].loc[q0 - pd.Timedelta(hours=3):q1 + pd.Timedelta(hours=1)]
        st.caption("Plasma furnace status around this time (±2 h clock uncertainty): "
                   + (", ".join(sorted(set(ps.dropna()))) if len(ps) else "not in the plasma file (unknown)"))

# -----------------------------------------------------------------------------
# Diagnostic Metric Cards
# -----------------------------------------------------------------------------
st.subheader("📊 Key Metrics for Selected Range")
col1, col2, col3, col4 = st.columns(4)

if s_site_15m is not None and "grid_supply_kw" in s_site_15m.columns:
    peak_grid = s_site_15m["grid_supply_kw"].max()
    mean_grid = s_site_15m["grid_supply_kw"].mean()
    col1.metric("Grid Peak (PAP)", f"{peak_grid:.1f} kW", delta=f"{peak_grid - 574:.1f} kW vs Cap" if peak_grid > 574 else "Under Cap")
    col2.metric("Grid Mean Load", f"{mean_grid:.1f} kW")

if s_site_15m is not None and "site_equipment_kw" in s_site_15m.columns:
    peak_equip = s_site_15m["site_equipment_kw"].max()
    col3.metric("Equipment Peak", f"{peak_equip:.1f} kW")

if s_hemo_15m is not None and "hemo_kw_avg" in s_hemo_15m.columns:
    mean_hemo = s_hemo_15m["hemo_kw_avg"].mean()
    col4.metric("HEMO Mean", f"{mean_hemo:.1f} kW")
