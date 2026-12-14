"""Draw the anomaly-detection figures for the Notion documentation into docs_notion/images/.
Run from the 'Chromin Data' folder:  python docs_notion/scripts/make_figures.py
Inputs: docs_notion/data/ex_*.json (from the two extract_*_examples.py scripts),
        Censo/Peak_20-10-2025_25-10-2025.csv
"""
import json, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

IMG = "docs_notion/images"
GREY, DARK, BLUE, REF = "#B9B9AF", "#6E6E66", "#2F6FD6", "#8A8A8A"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#E8E8E8",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
                     "xtick.major.pad": 7, "ytick.major.pad": 6})
T = json.load(open("docs_notion/data/ex_temp.json"))
M = json.load(open("docs_notion/data/ex_meter.json"))
nan = lambda vals: np.array([np.nan if v is None else v for v in vals], float)

import matplotlib.text as mtext
def check_overlaps(fig, name):
    """Print pairs of text labels that overlap (a quick layout check, since nobody looks at every PNG)."""
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    items = [(t, t.get_window_extent(rend)) for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (a, ba), (b, bb) = items[i], items[j]
            if ba.overlaps(bb) and ba.width * bb.width > 0:
                print(f"  [{name}] overlap: {a.get_text()[:40]!r} / {b.get_text()[:40]!r}")
def finish(fig, ax, name, title, sub):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=22)
    ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=9, color="#555555")
    check_overlaps(fig, name); fig.savefig(f"{IMG}/{name}.png", bbox_inches="tight"); plt.close(fig)

def linechart(name, title, sub, t, series, flags=None, mode="dot", limits=(), unit="°C",
              ylim=None, every=5, flag_label="flagged"):
    fig, ax = plt.subplots(figsize=(10, 4)); x = np.arange(len(t))
    styles = [dict(color=GREY, lw=1.9), dict(color=DARK, lw=1.3, ls="--"), dict(color=DARK, lw=1.2, ls=":")]
    if flags is not None and mode == "band":
        first = True
        for i, f in enumerate(flags):
            if f:
                ax.axvspan(i - .5, i + .5, color=BLUE, alpha=.15, lw=0, label=flag_label if first else None); first = False
    for k, (vals, lab) in enumerate(series):
        ax.plot(x, nan(vals), label=lab, **styles[k])
    if flags is not None and mode == "dot":
        a = nan(series[0][0]); idx = [i for i, f in enumerate(flags) if f]
        ax.scatter(idx, a[idx], color=BLUE, s=24, zorder=5, label=flag_label)
    for y, lab in limits:
        ax.axhline(y, color=REF, ls=(0, (4, 3)), lw=1)
        ax.annotate(lab, (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=9, color="#555555")
    ax.set_xticks(x[::every]); ax.set_xticklabels(t[::every]); ax.set_xlim(-.5, len(t) - .5)
    if ylim: ax.set_ylim(*ylim)
    ax.set_ylabel(unit)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.1), ncol=4, frameon=False, fontsize=9)
    finish(fig, ax, name, title, sub)

col = lambda rows, k: [r[k] for r in rows]

# ---------------- A. anomaly detection ----------------
r = T["range"]; linechart("A01_impossible_value", "Oven 7 read down to −204 °C: every reading below −10 °C is flagged",
    "Oven 7, 5 Aug 2026, 18:15–19:15, one reading per minute", col(r,0), [(col(r,1), "gem oven 7")],
    flags=col(r,2), limits=[(-10, "−10 °C")], every=10)
r = T["jitter"]; linechart("A02_jitter", "Swings of >50 °C up AND down within minutes: 18:55–19:07 is flagged",
    "Oven 7, 2 Aug 2026, 18:35–19:25, one reading per minute", col(r,0), [(col(r,1), "gem oven 7")],
    flags=col(r,2), mode="band", every=10)
r = T["spike"]; linechart("A03_spike", "One reading of 210 °C on a cold oven: 193 °C off its 5-minute median, flagged",
    "Oven 34 (middle sensor), 17 Sep 2026, 10:55–11:25", col(r,0), [(col(r,1), "oven 34, middle sensor"), (col(r,2), "5-minute median")],
    flags=col(r,3))
r = T["step"]; linechart("A04_fast_fall_not_flagged", "A real fall from 1,051 to 398 °C: the median follows it, nothing is flagged",
    "Oven 7, 7 Aug 2026, 14:02–14:47", col(r,0), [(col(r,1), "gem oven 7"), (col(r,2), "5-minute median")], flags=col(r,3))
r = T["stuck"]; linechart("A05_stuck", "The vacuum sensor jumped from 32 °C to exactly 1,400.0 °C and stayed there for 6 hours",
    "Vacuum furnace TC1, 17 Aug 2026, 05:00–17:00, 10-minute averages", col(r,0), [(col(r,1), "TC1")],
    flags=col(r,2), mode="band", every=6, ylim=(0, 1500))
r = T["missing"]; fl = [1 if "09:00" <= t < "09:30" else 0 for t in col(r,0)]
linechart("A06_missing_minutes", "Seven minutes without readings: both quarter-hours they touch are excluded",
    "Vacuum furnace TC1, 31 Aug 2026, 08:55–09:40; no data 09:13–09:19", col(r,0), [(col(r,1), "TC1")],
    flags=fl, mode="band", flag_label="excluded quarter-hours", ylim=(28, 34))
r = T["mismatch"]; linechart("A07_channels_disagree", "Oven 7's two channels >20 °C apart for 3+ minutes in a row: flagged",
    "Oven 7, 1 Aug 2026, 01:30–02:10 (during the thermocouple fault)", col(r,0),
    [(col(r,1), "gem oven 7 (averaged)"), (col(r,2), "OVEN 7 (instant)")], flags=col(r,3), mode="band", ylim=(0, 500))
r = T["ctrlmax"]; linechart("A08_above_controller_max", "Oven 10 held 47–50 °C above its controller's Max setting: review only",
    "Oven 10, 24 Aug 2026, 10:00–15:30, 10-minute averages", col(r,0), [(col(r,1), "gem oven 10"), (col(r,2), "controller Max setting")],
    flags=col(r,3), mode="band", flag_label="marked for review", every=6)
r = T["alarm"]; linechart("A09_controller_alarm", "Oven 29's alarm was on for 4 minutes while it heated smoothly: review only",
    "Oven 29, 11 Sep 2026, 14:40–15:40", col(r,0), [(col(r,1), "gem oven 29")], flags=col(r,2), mode="band",
    flag_label="alarm on", every=10, ylim=(650, 780))
r = T["tcmis"]; linechart("A10_vacuum_tc_disagree", "During heat-up TC1 ran up to 180 °C ahead of TC2: real physics, review only",
    "Vacuum furnace, 14 Jul 2026, 3-minute averages", col(r,0), [(col(r,1), "TC1 (near the heaters)"), (col(r,2), "TC2 (in the load)")],
    flags=col(r,3), mode="band", flag_label="marked for review")
zt = [f"10:{m:02d}" for m in range(30)]
za = [950.2,950.6,949.9,950.3,950.1,950.4,950.0,950.2,949.8,950.1,905,822,771,765,762,760,761,764,768,775,850,928,946,949.5,950,950.3,950.1,950.4,949.9,950.2]
zb = [951.9 + (i % 3) * 0.1 for i in range(30)]
linechart("A11_zone_illustration", "Illustration: one zone 180 °C below the other for 8 minutes → marked for review",
    "Made-up numbers; this never happened in Jul–Sep 2026", zt, [(za, "zone A"), (zb, "zone B")],
    flags=[1 if 12 <= i <= 19 else 0 for i in range(30)], mode="band", flag_label="marked for review", ylim=(600, 1000))
r = [x for x in M["neg"] if x[0] >= "15:00"]
linechart("A12_negative_site_use", "With the original battery labels, site use fell to −38.6 kW: impossible, flagged",
    "Calculated site use, 25 Aug 2026, 15:00–20:00, per quarter-hour", col(r,0),
    [(col(r,1), "original labels"), (col(r,2), "labels corrected")], flags=[1 if v < -0.5 else 0 for v in col(r,1)],
    limits=[(0, "0 kW")], unit="kW", every=4)
r = M["hemosite"]; linechart("A13_hemo_above_site", "HEMO's meter showed more than the whole site used: 16:15–17:00 is excluded",
    "8 Sep 2026, 13:00–19:00, per quarter-hour", col(r,0), [(col(r,2), "whole site"), (col(r,1), "HEMO meter")],
    flags=[1 if h is not None and s is not None and h > s + 1 else 0 for _, h, s in r], mode="band", unit="kW", every=4)
r = M["chdis"]; linechart("A14_battery_both_ways", "Charging and discharging both above 20 kW in one quarter: review only",
    "Battery, 20 Aug 2026, 11:00–16:00, per quarter-hour", col(r,0), [(col(r,1), "charging"), (col(r,2), "discharging")],
    flags=[1 if a > 20 and b > 20 else 0 for _, a, b in r], mode="band", flag_label="marked for review",
    limits=[(20, "20 kW")], unit="kW", every=4)
r = M["sspike"]; linechart("A15_load_step", "Load jumped 79 kW at 08:45 and fell 89 kW at 09:30: review only",
    "Site use, 15 Jul 2026, 05:00–12:00, per quarter-hour", col(r,0), [(col(r,1), "site use")], flags=col(r,2),
    flag_label="marked for review", unit="kW", every=4)
# A16 Mondays (bars)
mon = M["mondays"]; v = np.array(col(mon,1)); med = np.median(v); fl = [1 if (x - med) / (1.4826 * np.median(np.abs(v - med))) > 3.5 else 0 for x in v]
fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(range(len(v)), v, color=[BLUE if f else GREY for f in fl], width=.6)
ax.axhline(med, color=REF, ls=(0, (4, 3)), lw=1); ax.annotate(f"median {med:.0f} kW", (1.01, med), xycoords=("axes fraction","data"), va="center", fontsize=9, color="#555")
for i, (x, f) in enumerate(zip(v, fl)):
    if f: ax.text(i, x + 4, f"{x:.0f}", ha="center", fontweight="bold")
ax.set_xticks(range(len(v))); ax.set_xticklabels(col(mon,0), fontsize=9); ax.set_ylabel("kW"); ax.grid(axis="x", visible=False)
finish(fig, ax, "A16_unusual_mondays", "Two Mondays averaged about 216 kW against a typical 123 kW: marked for review", "Average site use per Monday, Jul–Sep 2026")
# A17 cap exceedance (bars)
pk = pd.read_csv("Censo/Peak_20-10-2025_25-10-2025.csv", encoding="utf-8-sig"); pk = pk[pk.iloc[:,0] != "Piek"]
days, vals = [d.replace(" okt. 2025", " Oct") for d in pk.iloc[:,0]], pk.iloc[:,1].astype(float).values
fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(range(len(vals)), vals, color=[BLUE if x > 574 else GREY for x in vals], width=.55)
ax.axhline(574, color=REF, ls=(0, (4, 3)), lw=1); ax.annotate("contract 574 kW", (1.01, 574), xycoords=("axes fraction","data"), va="center", fontsize=9, color="#555")
for i, x in enumerate(vals): ax.text(i, x + 8, f"{x:.0f}", ha="center", fontweight="bold" if x > 574 else "normal")
ax.set_xticks(range(len(vals))); ax.set_xticklabels(days); ax.set_ylabel("kW"); ax.set_ylim(0, 660); ax.grid(axis="x", visible=False)
finish(fig, ax, "A17_cap_exceedance", "One quarter-hour reached 580 kW on 24 Oct 2025, above the 574 kW contract",
       "Highest quarter-hour of grid import per day, 20–26 Oct 2025 (Censo). Info only, never excluded")
# A18 never-fired illustrations (6 panels)
P = [("Missing quarter", [182,185,188,None,191,195,193,190,188,186,184,183], None, [3], None),
     ("Frozen meter: same value for 2 h", [150,162,171]+[168.4]*9, None, list(range(3,12)), None),
     ("Solar at night (22:00–05:00)", [0,0,0,0,3.2,3.4,3.1,0,0,0,0,0], None, [4,5,6], (0.5, "0.5 kW")),
     ("Export above solar + battery", [10,12,15,18,20,35,38,22,18,15,12,10], [14,16,18,22,24,24,25,26,22,18,15,13], [5,6], None),
     ("Battery faster than its rating", [40,60,80,95,104,118,121,100,80,60,40,20], None, [5,6], (110.25, "110 kW")),
     ("HEMO average above its maximum", [60,62,61,63,64,70,62,61,60,63,62,61], [66,68,67,69,70,65,68,67,66,69,68,67], [5], None)]
fig, axs = plt.subplots(2, 3, figsize=(12, 5.6))
YL = {"Missing quarter": (0, 250), "Frozen meter: same value for 2 h": (0, 250), "Solar at night (22:00–05:00)": (0, 4), "Export above solar + battery": (0, 45), "Battery faster than its rating": (0, 140), "HEMO average above its maximum": (40, 80)}
for ax, (nm, v, w, f, lim) in zip(axs.flat, P):
    a = nan(v); x = np.arange(len(v)); ax.plot(x, a, color=GREY, lw=1.9)
    if w: ax.plot(x, w, color=DARK, lw=1.3, ls="--")
    if lim: ax.axhline(lim[0], color=REF, ls=(0,(4,3)), lw=1); ax.text(11, lim[0], lim[1], ha="right", va="bottom", fontsize=8, color="#555")
    for i in f:
        if np.isnan(a[i]): ax.axvspan(i-.5, i+.5, color=BLUE, alpha=.25, lw=0)
        else: ax.scatter(i, a[i], color=BLUE, s=20, zorder=5)
    ax.set_title(nm, loc="left", fontsize=10, fontweight="bold"); ax.set_xticks([]); ax.tick_params(labelsize=8); ax.set_ylim(*YL[nm]); ax.locator_params(axis="y", nbins=3)
fig.suptitle("Illustrations: what six meter rules that never fired would catch", x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.text(0.01, 0.92, "Made-up numbers, 12 quarter-hours each. Grey = reading, dashed = what it is checked against, blue = flagged", fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=3.5, h_pad=2.5); check_overlaps(fig, "A18_never_fired"); fig.savefig(f"{IMG}/A18_never_fired.png", bbox_inches="tight"); plt.close(fig)
# A19 coverage
cov = [("Site meter", "2026-07-01", "2026-09-30"), ("Vacuum furnace", "2026-07-01", "2026-10-01"),
       ("Oven temperatures", "2026-07-28", "2026-09-29"), ("HEMO meter", "2026-08-27", "2026-10-06")]
fig, ax = plt.subplots(figsize=(10, 3.4)); d0 = pd.Timestamp("2026-07-01")
oa = max(pd.Timestamp(a) for _, a, _ in cov); ob = min(pd.Timestamp(b) for _, _, b in cov)
ax.axvspan((oa-d0).days, (ob-d0).days, color=BLUE, alpha=.12, lw=0); ax.text((oa-d0).days + 1, 3.55, "all four", fontsize=9)
for j, (s, a, b) in enumerate(cov[::-1]):
    a, b = pd.Timestamp(a), pd.Timestamp(b); ax.barh(j, (b-a).days, left=(a-d0).days, height=.45, color=GREY)
    ax.text((a-d0).days + 1, j - .42, f"{a:%-d %b} – {b:%-d %b}", fontsize=8, color="#555", va="top")
ax.set_yticks(range(4)); ax.set_yticklabels([c[0] for c in cov[::-1]]); ax.set_ylim(-.9, 3.9)
ax.set_xticks([0, 31, 62, 92]); ax.set_xticklabels(["1 Jul", "1 Aug", "1 Sep", "1 Oct"]); ax.set_xlim(0, 99); ax.grid(axis="y", visible=False)
finish(fig, ax, "A19_coverage", "All four data sources overlap only from 27 Aug to 29 Sep", "Period with data, per source, 2026")
r = M["unexp"]; linechart("A20_unexplained_load", "Flagged as unexplained, but only because there was no oven data yet",
    "Site use, night of 13–14 Jul 2026; oven temperature logging starts 28 Jul", col(r,0), [(col(r,1), "site use")],
    flags=col(r,2), mode="band", flag_label="marked for review", limits=[(55, "55 kW")], unit="kW", every=8, ylim=(0, 250))
lags = [f"{k/4:+g} h".replace("+0 h", "0 h").replace("-", "−") for k in range(-16, 17)]
linechart("A21_clock_scan", "After the clock fix, the biggest site-load jump sits exactly at HEMO's switch time",
    "Average site-load step at HEMO switch-on/off, shifted −4 to +4 hours", lags,
    [(M["lag_now"], "after the full 1 day 2 h 15 min fix"), (M["lag_old"], "with the 1-day fix only")],
    flags=[1 if k == 0 else 0 for k in range(-16, 17)], flag_label="biggest jump now", unit="kW", every=4)
b = M["batt"]; fig, ax = plt.subplots(figsize=(10, 4)); x = col(b,0)
ax.plot(x, col(b,1), color=GREY, lw=1.9, label="labelled “charging”"); ax.plot(x, col(b,2), color=BLUE, lw=1.9, marker="o", ms=3, label="labelled “discharging”")
ax.plot(x, col(b,3), color=DARK, lw=1.2, ls=":", label="solar"); ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
ax.set_ylabel("kW"); ax.legend(loc="upper left", bbox_to_anchor=(0, -.1), ncol=3, frameon=False, fontsize=9)
finish(fig, ax, "A22_battery_labels", "The column labelled “discharging” peaks with the sun: the labels were swapped", "Hourly averages, Jul–Sep 2026, as labelled in the Fudura export")
