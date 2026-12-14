# 1. Anomaly detection — what we check and how

Part of the Layer 1 documentation (oven power model, Chromin). Script: `detect_anomalies.py`. Data: July–September 2026.

## Why we need it

The regression (page 2) learns from whatever data it is given, including broken sensors. A thermocouple that reads −204 °C, or a meter whose clock is a day off, would teach the model nonsense. So before fitting, every reading is checked against simple rules, and quarter-hours whose data cannot be trusted are left out.

**The idea behind every rule:** would a real oven or a real meter ever do this? If not, the data is wrong.

## Severity levels

| Level | Meaning | What happens in the fit |
| --- | --- | --- |
| exclude | The data is wrong (physically impossible, or a clear sensor fault) | Quarter-hour is left out |
| review | Unusual, but could be real | Kept; marked so a person can look at it |
| info | A real event worth knowing | Never removed (e.g. exceeding 574 kW) |

## Two kinds of problems

- **Row problems** happen at certain moments (a sensor fault, a gap). They are flagged per timestamp.
- **Systematic problems** affect all data at once (swapped labels, a meter clock that is off). They are not flagged row by row: they are reported and fixed in the cleaning scripts, because masking them would remove everything or hide the bug.

## From flags to the regression mask

1. Each rule runs at the data's own resolution: 1 minute for temperatures, 15 minutes for meters.
2. A 1-minute flag marks its whole quarter-hour. Exception: missing minutes only count when more than 1 of the 15 is missing.
3. All flags with the same name are combined; `exclude_any` = any exclude-level flag in that quarter.
4. `exclude_buffered` = `exclude_any` widened by one quarter on each side, because a fault rarely starts exactly on a quarter boundary.
5. `fit_layer1.py` drops every quarter where `exclude_buffered` is True.

```python
# the idea in pandas (simplified; the full version is in detect_anomalies.py)
q_flag = minute_flag.resample("15min").max()                  # any flagged minute -> quarter flagged
q_missing = T.isna().resample("15min").sum() > 1              # more than 1 of 15 minutes missing
exclude_buffered = (exclude_any
                    | exclude_any.shift(1, fill_value=False)
                    | exclude_any.shift(-1, fill_value=False))  # +/- one quarter
```

**Outputs** (in `clean_data/`): `anomaly_flags_15min.csv` (the mask, one column per rule), `anomaly_events.csv` (one row per anomaly episode, for plotting), `anomaly_report.txt` (summary and systematic checks).

**Result (Jul–Sep 2026):** where all four data sources overlap (27 Aug – 29 Sep, about 3,150 quarter-hours), only **0.8%** of quarters are excluded for real data faults. Almost all real faults come from two sensors: oven 7's thermocouple (31 Jul – 7 Aug, repaired around 7 Aug) and the vacuum sensor stuck at 1,400 °C (about 189 hours in August).

The code snippets below show the core idea of each rule in pandas; the full versions are in `detect_anomalies.py`. In every chart: grey = data, blue = what the rule flags, dashed = the rule's limit.

---

## A. Temperature sensor rules (checked every minute)

### A1. Impossible value — exclude

**Rule:** below −10 °C, or above 1,150 °C (vacuum furnace: 1,350 °C).
**Why:** a disconnected thermocouple reads around −269 °C, and no oven here runs above about 1,100 °C. Small negative offsets on a cold oven are normal, hence −10 instead of 0.

```python
impossible = (T < -10) | (T > 1150)
```

![Impossible value](images/A01_impossible_value.png)

During its thermocouple fault, oven 7 jumped between about +200 and −204 °C from minute to minute. Every reading below −10 °C is flagged.

### A2. Jitter — exclude

**Rule:** within a 15-minute window, at least two 1-minute rises **and** two 1-minute falls of more than 50 °C.
**Why:** an oven full of steel and powder cannot heat up and cool down that fast. A loose wire can.

```python
d = T.diff()
ups   = (d >  50).rolling(15, center=True, min_periods=1).sum()
downs = (d < -50).rolling(15, center=True, min_periods=1).sum()
jitter = (ups >= 2) & (downs >= 2)
```

![Jitter](images/A02_jitter.png)

Only 18:55–19:07 has big enough swings in both directions (e.g. 252.6 → 386.7 °C in one minute).

### A3. Spike — exclude

**Rule:** a reading more than 100 °C away from the median of the 5 minutes around it.
**Why:** a one-off blip. The median (middle value) ignores a single odd reading.

```python
median5 = T.rolling(5, center=True, min_periods=1).median()
spike = (T - median5).abs() > 100
```

![Spike](images/A03_spike.png)

Oven 34's middle sensor sat at 17.6 °C, read 210.3 °C for one minute, and was back the next minute.

**Not a spike: a fast but real change.** When the temperature keeps moving minute after minute, the median moves with it, so nothing is flagged:

![Fast fall not flagged](images/A04_fast_fall_not_flagged.png)

### A4. Stuck — exclude

**Rule:** exactly the same value for 30 minutes or more, while above 100 °C.
**Why:** a working sensor always wiggles a little. A flat line means a frozen logger or a sensor at its maximum.

```python
same = T.diff().eq(0)
run_id = (~same).cumsum()
run_len = same.groupby(run_id).transform("sum") + 1
stuck = (run_len >= 30) & (T > 100)
```

![Stuck](images/A05_stuck.png)

The vacuum furnace's TC1 jumped from 32 °C to exactly 1,400.0 °C and stayed there for 6 hours, then a normal heat-up started.

### A5. Missing minutes — exclude

**Rule:** a quarter-hour is excluded if more than 1 of its 15 minutes has no reading.

![Missing minutes](images/A06_missing_minutes.png)

No readings 09:13–09:19: the quarter 09:00–09:15 misses 2 minutes and 09:15–09:30 misses 5, so both are excluded.

### A6. Two channels disagree — exclude

**Rule:** the oven's instant reading (`OVEN 7`) and its averaged reading (`gem oven 7`) more than 20 °C apart for 3 minutes or more in a row.
**Why:** both come from the same oven and normally agree within a few degrees.

```python
gap = (inst - avg).abs() > 20
run_len = gap.groupby((gap != gap.shift()).cumsum()).transform("size")
mismatch = gap & (run_len >= 3)
```

![Channels disagree](images/A07_channels_disagree.png)

### A7. Above the controller's maximum — review

**Rule:** temperature more than 30 °C above the controller's "Max" setting.
**Why review, not exclude:** "Max" is an adjustable alarm setting, not a physical limit. The oven may simply have run a hotter program.

![Above controller max](images/A08_above_controller_max.png)

### A8. Controller alarm — review

**Rule:** the controller's alarm channel is not 0.

![Controller alarm](images/A09_controller_alarm.png)

The alarm was on for 4 minutes while oven 29 heated perfectly smoothly, so alarms are only marked for review.

### A9. Vacuum thermocouples disagree — review

**Rule:** TC1 and TC2 more than 50 °C apart for 10+ minutes while TC1 is above 300 °C.

![Vacuum thermocouples](images/A10_vacuum_tc_disagree.png)

TC1 sits next to the heaters and TC2 deeper in the load, so TC1 leads during heat-up. That is real physics, so it stays in the data.

### A10. Zones of one oven disagree — review (never happened; illustration)

**Rule:** the zones of one oven (e.g. oven 33's three sensors) more than 150 °C apart while their average is above 500 °C, for 5+ minutes.

![Zone illustration](images/A11_zone_illustration.png)

---

## B. Meter rules (checked every quarter-hour)

The meters give the factory's real use only after adding back solar and the battery:

$$\text{site use} = \text{import} - \text{export} + \text{solar} + \text{battery discharge} - \text{battery charge}$$

### B1. Negative site use — exclude

**Rule:** calculated site use below −0.5 kW. A factory can't use less than nothing.

![Negative site use](images/A12_negative_site_use.png)

With the battery labels as they were in the original export, site use fell to −38.6 kW on 25 August. This rule is how the swapped labels were found: before the fix it flagged 120 quarters, now none.

### B2. HEMO bigger than the whole site — exclude

**Rule:** HEMO's own meter shows more than the whole site's use (+1 kW). A part can't be bigger than the whole.

![HEMO above site](images/A13_hemo_above_site.png)

On 8 September HEMO's switch-off appears about an hour after the site's drop. Most likely HEMO's unsynced clock was off that day.

### B3. Battery charging and discharging in the same quarter — review

**Rule:** both above 20 kW in one quarter-hour. Possible if the battery switches direction mid-quarter, so review only.

![Battery both ways](images/A14_battery_both_ways.png)

### B4. Sudden load step — review

**Rule:** the change from one quarter to the next is unusually large compared with the changes in the surrounding 24 hours (robust z-score above 6).

The robust z-score measures "how many typical deviations away from normal". It uses the median and the median absolute deviation (MAD) instead of mean and standard deviation, so the outliers it looks for don't distort the yardstick:

$$z = \frac{x - \operatorname{median}(x)}{1.4826 \cdot \operatorname{MAD}(x)}$$

The factor 1.4826 makes the MAD comparable to a standard deviation.

```python
def robust_z(s, window):
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median()
    return (s - med) / (1.4826 * mad + 1e-9)

load_step = robust_z(site_use.diff(), 97).abs() > 6     # 97 quarters = about 24 h
```

![Load step](images/A15_load_step.png)

Several ovens heating at once can do this, so it is kept and only marked for review.

### B5. Unusual day — review

**Rule:** a day's average load compared with all days of the same weekday, robust z-score above 3.5.

![Unusual Mondays](images/A16_unusual_mondays.png)

6 and 13 July (and Sunday 12 July) stand out. They lie before the oven data starts, so they can't be cross-checked.

### B6. Cap exceedance — info, never removed

**Rule:** grid import above 574 kW in a quarter-hour. Not in Jul–Sep 2026 (highest about 470 kW); the known event was in October 2025:

![Cap exceedance](images/A17_cap_exceedance.png)

### B7. Rules that never fired (illustrations)

| Rule | Limit | Why it means bad data |
| --- | --- | --- |
| Missing quarter | no value | a gap must not read as zero load |
| Frozen meter | same import value 8 quarters (2 h) | a factory never uses exactly the same for 2 hours |
| Solar at night | > 0.5 kW between 22:00 and 05:00 | points to a time shift or a wrong label |
| Impossible export | export > solar + battery discharge + 2 kW | energy can only be exported if something produced it |
| Battery too fast | > 105 kW × 1.05 | above the battery's rating |
| HEMO average above maximum | average > maximum + 0.05 kW | internally impossible |
| HEMO meter flags | the meter's own error bits | the meter says the quarter is invalid |
| HEMO partial period | period length off by more than 1% of 15 min | the average doesn't cover a full quarter |

![Never fired](images/A18_never_fired.png)

---

## C. Across sources

### C1. Coverage — which data exists when

Every quarter where a source has no data at all is marked `no_data` for that source.

![Coverage](images/A19_coverage.png)

### C2. Unexplained load — review (known flaw)

**Rule:** at a quiet hour (before 05:00 or weekend), no oven hot, vacuum furnace cold and HEMO off, yet site use is more than 40 kW above the base load (15 + 40 = 55 kW).

![Unexplained load](images/A20_unexplained_load.png)

**Flaw:** oven data only starts on 28 July. With no oven temperature, the rule reads "all ovens cold". All 168.5 flagged hours lie outside the oven-data period, so the rule has not found a real case yet. Fix: only evaluate it where oven data exists.

---

## D. Checks on the whole dataset (systematic problems)

### D1. Clock check — does HEMO's clock agree with the site meter?

**Method:** find every moment HEMO switches on or off (crosses 20 kW). Measure the average site-load jump at that moment, and at every shift from −4 h to +4 h in 15-minute steps. The shift with the biggest jump is where the site meter "saw" HEMO switch. Off-switches count with the sign flipped.

![Clock scan](images/A21_clock_scan.png)

With only a 1-day correction the biggest jump came 2 h 15 min before HEMO's own timestamps. After the full 1 day 2 h 15 min correction it sits at 0. The same scan, using oven heat-up starts, confirms the oven clock (best shift 0).

### D2. Battery labels — the right way round?

**Method:** average each battery column by hour of day and compare with solar.

![Battery labels](images/A22_battery_labels.png)

A battery charges from surplus solar and discharges later. The column labelled "discharging" peaked with the sun, so the labels were swapped. Swapped back, total charge exceeds discharge as it must, with 88% round-trip efficiency.

### D3. Other systematic checks

- Battery state of charge: the daily swing must stay within the 215 kWh capacity (+20% tolerance).
- Oven channels lost during cleaning, and channels that are never hot (inactive: 14, 18, 20, 154, 155, some oven-34 sensors).
- Vacuum TC2 must not be a copy of TC1.
- Days without exactly 96 quarters (daylight saving).
- HEMO raw file vs cleaned file: the clock shift must be the same in both.

## Known limitations

1. Thresholds were set by inspecting Jul–Sep 2026, not tuned on known faults.
2. The HEMO clock correction is a fixed offset; the meter clock isn't synced and may drift. Re-run the clock check after each new export.
3. `unexplained_load` treats missing oven data as "cold" (see C2).
4. Daylight-saving handling after 25 October is still open.
