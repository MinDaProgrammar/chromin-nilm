import pandas as pd, numpy as np, json
S=pd.read_csv("clean_data/site_energy_master_15min.csv",index_col=0,parse_dates=True)
H=pd.read_csv("clean_data/hemo_master_15min.csv",index_col=0,parse_dates=True)["hemo_kw_avg"]
F=pd.read_csv("clean_data/anomaly_flags_15min.csv",index_col=0,parse_dates=True)
print(S.columns.tolist())
O={}
r=lambda x: None if pd.isna(x) else round(float(x),1)
old=S.grid_import_kw-S.grid_export_kw+S.solar_pv_kw+S.batt_charge_kw-S.batt_discharge_kw
day=old.idxmin().date(); print("neg day",day, old.min(), (old< -0.5).sum())
w=slice(f"{day} 06:00",f"{day} 20:00")
O["neg"]=[[t.strftime("%H:%M"),r(a),r(b)] for t,a,b in zip(old[w].index,old[w],S.site_equipment_kw[w])]; O["neg_day"]=str(day)
w=slice("2026-08-20 11:00","2026-08-20 16:00")
O["chdis"]=[[t.strftime("%H:%M"),r(a),r(b)] for t,a,b in zip(S[w].index,S.batt_charge_kw[w],S.batt_discharge_kw[w])]
w=slice("2026-07-15 05:00","2026-07-15 12:00"); sp=F["review|site|site_equipment_kw|spike"]
O["sspike"]=[[t.strftime("%H:%M"),r(a),int(b)] for t,a,b in zip(S[w].index,S.site_equipment_kw[w],sp[w])]
dm=S.site_equipment_kw.resample("D").mean(); mon=dm[dm.index.dayofweek==0]; sun=dm[dm.index.dayofweek==6]
O["mondays"]=[[t.strftime("%d %b"),r(v)] for t,v in mon.items()]; O["sundays"]=[[t.strftime("%d %b"),r(v)] for t,v in sun.items()]
w=slice("2026-09-08 13:00","2026-09-08 19:00"); fl=F["exclude|hemo|hemo|exceeds_site_load"] if "exclude|hemo|hemo|exceeds_site_load" in F else None
O["hemosite"]=[[t.strftime("%H:%M"),r(a),r(b)] for t,a,b in zip(S[w].index,H.reindex(S[w].index),S.site_equipment_kw[w])]
base=S.site_equipment_kw.quantile(.05); O["base_p5"]=r(base)
w=slice("2026-07-13 20:00","2026-07-14 08:00"); ul=F["review|cross|site|unexplained_load"]
O["unexp"]=[[t.strftime("%H:%M"),r(a),int(b)] for t,a,b in zip(S[w].index,S.site_equipment_kw[w],ul[w])]
# HEMO edge-lag scan now vs with clock 2h15 off
ds=S.site_equipment_kw.diff()
def scan(h):
    on=(h>20).astype(int); e=on.diff(); up=e[e==1].index; dn=e[e==-1].index; out=[]
    for k in range(-16,17):
        sh=pd.Timedelta(minutes=15*k)
        a=ds.reindex(up+sh).mean(); b=-ds.reindex(dn+sh).mean(); out.append(round((a+b)/2,1))
    return out
O["lag_now"]=scan(H); O["lag_old"]=scan(H.shift(freq=pd.Timedelta(hours=2,minutes=15)))
hr=S.groupby(S.index.hour)
O["batt"]=[[h, r(hr.batt_discharge_kw.mean()[h]), r(hr.batt_charge_kw.mean()[h]), r(hr.solar_pv_kw.mean()[h])] for h in range(24)]
json.dump(O,open("docs_notion/data/ex_meter.json","w"))
for k,v in O.items(): print(k, json.dumps(v,separators=(',',':')))
print("HEMO exceeds flag col present:", fl is not None)
