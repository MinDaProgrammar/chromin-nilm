import pandas as pd, numpy as np, glob, json
OUT={}
def raw(cols):
    fr=[]
    for f in sorted(glob.glob("raw_data/oven/*.csv")):
        with open(f,encoding="cp1252",errors="replace") as fh:
            hr=next(i for i,l in enumerate(fh) if l.startswith("Date;Time"))
        hdr=pd.read_csv(f,sep=";",skiprows=hr,nrows=0,encoding="cp1252").columns
        use=["Date","Time"]+[c for c in hdr if c.strip() in cols]
        d=pd.read_csv(f,sep=";",skiprows=list(range(hr))+[hr+1],usecols=use,decimal=",",encoding="cp1252")
        d.columns=[c.strip() for c in d.columns]
        d.index=pd.to_datetime(d.Date+" "+d.Time,format="%d-%m-%Y %H:%M:%S",errors="coerce"); d=d[d.index.notna()]; fr.append(d.drop(columns=["Date","Time"]))
    r=pd.concat(fr); r=r[~r.index.duplicated()].sort_index()
    return r.apply(pd.to_numeric,errors="coerce")
R=raw({"gem oven 7","OVEN 7","gem oven 10","Max oven 10","gem oven 29","Alarm oven 29","gem oven 34 midden"})
V=pd.read_csv("clean_data/vacuum_master_1min.csv",index_col=0,parse_dates=True)
def jit(s):
    d=s.diff(); up=(d>50).astype(int).rolling(15,center=True,min_periods=1).sum(); dn=(d<-50).astype(int).rolling(15,center=True,min_periods=1).sum()
    return (up>=2)&(dn>=2)
def stuck(s,n=30):
    g=(s!=s.shift()).cumsum(); L=s.groupby(g).transform("size"); return (L>=n)&(s>100)
def med(s): return s.rolling(5,center=True,min_periods=1).median()
def rows(df,fmt="%H:%M"):
    return [[t.strftime(fmt)]+[None if pd.isna(x) else round(float(x),1) for x in r] for t,r in zip(df.index,df.values)]
# 1 out_of_range
s=R["gem oven 7"]["2026-08-05 18:15":"2026-08-05 19:15"]; OUT["range"]=rows(pd.DataFrame({"v":s,"f":((s<-10)|(s>1150)).astype(int)}))
# 2 jitter
s=R["gem oven 7"]["2026-08-02 18:35":"2026-08-02 19:25"]; full=R["gem oven 7"]; jf=jit(full)[s.index]; OUT["jitter"]=rows(pd.DataFrame({"v":s,"f":jf.astype(int)}))
# 3 spike oven 34 midden
s34=R["gem oven 34 midden"]; m=med(s34); w=slice("2026-09-17 10:55","2026-09-17 11:25")
OUT["spike"]=rows(pd.DataFrame({"v":s34[w],"m":m[w],"f":((s34-m).abs()>100)[w].astype(int)}))
# 3b door step oven 7 Aug 7: find biggest 1-min drop 13-16h
s7=R["gem oven 7"]["2026-08-07 13:00":"2026-08-07 16:00"]; t0=s7.diff().idxmin()
w=slice(t0-pd.Timedelta("20min"),t0+pd.Timedelta("25min")); m7=med(R["gem oven 7"])
OUT["step"]=rows(pd.DataFrame({"v":R["gem oven 7"][w],"m":m7[w],"f":((R["gem oven 7"]-m7).abs()>100)[w].astype(int)})); OUT["step_t0"]=str(t0)
# 4 stuck vacuum TC1 17 Aug
tc=V["vac_temp_1"]; sf=stuck(tc); w=slice("2026-08-17 05:00","2026-08-17 17:00")
d=pd.DataFrame({"v":tc[w],"f":sf[w].astype(int)}).resample("10min").agg({"v":"mean","f":"max"}); OUT["stuck"]=rows(d)
# 5 missing minute vacuum 31 Aug
w=slice("2026-08-31 08:55","2026-08-31 09:40"); idx=pd.date_range("2026-08-31 08:55","2026-08-31 09:40",freq="1min")
OUT["missing"]=rows(pd.DataFrame({"v":tc.reindex(idx)}))
# 6 channel mismatch oven 7 Aug 1 01:47
w=slice("2026-08-01 01:30","2026-08-01 02:10"); a=R["gem oven 7"][w]; b=R["OVEN 7"][w]
dif=(R["OVEN 7"]-R["gem oven 7"]).abs()>20; g=(dif!=dif.shift()).cumsum(); L=dif.groupby(g).transform("size"); mm=(dif&(L>=3))[w]
OUT["mismatch"]=rows(pd.DataFrame({"avg":a,"inst":b,"f":mm.astype(int)}))
# 7 above controller max oven 10 Aug 24
w=slice("2026-08-24 10:00","2026-08-24 15:30"); d=pd.DataFrame({"v":R["gem oven 10"][w],"mx":R["Max oven 10"][w]}).resample("10min").mean()
d["f"]=(d.v>d.mx+30).astype(int); OUT["ctrlmax"]=rows(d)
# 8 controller alarm oven 29 Sep 11
w=slice("2026-09-11 14:40","2026-09-11 15:40"); OUT["alarm"]=rows(pd.DataFrame({"v":R["gem oven 29"][w],"a":(R["Alarm oven 29"][w]!=0).astype(int)}))
# 10 vacuum TC mismatch Jul 14
w=slice("2026-07-14 09:50","2026-07-14 11:20"); d=pd.DataFrame({"tc1":V["vac_temp_1"][w],"tc2":V["vac_temp_2"][w]}).resample("3min").mean()
d["f"]=(((d.tc1-d.tc2).abs()>50)&(d.tc1>300)).astype(int); OUT["tcmis"]=rows(d)
json.dump(OUT,open("docs_notion/data/ex_temp.json","w"))
print("step at",t0); print({k:len(v) for k,v in OUT.items() if isinstance(v,list)})
