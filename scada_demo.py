"""Synthetic SCADA anomaly-detection demo (fictional data, portfolio sample)."""
import numpy as np, pandas as pd, json, os
rng=np.random.default_rng(42)
n=24*14*6  # 14 days, 10-min
t=pd.date_range("2026-11-01",periods=n,freq="10min")
wind=np.clip(8+3*np.sin(np.arange(n)/180)+rng.normal(0,1.6,n),0,25)
# power curve: cubic to rated 2000kW at 12 m/s, cut-out 25
power=np.where(wind<3,0,np.where(wind<12,2000*((wind-3)/9)**3,2000))
power=np.clip(power+rng.normal(0,45,n),0,2100)
temp=45+0.012*power+rng.normal(0,1.2,n)   # gearbox temp
vib=2.2+0.0006*power+rng.normal(0,0.25,n) # vibration mm/s
label=np.zeros(n,bool)
# inject 3 fault episodes
for start,length,kind in [(500,60,"temp"),(1150,48,"vib"),(1700,72,"power")]:
    label[start:start+length]=True
    if kind=="temp": temp[start:start+length]+=np.linspace(7,18,length)
    if kind=="vib": vib[start:start+length]+=np.linspace(1.8,4.5,length)
    if kind=="power": power[start:start+length]*=np.linspace(0.82,0.55,length)
df=pd.DataFrame({"time":t,"wind_ms":wind,"power_kw":power,"gearbox_temp_c":temp,"vibration_mm_s":vib,"fault":label})
# detector: residuals vs expected relations fitted on first 3 days (assumed healthy)
base=df.iloc[:432]
exp_power=np.where(wind<3,0,np.where(wind<12,2000*((wind-3)/9)**3,2000))
res_power=(exp_power-power)/np.maximum(exp_power,200)
exp_temp=45+0.012*power; res_temp=temp-exp_temp
exp_vib=2.2+0.0006*power; res_vib=vib-exp_vib
score=np.maximum.reduce([res_power/0.18,res_temp/6,res_vib/1.5])
alarm=pd.Series(score>1).rolling(6,min_periods=1).mean().values>0.5  # sustained 1h
tp=int((alarm&label).sum()); fp=int((alarm&~label).sum()); fn=int((~alarm&label).sum())
prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
f1=2*prec*rec/(prec+rec) if prec+rec else 0
df["alarm"]=alarm; df["score"]=score
out=os.path.dirname(os.path.abspath(__file__))
df.to_csv(f"{out}/synthetic_scada.csv",index=False)
episodes=[(500,60),(1150,48),(1700,72)]
detected=sum(bool(alarm[s:s+l].any()) for s,l in episodes)
delays=[int(np.argmax(alarm[s:s+l]))*10 if alarm[s:s+l].any() else None for s,l in episodes]
res={"episodes_detected":f"{detected}/3","detection_delay_min":delays,"records":n,"fault_records":int(label.sum()),"alarms":int(alarm.sum()),"tp":tp,"fp":fp,"fn":fn,
     "precision":round(prec,3),"recall":round(rec,3),"f1":round(f1,3)}
json.dump(res,open(f"{out}/evaluation_results.json","w"),indent=2)
print(res)
