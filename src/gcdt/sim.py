
import numpy as np, pandas as pd

PLANTS = pd.DataFrame([
 # id, city, country, lat, lon, Tmean, Tamp, RH, dust, load, shifts, age_lo, age_hi, vib_off, temp_off, pow_scale, noise, south, grid_ef
 dict(plant="P1", city="Location 1", country="—", lat=13.08, lon=80.27, Tm=29.5, Ta=3.5, RH=74, dust=0.45, load=0.86, shifts=3, a0=2, a1=9,  vib_off=0.45, temp_off=1.5, pow_scale=1.06, noise=1.25, south=0, ef=0.71),
 dict(plant="P2", city="Location 2", country="—", lat=48.78, lon=9.18, Tm=10.5, Ta=8.5, RH=72, dust=0.10, load=0.66, shifts=2, a0=1, a1=7,  vib_off=0.00, temp_off=0.0, pow_scale=0.97, noise=0.80, south=0, ef=0.38),
 dict(plant="P3", city="Location 3", country="—", lat=42.33, lon=-83.05, Tm=10.0, Ta=12.0, RH=68, dust=0.20, load=0.72, shifts=2, a0=4, a1=14, vib_off=0.25, temp_off=-1.0, pow_scale=1.03, noise=1.00, south=0, ef=0.37),
 dict(plant="P4", city="Location 4", country="—", lat=22.54, lon=114.06, Tm=23.0, Ta=6.0, RH=77, dust=0.30, load=0.91, shifts=3, a0=1, a1=6,  vib_off=0.35, temp_off=2.5, pow_scale=1.08, noise=1.10, south=0, ef=0.58),
 dict(plant="P5", city="Location 5", country="—", lat=-23.55, lon=-46.63, Tm=19.5, Ta=3.5, RH=78, dust=0.25, load=0.60, shifts=2, a0=3, a1=12, vib_off=0.15, temp_off=0.5, pow_scale=1.00, noise=1.05, south=1, ef=0.09),
 dict(plant="P6", city="Location 6", country="—", lat=35.18, lon=136.91, Tm=16.0, Ta=9.5, RH=66, dust=0.10, load=0.76, shifts=2, a0=2, a1=10, vib_off=-0.10, temp_off=-0.5, pow_scale=0.95, noise=0.75, south=0, ef=0.46),
 dict(plant="P7", city="Location 7", country="—", lat=25.69, lon=-100.32, Tm=22.5, Ta=7.0, RH=60, dust=0.55, load=0.81, shifts=3, a0=3, a1=13, vib_off=0.55, temp_off=2.0, pow_scale=1.05, noise=1.20, south=0, ef=0.43),
 dict(plant="P8", city="Location 8", country="—", lat=-26.20, lon=28.05, Tm=16.0, Ta=5.0, RH=55, dust=0.60, load=0.56, shifts=2, a0=5, a1=16, vib_off=0.30, temp_off=1.0, pow_scale=1.02, noise=1.30, south=1, ef=0.90),
])
CLASSES = ["Healthy","Bearing wear","Thermal/cooling","Misalignment","Lubrication/energy"]
SENSORS = ["vib","temp_rise","align","power","acoustic","lube"]
CONTEXT = ["age","load","ambient","rh","speed","feed","coolant"]

def make_fleet(seed, n_per_plant=16, shift_mult=1.0):
    rng = np.random.default_rng(seed)
    rows=[]
    for _,p in PLANTS.iterrows():
        for j in range(n_per_plant):
            rows.append(dict(machine=f"{p.plant}-M{j+1:02d}", plant=p.plant,
                age=rng.uniform(p.a0,p.a1), qb=rng.lognormal(0,0.18), qt=rng.lognormal(0,0.18),
                qa=rng.lognormal(0,0.20), qe=rng.lognormal(0,0.18), lbias=rng.normal(0,0.06),
                vb=rng.normal(1.0,0.08), voff_m=rng.normal(0,0.15)*shift_mult, toff_m=rng.normal(0,0.8)*shift_mult,
                aoff_m=rng.normal(0,0.8)*shift_mult, poff_m=rng.normal(1,0.03),
                s0=rng.uniform(0.85,1.0), f0=rng.uniform(0.85,1.0), c0=rng.uniform(18,23)))
    F = pd.DataFrame(rows).merge(PLANTS, on="plant")
    for k in ["vib_off","temp_off"]: F[k]=F[k]*shift_mult
    F["pow_scale"]=1+(F["pow_scale"]-1)*shift_mult
    return F

def simulate(F, days=730, seed=1, policy=None, noise_mult=1.0, params=None, record=True, hist_pm=True):
    """Vectorised daily simulation of all machines.
    policy(d, obs_df, state) -> list of (machine_idx, component) maintenance actions for day d+1 (or None = reactive)
    params: optional dict of arrays speed/feed/coolant per machine (fixed setpoints)"""
    rng = np.random.default_rng(seed)
    n=len(F); P=F
    W = np.zeros((n,4)) + rng.uniform(0.0,0.25,(n,4))     # initial health states (bearing, thermal, align, lube)
    since = rng.integers(0,200,(n,4)).astype(float)        # days since last service per component
    out=[]; events=[]
    phase = np.where(P.south.values==1, 182, 0)
    s = P.s0.values.copy(); f=P.f0.values.copy(); c=P.c0.values.copy()
    down = np.zeros(n)   # remaining downtime days
    for d in range(days):
        T = P.Tm.values + P.Ta.values*np.sin(2*np.pi*(d-110+phase)/365) + rng.normal(0,1.8,n)
        RH = np.clip(P.RH.values + rng.normal(0,6,n),20,98)
        L = np.clip(P.load.values + P.lbias.values + rng.normal(0,0.07,n), 0.25, 1.0)
        if params is None:
            s = np.clip(s + rng.normal(0,0.01,n) + 0.05*(P.s0.values-s), 0.70, 1.12)
            f = np.clip(f + rng.normal(0,0.01,n) + 0.05*(P.f0.values-f), 0.70, 1.15)
            c = np.clip(c + rng.normal(0,0.15,n) + 0.05*(P.c0.values-c), 16, 26)
            # operators explore settings occasionally (gives the fleet varied operating data)
            jump = rng.random(n)<0.01
            s[jump]=rng.uniform(0.72,1.10,jump.sum()); f[jump]=rng.uniform(0.72,1.12,jump.sum()); c[jump]=rng.uniform(16,26,jump.sum())
        else:
            s=params["speed"]; f=params["feed"]; c=params["coolant"]
        up = down<=0
        hours = np.where(up, P.shifts.values*7.5*rng.uniform(0.85,1.0,n), 0.0)
        frac = hours/24
        age = P.age.values + d/365
        # --- degradation (gamma-process increments) ---
        g = lambda mean, shape: rng.gamma(shape, np.maximum(mean,1e-9)/shape)
        mb = 0.0016*frac*L**1.5*s**2.2*(1+0.9*P.dust.values)*(1+0.9*W[:,3])*P.qb.values*(1+0.02*age)
        mt = 0.0011*frac*(1+0.045*(T-20)+0.012*(RH-60))*np.clip(1+0.06*(24-c),0.5,2)*P.qt.values
        ma = 0.0006*frac*L*f*P.qa.values
        shock = (rng.random(n) < 0.0016*L*f*P.qa.values*up)
        me = 0.0010*frac*(1+0.8*P.dust.values)*(1+0.3*L)*P.qe.values
        inc = np.c_[g(mb,2.0), g(np.maximum(mt,0),2.0), g(ma,2.0)+shock*rng.uniform(0.15,0.45,n), g(me,2.0)]
        W = W + inc*up[:,None]
        since += 1
        # --- sensors (daily aggregates, with plant-specific calibration offsets and noise) ---
        nz = P.noise.values*noise_mult
        wb,wt,wa,we = W[:,0],W[:,1],W[:,2],W[:,3]
        vib = P.vib_off.values+P.voff_m.values + P.vb.values*(0.6+1.3*L*s) + 2.6*wb**2 + 1.7*wa**1.5 + 0.25*we + rng.normal(0,0.18,n)*nz
        temp = T + 16*L*s + P.temp_off.values+P.toff_m.values + 13*wt**1.5 + 4.0*wb**2 + 0.55*(c-20) + rng.normal(0,1.0,n)*nz
        align = 4 + P.aoff_m.values + 24*wa**1.3 + 2*wb + rng.normal(0,1.3,n)*nz
        power = (15*(0.22+0.62*L*s*f)*(1+0.20*we**1.5+0.05*wb+0.03*wa)*P.pow_scale.values*P.poff_m.values
                 + 0.10*np.maximum(T-c,0) + rng.normal(0,0.30,n)*nz)
        acoustic = 62 + 7.5*wb**1.5 + 4.5*we**1.2 + 3*L*s + 0.5*P.vib_off.values*10 + rng.normal(0,0.9,n)*nz
        lube = 1.0 - 0.38*we**1.4 - 0.04*wt + rng.normal(0,0.035,n)*nz
        cyc = 4.2/((s*f)**0.85)*(1+0.06*wa)            # minutes per part
        parts = hours*60/cyc
        defect = 0.004 + 0.022*wa**2 + 0.010*wb**2 + 0.03*np.maximum(s*f-1.0,0)**2 + rng.normal(0,0.0008,n)
        energy = np.where(up, power*hours, 0.0)
        # labels
        warn = W>=0.6
        lab = np.where(warn.any(1), 1+np.argmax(np.where(warn,W,-1),1), 0)
        fail = (W>=1.0).any(1) & up
        rec = dict(day=d, mi=np.arange(n), up=up.astype(int), hours=hours, age=age, load=L, ambient=T, rh=RH, speed=s, feed=f, coolant=c,
                   vib=vib, temp=temp, temp_rise=temp-T, align=align, power=power, acoustic=acoustic, lube=lube, parts=parts, defect=defect,
                   energy=energy, label=lab, wb=wb, wt=wt, wa=wa, we=we, db=inc[:,0], since_b=since[:,0], fail=fail.astype(int))
        if record: out.append(pd.DataFrame(rec))
        # --- failures (corrective) ---
        for i in np.where(fail)[0]:
            comp = int(np.argmax(W[i]))
            events.append(dict(day=d, mi=i, kind="failure", comp=comp, state=W[i].copy()))
            W[i,comp]=rng.uniform(0.02,0.10); since[i,comp]=0; down[i]=2.0
        # historical opportunistic preventive services (plant practice) diversify the record
        if policy is None and hist_pm:
            pm = (rng.random((n,4))<0.0015) & up[:,None]
            for i,k in zip(*np.where(pm)):
                events.append(dict(day=d, mi=i, kind="pm", comp=int(k), state=W[i].copy()))
                W[i,k]=min(W[i,k], rng.uniform(0.02,0.15)); since[i,k]=0
        # --- policy actions ---
        if policy is not None:
            acts = policy(d, rec, dict(W=W, since=since, down=down))
            for (i,k,kind) in acts:
                if down[i]>0: continue
                events.append(dict(day=d, mi=i, kind=kind, comp=k, state=W[i].copy()))
                if k>=0: W[i,k]=min(W[i,k], rng.uniform(0.02,0.10)); since[i,k]=0
                down[i] = max(down[i], 0.25 if kind!="inspect" else 0.08)
        down = down-1
    df = pd.concat(out, ignore_index=True) if record else None
    if df is not None:
        df["machine"]=F.machine.values[df.mi]; df["plant"]=F.plant.values[df.mi]
    return df, pd.DataFrame(events)

def add_rul(df, ev):
    """days to next failure per machine (censored at end)"""
    df = df.sort_values(["mi","day"]).copy()
    df["rul"]=np.nan
    fails = ev[ev.kind=="failure"] if len(ev) else ev
    for i,g in df.groupby("mi"):
        fd = np.sort(fails[fails.mi==i].day.values) if len(fails) else np.array([])
        days = g.day.values
        nxt = np.searchsorted(fd, days)
        r = np.where(nxt<len(fd), fd[np.minimum(nxt,len(fd)-1)]-days, np.nan)
        df.loc[g.index,"rul"]=r
    return df

def add_baseline(df, B=30):
    """machine-specific digital state: subtract each machine's commissioning baseline (median of first B up-days)"""
    df = df.copy()
    base = df[(df.day<B)&(df.up==1)].groupby("mi")[SENSORS].median()
    for sname in SENSORS:
        df[sname+"_n"] = df[sname] - df.mi.map(base[sname])
    return df
