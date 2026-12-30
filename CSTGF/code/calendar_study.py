"""Retrospective clocks on inferred graphs. Use release dates as well as observation dates."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import csv
import json
import numpy as np
import inputs

OUT=Path(__file__).resolve().parents[1]/'results'
C0=.299792458
ISSUES=range(440,468)


def publication(index):
    name=inputs.DATA/f'cirt.{index}'
    stamp=name.read_text(encoding='latin1').splitlines()[1].strip()
    release=datetime.strptime(stamp,'%Y %B %d, %Hh UTC')
    return (release-datetime(1858,11,17)).total_seconds()/86400


def panel(db):
    eligible=sorted((max(map(abs,d.values())),lab) for lab,d in db.items()
                    if len(d)>=30 and max(map(abs,d.values()))<50)
    return sorted(l for _,l in eligible[:24]),len(eligible)


def bulletins(partial=False):
    db=defaultdict(dict)
    snapshots={}
    for i in ISSUES:
        for lab,lines in inputs.parse_circular_t(inputs.DATA/f'cirt.{i}',partial=partial).items():
            for times,x in lines:
                db[lab].update({t:v for t,v in zip(times,x) if np.isfinite(v)})
        snapshots[i]={lab:dict(d) for lab,d in db.items()}
    return snapshots


def series(db,labs):
    times=sorted(set.intersection(*(set(db[k]) for k in labs)))
    return np.array(times),C0*np.array([[db[lab][t] for lab in labs] for t in times])


def detrend(days,y,n):
    t=days-days[:n].mean()
    return y-y[:n].mean(0)-np.outer(t,t[:n]@y[:n]/np.dot(t[:n],t[:n]))


def radius(x):
    return np.stack([np.sqrt(24)*abs(x.mean(-1)),np.linalg.norm(x-x.mean(-1,keepdims=True),axis=-1)],axis=-1)


def bound(u):
    return np.hypot(u[...,0],.2*u[...,1])


def spatial_grams():
    # Signed common component is equivalent for a single spatial output norm.
    M=np.eye(92)[:,np.r_[np.linspace(0,79,12).astype(int),80:92]]
    B=np.ones((92,24))/np.sqrt(92*24)+M@(np.eye(24)-np.ones((24,24))/24)
    assert np.allclose(B.T@B,np.eye(24))
    grams=[]
    for L in inputs.build_combinatorial(range(0,1441,10)):
        H=np.linalg.solve(np.eye(92)+4*L/np.linalg.eigvalsh(L)[1],B)
        grams.append(H.T@H)
    return np.stack(grams)


def norms(grams,r):
    return np.sqrt(np.einsum('ti,gij,tj->tg',r,grams,r))


def stats(rows):
    def col(key):return np.array([r[key] for r in rows])
    if not rows:return dict(n=0)
    pre,obs,actual=col('forecast'),col('current'),col('worst')
    def errors(tol):
        ok=pre<=tol
        good=actual<=tol
        return [int(sum(x)) for x in (ok,good,ok & ~good,~ok & good)]
    return dict(n=len(rows),component=int(sum(col('component'))),bound=int(sum(obs>pre)),
                mean=int(sum(col('mean')>pre)),worst=int(sum(actual>pre)),
                actual_max=float(max(actual)),lead=np.percentile(col('lag_days'),[0,50,100]).tolist(),
                thresholds={str(t):errors(t) for t in [.75,1.,1.5]})


def forecast(grams,mode,w,days,y,day,truth,issue=0):
    if len(days)<w:return None
    dates=np.r_[days[-w:],day]
    assert dates[-1]>dates[-2]
    residual=detrend(dates,np.vstack([y[-w:],truth]),w)
    modes=radius(residual)
    predicted=modes[:-1].max(0)
    obs=modes[-1]
    actual=norms(grams,residual[-1:])[0]
    assert max(actual)<=bound(obs)+1e-10
    return dict(mode=mode,window=w,day=int(day),last_issue=issue,lag_days=int(day-days[-1]),
                pred_c=predicted[0],pred_r=predicted[1],forecast=bound(predicted),c=obs[0],r=obs[1],
                current=bound(obs),component=int(any(obs>predicted)),mean=actual.mean(),worst=actual.max())


def main():
    grams=spatial_grams()
    hist=bulletins()
    z=np.load(OUT/'solutions.npz')
    rows=[]
    summ={}
    for mode,vintage in [('complete',hist),('cells',bulletins(True))]:
        labs,pop=panel(vintage[466])
        days,y=series(vintage[466],labs)
        n=len(days)
        r=detrend(days,y,n)
        actual=norms(grams,r)
        if mode=='complete':
            assert np.max(abs(actual.T-z['norms'][:,:155]))<1e-10
        q=radius(r)
        summ[mode]=dict(eligible=pop,labs=labs,n=n,first=int(days[0]),last=int(days[-1]),
                        mean=float(actual.mean()),maximum=float(actual.max()),
                        pass1=[int(sum(a<=1))for a in [q[:,0]+.2*q[:,1],bound(q),actual.max(1)]],
                        carry=int(sum(actual.mean(1)[1:]>bound(q)[:-1])),
                        missing={l:int(166-len(vintage[466][l]))for l in labs if len(vintage[466][l])<166})
        if mode=='complete':
            for n0 in range(100,155):
                for w in [20,60,100]:
                    rows.append(forecast(grams,'retrospective',w,days[:n0],y[:n0],days[n0],y[n0]))
    release={i:publication(i)for i in ISSUES}
    labs,_=panel(hist[456])
    preliminary={}
    for i in range(456,468):
        t0,y0=series(hist[i],labs)
        for t,y in zip(t0,y0):
            preliminary.setdefault(int(t),y)
    # First complete released panel at each date is the eventual score target.
    obs_dates=np.array(sorted(preliminary))
    obs_y=np.stack([preliminary[d]for d in obs_dates])
    grid=np.arange(61049,61375,5)
    assert grid[0]-5<=release[456]<grid[0]
    for day in grid:
        if day not in preliminary:continue
        last=max(i for i in ISSUES if release[i]<day)
        dt,x=series(hist[last],labs)
        mask=obs_dates<day
        for w in (20,60):
            delayed=forecast(grams,'release',w,dt,x,day,preliminary[day],last)
            if delayed is None:continue
            immediate=forecast(grams,'instant',w,obs_dates[mask],obs_y[mask],day,preliminary[day])
            assert immediate is not None
            rows.extend((delayed,immediate))
    summ['selection']=dict(labs=labs,n0=len(series(hist[456],labs)[0]),start_mjd=release[456],
                           missing=[int(t) for t in grid if t not in preliminary],grid=len(grid))
    for mode in ['retrospective','instant','release']:
        for w in ([20,60,100] if mode=='retrospective' else [20,60]):
            summ[mode+str(w)]=stats([r for r in rows if r['mode']==mode and r['window']==w])
    cc=z['components']
    summ['phase']=[[len(cc[i::10]),int(sum(cc[i::10]>1))] for i in range(10)]
    receivers=inputs.parse(next(inputs.DATA.glob('IGS*CLK.gz')))
    stations=[s for s in receivers if len(receivers[s])>=288]
    ts=sorted(set.intersection(*(set(receivers[s]) for s in stations)))
    assert len(ts)==288 and np.all(np.diff([datetime(*t)for t in ts])==np.timedelta64(300,'s'))
    y=np.array([[receivers[s][t]*1e9 for s in stations]for t in ts])
    r=detrend(np.arange(len(y)),y,len(y))
    mad=np.median(abs(r-np.median(r,axis=0)),axis=0)
    for cut in [.5,1.,2.]:
        x=r[:,mad<cut]*C0
        m=x.shape[1]
        med=float(np.median(np.linalg.norm(x-x.mean(1,keepdims=True),axis=1)))
        summ['mad'+str(cut)]=[m,med,med/np.sqrt(m)]
    with (OUT/'clock_windows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(summ)
    (OUT/'clock_windows.json').write_text(json.dumps(summ,indent=2))


if __name__=='__main__':
    main()
