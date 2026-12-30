"""Evaluate the fitted readouts on new graphs, link outages and recorded clock residuals."""
from collections import defaultdict
import csv,sys
import numpy as np
import networkx as nx
from scipy.sparse.csgraph import minimum_spanning_tree,connected_components
from scipy.spatial.distance import cdist
from scipy.signal import lfilter
import transfer_core as tc
import inputs
import gps_panel as gps
import calendar_study as cal

def clocks():
    gps.verify()
    p1,train,_=gps.clocks(1)
    p2,test,_=gps.clocks(2)
    t=np.arange(408)*300
    complete=sorted(k for k in train if k in p1 and k in p2 and set(t[:288])<=train[k].keys() and set(t[:120])<=test[k].keys())
    # Eligibility uses availability only. Rank by the training residual only.
    y=np.array([[train[k][s] for s in t[:288]]+[test[k][s] for s in t[:120]]
                for k in complete]).T*gps.C0
    r=cal.detrend(t,y,288)
    order=np.argsort(abs(r[:288]).max(0),kind='stable')[:24]
    assert len(order)==24
    sites=[complete[i] for i in order]
    hist=cal.bulletins()
    labs,_=cal.panel(hist[456])
    first={}
    for i in range(456,468):
        dt,x=cal.series(hist[i],labs)
        for day,u in zip(dt,x):first.setdefault(int(day),u)
    dates=[]
    release=[]
    with (tc.OUT/'clock_windows.csv').open() as fh:
        old={int(row['day']):row for row in csv.DictReader(fh) if row['mode']=='release' and row['window']=='20'}
    for day in range(61049,61375,5):
        if day not in first:continue
        last=max(i for i in cal.ISSUES if cal.publication(i)<day)
        dt,x=cal.series(hist[last],labs)
        res=cal.detrend(np.r_[dt[-20:],day],np.vstack([x[-20:],first[day]]),20)[-1]
        assert last==int(old[day]['last_issue'])
        assert np.max(abs(cal.radius(res)-[float(old[day][k]) for k in ['c','r']]))<1e-8
        release.append(res)
        dates.append(day)
    assert len(release)==61
    data={'IGS':r[288:,order],'BIPM':np.array(release)}
    meta=dict(complete=len(complete),receivers=sites,labs=labs,dates=dates)
    for name,v in list(data.items()):
        c,d=cal.radius(v).T
        meta[name]=dict(n=len(c),common_miss=sum(c>.024),diff_miss=sum(d>.070),
                         either_miss=sum((c>.024)|(d>.070)),common_max=max(c),diff_max=max(d),
                         common_median=np.median(c),diff_median=np.median(d))
        data[name+'_cap']=v.mean(1,keepdims=True)*np.minimum(1,.024/c[:,None])+tc.center(v)*np.minimum(1,.07/d[:,None])
    tc.save('transfer_clocks.json',meta)
    return data

def lap(A):return np.diag(A.sum(1))-A
def geom(rng,n):
    p=rng.random((n,2))
    d=cdist(p,p)
    m=minimum_spanning_tree(d).toarray()
    return ((d<=.42)|(m>0)|(m.T>0)).astype(float)-np.eye(n)

def edges(rng,A,condition=False):
    blocks=[]
    for _ in range(6):
        while True:
            s=np.triu(rng.random(A.shape),1)
            s=s+s.T
            if not condition or connected_components(A*(s>=.1),directed=False)[0]==1:break
        blocks.append(s)
    return np.stack(blocks)

def blocks(A,s,p=.1):
    return np.stack([lap(A*(a>=p)) for a in s])

def plane(L):
    w,V=np.linalg.eigh(L)
    assert w[1]>1e-9
    # Fix signs and select a deterministic two-plane within tied eigenspaces.
    basis=[]
    for j in (1,2):
        Vj=V[:,abs(w-w[j])<1e-9]
        P=Vj@Vj.T
        for b in basis:P-=np.outer(b,b)@P
        h=np.flatnonzero(np.diag(P)>1e-6)[0]
        basis.append(P[:,h]/np.linalg.norm(P[:,h]))
    u=np.stack(basis,1)
    assert np.max(abs(u.T@u-np.eye(2)))<1e-9
    return u

def stream(seed,n):
    rng=np.random.default_rng(seed)
    theta=rng.uniform(0,2*np.pi)+.01*np.arange(120)
    uv=.20*np.stack([np.cos(theta),np.sin(theta)],1)
    def unit(v):
        v=tc.center(v)
        return v/tc.norm(v)[:,None]
    e=rng.normal(size=(120,n))
    e[1:]*=np.sqrt(1-.98**2)
    noise=.05*unit(lfilter([1],[1,-.98],e,axis=0))+.02*unit(rng.normal(size=(120,n)))
    return uv,noise+(.020+.004*rng.choice([-1,1],(120,1)))/np.sqrt(n)

def masks(rng):
    times=rng.random(120)
    burst=np.ones(120,bool)
    for h in range(4):
        j=h*30+rng.integers(0,26)
        burst[j:j+5]=False
    return {'none':times>=0,'p05':times>=.05,'p20':times>=.2,'burst':burst}

def aggregates(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    summary=[]
    for key,subset in groups.items():
        row=dict(zip(keys,key),count=len(subset))
        for k in subset[0]:
            if k in keys or k in ['fit','seed','index']:continue
            y=np.array([r[k] for r in subset])
            row[k]=int(y.sum()) if k in ('updates','held','connected','nominal_updates','nominal_states','steps','clip','input_miss','viol') else np.mean(y)
        row['seq_viol']=sum(r['viol']>0 for r in subset)
        row['max_mm']=max(r['peak_mm'] for r in subset)
        row['min_updates']=min(r['updates'] for r in subset)
        if 'time' in row:
            for k in ['time','low6','avg','separate','raw_graph']:
                diff=np.array([r['joint']-r[k] for r in subset])
                row['gap_'+k]=np.mean(diff)
                row['wins_'+k]=int(sum(diff<0))
                per=[np.mean([r['joint']-r[k] for r in subset if r['fit']==j]) for j in range(5)]
                row['min_gap_'+k],row['max_gap_'+k]=min(per),max(per)
        summary.append(row)
    return summary

def main():
    models=tc.models()
    physical=clocks()
    topology=[]
    faults=[]
    replay=[]
    for f,m in enumerate(models):
        for i in range(100):
            for n in ((24,12,48,96) if i<20 else (24,)):
                seed=7200000+10000*n+1000*f+i
                rng=np.random.default_rng(seed)
                A=geom(rng,n)
                uv,e=stream(seed+2000000,n)
                x=uv@plane(lap(A)).T
                base=dict(fit=f,index=i,seed=seed)
                L=blocks(A,edges(rng,A,True))
                g=tc.geometry(L,20)
                assert g['good'].all()
                topology.append(dict(**base,n=n,kind='geometric',target='own',**tc.score(x,x+e,g,m)))
                if n!=24:continue
                alt={'WS':nx.connected_watts_strogatz_graph(n,6,.2,seed=seed),
                     'BA':nx.barabasi_albert_graph(n,3,seed=seed),
                     'grid':nx.grid_2d_graph(4,6)}
                for kind,G in alt.items():
                    A1=nx.to_numpy_array(G)
                    g1=tc.geometry(blocks(A1,edges(rng,A1,True)),20)
                    assert g1['good'].all()
                    for target,y in [('own',uv@plane(lap(A1)).T),('fixed',x)]:
                        topology.append(dict(**base,n=n,kind=kind,target=target,**tc.score(y,y+e,g1,m)))
                perm=rng.permutation(n)
                for key,r in physical.items():
                    partial=tc.geometry(L[:(len(r)+19)//20],20)
                    partial['good']=partial['good'][:len(r)]
                    # Keep 20-step blocks even for the 61-date panel, score only observed records.
                    if len(r)%20:
                        partial={k:(np.repeat(v,20,axis=0)[:len(r)] if k in ['H','W','low','low6'] else v) for k,v in partial.items()}
                        partial['block']=1
                    y=x[:len(r)]
                    replay.append(dict(**base,source=key,**tc.score(y,y+r[:,perm],partial,m)))
                marks=edges(rng,A)
                arrivals=masks(rng)
                for p in [0,.1,.3,.5]:
                    g2=tc.geometry(blocks(A,marks,p),20)
                    for label,avail in arrivals.items():
                        faults.append(dict(**base,edge=p,missing=label,**tc.score(x,x+e,g2,m,avail,False)))
        print('finished family',f,flush=True)
    snapshots=inputs.build_combinatorial(range(0,1441,10))
    assert snapshots.shape==(145,92,92)
    for i in range(140):
        # Interleave the fits to span the whole observation period.
        f=i%5
        seed=9800000+i
        uv,e=stream(seed,92)
        x=uv@plane(snapshots[i]).T
        g=tc.geometry(snapshots[i:i+6],20)
        assert g['good'].all()
        topology.append(dict(fit=f,index=i,seed=seed,n=92,kind='orbit',target='own',**tc.score(x,x+e,g,models[f])))
    for key,rows,group in [('graphs',topology,['n','kind','target']),('outages',faults,['edge','missing']),('injection',replay,['source'])]:
        tc.write('transfer_'+key+'.csv',rows)
        tc.write('transfer_'+key+'_summary.csv',aggregates(rows,group))
        print(key,len(rows),flush=True)

if __name__=='__main__':main()
