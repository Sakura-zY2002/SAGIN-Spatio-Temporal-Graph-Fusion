"""Postprocessed, fixed day-1 calibration. One pass is one contiguous PRN arc.
No test targets are used when fitting input bounds, weights, units or the graph.
"""
from collections import defaultdict
import csv
import numpy as np
from scipy.spatial.distance import cdist
from gps_panel import SITES
import transfer_core as tc

def load():
    with (tc.OUT/'gps_codes.csv').open() as fh:rows=list(csv.DictReader(fh))
    assert [r['site'] for r in rows]==SITES*(len(rows)//6)
    def field(k):return np.array([float(r[k]) for r in rows]).reshape(-1,6)
    xyz=np.stack([field(k)[0] for k in 'XYZ'],1)
    arc=field('arc')[:,0].astype(int)
    day=field('day')[:,0].astype(int)
    t=field('seconds')[:,0].astype(int)
    g=np.array([r['satellite'] for r in rows[::6]])
    return xyz,day,arc,t,g,field('target_m'),field('residual_m'),1/field('sin_elevation'),field('rel_s')

def limits(x,z,start):
    dx=tc.norm(np.diff(x,axis=0,prepend=x[:1]))
    dx[start]=0.
    return dict(C=abs((z-x).mean(1))*np.sqrt(6),R=tc.norm(tc.center(z-x)),
                X=tc.norm(tc.center(x)),E0=tc.norm(x)*start,delta=dx)

def main():
    xyz,day,arc,t,g,x,z0,air,rel=load()
    cal=day==1
    test=day==2
    assert cal.sum()==1430 and test.sum()==1414
    start=np.r_[True,(np.diff(day)!=0)|(np.diff(arc)!=0)]
    assert np.all(np.diff(t)[~start[1:]]==300)
    A=np.exp(-(cdist(xyz,xyz)/1e6)**2)-np.eye(6)
    L=np.diag(A.sum(1))-A
    coeff=[]
    for j in range(6):
        H=np.stack([np.ones(len(x)),air[:,j]],1)
        coeff.append(np.linalg.lstsq(H[cal],(z0-x)[cal,j],rcond=None)[0])
    a,b=np.array(coeff).T
    constant=x[cal].mean(0)
    meta=dict(sites=SITES,coefficients_m=np.array(coeff).tolist(),constant_m=constant.tolist(),
              calibration_epochs=sum(cal),test_epochs=sum(test),calibration_passes=sum(cal&start),
              test_passes=sum(test&start),satellites_test=len(set(g[test])),
              clock_times_test=len(set(t[test])),graph=A.tolist())
    epochs=[]
    passes=[]
    fits=tc.models()
    for name,z in [('clock',z0),('calibrated',z0-a-b*air),('omit_periodic',z0-299792458.*rel)]:
        lim=limits(x,z,start)
        cfg={key:float(max(u[cal])) for key,u in lim.items()}
        scale=.2/max(cfg['X'],max(tc.norm(tc.center(z[cal]))))
        low=tc.geometry(L[None],1)['low'][0]
        J=tc.radius(.8,low,cfg['R'],cfg['X'])
        cfg['tol']=max(cfg['E0'],1.1*(cfg['delta']+np.hypot(cfg['C'],J)))
        miss={key:u>cfg[key]+1e-10 for key,u in lim.items()}
        out=np.logical_or.reduce(list(miss.values()))
        assert not np.any(out[cal])
        errors=defaultdict(list)
        total=defaultdict(int)
        diag=[]
        for s in sorted(set(arc[test])):
            ids=np.flatnonzero(test&(arc==s))
            assert len(ids)>=4 and len(set(g[ids]))==1
            y,v=x[ids],z[ids]
            geo=tc.geometry(L[None],len(ids))
            assert geo['good'].all()
            qbad=np.maximum.accumulate(out[ids])
            for f,m in enumerate(fits):
                signals=tc.signals(geo,v,m,scale)
                pred,clip,radius=tc.project(signals,cfg)
                pred.update(zero=np.zeros_like(y),direct=v,constant=constant+np.zeros_like(y))
                vals={k:tc.norm(a-y) for k,a in pred.items()}
                for k,u in vals.items():errors[k].extend(u)
                e=pred['joint']-y
                p=np.sqrt(6)*abs(e.mean(1))
                q=tc.norm(tc.center(e))
                assert np.allclose(tc.norm(e),np.hypot(p,q))
                assert np.allclose(p,np.sqrt(6)*abs((pred['avg']-y).mean(1)))
                assert np.max(radius)<=cfg['tol']+1e-9
                assert np.all((vals['joint']<=radius+1e-8)|qbad)
                flagged=vals['joint']>cfg['tol']+1e-9
                for k,u in [('clipped',clip<1-1e-10),('tol_viol',flagged),
                            ('radius_viol',vals['joint']>radius+1e-9)]:
                    total[k]+=int(u.sum())
                diag.extend(zip(p,q))
                base=dict(stream=name,arc=s,sat=g[ids[0]],fit=f)
                passes.append(dict(**base,n=len(ids),start=t[ids[0]],end=t[ids[-1]],
                                   input_miss=sum(out[ids]),prefix_bad=sum(qbad),over_tol=sum(flagged),
                                   **{k:tc.rms(u) for k,u in vals.items()}))
                for j,h in enumerate(ids):
                    epochs.append(dict(**base,sec=t[h],miss=int(out[h]),prefix_bad=int(qbad[j]),
                                       clip=clip[j],radius=radius[j],common=p[j],diff=q[j],
                                       **{k:u[j] for k,u in vals.items()}))
        counts={key:int(sum(v[test])) for key,v in miss.items()}
        subset=[r for r in passes if r['stream']==name and r['fit']==0]
        all_rms={k:tc.rms(v) for k,v in errors.items()}
        meta[name]=dict(cfg=cfg,scale=scale,J=J,miss=counts,either=sum(out[test]),
                         affected_arcs=sum(r['input_miss']>0 for r in subset),
                         bad_prefixes=sum(r['prefix_bad'] for r in subset),
                         decisions=sum(test)*5,**total,rms_m=all_rms,
                         common_rms_m=tc.rms(np.array(diag)[:,0]),diff_rms_m=tc.rms(np.array(diag)[:,1]))
        print(name,'miss',counts,sum(out[test]),'tol',cfg['tol'],'m',dict(total))
        print('pooled RMS metres', {k:round(v,4) for k,v in all_rms.items()})
    tc.save('gps_summary.json',meta)
    tc.write('gps_epochs.csv',epochs)
    tc.write('gps_passes.csv',passes)

if __name__=='__main__':main()
