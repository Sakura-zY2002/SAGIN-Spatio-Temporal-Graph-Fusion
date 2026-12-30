"""Recompute spatial stress test from local TLE and clock products, no network access."""
import os
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import inputs as a
import json,sgp4
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'results'
out.mkdir(exist_ok=True)
db={}
def issue(i):
    for lab,entries in a.parse_circular_t(a.DATA/f'cirt.{i}').items():
        for dates,y in entries:db.setdefault(lab,{}).update(dict(zip(dates,y)))
for i in range(440,467):issue(i)
def choose(n):
    pop=[k for k in db if len(db[k])>=30 and max(map(abs,db[k].values()))<50]
    return sorted(sorted(pop,key=lambda k:max(map(abs,db[k].values())))[:n]),len(pop)
labs,count=choose(24)
dates=sorted(set.intersection(*(set(db[k]) for k in labs)))
assert len(dates)==155
issue(467)
days=np.array(sorted(set.intersection(*(set(db[k]) for k in labs))))
assert dates==list(days[:155]) and len(days)==161
raw=np.array([[db[k][t] for k in labs] for t in days])*.299792458
F=np.stack([days-days[0],np.ones_like(days)],1)
def detrend(start,end):
    return raw-F@np.linalg.lstsq(F[start:end],raw[start:end],rcond=None)[0]
def budgets(r):
    return np.sqrt(24)*abs(r.mean(1)),np.linalg.norm(r-r.mean(1,keepdims=True),axis=1)
r=detrend(0,155)
c,d=budgets(r)
add=c+.2*d
ort=np.hypot(c,.2*d)
nodes=np.r_[np.linspace(0,79,12).astype(int),80:92]
b=np.tile(c[:,None]/np.sqrt(92),(1,92))
b[:,nodes]+=r-r.mean(1,keepdims=True)
L=a.build_combinatorial(range(1441))
assert len(L)==145
l,V=np.linalg.eigh(L)
rho=l[:,-1]/l[:,1]
Y=[];check=0
for mat,v,e in zip(L,V,l):
    gain=1/(1+4*e/e[1])
    y=np.linalg.solve(np.eye(92)+4*mat/e[1],b.T)
    check=max(check,np.max(abs(y-(v*gain)@(v.T@b.T))))
    Y.append(np.linalg.norm(y,axis=0))
assert check<1e-9
Y=np.stack(Y)
M=Y.mean(0);W=Y.max(0)
assert np.all(W<=ort+1e-10)
h=slice(0,155)
def passes(mask):
    return {str(t):[int(sum(z[mask]<=t))for z in (add,ort,W)]for t in [1,1.5,2]}
trend={}
for name,rr in [('retrospective',r[100:155]),('fixed',detrend(0,100)[100:155])]+[
    (str(n),np.stack([detrend(i-n,i)[i]for i in range(100,155)]))for n in [20,60]]:
    C,D=budgets(rr)
    trend[name]=[int(sum(C+.2*D<=1.5)),int(sum(np.hypot(C,.2*D)<=1.5))]
rows=a.parse(next(a.DATA.glob('IGS*CLK.gz')))
full=[k for k in rows if len(rows[k])>=288]
ts=sorted(set.intersection(*(set(rows[k]) for k in full)))
x=np.array([[rows[k][t]*1e9 for k in full]for t in ts])
t=np.stack([np.arange(len(ts)),np.ones(len(ts))],1)
x-=t@np.linalg.lstsq(t,x,rcond=None)[0]
x=x[:,np.median(abs(x-np.median(x,axis=0)),axis=0)<1]*.299792458
u=x.mean(1)
summary=dict(sgp4=sgp4.__version__,max_diff=check,eligible=count,labs=labs,dates=[int(days[0]),int(days[154])],
             missing_gaps=np.diff(days[h])[np.diff(days[h])>5].tolist(),disconnected=np.where(np.array(a.PRECOMP)>1)[0].tolist(),
             edges=np.median(a.PREEDGES[::10]),l2=np.percentile(l[:,1],[0,50,100]).tolist(),rho=np.percentile(rho,[0,50,100]).tolist(),
             original=passes(h),holdout=passes(slice(155,None)),trend=trend,
             previous=[[int(sum(v[1:155]>w[:154]))for v in (M,W)]for w in (add,ort)],
             means=[z[h].mean() for z in (c,d,M,add,ort)],maximum=W[h].max(),
             power=np.sum(c[h]**2)/np.sum(Y[:,h]**2)*len(Y),
             igs=[len(full),*x.shape,np.median(abs(u))*np.sqrt(x.shape[1]),np.median(np.linalg.norm(x-u[:,None],axis=1))])
print(summary)
(out/'replay.json').write_text(json.dumps(summary,indent=2))
np.savetxt(out/'epochs.csv',np.stack([days,c,d,add,ort,M,W],1),delimiter=',',header='MJD,C,R,add,orth,mean,max',comments='',fmt=['%d']+['%.12f']*6)
np.savez_compressed(out/'solutions.npz',norms=Y,lambda2=l[:,1],lambdaN=l[:,-1],components=a.PRECOMP,raw_m=raw)
