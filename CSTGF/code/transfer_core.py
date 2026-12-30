"""Variable graph size, frozen readouts and blockwise projection.
All internal quantities in metres. No fitting or test-time tuning.
"""
import csv,json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from budget_study import radius

OUT=Path(__file__).resolve().parents[1]/'results'
NOM=dict(C=.024,R=.070,X=.20,E0=.20,delta=.002,tol=.300)
def norm(y):return np.linalg.norm(y,axis=-1)
def center(y):return y-y.mean(axis=-1,keepdims=True)
def rms(y,axis=None):return np.sqrt(np.mean(np.square(y),axis=axis))
def write(name,rows):
    with (OUT/name).open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,default=lambda x:x.item())+'\n')
def models():
    with np.load(OUT/'transfer_fits.npz') as z:
        return [{key:[z[f'{key}{f}_{i}'].astype(float) for i in range(4)]
                 for key in ['graph','time']} for f in range(5)]

def readout(m,F,scale):
    A,b,w,c=m
    h=np.maximum(0,(25*scale*F)@A.T+b)
    return center((h@w[0]+c[0])/(25*scale))

def geometry(L,block):
    """Use an identity placeholder only for blocks without updates."""
    n=L.shape[-1]
    d,V=np.linalg.eigh(L)
    connected=d[:,1]>1e-9
    d=d[:,1:]
    V=V[:,:,1:]
    d[~connected]=1.
    V[~connected]=0
    g=1/(1+.25*d/d[:,:1])
    cut=d[:,[min(5,n-2)]]
    lowpass=d<=cut+1e-10*np.maximum(d[:,[-1]]/2,1e-12)
    def filt(u):return (V*u[:,None,:])@V.transpose(0,2,1)
    return dict(W=np.eye(n)-L/np.maximum(d[:,[-1],None],1e-10),H=filt(g),
                low6=filt(lowpass),low=g[:,-1],good=np.repeat(connected,block),
                block=block)

def apply(A,y):
    return np.einsum('bij,btj->bti',A,y.reshape(len(A),-1,y.shape[1])).reshape(y.shape)

def signals(geo,z,m,scale=1.,uses=None,full=True):
    ok=geo['good'].copy()
    if uses is not None:ok &= uses
    if not ok.all():
        # Keep only information already available. Initialize missing history at zero.
        idx=np.maximum.accumulate(np.where(ok,np.arange(len(z))+1,0))
        z=np.vstack([np.zeros(z.shape[1]),z])[idx]
    q=center(z)
    F=[]
    for h in range(3):
        a=q[np.maximum(np.arange(len(q))-h,0)]
        b=apply(geo['W'],a)
        F.extend((a,b,apply(geo['W'],b)))
    F=np.stack(F,-1)
    out=dict(ok=ok,p=z.mean(1,keepdims=True),q=q,ref=apply(geo['H'],q),
             graph=readout(m['graph'],F,scale),low=np.repeat(geo['low'],geo['block']))
    if full:
        out.update(time=readout(m['time'],F[:,:,[0,3,6]],scale),low6=apply(geo['low6'],q))
    return out

def project(a,cfg=NOM,full=True):
    X,R,C,delta,tol=[cfg[k] for k in ('X','R','C','delta','tol')]
    J=radius(.8,a['low'],R,X)
    cap=np.sqrt((tol-delta)**2-C*C)
    def step(u,anchor,s):
        diff=u-anchor
        assert np.min(s)>=-1e-10
        m=np.minimum(1,np.maximum(0,s)/np.maximum(norm(diff),1e-14))
        return anchor+m[:,None]*diff,m,norm(diff)*m
    y,clip,d=step(a['graph'],a['ref'],cap-J)
    out=dict(joint=y)
    if full:
        sep=.8*R+(1-a['low'])*X
        out.update(avg=a['q'],mean=np.zeros_like(y),ref=a['ref'],raw_graph=a['graph'],
                   raw_time=a['time'],time=step(a['time'],a['ref'],cap-J)[0],
                   low6=step(a['low6'],a['ref'],cap-J)[0],raw_low6=a['low6'])
        if np.min(tol-delta-C-sep)>=0:
            out.update(separate=step(a['graph'],a['ref'],cap-sep)[0],
                       add=step(a['graph'],a['ref'],tol-delta-C-sep)[0],
                       flat=step(a['graph'],.8*a['q'],cap-.8*R-.2*X)[0])
    ok=a['ok']
    local=np.hypot(C,J+d)
    err=np.empty(len(y))
    e=cfg['E0']
    for j in range(len(y)):
        e=e+delta
        if ok[j]:e=.5*(e+local[j])
        err[j]=e
    pred={}
    for k,v in out.items():
        active=lfilter([.5],[1,-.5],(a['p']+v)[ok],axis=0) if np.any(ok) else np.empty((0,y.shape[1]))
        pred[k]=np.vstack([np.zeros(y.shape[1]),active])[np.cumsum(ok)]
    return pred,clip,err

def score(x,z,geo,m,uses=None,full=True):
    a=signals(geo,z,m,uses=uses,full=full)
    ok=a['ok']
    pred,clip,err=project(a,full=full)
    over=(norm(center(z-x))>.070+1e-10)|(np.sqrt(x.shape[1])*abs((z-x).mean(1))>.024+1e-10)
    v=norm(pred['joint']-x)
    if not over.any():assert max(v-err)<1e-9
    within=err<=.300+1e-10
    row=dict(steps=len(x),updates=int(sum(ok)),held=int(sum(~ok)),connected=int(sum(geo['good'])),
             nominal_updates=int(sum(ok&within)),nominal_states=int(sum(within)),input_miss=int(sum(over)),
             clip=int(sum((clip<1-1e-10)&ok)),viol=int(sum(v>.3+1e-10)),
             bound_peak_mm=1000*max(err),peak_mm=1000*max(v),end_mm=1000*v[-1],
             all_mm=1000*rms(v),node_mm=1000*rms(v[-40:])/np.sqrt(x.shape[1]))
    for name,y in pred.items():
        e=norm(y-x)
        row[name]=1000*rms(e[-40:])
        if not over.any() and name in ['separate','add','flat','time','ref','low6'] and ok.all():
            assert max(e)<=.3+1e-9
    return row
