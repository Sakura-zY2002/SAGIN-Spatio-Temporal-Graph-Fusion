"""Offline paired experiment. Run from a clean copy with Python >=3.10, NumPy and SciPy."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv, json, sys, hashlib
import numpy as np
import scipy
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.signal import lfilter
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
N,T,B=24,120,20
C=.024
cases=['white','ar','smooth','separated','isotropic']
methods=['raw','temporal','mean','blend','frozen','heat','resolvent','timefit','graphfit','guardtime','guardgraph','flatguard']
I=np.eye(N)
def unit(A):
    return A/np.linalg.norm(A,axis=-1,keepdims=True)
def centered(A):
    return A-A.mean(axis=-1,keepdims=True)
def graph(p):
    d=cdist(p,p)
    m=minimum_spanning_tree(d).toarray()
    A=((d<=.42)|(m>0)|(m.T>0)).astype(float)
    L=np.diag(A.sum(1))-A
    lam,V=np.linalg.eigh(L)
    assert lam[1]>1e-9
    return L*(2/lam[-1]),lam[1:]*(2/lam[-1]),V[:,1:]
# Fix base-plane orientations as well as ambiguous high-pass cutoffs.
# The fixture contains simulated eigenvectors only. Laplacians and spectra
# are recomputed. Repeated eigenvalues do not define a unique eigenbasis.
BASES, BLOCKS = {}, {}
fixture=ROOT/'fixtures/modes.npz'
if fixture.is_file():
    with np.load(fixture,allow_pickle=False) as z:
        BASES=dict(zip(z['seeds'],z['bases']))
        BLOCKS=dict(zip(map(tuple,z['keys']),z['blocks']))

def check_basis(L,lam,V):
    assert np.max(abs(L@V-V*lam)) < 1e-9
    assert np.max(abs(V.T@V-np.eye(N-1))) < 1e-9

def topology(seed):
    rng=np.random.default_rng(seed)
    p=rng.random((N,2))
    graphs=[graph(np.clip(p+rng.normal(0,.035,(N,2)),0,1)) for _ in range(T//B)]
    base=graph(p)
    if seed in BASES:
        base=base[:2]+(BASES[seed],)
        check_basis(*base)
        for j,(L,v,V) in enumerate(graphs):
            if (seed,j) in BLOCKS:
                graphs[j]=(L,v,BLOCKS[seed,j])
                check_basis(*graphs[j])
    return base,[np.stack(z) for z in zip(*graphs)]
def params(case):
    return (.02,.20,.20,.090,0.) if case in cases[:2] else (.20,.05,.80,.300,.002)
def draw(seed,case,topo,complete_high=False):
    rng=np.random.default_rng(seed)
    X,d,k,cap,drift=params(case)
    base,(L,l,V)=topo
    if case in ['smooth','separated']:
        U=base[2][:,:2]
    else:
        U=np.linalg.qr(centered(rng.normal(size=(2,N))).T)[0]
    angle=rng.uniform(0,2*np.pi)+np.arange(T)*drift/X
    x=X*np.stack((np.cos(angle),np.sin(angle)),1)@U.T
    a=0 if case=='white' else .98
    e=rng.normal(size=(T,N))
    e[1:]*=np.sqrt(1-a*a)
    e=lfilter([1],[1,-a],e,axis=0)
    if case=='separated':
        H=V[:,:,-12:]
        if complete_high:
            H=V*(l>=l[:,11:12]-1e-10)[:,None,:]
        e=np.einsum('bij,btj->bti',H@H.transpose(0,2,1),e.reshape(-1,B,N)).reshape(T,N)
    bias=d*unit(centered(e))
    noise=.02*unit(centered(rng.normal(size=(T,N))))
    common=(.02+.004*rng.choice([-1,1],(T,1)))/np.sqrt(N)
    z=x+bias+noise+common
    assert np.max(np.linalg.norm(np.diff(x,axis=0),axis=1))<=drift+1e-11
    return x,z
def apply(A,X):
    return np.einsum('bij,btj->bti',A,X.reshape(-1,B,N)).reshape(T,N)
def features(L,z):
    q=centered(z)
    F=[]
    for h in range(3):
        f=q[np.maximum(np.arange(T)-h,0)]
        F.append(f)
        F.append(apply(I-L/2,f))
        F.append(apply(I-L/2,F[-1]))
    return np.stack(F,-1)
def train(fam):
    G=np.zeros((9,9));b=np.zeros(9)
    for i in range(100):
        seed=100000+1000*fam+i
        topo=topology(seed)
        x,z=draw(seed+10000,cases[i%5],topo)
        M=features(topo[1][0],z).reshape(-1,9)
        G+=M.T@M
        b+=M.T@x.ravel()
    def fit(idx):
        w=np.zeros(9)
        w[idx]=np.linalg.solve(G[np.ix_(idx,idx)]+.001*np.eye(len(idx)),b[idx])
        return w
    return fit([0,3,6]),fit(list(range(9)))
def support(k,l,r,x):
    # Maximum of two weighted square roots on a line segment.
    u=k*k-l*l
    v=(1-l)**2-(1-k)**2
    den=r*r*u*u*v+x*x*v*v*u
    p=np.clip((r*r*u*u*(1-l)**2-x*x*v*v*l*l)/np.maximum(den,1e-30),0,1)
    return r*np.sqrt(l*l+p*u)+x*np.sqrt((1-l)**2-p*v)
def guard(anchor,candidate,k,l,r,X,E,delta):
    D=1-l
    J=support(k,l,r,X)
    assert (J<=k*r+D*X+1e-10).all()
    reserve=np.sqrt((E-delta)**2-C**2)-J
    assert reserve.min()>=0
    diff=centered(candidate-anchor)
    norm=np.linalg.norm(diff,axis=1)
    m=np.minimum(1,np.repeat(reserve,B)/np.maximum(norm,1e-12))
    return anchor+m[:,None]*diff,m
def evaluate(topo,seed,case,weights,verify):
    X,d,k,E,delta=params(case)
    base,(L,l,V)=topo
    x,z=draw(seed,case,topo)
    p=z.mean(axis=1,keepdims=True)
    q=z-p
    gain=1/(1+(1/k-1)*l/l[:,:1])
    S=(V*gain[:,None,:])@V.transpose(0,2,1)
    H=(V*(k**(l/l[:,:1]))[:,None,:])@V.transpose(0,2,1)
    A=I+(1/k-1)*base[0]/base[1][0]
    fixed=np.linalg.solve(A,z.T).T
    s=p+apply(S,q)
    flat=p+k*q
    time,learn=[p+centered(features(L,z)@w) for w in weights]
    low=gain[:,-1]
    r=d+.02
    tg,tm=guard(s,time,k,low,r,X,E,delta)
    gg,gm=guard(s,learn,k,low,r,X,E,delta)
    fg,fm=guard(flat,time,k,np.full(len(l),k),r,X,E,delta)
    inputs=np.stack([z,z,np.broadcast_to(p,z.shape),flat,fixed,p+apply(H,q),s,time,learn,tg,gg,fg])
    # All signals use the offset coordinate system in which the known baseline is zero.
    Y=lfilter([.5],[1,-.5],inputs,axis=1)
    Y[0]=z
    err=np.linalg.norm(Y-x,axis=-1)
    J=support(k,low,r,X)
    if verify:
        for j,lo in enumerate(low):
            def obj(t):
                return -(r*np.sqrt(t*k*k+(1-t)*lo*lo)+X*np.sqrt(t*(1-k)**2+(1-t)*(1-lo)**2))
            sol=minimize_scalar(obj,bounds=(0,1),method='bounded',options={'xatol':1e-12})
            assert abs(J[j]+min(sol.fun,obj(0),obj(1)))<1e-8
            sl=s[j*B:(j+1)*B]
            actual=np.linalg.solve(I+(1/k-1)*L[j]/l[j,0],z[j*B:(j+1)*B].T).T
            assert np.max(abs(sl-actual))<1e-10
        y=np.zeros_like(x[0])
        for j in range(T):
            y=(y+gg[j])/2
            assert np.max(abs(y-Y[10,j]))<1e-10
    assert max(err[9:].max(),err[6].max())<=E+1e-10
    assert err[6].max()<=max(X,np.hypot(C,J.max())+delta)+1e-10
    vals=[np.sqrt(np.mean(err[:,-40:]**2,1)),err.max(1)]
    out={n:float(v) for names,a in zip([methods,['peak_'+m for m in methods]],vals) for n,v in zip(names,a)}
    out.update(gate=float((gm<1-1e-12).mean()),timegate=float((tm<1-1e-12).mean()),avg_m=float(gm.mean()),E=E,
               additive=float(C+k*r+(1-low.min())*X+delta),orth=float(np.hypot(C,k*r+(1-low.min())*X)+delta),
               joint=float(np.hypot(C,J.max())+delta),D=float(1-low.min()),slack=float(E-err[10].max()))
    return out
def main():
    OUT.mkdir(exist_ok=True)
    version=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    rows=[];coefs=[]
    for f in range(5):
        w=train(f);coefs.append(np.array(w).tolist())
        for i in range(100):
            gseed=200000+f*1000+i
            topo=topology(gseed)
            for j,name in enumerate(cases):
                obs=gseed+10000*(j+1)
                rows.append(dict(case=name,family=f,graph=gseed,obs=obs,**evaluate(topo,obs,name,w,i<5)))
        print('completed family',f,flush=True)
    with (OUT/'trials.csv').open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    res={'software':version,'weights':coefs}
    rng=np.random.default_rng(900001)
    idx=(rng.integers(100,size=(10000,5,100))+100*np.arange(5)[None,:,None]).reshape(10000,-1)
    for name in cases:
        rr=[r for r in rows if r['case']==name]
        def vec(key):return np.array([r[key] for r in rr])
        d={k:float(vec(k).mean()) for k in list(rr[0])[4:]}
        for key in methods:
            a=vec('guardgraph')-vec(key)
            d[key+'_contrast']=[float(a.mean()),*np.percentile(a[idx].mean(1),[2.5,97.5]).tolist(),int(sum(a<0))]
            d[key+'_exceed']=int(sum(vec('peak_'+key)>d['E']+1e-10))
        d['worst_guard']=float(vec('peak_guardgraph').max())
        d['worst_resolvent']=float(vec('peak_resolvent').max())
        res[name]=d
        print(name,{k:round(d[k],6) for k in methods+['gate','joint','worst_guard']},flush=True)
    (OUT/'study.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
