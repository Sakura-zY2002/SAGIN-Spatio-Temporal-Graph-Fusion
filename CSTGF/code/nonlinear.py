"""Nonlinear graph and temporal readouts, fixed training budget, CPU only."""
import paired_study as a
import torch
import numpy as np
import csv,json
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
def feature_block(L,z,seed,controls):
    if controls:
        # One permutation per sequence, shared by the six blocks. The reference never changes.
        order=np.random.default_rng(800000+seed).permutation(a.N)
        L=L[:,order][:,:,order]
    return a.features(L,z)

def fit(f,controls):
    feats=[];labels=[]
    for i in range(100):
        seed=100000+1000*f+i
        top=a.topology(seed)
        x,z=a.draw(seed+10000,a.cases[i%5],top)
        feats.append(feature_block(top[1][0],z,seed,controls))
        labels.append(x)
    F=torch.tensor(np.stack(feats).reshape(-1,24,9)*25,dtype=torch.float32)
    Y=torch.tensor(np.stack(labels).reshape(-1,24)*25,dtype=torch.float32)
    out=[]
    for j,ix in enumerate(([0,3,6],list(range(9)))):
        torch.manual_seed(660000+f)
        width=35 if controls and j==0 else 16
        M=torch.nn.Sequential(torch.nn.Linear(len(ix),width),torch.nn.ReLU(),torch.nn.Linear(width,1))
        opt=torch.optim.Adam(M.parameters(),lr=.005)
        g=torch.Generator().manual_seed(440000+f)
        inp=F[:,:,ix]
        for epoch in range(20):
            for ids in torch.randperm(len(Y),generator=g).split(256):
                opt.zero_grad()
                q=M(inp[ids]).squeeze(-1)
                loss=((q-q.mean(1,keepdim=True)-Y[ids])**2).mean()
                loss.backward()
                opt.step()
        out.append((ix,M))
    return out
def evaluate(f,controls):
    models=fit(f,controls)
    with torch.no_grad():
        for i in range(100):
            seed=200000+f*1000+i
            top=a.topology(seed)
            _,(L,l,V)=top
            for j,name in enumerate(a.cases):
                x,z=a.draw(seed+10000*(j+1),name,top)
                X,d,k,E,delta=a.params(name)
                G=1/(1+(1/k-1)*l/l[:,:1])
                p=z.mean(axis=1,keepdims=True)
                s=p+a.apply((V*G[:,None,:])@V.transpose(0,2,1),z-p)
                F=torch.tensor(feature_block(L,z,seed,controls)*25,dtype=torch.float32)
                row=dict(family=f,graph_seed=seed,case=name)
                for key,(ix,M) in zip(('time','graph'),models):
                    cand=p+a.centered(M(F[:,:,ix]).squeeze(-1).double().numpy()/25)
                    guarded,scale=a.guard(s,cand,k,G[:,-1],d+.02,X,E,delta)
                    row[key+'_clip']=float(np.mean(scale<1-1e-12))
                    for label,inp in [(key,cand),(key+'_safe',guarded)]:
                        y=a.lfilter([.5],[1,-.5],inp,axis=0)
                        err=np.linalg.norm(y-x,axis=1)
                        row[label]=float(np.sqrt(np.mean(err[-40:]**2)))
                        row[label+'_peak']=float(max(err))
                        row[label+'_exceed']=int(max(err)>E+1e-10)
                    assert row[key+'_safe_exceed']==0
                yield row
def main(controls=False):
    prefix="controls" if controls else "nonlinear"
    a.OUT.mkdir(exist_ok=True)
    rows=[]
    for f in range(5):
        rows.extend(evaluate(f,controls))
        print('completed',f,flush=True)
    with (a.OUT/(prefix+'.csv')).open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    out={'torch':str(torch.__version__)}
    rng=np.random.default_rng(900001)
    idx=(rng.integers(100,size=(10000,5,100))+100*np.arange(5)[None,:,None]).reshape(10000,-1)
    for name in a.cases:
        r=[v for v in rows if v['case']==name]
        d={key:float(np.mean([v[key] for v in r])) for key in list(r[0])[3:]}
        for key in ['time_safe','graph']:
            diff=np.array([v['graph_safe']-v[key] for v in r])
            d['vs_'+key]=[float(diff.mean()),*np.percentile(diff[idx].mean(1),[2.5,97.5]).tolist()]
        out[name]=d
        print(name,d,flush=True)
    (a.OUT/(prefix+'.json')).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    if '--controls-only' not in sys.argv:
        main()
    main(True)
