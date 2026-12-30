"""Projection ablations, matched test streams, inverse budgets and objective controls."""
import csv
import json
import numpy as np
from scipy.optimize import minimize_scalar
import torch
import nonlinear as net
import paired_study as a

OUT = a.OUT
LABELS = a.cases
BATCH = 2
# Exact causal averaging on a sequence with zero initial state.
step = torch.arange(a.T)
decay = torch.tril(0.5 ** (1 + step[:,None] - step[None,:]).float().clamp_min(0))


def radius(k, low, r, x):
    """Independent weighted Cauchy calculation, including endpoint optima."""
    q = (k+low)/2
    h = 1-q
    interior = np.sqrt((r*r*q+x*x*h)*(1+(k-low)**2/(4*q*h)))
    return np.where(r*q*(1-low) <= x*h*low, r*low+x*(1-low),
                    np.where(r*q*(1-k) >= x*h*k, r*k+x*(1-k), interior))


def inverse(k, low, x, budget):
    """Return NaN if no nonnegative disturbance fits. Bisection on exact radius."""
    if budget < x*(1-low):
        return np.nan
    left,right = 0.,budget/k
    for _ in range(60):
        m = .5*(left+right)
        if radius(k,low,m,x) <= budget:
            left = m
        else:
            right = m
    def loss(t):
        return (budget-x*np.hypot((1-k)*np.cos(t),(1-low)*np.sin(t)))/np.hypot(k*np.cos(t),low*np.sin(t))
    result=minimize_scalar(loss,bounds=(0,np.pi/2),method='bounded',options={'xatol':1e-12})
    assert abs(min(result.fun,loss(0.),loss(np.pi/2))-left)<1e-9
    return left


def reference(top,z,case):
    X,d,k,E,drift = a.params(case)
    L,l,_ = top[1]
    mat = a.I+(1/k-1)*L/l[:,0,None,None]
    q = a.centered(z)
    ref = np.linalg.solve(mat,q.reshape(-1,a.B,a.N).transpose(0,2,1)).transpose(0,2,1).reshape(a.T,a.N)
    low = 1/(1+(1/k-1)*l[:,-1]/l[:,0])
    J = radius(k,low,d+.020,X)
    assert np.max(abs(J-a.support(k,low,d+.020,X)))<1e-11
    return ref,low,J


def train_pair(f, temporal=False):
    """Same optimizer updates and batch order. Only the loss location changes."""
    train=[]
    for i in range(100):
        seed=100000+1000*f+i
        top=a.topology(seed)
        case=LABELS[i%5]
        x,z=a.draw(seed+10000,case,top)
        ref,_,J=reference(top,z,case)
        X,d,k,E,drift=a.params(case)
        s=np.repeat(np.sqrt((E-drift)**2-a.C**2)-J,a.B)
        train.append((a.features(top[1][0],z),x,ref,s[:,None],z.mean(1,keepdims=True)))
    feats,truth,refs,cap,mean=[torch.tensor(25*np.stack(arr),dtype=torch.float32) for arr in zip(*train)]
    if temporal:
        feats=feats[:,:,:,[0,3,6]]
    models=[]
    for post in (False,True):
        torch.manual_seed(660000+f)
        model=torch.nn.Sequential(torch.nn.Linear(feats.shape[-1],16),torch.nn.ReLU(),torch.nn.Linear(16,1))
        optim=torch.optim.Adam(model.parameters(),lr=.005)
        generator=torch.Generator().manual_seed(440000+f)
        for _ in range(20):
            for ids in torch.randperm(len(train),generator=generator).split(BATCH):
                optim.zero_grad()
                y=model(feats[ids]).squeeze(-1)
                y=y-y.mean(-1,keepdim=True)
                if post:
                    diff=y-refs[ids]
                    m=(cap[ids]/diff.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1.)
                    y=decay@(mean[ids]+refs[ids]+m*diff)
                loss=(y-truth[ids]).square().mean()
                loss.backward()
                optim.step()
        models.append(model.eval())
    return models


def draw_test(split,seed,j,top):
    if split=='fresh' and j==4:
        # Preserve angle, noise, bias, graph and starting phase in the S/I pair.
        x,z=a.draw(seed+30000,'smooth',top)
        U=np.linalg.qr(a.centered(np.random.default_rng(seed+400000).normal(size=(2,a.N))).T)[0]
        new=(x@top[0][2][:,:2])@U.T
        assert np.allclose(np.linalg.norm(new,axis=1),.2)
        assert np.linalg.norm(np.diff(new,axis=0),axis=1).max()<=.002+1e-10
        return new,new+(z-x)
    return a.draw(seed+10000*(j+1),LABELS[j],top)


def sweep(g, ref, x, cm, J, delta):
    # Same trajectories and proposal at each tolerance. No retuning.
    mm=np.arange(210,301,10)
    s=np.sqrt((mm[:,None]/1000-delta)**2-a.C**2)-J
    assert np.all(s>=0)
    diff=g-ref
    r=np.linalg.norm(diff,axis=-1)
    scale=np.minimum(1,np.repeat(s,a.B,axis=1)/np.maximum(r[None,:],1e-14))
    y=a.lfilter([.5],[1,-.5],cm+ref+scale[:,:,None]*diff,axis=1)
    e=1000*np.linalg.norm(y-x,axis=2)
    peak=e.max(axis=1)
    assert np.all(peak<=mm+1e-7)
    return np.stack([mm,np.sqrt(np.mean(e[:,-40:]**2,1)),100*np.mean(scale<1-1e-10,1),peak],axis=1)


def simulate(f,baseline,sweeps):
    models=net.fit(f,False)
    raw,post=train_pair(f)
    with torch.no_grad():
        for split,offset in [('original',200000),('fresh',300000)]:
            for i in range(100):
                seed=offset+1000*f+i
                top=a.topology(seed)
                for j,case in enumerate(LABELS):
                    x,z=draw_test(split,seed,j,top)
                    X,d,k,E,delta=a.params(case)
                    R=d+.020
                    q=a.centered(z)
                    cm=z.mean(axis=1,keepdims=True)
                    ref,low,J=reference(top,z,case)
                    feats=torch.tensor(25*a.features(top[1][0],z),dtype=torch.float32)
                    def proposal(model,idx):
                        return a.centered(model(feats[:, :, idx]).squeeze(-1).double().numpy()/25)
                    g=proposal(models[1][1],models[1][0])
                    t=proposal(models[0][1],models[0][0])
                    b=np.sqrt((E-delta)**2-a.C**2)
                    s=b-J
                    row={'split':split,'family':f,'graph':seed,'case':case,
                         'margin_min_mm':1000*min(s),'lambda_ratio':max(top[1][1][:,-1]/top[1][1][:,0])}
                    def evaluate(key,anchor,allow,candidate=g,tol=E):
                        limit=np.repeat(np.broadcast_to(allow,J.shape),a.B)
                        assert min(limit)>=-1e-10
                        diff=candidate-anchor
                        r=np.linalg.norm(diff,axis=1)
                        m=np.minimum(1,np.maximum(limit,0)/np.maximum(r,1e-14))
                        corr=m[:,None]*diff
                        y=a.lfilter([.5],[1,-.5],cm+anchor+corr,axis=0)
                        err=np.linalg.norm(y-x,axis=1)
                        assert max(err)<=tol+1e-10
                        row[key]=float(1000*np.sqrt(np.mean(err[-40:]**2)))
                        row[key+'_peak']=float(1000*max(err))
                        row[key+'_clip']=float(100*np.mean(m<1-1e-10))
                        row[key+'_scale']=float(np.mean(m))
                        row[key+'_applied']=float(1000*np.linalg.norm(corr,axis=1).mean())
                    evaluate('joint',ref,s)
                    evaluate('separate',ref,b-k*R-(1-low)*X)
                    evaluate('add',ref,E-delta-a.C-k*R-(1-low)*X)
                    evaluate('flat',k*q,b-k*R-(1-k)*X)
                    endpoint=np.zeros_like(q) if X<=R else q
                    evaluate('endpoint',endpoint,0.,endpoint)
                    evaluate('temporal',ref,s,t)
                    evaluate('preloss',ref,s,proposal(raw,list(range(9))))
                    evaluate('postloss',ref,s,proposal(post,list(range(9))))
                    if split=='original':
                        v=baseline[(case,seed)]
                        for field,old in [('joint','graph_safe'),('temporal','time_safe')]:
                            assert abs(row[field]-1000*float(v[old]))<1e-6
                    if j>=2:
                        evaluate('tight',ref,np.sqrt((.210-delta)**2-a.C**2)-J,g,.210)
                        if split=='original':
                            curve=sweep(g,ref,x,cm,J,delta)
                            for index,label in [(0,'tight'),(-1,'joint')]:
                                assert abs(curve[index,1]-row[label])<1e-8
                                assert abs(curve[index,2]-row[label+'_clip'])<1e-8
                            sweeps[case].append(curve)
                        # All k are equal. The smallest low gives the largest spectral interval.
                        max_r=inverse(k,float(low.min()),X,b-.100)
                        row.update(rmax_m=max_r,clock_ns=(max_r-.020)/(.299792458*np.sqrt(a.N)),
                                   cannot_reserve=int(max_r<R),blocks_short=int(sum(s<.100)))
                        assert int(min(s)<.100)==row['cannot_reserve']
                    yield row


def summarize(rows):
    # Family-level bootstrap lets the identity of the training run vary.
    idx=np.random.default_rng(900001).integers(100,size=(10000,5,100))+np.arange(5)[None,:,None]*100
    rng=np.random.default_rng(1218)
    nested=rng.integers(5,size=(10000,5,1))*100+rng.integers(100,size=(10000,5,100))
    out={}
    for split in ['original','fresh']:
        out[split]={}
        for case in LABELS:
            sub=[r for r in rows if r['case']==case and r['split']==split]
            assert len(sub)==500
            def vec(key):
                return np.asarray([r[key] for r in sub])
            rec={k:float(vec(k).mean()) for k in sub[0] if k not in ('case','graph','family','split')}
            for k in ('add','separate','flat','endpoint','temporal','joint','preloss','postloss','tight'):
                if k not in rec:continue
                rec[k+'_peak_max']=float(max(vec(k+'_peak')))
                a0='postloss' if k=='preloss' else 'joint'
                diff=vec(a0)-vec(k)
                rec[a0+'_minus_'+k]=[float(diff.mean()),*np.percentile(diff[idx].mean((1,2)),[2.5,97.5]).tolist(),
                                    *np.percentile(diff[nested].mean((1,2)),[2.5,97.5]).tolist(),
                                    *diff.reshape(5,100).mean(1).tolist()]
            if 'clock_ns' in rec:
                for k in ['clock_ns','rmax_m','margin_min_mm']:
                    rec[k+'_range']=np.percentile(vec(k),[0,50,100]).tolist()
                low=1/(1+.25*vec('lambda_ratio'))
                b=np.sqrt(.298**2-.024**2)
                for label,allow in [('add',.298-.024-.056-.20*(1-low)),('separate',b-.056-.20*(1-low)),
                                    ('joint',vec('margin_min_mm')/1000),('flat',np.full_like(low,b-.096))]:
                    rec[label+'_reserve_pass']=int(sum(allow>=.100))
                assert rec['joint_reserve_pass']==500-sum(vec('cannot_reserve'))
                rec['rejected_sequences']=int(sum(vec('cannot_reserve')))
                rec['rejected_blocks']=int(sum(vec('blocks_short')))
            out[split][case]=rec
    return out


def main():
    with (OUT/'nonlinear.csv').open() as fp:
        baseline={(v['case'],int(v['graph_seed'])):v for v in csv.DictReader(fp)}
    rows=[]
    sweeps={k:[] for k in LABELS[2:]}
    for f in range(5):
        rows.extend(simulate(f,baseline,sweeps))
        print('Completed projection controls for fit',f,flush=True)
    with (OUT/'sensitivity.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['case','tolerance_mm','score_mm','clip_percent','peak_mm'])
        for k,v in sweeps.items():
            assert len(v)==500
            avg=np.mean(v,axis=0)
            avg[:,3]=np.max(v,axis=0)[:,3]
            w.writerows([[k,*r] for r in avg])
    with (OUT/'budgets.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'budgets.json').write_text(json.dumps(summarize(rows),indent=2))


if __name__=='__main__':
    main()
