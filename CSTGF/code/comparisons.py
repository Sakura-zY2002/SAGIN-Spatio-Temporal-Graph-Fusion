"""Matched losses, spectral controls and requests before clipping. All scores in mm."""
import csv,json
import numpy as np
import torch
import paired_study as a
import budget_study as b
import nonlinear as net

CUTS=(1,2,3,4,6)
RESERVES=(50,75,90,100,110,125,150)
SPLITS={'fresh':300000,'repeat':400000}
TOL=1e-10
OUT=a.OUT

def write(name,rows):
    with (OUT/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def projectors(top):
    _,lam,V=top[1]
    # Retain an entire cluster, including eigenvalues at most 1e-10 above the cutoff.
    for m in CUTS:
        mask=lam<=lam[:,m-1:m]+TOL
        yield m,((V*mask[:,None,:])@V.transpose(0,2,1)),int(sum(mask.sum(1)>m))

def score(y,x):
    e=1000*np.linalg.norm(a.lfilter([.5],[1,-.5],y,axis=0)-x,axis=-1)
    return float(np.sqrt(np.mean(e[-40:]**2))),float(max(e))

def apply(x,cm,ref,allow,u,E):
    d=u-ref
    norm=np.linalg.norm(d,axis=1)
    cap=np.repeat(allow,a.B)
    assert min(cap)>=0
    v=cm+ref+d*np.minimum(1.,cap/np.maximum(norm,1e-15))[:,None]
    result,peak=score(v,x)
    assert peak<=1000*E+1e-7
    return result,norm

def evaluate(f,archive):
    base=net.fit(f,False)
    graph=b.train_pair(f)
    time=b.train_pair(f,temporal=True)
    models={'frame':base[1],'time_frame':base[0],
            'Gpre':(list(range(9)),graph[0]),'Gpost':(list(range(9)),graph[1]),
            'Tpre':([0,3,6],time[0]),'Tpost':([0,3,6],time[1])}
    with torch.no_grad():
        for split,first in SPLITS.items():
            for i in range(100):
                seed=first+1000*f+i
                top=a.topology(seed)
                L,lam,V=top[1]
                proj=list(projectors(top))
                for j,case in enumerate(a.cases):
                    x,z=b.draw_test('fresh',seed,j,top)
                    X,d,k,E,drift=a.params(case)
                    ref,low,J=b.reference(top,z,case)
                    cm=z.mean(1,keepdims=True)
                    q=z-cm
                    budget=np.sqrt((E-drift)**2-a.C**2)
                    allowances={'joint':budget-J,'separate':budget-k*(d+.02)-(1-low)*X,
                        'add':E-drift-a.C-k*(d+.02)-(1-low)*X,
                        'flat':np.full(6,budget-k*(d+.02)-(1-k)*X)}
                    cap=allowances['joint']
                    feat=torch.tensor(25*a.features(L,z),dtype=torch.float32)
                    def read(F,ix,model):
                        return a.centered(model(F[:,:,ix]).squeeze(-1).double().numpy()/25)
                    r=dict(split=split,fit=f,graph=seed,case=case)
                    for key,(ix,model) in models.items():
                        v=read(feat,ix,model)
                        r[key],req=apply(x,cm,ref,cap,v,E)
                        if key=='frame':
                            g,request=v,req
                    for key,allow in allowances.items():
                        anchor=k*q if key=='flat' else ref
                        r[key],norm=apply(x,cm,anchor,allow,g,E)
                        limit=np.repeat(allow,a.B)
                        r[key+'_clips']=int(sum(norm>limit+1e-12))
                        r[key+'_applied']=float(1000*np.minimum(norm,limit).mean())
                        r[key+'_min']=float(1000*min(allow))
                    assert r['frame']==r['joint']
                    r['average']=score(z,x)[0]
                    r['broadcast']=score(cm,x)[0]
                    r['endpoint']=r['broadcast'] if X<=d+.02 else r['average']
                    for m,P,count in proj:
                        r['low'+str(m)]=apply(x,cm,ref,cap,a.apply(P,q),E)[0]
                        r['ties'+str(m)]=count
                    r['high_ties']=int(sum(lam[:,11]-lam[:,10]<TOL))
                    r['full_high']=r['frame']
                    if case=='separated' and r['high_ties']:
                        xx,zz=a.draw(seed+40000,case,top,complete_high=True)
                        assert np.allclose(x,xx)
                        rf=b.reference(top,zz,case)[0]
                        vv=read(torch.tensor(25*a.features(L,zz),dtype=torch.float32),*models['frame'])
                        r['full_high']=apply(x,zz.mean(1,keepdims=True),rf,cap,vv,E)[0]
                    r['request_mean']=float(request.mean()*1000)
                    for t in RESERVES:
                        ask=request>=t/1000
                        short=np.repeat(cap<t/1000,a.B)
                        r['demand'+str(t)]=int(sum(ask))
                        r['overlap'+str(t)]=int(sum(ask&short))
                    if split=='fresh':
                        prev=archive[(seed,case)]
                        for key,old in [('joint','joint'),('separate','separate'),('flat','flat'),('add','add'),('time_frame','temporal'),('Gpre','preloss'),('Gpost','postloss'),('endpoint','endpoint')]:
                            assert abs(r[key]-float(prev[old]))<1e-6,(seed,case,key)
                        assert abs(float(prev['joint_clip'])*1.2-r['joint_clips'])<1e-6
                    yield r

def summarize(rows):
    rng=np.random.default_rng(1218)
    idx=100*rng.integers(5,size=(10000,5,1))+rng.integers(100,size=(10000,5,100))
    summary={}
    for split in SPLITS:
        stats=summary[split]={}
        for case in a.cases:
            group=[r for r in rows if r['case']==case and r['split']==split]
            assert len(group)==500 and all(r['fit']==i//100 for i,r in enumerate(group))
            v=lambda key:np.array([r[key] for r in group])
            res=stats[case]={k:float(v(k).mean()) for k in group[0] if k not in ('graph','split','case','fit') and not k.startswith(('demand','overlap'))}
            res['totals']={k:int(v(k).sum()) for k in group[0] if k.endswith('_clips') or k.startswith(('ties','high_ties'))}
            res['thresholds']={}
            for t in RESERVES:
                ask,miss=v('demand'+str(t)),v('overlap'+str(t))
                res['thresholds'][t]=dict(request_frames=int(ask.sum()),overlap_frames=int(miss.sum()),
                    request_sequences=int(sum(ask>0)),overlap_sequences=int(sum(miss>0)),
                    **{k:int(sum(v(k+'_min')>=t)) for k in ('joint','separate','flat','add')})
            for l,r in [('Gpost','Tpost'),('Gpre','Tpre'),('Gpost','low6'),('Gpost','endpoint'),
                        ('joint','separate'),('joint','flat'),('full_high','frame')]:
                diff=v(l)-v(r)
                ci=np.percentile(diff[idx].mean((1,2)),[2.5,97.5])
                res[l+'_minus_'+r]=dict(delta=float(diff.mean()),interval=ci.tolist(),fits=diff.reshape(5,100).mean(1).tolist(),
                    wins=int(sum(diff< -1e-6)),ties=int(sum(abs(diff)<=1e-6)),max_abs=float(max(abs(diff))))
        assert all(stats[k]['thresholds'][100]['joint']==stats['smooth']['thresholds'][100]['joint']for k in a.cases[2:])
    return summary

if __name__=='__main__':
    with (OUT/'budgets.csv').open() as fp:
        old={(int(r['graph']),r['case']):r for r in csv.DictReader(fp) if r['split']=='fresh'}
    rows=[]
    for f in range(5):
        rows.extend(evaluate(f,old))
        print('Matched readouts and spectral controls, fit',f,flush=True)
    write('comparisons.csv',rows)
    (OUT/'comparisons.json').write_text(json.dumps(summarize(rows),indent=2))
