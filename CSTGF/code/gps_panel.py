"""Small, format-specific reader for the dated GPS C1C replay. No positioning.
Validate SHA-256 before parsing. Times are seconds of the GPS day in input files.
Algorithms: Hatanaka CRINEX 3, GPS broadcast equations, SP3 interpolation.
"""
import csv, gzip, hashlib, json, math, re
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'results'
SITES='BRST BRUX WTZR MATE VILL DYNG'.split()
C0=299792458.
WE=7.2921151467e-5

def file(day,pattern):
    f,=DATA.rglob(f'*202400{day}0000*{pattern}.gz')
    return f

def verify():
    sources=json.loads((DATA/'gps/sources.json').read_text())
    assert len(sources)==18
    for src in sources:
        assert hashlib.sha256((DATA/src['name']).read_bytes()).hexdigest()==src['sha256']

def sow_time(hms):
    h,m,s=map(float,hms)
    t=3600*h+60*m+s
    assert t%30==0 and 0<=t<86400
    return int(t)

def codes(day,site,stats):
    f,=(DATA/'gps').glob(f'{site}*202400{day}0000*MO.crx.gz')
    out={}
    state={}
    stamp=''
    last=-1
    njump=nepoch=ncode=narcs=0
    prev={}
    maxspeed=0.
    with gzip.open(f,'rt',encoding='ascii',errors='strict') as fh:
        gps=False
        for line in fh:
            if line.startswith('G ') and 'SYS / # / OBS TYPES' in line:
                assert line.split()[2]=='C1C'
                gps=True
            if 'RCV CLOCK OFFS APPL' in line:assert int(line[:6])==0
            if 'END OF HEADER' in line:break
        assert gps
        for raw in fh:
            line=raw.rstrip('\r\n')
            if line.startswith('>'):
                stamp=line
                state.clear()
            else:
                chars=list(stamp.ljust(len(line)))
                for j,c in enumerate(line):
                    if c!=' ':chars[j]=' ' if c=='&' else c
                stamp=''.join(chars)
            q=stamp[:35].split()
            assert q[0]=='>' and list(map(int,q[1:4]))==[2024,1,day] and int(q[7])==0,(site,stamp)
            t=sow_time(q[4:7])
            assert t>last
            nepoch+=1
            last=t
            n=int(q[8])
            next(fh)  # optional epoch clock field. Use product AR, not two corrections.
            current={}
            for j in range(n):
                name=stamp[41+3*j:44+3*j]
                line=next(fh).rstrip('\r\n')
                if not name.startswith('G'):continue
                g='G%02d'%int(name[1:])
                token=line.partition(' ')[0]
                if not token:continue
                if '&' in token:
                    order,word=map(int,token.split('&'))
                    d=[word]
                    narcs+=1
                else:
                    order,old=state[g]
                    r=min(order,len(old))
                    d=old[:r]+[int(token)]
                    for k in range(r-1,-1,-1):d[k]+=d[k+1]
                current[g]=(order,d)
                p=d[0]/1000.
                assert 1.8e7<p<3.0e7,(site,t,g,p)
                ncode+=1
                if g in prev and t==prev[g][0]+30:
                    speed=abs(p-prev[g][1])/30
                    maxspeed=max(speed,maxspeed)
                    njump+=int(speed>1500)
                prev[g]=(t,p)
                if t%300==0:out[t,g]=p
            state=current
    stats[site]=dict(epochs=nepoch,C1C=ncode,absolute_starts=narcs,grid=len(out),
                     jumps_over_1500_mps=njump,max_code_speed=maxspeed)
    return out

def clocks(day):
    pos={}
    rx=defaultdict(dict)
    sat=defaultdict(dict)
    with gzip.open(file(day,'CLK.CLK'),'rt') as fh:
        for s in fh:
            if 'SOLN STA NAME / NUM' in s:
                q=s[:60].split()
                pos[q[0]]=np.array(list(map(float,q[-3:])))/1000.
            if 'END OF HEADER' in s:break
        for s in fh:
            if not s.startswith(('AR ','AS G')):continue
            q=s.split()
            assert list(map(int,q[2:5]))==[2024,1,day]
            t=sow_time(q[5:8])
            (rx if q[0]=='AR' else sat)[q[1]][t]=float(q[9])
    return pos,rx,sat

def nav(day):
    messages=defaultdict(list)
    with gzip.open(file(day,'MN.rnx'),'rt') as fh:
        for s in fh:
            if not re.match(r'^G\d\d ',s):continue
            v=[]
            for k in range(7):
                row=next(fh)
                for j in range(4):
                    word=row[4+j*19:23+j*19].strip()
                    v.append(float(word.replace('D','E')) if word else np.nan)
            if v[21]==0 and v[18]==2295 and np.isfinite(v[24]):
                messages[s[:3]].append(v)
    return messages

def sp3(day):
    positions=defaultdict(dict)
    with gzip.open(file(day,'ORB.SP3'),'rt') as fh:
        for line in fh:
            if line.startswith('*  '):
                q=line.split()
                assert list(map(int,q[1:4]))==[2024,1,day]
                t=sow_time(q[4:7])
            if line.startswith('PG'):
                p=np.array(list(map(float,line.split()[1:4])))*1000
                if np.linalg.norm(p)>1e7:positions[line[1:4]][t]=p
    return positions

def precise(points,t0,t,half=4):
    k=round(t0/900)
    offsets=np.arange(-half,half+1)
    block=np.stack([points[900*(k+j)] for j in offsets])
    u=t/900-k
    d=offsets[:,None]-offsets
    np.fill_diagonal(d,1)
    a=(u[:,None,None]-offsets)/d
    a[:,np.arange(len(d)),np.arange(len(d))]=1.
    return np.prod(a,axis=2)@block

def broadcast(v,t,relativity=False):
    dt=t-v[8]
    a=v[7]**2
    M=v[3]+(np.sqrt(3.986005e14/a**3)+v[2])*dt
    E=M.copy()
    for _ in range(8):E=M+v[5]*np.sin(E)
    assert np.max(abs(E-M-v[5]*np.sin(E)))<1e-12
    if relativity:
        return -2*np.sqrt(3.986005e14*a)*v[5]*np.sin(E)/(C0*C0)
    phi=np.arctan2(np.sqrt(1-v[5]**2)*np.sin(E),np.cos(E)-v[5])+v[14]
    c,s=np.cos(2*phi),np.sin(2*phi)
    u=phi+v[4]*c+v[6]*s
    r=a*(1-v[5]*np.cos(E))+v[13]*c+v[1]*s
    i=v[12]+v[16]*dt+v[9]*c+v[11]*s
    O=v[10]+(v[15]-WE)*dt-WE*v[8]
    x,y=r*np.cos(u),r*np.sin(u)
    return np.stack([x*np.cos(O)-y*np.cos(i)*np.sin(O),x*np.sin(O)+y*np.cos(i)*np.cos(O),y*np.sin(i)],1)

def rotate(p,delay):
    c,s=np.cos(WE*delay),np.sin(WE*delay)
    x,y,z=p.T
    return np.stack([c*x+s*y,c*y-s*x,z],1)

def norm(p):return np.linalg.norm(p,axis=-1)

def day_panel(day):
    stats={}
    code=[codes(day,site,stats) for site in SITES]
    common=sorted(set.intersection(*(set(g) for g in code)))
    p,rx,sv=clocks(day)
    xyz=np.stack([p[site] for site in SITES])
    up=xyz/norm(xyz)[:,None]
    br=nav(day)
    pr=sp3(day)
    cnt=Counter()
    check=[]
    ok=defaultdict(dict)
    for t,g in common:
        if not (4500<=t<=81000):
            cnt['without_centered_window']+=1
            continue
        if any(t not in rx[k] for k in SITES) or any(h not in sv[g] for h in [t-30,t]):
            cnt['clock']+=1
            continue
        dr=np.array([rx[k][t] for k in SITES])
        tr=t-dr
        w=86400*day+tr
        records=[v for v in br[g] if v[24]<=min(w)-.1 and max(abs(w-.08-v[8]))<=7200]
        if not records:
            cnt['navigation']+=1
            continue
        v=max(records,key=lambda v:v[24])
        dt=np.full(len(SITES),.08)
        for _ in range(4):
            b=rotate(broadcast(v,w-dt),dt)
            rho=norm(b-xyz)
            dt=rho/C0
        if max(abs(w-dt-v[8]))>7200 or min(w-dt)<v[24]:
            cnt['navigation']+=1
            continue
        el=np.sum((b-xyz)*up,axis=1)/rho
        if min(el)<np.sin(np.deg2rad(15)):
            cnt['elevation']+=1
            continue
        tx=tr-dt
        try:
            r=precise(pr[g],t,tx)
            alt=precise(pr[g],t,tx,5)
        except KeyError:
            cnt['orbit']+=1
            continue
        ds=sv[g][t]+(sv[g][t-30]-sv[g][t])*(t-tx)/30
        assert np.all((t-tx>0)&(t-tx<30))
        raw=np.array([row[t,g] for row in code])
        x=norm(rotate(r,dt)-xyz)-rho
        # The periodic eccentricity term is separate from the IGS AS offset.
        rel=broadcast(v,w-dt,True)
        z=raw+C0*(ds+rel-dr)-rho
        # Check against an independent finite-difference SP3 velocity.
        vel=(precise(pr[g],t,tx+.5)-precise(pr[g],t,tx-.5))
        relcheck=-2*np.sum(r*vel,axis=1)/(C0*C0)
        check.append(max(norm(r-alt)))
        ok[g][t]=np.column_stack((xyz,raw,dr,ds,rho,x,z,el,dt,norm(r-alt),rel,C0*(rel-relcheck)))
    rows=[]
    arc=0
    for g,passes in sorted(ok.items()):
        times=np.array(sorted(passes))
        for span in np.split(times,np.where(np.diff(times)>300)[0]+1):
            if len(span)<4:
                cnt['short']+=len(span)
                continue
            arc+=1
            for t in span:
                for site,a in zip(SITES,passes[t]):
                    rows.append([day,arc,g,t,site,*a])
    assert rows and len(rows)//6+sum(cnt.values())==len(common)
    stats.update(common_grid=len(common),dropped=dict(cnt),passes=arc,epochs=len(rows)//6,
                 max_orbit_interp_difference_m=max(check))
    print(day,arc,len(rows)//6,dict(cnt),max(check),flush=True)
    return rows,stats

def main():
    verify()
    meta={}
    with (OUT/'gps_codes.csv').open('w',newline='') as fh:
        writer=csv.writer(fh)
        writer.writerow('day arc satellite seconds site X Y Z code_m AR_s AS_s broadcast_m target_m residual_m sin_elevation flight_s interp_check_m rel_s rel_check_m'.split())
        for day in [1,2]:
            rows,meta[day]=day_panel(day)
            writer.writerows(rows)
    (OUT/'gps_decoding.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':main()
