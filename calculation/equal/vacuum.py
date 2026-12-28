"""Vacuum, temporary fill, removal and lightweight permanent embankment.
Stress increments in kPa, time in days, x and depth in m. No permanent
vacuum. The reload stiffness is a test requirement, not a measured parameter.
"""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import splu
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'biot'))
from coupled import block
from geo import element, S, M, gw, k, YEAR
def write(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def ramp(t,t1,t2):return max(0.,min(1.,(t-t1)/(t2-t1)))
PEAK=445
def loads(day,live,pressure=65.,makeup=1.50):
    v=pressure*(ramp(day,70,160)-ramp(day,PEAK,481))
    # The 0.5 m pad and eight temporary 0.25 m lifts, continuously distributed in each interval.
    ht=.50*ramp(day,12,32)+2*ramp(day,170,234)-1.50*ramp(day,PEAK,481)
    lev=7.*makeup*ramp(day,481,505)
    core=5*ramp(day,505,585)
    # Subtract the 0.80 m pavement recess as the top 0.80 m of inclined protection is placed.
    q= -7.*max(0.,core-4.2)+16.8*ramp(day,614,634)+2.4*ramp(day,717,725)+10.*live
    return ht,core,lev,q,v
def parts(key):
    h,c,g,q,_=key
    return (('trap',h,19.),('trap',1+c,7.),('trap',1.,-7.),('rect',28.,g),('rect',18.,q))
def weight(key):
    return sum(((60-2*a)*a if ty=='trap' else 2*a)*v for ty,a,v in parts(key))
def qx(x,key):
    return sum((np.clip((30-x)/2.,0,a) if ty=='trap' else (x<a))*v for ty,a,v in parts(key))
def forces(x,key):
    f=np.zeros(len(x))
    xl=x[::2][:-1];xr=x[2::2]
    for ty,a,v in parts(key):
        mid=np.clip((30-2*a) if ty=='trap' else a,xl,xr)
        for left,right in [(xl,mid),(mid,xr)]:
            for b in (-1.,1.):
                xx=.5*(left+right+b*(right-left)/np.sqrt(3))
                force=v*(np.clip((30-xx)/2,0,a) if ty=='trap' else (xx<a))*(right-left)/2
                t=(2*xx-xl-xr)/(xr-xl)
                f[0:-1:2]+=force*t*(t-1)/2
                f[1::2]+=force*(1-t*t)
                f[2::2]+=force*t*(t+1)/2
    assert abs(2*f.sum()-weight(key))<1.e-7
    return f
def rate(z,r=4.):
    dw=2*.154/np.pi
    F=np.log(1.05/dw)-.75+(r-1)*np.log(3)+np.pi*k*YEAR*z*(40-z)/100
    return 8*k*YEAR*M/gw/(1.05**2*F)
def solve(tag='design',h=1.,ratio=4.,R=4.,pre=65.,makeup=1.5,step=1.,save=False):
    nx,nz=round(75/h),round(20/h)
    x=np.arange(2*nx+1)*h/2;z=np.arange(2*nz+1)*h/2
    nu=len(x)*len(z)*2;npw=(nx+1)*(nz+1)
    ix=np.arange(0,nu,2).reshape(len(z),len(x));iz=ix+1
    ip=np.arange(npw).reshape(nz+1,nx+1)
    off=np.array([(0,0),(2,0),(2,2),(0,2),(1,0),(2,1),(1,2),(0,1),(1,1)])
    i,j=np.indices((nz,nx));j=j.ravel()[:,None];i=i.ravel()[:,None]
    eu=(ix[2*i+off[:,1],2*j+off[:,0]][:,:,None]+[0,1]).reshape(-1,18)
    ep=ip[i+[0,0,1,1],j+[0,1,1,0]]
    C,Q,H,B=element(h,h)
    cx=(j[:,0]+.5)*h;cz=(i[:,0]+.5)*h
    PP=(npw,npw)
    QQ=block(eu,ep,Q,(nu,npw));HH=block(ep,ep,H,PP)
    L=block(ep,ep,((cx<36)*rate(cz,ratio)*(S+1/M))[:,None,None]*B/S,PP)
    A=HH+L
    free=np.ones(nu,bool)
    free[ix[:,[0,-1]]]=False;free[ix[-1]]=False;free[iz[-1]]=False
    ui=np.flatnonzero(free);pi=ip[1:].ravel()
    Qr=QQ[ui][:,pi];zp=ip[0]
    ux=np.zeros(nu);p=np.zeros(npw);f=np.zeros(nu)
    records=[];snap=[];cache={};prev=0.
    road=x<=18;length=road.sum()
    peakerr=0.;forceerr=0.;balance=0.;watererr=0.
    slope=np.where((cx<36),R,1.)
    assembly=[]
    for a in (np.ones(len(cx)),slope):
        K=block(eu,eu,a[:,None,None]*C,(nu,nu))
        BS=block(ep,ep,B/a[:,None,None],PP)
        assembly.append((K,BS,K[ui][:,ui],BS[pi][:,pi]))
    Ar=A[pi][:,pi]
    seq=[(t,0) for t in np.arange(0.,730.01,step)]+[(730.,1)]+[(730+n*365/24,0) for n in range(1,241)]
    prevbranch=-1
    # Recover vertical effective stress at Gauss-cell centres, positive in compression.
    # local mids: 4=bottom, 5=right, 6=top, 7=left
    def vertical(du):
        v=du[eu]
        return -M*((v[:,13]-v[:,9])+.35/.65*(v[:,10]-v[:,14]))/h
    eff=np.zeros(len(cx));field=(cx<36)
    maxover=-1e9
    for day,jump in seq:
        live=int(day>730 or jump)
        key=loads(day,live,pre,makeup)
        dt=round((day-prev)/365,12)
        active=int(day>PEAK)
        installed=int(day>70)
        state=active+installed
        K,BS,Kr,Bs=assembly[active]
        new=np.zeros(nu)
        new[iz[0]]=forces(x,key)
        df=new-f
        dp=np.zeros(npw)
        dp[zp]=-key[-1]*(x[::2]<=36)-p[zp]
        # Solve equilibrium of increments and balance of water at end of step.
        # The volumetric source connects the soil to a negative drain pressure, not a fill force.
        r1=df+QQ@dp
        r2=BS@dp+dt*(HH@(p+dp)+installed*L@(p+dp+key[-1]))
        if prevbranch!=state:cache.clear()
        if dt not in cache:
            cache[dt]=splu(bmat([[Kr,-Qr],[-Qr.T,-Bs-dt*(Ar if installed else HH[pi][:,pi])]],format='csc'),
                             permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        sol=cache[dt].solve(np.r_[r1[ui],r2[pi]])
        du=np.zeros(nu);du[ui]=sol[:len(ui)];dp[pi]=sol[len(ui):]
        ux+=du;p+=dp
        mech=K@du-QQ@dp-df
        rad=installed*dt*(L@(p+key[-1]))
        flow=QQ.T@du+BS@dp+dt*(HH@p)+rad
        peakerr=max(peakerr,abs(mech[ui]).max())
        forceerr=max(forceerr,abs(mech[iz[-1]].sum()+df.sum()))
        watererr=max(watererr,abs(flow[pi]).max())
        balance=max(balance,abs(flow.sum()-flow[zp].sum()))
        eff+=vertical(du)*(slope if active else 1.)
        if day==PEAK:peak=eff.copy()
        if active:maxover=max(maxover,(eff-peak)[field].max())
        w=ux[iz]*1.e3
        if day==730 and not jump:ref=w[0].copy()
        dif=w[0,road]-ref[road] if live else np.zeros(length)
        rec=dict(day=day,month=day*12/365,jump=jump,height_m=key[0]+key[1],q0_kPa=qx(0.,key),
                 total_kN_m=weight(key),vacuum_kPa=key[-1],s0_mm=w[0,0],s18_mm=w[0,length-1],
                 p10_kPa=p[ip[nz//2,0]],p19_kPa=p[ip[round(19/h),0]],ux_toe_mm=ux[ix[0,round(60/h)]]*1000,
                 max_post_mm=dif.max(),xmax_m=x[dif.argmax()],min_post_mm=dif.min(),center_post_mm=dif[0],
                 edge_post_mm=dif[-1],max_side_mm=abs(du[ix[0]]).max()*1000,top_m3_m=-2*flow[zp].sum(),
                 radial_m3_m=2*rad.sum())
        records.append(rec)
        if save:snap.append((p[ip].copy(),w.copy()))
        f=new;prev=day;prevbranch=state
    assert peakerr<1.e-7 and forceerr<1.e-6 and watererr<1.e-8 and balance<1.e-7
    if save:
        write('vac_time',records)
        np.savez_compressed(ROOT/'vac_time.npz',x=x,z=z,month=[r['month'] for r in records],jump=[r['jump'] for r in records],
                        p=np.array([a for a,b in snap],dtype='f4'),settlement_mm=np.array([b for a,b in snap],dtype='f4'))
        write('vac_effective',[dict(x=cx[l],z=cz[l],peak_eff=peak[l],end_eff=eff[l],margin=peak[l]-eff[l]) for l in range(len(cx))])
    def at(day):return records[round(day/step)]
    def change(t,s):
        return at(t)['s0_mm']-at(s)['s0_mm']
    def maxdaily(k):
        a=np.array([at(i)[k] for i in range(731)])
        return abs(np.diff(a)).max()
    result=dict(case=tag,preload_end=at(PEAK)['s0_mm'],pre=at(730)['s0_mm'],d1=change(414,383),d2=change(445,414),
        before1=change(685,654),before2=change(716,685),center_maxday=maxdaily('s0_mm'),toe_maxday=maxdaily('ux_toe_mm'),
        side_maxday=max(r['max_side_mm'] for r in records[:round(730/step)+1])/step,
        post=dif.max(),x=x[dif.argmax()],stress_margin=(peak-eff)[field].min(),overshoot=maxover,
        mech=peakerr,reaction=forceerr,flux=watererr,balance=balance)
    print(tag, {k:round(float(v),5) for k,v in result.items() if k!='case'},flush=True)
    return result
if __name__=='__main__':
    cases=[solve(save=True),solve('halfday',step=.5),solve('smear',ratio=7.),solve('R3',R=3.),solve('R1',R=1.),solve('V55',pre=55.),solve('lowmake',makeup=.75),solve('V85',pre=85.),solve('fine',h=.5)]
    write('vac_cases',cases)
