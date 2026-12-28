"""Plane-strain coupled FE checks. Uses Kratos GeoMechanics mixed Q2/Q1
matrices and SciPy direct sparse solvers. Units kN,m,kPa,year. z downward.
The extra PVD sink represents radial discharge, DMM uses equal vertical strain.
"""
import sys, time
from stage import *
sys.path.insert(0,str(BASE.parent/'biot'))
from geo import element,S as S0,M as M0
from coupled import block
import scipy.sparse as sp
from scipy.sparse.linalg import splu
assert abs(S-S0)<1.e-14 and M==M0

def vert(h):
    # Contribution of uniaxial columns. No fictitious transverse frame action.
    local=np.array([[0,0],[2,0],[2,2],[0,2],[1,0],[2,1],[1,2],[0,1],[1,1]])
    T=np.zeros((18,18))
    pts,wts=np.polynomial.legendre.leggauss(3)
    for x,a in zip(pts,wts):
        for z,b in zip(pts,wts):
            l=np.array([.5*x*(x-1),1-x*x,.5*x*(1+x)])
            L=np.array([z-.5,-2*z,z+.5])
            d=l[local[:,0]]*L[local[:,1]]*2/h
            T[1::2,1::2]+=np.outer(d,d)*a*b*h*h/4
    v=np.zeros(18);v[1::2]=local[:,1]*h/2
    assert np.isclose(v@T@v,h*h)
    return T

def loading(X,key):
    # Exact quadratic boundary interpolation integrated separately on each
    # side of a pressure kink, also when the kink lies within an edge.
    P=np.zeros(len(X))
    h,d,p,v=key
    for a in range(0,len(X)-1,2):
        l,r=X[a],X[a+2]
        pts=[l]+sorted(set(t for t in (30-2*h,30-2*d,30.,18.) if l<t<r))+[r]
        for y,z in zip(pts,pts[1:]):
            for s in (-1.,1.):
                x=(y+z)/2+s*(z-y)/(2*np.sqrt(3))
                u=(2*x-l-r)/(r-l)
                P[a:a+3]+=np.array([u*(u-1)/2,1-u**2,u*(u+1)/2])*stress(x,key)*(z-y)/2
    assert abs(2*sum(P)-resultant(key))<1e-7
    return P

def run(name,kind,h=1.,step=.5,far=75.,ratio=4.,ep=EP,qw=100.,save=False,locked=False,dense=False,daily=False,schedule=None):
    start=time.time()
    nx,nz=round(far/h),round(20/h)
    x=np.linspace(0,far,2*nx+1);z=np.linspace(0,20,2*nz+1)
    nu=2*len(x)*len(z);npw=(nx+1)*(nz+1)
    ix=np.arange(0,nu,2).reshape(len(z),-1);iz=ix+1
    ip=np.arange(npw).reshape(nz+1,nx+1)
    offsets=np.array([(0,0),(2,0),(2,2),(0,2),(1,0),(2,1),(1,2),(0,1),(1,1)])
    I,J=np.indices((nz,nx))
    cx=(J.ravel()+.5)*h;cz=(I.ravel()+.5)*h
    i=I.ravel()[:,None];j=J.ravel()[:,None]
    eu=(ix[2*i+offsets[:,1],2*j+offsets[:,0]][:,:,None]+[0,1]).reshape(-1,18)
    epn=ip[i+[0,0,1,1],j+[0,1,1,0]]
    C,Q,H,B=element(h,h)
    # Area fraction of the terminal strip is integrated for the 64.5 m case.
    width=32.25 if dense else 32.
    fraction=np.clip((width-cx)/h+.5,0.,1.)
    a=(fraction*(pi*.8**2/(4*1.5**2) if dense else MIX) if kind=='mix' else np.zeros_like(cx))
    def ext(f):return f[:,None,None]
    KK=block(eu,eu,ext(1-a)*C+ext(a*ep)*vert(h),(nu,nu))
    QQ=block(eu,epn,ext(1-a)*Q,(nu,npw))
    HH=block(epn,epn,ext(1-a)*H,(npw,npw))
    BB=block(epn,epn,ext(1-a)*B,(npw,npw))
    sink=sp.csr_matrix(HH.shape)
    if kind=='pvd':
        lam=(cx<33.)*drain_rate(cz,ratio,qw)*(S+1/M)
        sink=block(epn,epn,ext(lam)*B/S,HH.shape)
    fu=np.ones(nu,dtype=bool);fu[ix[:,[0,-1]]]=False
    fu[ix[-1]]=False;fu[iz[-1]]=False
    if locked:fu[ix]=False
    ids=np.r_[np.where(fu)[0],ip[1:].ravel()+nu]
    ui=fu.nonzero()[0];pii=ip[1:].ravel()
    # Congruent blocks after homogeneous constraints.
    Kr=KK[ui][:,ui];Qr=QQ[ui][:,pii]
    Br=BB[pii][:,pii];Hr=(HH+sink)[pii][:,pii]
    def factor(dt):
        K=sp.bmat([[Kr,-Qr],[-Qr.T,-Br-dt*Hr]],format='csc')
        return splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    systems={};loads={}
    u=np.zeros(nu);p=np.zeros(npw);prev=0.
    rows=[]; snapshots=[];drain=0.;pvd=0.
    seq=list(times(kind,step))
    if dense:seq=sorted(seq+[(22.5,1)])
    if daily:
        assert kind=='mix'
        day0=np.rint(FILL*365/12).astype(int)
        lift=(day0[:,None]+np.array([-3,-1,1,3])).ravel()
        seq=[(d*12/365,0) for d in range(731)]+[(24.,1)]
        seq.extend([(m,0) for m in [21.,22.,22.5,23.]])
        seq=sorted(set(seq))+[(m,0) for m in np.arange(24.5,144.01,.5)]
        assert len(lift)==24
    if schedule is not None:
        assert not daily
        seq=sorted(schedule)
    for m,jump in seq:
        dt=round((m-prev)/12,13);key=stage(kind,m,jump)
        if daily:
            day=m*365/12
            pad=(.25*(float(day>=365)+float(day>=367)) if daily=='split' else (.5 if m>=12 else 0.))
            hh=pad+5.5*np.sum(lift<=day+1e-7)/24
            key=hh,pad,4.*(m>=23),10.*(m>24 or jump)
        if dense and (m>22.5 or (m==22.5 and (jump or daily))):
            key=(key[0],key[1],key[2]+1.9,key[3])
        if schedule is not None:
            key=schedule[m,jump]
        if key not in loads:
            f=np.zeros(nu);f[iz[0]]=loading(x,key)
            loads[key]=f
        f=loads[key]
        old=QQ.T@u+BB@p
        rhs=np.r_[f[ui],-old[pii]]
        if dt not in systems:systems[dt]=factor(dt)
        sol=np.zeros(nu+npw);sol[ids]=systems[dt].solve(rhs)
        u=sol[:nu];p=sol[nu:];prev=m
        mech=KK@u-QQ@p-f
        delta=QQ.T@u+BB@p-old
        rad=dt*(sink@p)
        water=delta+dt*(HH@p)+rad
        top=-water[ip[0]].sum()
        bal=abs(delta.sum()+top+rad.sum())
        free_error=max(abs(mech[ui]));p_err=max(abs(water[pii]))
        reaction=abs(mech[iz[-1]].sum()+sum(f))
        assert free_error<1.e-7 and p_err<1.e-8 and bal<1.e-7 and reaction<1.e-6
        drain+=2*top;pvd+=2*rad.sum()
        w=u[iz]*1000;pr=p[ip];surface=w[0]
        if m==24 and not jump:ref=surface.copy()
        diff=surface-ref if m>=24 else np.zeros_like(surface)
        road=x<=18;imax=diff[road].argmax();imin=diff[road].argmin()
        rows.append(dict(month=m,jump=jump,height_m=key[0],q0_kPa=stress(0.,key),total_kN_m=2*f.sum(),
            s0_mm=surface[0],s18_mm=surface[np.searchsorted(x,18.)],
            center_post_mm=diff[0],edge_post_mm=diff[np.searchsorted(x,18.)],
            max_post_mm=diff[imax],xmin_m=x[imin],xmax_m=x[imax],min_post_mm=diff[imin],
            p10_kPa=pr[round(10/h),0],p19_kPa=pr[round(19/h),0],pmin=p.min(),pmax=p.max(),
            surface_drain_m3_m=drain,radial_drain_m3_m=pvd,force_err_kN=free_error,
            equilibrium_kN=reaction,flux_err_m3=p_err,balance_m3=bal))
        if daily or schedule is not None:
            rows[-1].update(day=m*365/12,ux_toe_mm=1000*u[ix[0,int(round(60/h))]])
        if save:snapshots.append((m,jump,pr.copy(),w.copy()))
    dump('fe_'+name,rows)
    if save:
        np.savez_compressed(BASE/('fe_'+name+'.npz'),x=x,z=z,month=[a[0] for a in snapshots],
           jump=[a[1] for a in snapshots],p=np.array([a[2] for a in snapshots],dtype='f4'),
           settlement_mm=np.array([a[3] for a in snapshots],dtype='f4'))
        dump('section_'+name,[dict(x_m=xi,pre_mm=s0,end_mm=s1,post_mm=s1-s0) for xi,s0,s1 in zip(x,ref,surface)])
    r=rows[-1];pre=next(v for v in rows if v['month']==24 and not v['jump'])
    summary=dict(case=name,elements=nx*nz,dofs=len(ids),steps=len(rows)-1,dt_m=(12/365 if daily or schedule is not None else step),pre_mm=pre['s0_mm'],
        end_mm=r['s0_mm'],max_post_mm=r['max_post_mm'],xmax_m=r['xmax_m'],min_post_mm=r['min_post_mm'],
        x_min_m=r['xmin_m'],pre_p10=pre['p10_kPa'],end_p10=r['p10_kPa'],
        maxF=max(d['force_err_kN'] for d in rows),maxB=max(d['balance_m3'] for d in rows),
        maxR=max(d['equilibrium_kN'] for d in rows))
    print(name,'runtime',round(time.time()-start,1),'sec',summary,flush=True)
    return summary

if __name__=='__main__':
    cases=[('pvd','pvd',dict(save=True)),('mix','mix',dict(save=True)),
           ('pvd_dt','pvd',dict(step=.25)),('mix_dt','mix',dict(step=.25)),
           ('pvd_fine','pvd',dict(h=.5)),('mix_fine','mix',dict(h=.5)),
           ('pvd_wide','pvd',dict(far=105.)),('mix_wide','mix',dict(far=105.)),
           ('pvd_eighth','pvd',dict(step=.125)),('pvd_16','pvd',dict(step=.0625)),('mix_split','mix',dict(daily='split')),('mix_dense_split','mix',dict(dense=True,daily='split')),('mix_daily','mix',dict(daily=True)),('mix_dense_daily','mix',dict(dense=True,daily=True)),('mix_dense','mix',dict(dense=True)),('pvd_lock','pvd',dict(locked=True)),('mix_lock','mix',dict(locked=True)),
           ('pvd_smear','pvd',dict(ratio=7.)),('mix_weak','mix',dict(ep=.6*EP))]
    dump('fe_summary',[run(name,kind,**opts) for name,kind,opts in cases])
