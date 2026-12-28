"""Transient effective-stress analysis. Kratos GeoMechanics element library,
custom sparse assembly, interface iteration and backward Euler time integrator.
All variants are generated from input values, not fitted to the design results.
Coordinates x right, z down. kN, m, kPa, years (schedule given in months).
"""
from pathlib import Path
import csv, argparse, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from geo import element, g, S, k, gw, YEAR
out=Path(__file__).resolve().parent
pi=np.pi
d=.8
A=pi*d*d/4
Ec=32.5e6
xp=np.arange(11)*3.
share=np.r_[.5,np.ones(10)]/3
su=lambda z:10+1.5*z
def mat(r,c,data,shape):
    i,j,a=np.broadcast_arrays(r,c,data)
    return sp.coo_matrix((a.ravel(),(i.ravel(),j.ravel())),shape=shape).tocsr()
def block(i,j,v,shape):
    return mat(i[:,:,None],j[:,None,:],v,shape)
def diagT(T,w):
    return T.T@sp.diags(w)@T
def simpson(n,h):
    a=np.ones(n);a[1:-1:2]=4;a[2:-1:2]=2
    return a*h/3
def write_csv(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def rock(x):
    # Equivalent row at the middle of a 102-row strip. Full pile forces are
    # recovered from the symmetric half and spacing 3 m along the highway.
    def influence(xx):
        dist=xx[:,None,None]-np.arange(-30,31,3)[None,:,None]
        r=np.hypot(dist,3*np.arange(-50,52))
        F=np.where(r==0,1/d,1/(pi*np.maximum(r,1.e-6))).sum(axis=-1)
        return np.c_[F[:,10],F[:,11:]+F[:,9::-1]]*(1-.25**2)/1e6/share
    G=influence(xp)
    assert np.allclose(G,G.T,atol=1e-14)
    R=np.linalg.inv(G)
    # Soil base translations interpolate the plane of pile tips. Outside the
    # last column extrapolate using the exterior half-space compliance, cap
    # the point-load singularity inside the self-compliance radius.
    W=np.array([np.interp(x,xp,v) for v in np.eye(11)]).T
    sel=x>30
    W[sel]=influence(np.maximum(x[sel],30+d/pi))@R
    return R,W

class Section:
    def __init__(self,nz=20,dx=1.5,L=75.,natural=False,open_top=False,
                 seed=0.,perm=1.,kscale=1.,hold=False):
        self.nat=natural; self.seed=seed; self.hold=hold
        z0=0. if natural else .6
        nx=round(L/dx); dz=(20-z0)/nz
        x=self.x=np.linspace(0,L,2*nx+1)
        z=self.z=np.linspace(z0,20,2*nz+1)
        nu=len(x)*len(z)*2
        ix=np.arange(0,nu,2).reshape(len(z),len(x)); iz=self.iz=ix+1
        npres=(nx+1)*(nz+1)
        ip=self.ip=np.arange(npres).reshape(nz+1,nx+1)
        # Interleaved nodal components. Independent bilinear pressure field.
        offsets=np.array([(0,0),(2,0),(2,2),(0,2),(1,0),(2,1),(1,2),(0,1),(1,1)])
        i,j=np.indices((nz,nx));j=j.ravel()[:,None];i=i.ravel()[:,None]
        eu=(ix[2*i+offsets[:,1],2*j+offsets[:,0]][:,:,None]+[0,1]).reshape(-1,18)
        ep=ip[i+[0,0,1,1],j+[0,1,1,0]]
        C,Q,H,B=element(dx,dz)
        # Continuum idealisation with embedded line piles (gross soil domain).
        K0=block(eu,eu,C,(nu,nu))
        Q0=block(eu,ep,Q,(nu,npres))
        self.H=block(ep,ep,H*perm,(npres,npres))
        self.B=block(ep,ep,B,(npres,npres))
        self.drain=ip[0,(x[::2]>=31.5) | natural | open_top]
        self.pfree=np.setdiff1d(np.arange(npres),self.drain)
        free=np.ones(nu,bool)
        free[ix[:,[0,-1]]]=False;free[ix[-1]]=False;free[iz[-1]]=False
        ns=free.sum()
        nf=ns
        # Beam, then piles; common unknowns at pile heads and beam.
        if not natural:
            xb=self.xb=x[x<=31.5];nb=len(xb)
            w=self.w=np.arange(ns,ns+nb); rot=w+nb;nf+=2*nb
            pile=self.pile=np.vstack((w[np.searchsorted(x,xp)],nf+np.arange(len(z)*11).reshape(len(z),11)))
            nf+=len(z)*11
            R,W=rock(x)
            self.R=R; self.unassigned=1.-W.sum(axis=1)
        self.nf=nf
        P=mat(np.where(free)[0],np.arange(ns),1.,(nu,nf))
        if not natural:
            P+=mat(iz[-1,:,None],pile[-1][None,:],W,(nu,nf))
        self.P=P
        self.bottomK=K0[iz[-1]]@P; self.bottomQ=Q0[iz[-1]]
        self.K=P.T@K0@P; self.Q=P.T@Q0
        self.fp=np.zeros(nf);self.fs=np.zeros(nf)
        self.ff=np.zeros(nf);self.fv=np.zeros(nf)
        self.initial=np.zeros(npres)
        fixed=[]
        if natural:
            nodes=P[iz[0]].T
            wt=simpson(len(x),dx/2)
            self.ff=nodes@(wt*19*np.clip((30-x)/2,0,6))
            wv=np.zeros(len(x));top=x<=18
            wv[top]=simpson(top.sum(),dx/2)
            self.fv=nodes@wv
            self.nt=0
        else:
            fixed=[rot[0]]
            s=(nf,nf)
            self.K+=mat(pile[-1,:,None],pile[-1,None,:],R,s)
            # Euler-Bernoulli transverse strip (per unit road length)
            h=dx/2
            ke=np.array([[12,6*h,-12,6*h],[6*h,4*h*h,-6*h,2*h*h],
                         [-12,-6*h,12,-6*h],[6*h,2*h*h,-6*h,4*h*h]])/h**3
            be=np.c_[w[:-1],rot[:-1],w[1:],rot[1:]]
            self.Kb=block(be,be,ke*.5*Ec*.6**3/(12*.96),s)
            self.Ka=sp.csr_matrix(s)
            self.shrink=np.zeros(nf)
            for i,length in enumerate(np.diff(np.r_[z,23])):
                row=np.c_[pile[i],pile[i+1]]
                self.Ka+=block(row,row,share[:,None,None]*Ec*A/length*np.array([[1.,-1.],[-1.,1.]]),s)
                self.fp[row]+=25*A*share[:,None]*length/2
                self.shrink[row]+=Ec*A*share[:,None]*np.array([1.,-1.])*150.e-6
            we=simpson(nb,h)
            self.fs[w]=15*we
            self.ff[w]=we*19*np.clip((30-xb)/2,0,6)
            self.fv[w[xb<=18]]=simpson((xb<=18).sum(),h)
            # Positive jump means structure pushes soil down. Reversible,
            # capped t-z transfer on each shaft. Compression-only plate.
            steel=np.r_[w,pile[:-1].ravel()]
            soil=np.r_[iz[0,:nb],iz[:,np.searchsorted(x,xp)].ravel()]
            self.nt=len(steel);self.nb=nb
            self.T=mat(np.arange(self.nt),steel,1.,(self.nt,nf))-P[soil]
            self.kz=np.r_[np.full(nb,1.e5),np.repeat(kscale*su(z)/.01,11)]
            self.area=np.r_[we,(simpson(len(z),dz/2)[:,None]*pi*d*share).ravel()]
            self.hi=np.r_[np.full(nb,np.inf),np.repeat(su(z),11)]
            self.lo=np.r_[np.zeros(nb),-np.repeat(su(z),11)]
            # Optional residual consolidation at installation. A balanced
            # initial effective-stress offset is retained thereafter.
            self.initial=(seed*np.minimum(1,np.maximum(0,(31.5-x[::2])/1.5))[None,:]*np.ones((nz+1,1))).ravel()
            self.initial[self.drain]=0.
        assert np.allclose([self.ff.sum(),self.fv.sum(),self.fp.sum(),self.fs.sum()],
                [2736.,18.,0 if natural else 10.5*25*A*22.4/3,0 if natural else 472.5])
        self.free=np.setdiff1d(np.arange(nf),fixed)
        self.ids=np.r_[self.free,nf+self.pfree]
        self.state=np.zeros(self.nt,dtype=np.int8)
        self.last=None;self.factor=None
        self.u=np.zeros(nf);self.p=np.zeros(npres)
        self.vol=0.;self.fresh=True;self.nel=nx*nz
        self.tx=simpson(len(x),dx/2)
        # Pressure result at prescribed probes by linear interpolation.
        self.probes=np.array([5.,10.,15.,19.])
    def solve(self,m,dt,jump=False):
        # m in months. For jumps solve an undrained increment at fixed time,
        # with zero excess pressure maintained at drained nodes.
        nat=self.nat
        a=0. if self.hold else min(1.,np.log1p(max(0,m-24)/12)/np.log(11))
        after=m+(.00001 if jump else -.00001)
        nf=self.nf
        injected=self.fresh and after>=9 and not nat
        if injected:
            self.p+=self.initial
            self.fresh=False
        nfill=np.clip(int(np.floor(after-11.5)),0,6)
        traffic=10.*(after>=24); road=4.*(after>=23)
        f=self.ff*nfill/6+self.fv*(road+traffic)
        Kel=self.K
        if not nat:
            f=f+self.fp*(after>=9)+self.fs*(after>=12)+self.shrink*a/(1+1.5*a)-self.Q@(self.initial*(after>=9))
            Kel=Kel+self.Kb/(1+a)+self.Ka/(1+1.5*a)
        old=self.Q.T@self.u+self.B@self.p
        rhs0=np.r_[f,-old]
        for it in range(24):
            key=(dt,a if not nat else 0.,self.state.tobytes())
            rhs=rhs0.copy()
            if self.nt:
                cap=np.where(self.state<0,self.lo,np.where(self.state>0,self.hi,0.))
                rhs[:nf]-=self.T.T@(cap*self.area)
            if self.last!=key:
                Kt=Kel
                if self.nt:Kt=Kt+diagT(self.T,self.area*self.kz*(self.state==0))
                L=sp.bmat([[Kt,-self.Q],[-self.Q.T,-(self.B+dt*self.H)]],format='csr')
                sub=L[self.ids][:,self.ids].tocsc()
                self.factor=splu(sub,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                                 options=dict(SymmetricMode=True))
                self.last=key
            sol=np.zeros(len(rhs));sol[self.ids]=self.factor.solve(rhs[self.ids])
            u=sol[:nf];p=sol[nf:]
            if nat:break
            trial=self.kz*(self.T@u)
            check=np.where(trial<self.lo-1.e-8,-1,np.where(trial>self.hi+1.e-8,1,0)).astype(np.int8)
            if np.array_equal(check,self.state):break
            self.state=check
        else:raise ValueError(('contact did not converge',m,it))
        mech=Kel@u-self.Q@p-f
        if not nat:
            t=np.clip(trial,self.lo,self.hi)
            mech+=self.T.T@(self.area*t)
        err=np.max(np.abs(mech[self.free]))
        delta=self.Q.T@u+self.B@p-old
        water=delta+dt*(self.H@p)
        net=-water[self.drain].sum()
        self.vol+=net
        bal=abs(delta.sum()+net)
        maxres=np.max(abs(water[self.pfree]),initial=0.)
        assert err<1.e-5 and maxres<1.e-8 and bal<1.e-8,(m,err,maxres,bal)
        self.u=u; self.p=p
        vec=(self.P@u).reshape(len(self.z),len(self.x),2)
        soil=vec[:,:,1]; pres=p.reshape(self.ip.shape)
        surf=soil[0] if nat else u[self.w]
        if m==24 and not jump:self.before=surf.copy()
        dif=surf-self.before if m>=24 else np.zeros_like(surf)
        wt=np.ones_like(pres);wt[[0,-1]]*=.5;wt[:,[0,-1]]*=.5
        center=np.interp(self.probes,self.z[::2],pres[:,0])
        record=dict(month=m,stage='after' if jump else 'end',step_y=dt,fill_kPa=nfill*19,
             road_kPa=road,traffic_kPa=traffic,center_mm=surf[0]*1000,post_max_mm=dif.max()*1000,
             post_x_m=self.x[dif.argmax()],soil_top_mm=soil[0,0]*1000,soil_base_mm=soil[-1,0]*1000,
             p_min_kPa=p.min(),p_max_kPa=p.max(),p_avg_kPa=(wt*pres).sum()/wt.sum(),
             p5_kPa=center[0],p10_kPa=center[1],p15_kPa=center[2],p19_kPa=center[3],
             net_out_m3_per_m=2*net,cum_out_m3_per_m=2*self.vol,
             residual_kN=err,water_res_m3=maxres,balance_m3=bal,iterations=it+1)
        shaft=np.empty(0); contact=np.empty(0)
        if not nat:
            pile=u[self.pile]
            shaft=-t[self.nb:].reshape(len(self.z),11)
            contact=t[:self.nb]
            drag=pi*d*simpson(len(self.z),(self.z[1]-self.z[0]))@np.maximum(shaft,0)
            pos=pi*d*simpson(len(self.z),(self.z[1]-self.z[0]))@np.maximum(-shaft,0)
            rockload=-(self.bottomK@u-self.bottomQ@(p-self.initial*(after>=9)))
            # Recover physical reaction incl. the constraint on the exterior soil base.
            bearing=np.r_[self.R@pile[-1],self.unassigned@rockload]
            ext=(self.fp.sum()*(after>=9)+self.fs.sum()*(after>=12)+self.ff.sum()*nfill/6+self.fv.sum()*(road+traffic))
            assert abs(bearing.sum()-ext)<1.e-5,(m,bearing.sum(),ext)
            record.update(max_drag_kN=drag.max(),center_drag_kN=drag[0],max_up_kN=pos.max(),
                          contact_kN_m=2*contact@self.area[:self.nb],qmax_kPa=contact.max(),
                          half_reaction_error_kN=abs(bearing.sum()-ext),max_mob=np.max(abs(shaft)/su(self.z[:,None])))
        return record,dict(soil_mm=soil*1000,ux_mm=vec[:,:,0]*1000,p_kPa=pres,surf_mm=surf*1000,
                           shaft_kPa=shaft,contact_kPa=contact)

def run(name,step=1.,save=True,**opts):
    start=time.time()
    ob=Section(**opts)
    print(name,'elements',ob.nel,'dofs',len(ob.ids),'dt',step,flush=True)
    rows=[]; data=[];prev=0.
    events=[12.5,13.5,14.5,15.5,16.5,17.5,23.,24.]
    if not ob.nat:events=[9.,12.]+events
    times=np.union1d(np.arange(0.,144.+step/2,step),events)
    for m in times:
        for jump in ([False,True] if m in events else [False]):
            dt=(m-prev)/12
            result,fields=ob.solve(m,dt,jump)
            prev=m
            rows.append(result)
            if save:data.append((m,jump,fields))
            if m in [18,24,36,72,144]:
                print(f'{m:g}{"+" if jump else ""} s={result["center_mm"]:.5f}, post={result["post_max_mm"]:.4f}, p10={result["p10_kPa"]:.4f}, pmax={result["p_max_kPa"]:.4f}, elapsed {time.time()-start:.2f}',flush=True)
    write_csv(name,rows)
    if save:
        np.savez_compressed(out/(name+'.npz'),x=ob.x,z=ob.z,month=[j[0] for j in data],jump=[j[1] for j in data],
                            **{a:np.stack([j[2][a] for j in data]) for a in data[0][2]})
    pre=next(r for r in rows if r['month']==24 and r['stage']=='end')
    imm=next(r for r in rows if r['month']==24 and r['stage']=='after')
    return dict(case=name,cells=ob.nel,dofs=len(ob.ids),steps=len(rows)-1,dt_month=step,
        pre_mm=pre['center_mm'],after_mm=imm['center_mm'],end_mm=result['center_mm'],
        post_mm=result['post_max_mm'],post_x_m=result['post_x_m'],p10_pre=pre['p10_kPa'],p10_end=result['p10_kPa'],
        pmax_end=result['p_max_kPa'],peak_p=max(r['p_max_kPa'] for r in rows),
        out_m3_m=result['cum_out_m3_per_m'],drag_end=result.get('max_drag_kN',0),
        max_res_kN=max(r['residual_kN'] for r in rows),max_bal_m3=max(r['balance_m3'] for r in rows),
        max_res_m3=max(r['water_res_m3'] for r in rows),max_iter=max(r['iterations'] for r in rows))

cases={'base':{},'natural':dict(natural=True),'residual':dict(seed=10.),'drained':dict(open_top=True),
       'fixed':dict(hold=True),'soft':dict(kscale=.25),'slow':dict(perm=.5),'fast':dict(perm=2.),
       'wide':dict(L=105.),'short_dt':dict(step=.5),'fine':dict(dx=.75,nz=40),
       'natwide':dict(natural=True,L=105.),'natfine':dict(dx=.75,nz=40,step=.5,natural=True)}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',nargs='*')
    args=parser.parse_args()
    records=[run(name,save=name in ("base","natural"),**cases[name]) for name in (args.cases or cases.keys())]
    if not args.cases:write_csv('summary',records)
    else:
        for r in records:print(r)
