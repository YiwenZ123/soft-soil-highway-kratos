"""Stability of the vacuum-preloaded, lightweight section. Python + NumPy.
Run directly from any directory. Coordinate y upwards, all lengths in m,
stresses in kPa, forces per longitudinal m in kN/m. Arc geometry and valid
arc search follow alt_stability/stage.py. No vacuum force is added to weight.
"""
from pathlib import Path
import csv
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'alt_stability'))
from stage import top, geo, grids, MU, TARGET

EDGE = 36.
RET = 10.
PAD = 10.5
FOAM = 7.
B = 18.
LIFT = 13.6


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as fh:
        writer=csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def terms(a,b,h,H,q,v,light):
    """Continuous slice integrals. Uniform recompensation v acts at y=0."""
    ya,yb,xc,yc,R,L,U = geo(a,b,h,H)
    # dD=(A+Bx)(xc-x)/R dx, dT=tan(phi)/R [(A+Bx)r+gamma*r^2] dx.
    # r = sqrt(R^2-(x-xc)^2). Integrals over intervals cut at every break.
    def ant(x):
        t=x-xc
        r=np.sqrt(np.maximum(0.,R*R-t*t))
        return .5*(t*r+R*R*np.arcsin(np.clip(t/R,-1,1))),-r**3/3,R*R*t-t**3/3
    def topD(s,e,A,B):
        mid=.5*(s+e)
        return (e-s)*((A+B*mid)*(xc-mid)-B*(e-s)**2/12)/R
    def Friction(s,e,A,B,gamma,dist):
        F=0.
        for a0,b0 in [(xc-dist,L),(U,xc+dist)]:
            lo=np.maximum(s,a0); hi=np.maximum(lo,np.minimum(e,b0))
            i0,i1,i2=(w-u for u,w in zip(ant(lo),ant(hi)))
            F+=MU/R*((A+B*xc-gamma*yc)*i0+B*i1+gamma*i2)
        return F
    def fill(hi,gamma):
        def volume(y):
            r=np.minimum(hi,y)
            return yc*r*r/2-r**3/3+r*(yc*(y-r)-(y*y-r*r)/2)
        D=-gamma*(volume(ya)-volume(yb))/R
        dist=np.sqrt(np.maximum(0.,R*R-np.maximum(0.,yc-hi)**2))
        F=0.
        w=30.-2*hi
        for lo,up,A,G in [(-30.,-w,15.,.5),(-w,w,hi,0.),(w,30.,15.,-.5)]:
            s=np.maximum(a,lo); e=np.maximum(s,np.minimum(b,up))
            D+=topD(s,e,gamma*A,gamma*G)
            F+=Friction(s,e,gamma*A,gamma*G,gamma,dist)
        return D,F
    D,F=fill(H,FOAM if light else 19.)
    if light:
        d,f=fill(1.,19.-FOAM)
        D+=d; F+=f
    if q:
        s=np.maximum(a,-B); e=np.maximum(s,np.minimum(b,B))
        D+=topD(s,e,q,0.)
        F+=Friction(s,e,q,0.,0.,R)
    if v:
        s=np.maximum(L,-28.); e=np.maximum(s,np.minimum(U,28.))
        D+=topD(s,e,v,0.)
    theta=np.arcsin(np.clip((U-xc)/R,-1.,1.))
    natural=(10.-1.5*yc)*2*R*theta+1.5*R*(U-L)
    end=np.minimum(U,EDGE)
    length=R*(theta+np.arcsin(np.clip((end-xc)/R,-1.,1.)))
    return D,F,natural,length,xc,yc,R,L,U


def scan(job,domain,depth,modes):
    best={m:(np.inf,None) for m in modes}
    for a,b,h in grids(*domain,job[0],depth):
        D,F,N,length,*_ = terms(a,b,h,*job)
        ok=D>1e-6
        den=np.where(ok,D,1.)
        for m in modes:
            if m=='need':
                inside=length>1e-9
                assert not np.any(ok & ~inside & (F+N<TARGET*D))
                val=np.where(inside,(F+N-TARGET*D)/np.where(inside,length,1.),np.inf)
            else:
                val=(F+N+m*length)/den
            val=np.where(ok,val,np.inf)
            j=val.argmin()
            if val[j]<best[m][0]:
                best[m]=(float(val[j]),(float(a[j]),float(b[j]),float(h[j])))
    return best


def search(label,H,q,v,light,gain,shallow=False):
    job=(H,q,v,light)
    modes=list(dict.fromkeys([gain,0.,'need']))
    depth=(.0001,.6) if shallow else (.6,20.)
    domain=[np.arange(-30.,30.,1.),np.arange(14.,75.1,1.),np.arange(0.,100.1,1.)]
    best=scan(job,domain,depth,modes)
    rows=[]
    for m in modes:
        value,par=best[m]
        if m=='need' and value>0:
            # A coarse grid can miss an adverse shallow arc. Include the
            # zero-strength-increment minimum found by the previous pass.
            zero = next(r for r in rows if r['mode']==0.)
            if zero['FS']>=TARGET:continue
            par=tuple(zero[k] for k in ('a','b','h'))
        for step,nh in [(.1,13),(.025,8),(.005,8)]:
            local=[]
            for x,lo,hi in zip(par,[-30,14,0],[29.999,75,100]):
                xx=x+np.arange(-nh,nh+1)*step
                local.append(xx[(xx>=lo)&(xx<=hi)])
            val,point=scan(job,local,depth,[m])[m]
            if point is not None:par=point
        a,b,h=par
        D,F,N,length,xc,yc,R,L,U=terms(a,b,h,*job)
        G=max(0.,(TARGET*D-F-N)/length) if m=='need' else m
        T=F+N+length*G
        rows.append(dict(stage=label,H=H,q=q,v=v,light=int(light),shallow=int(shallow),
            mode=m,increment=G,a=a,b=b,h=h,xc=xc,yc=yc,R=R,depth=R-yc,L=L,U=U,
            D=D,fill=F,natural=N,treated=length,T=T,FS=T/D))
    print(label, 'shallow' if shallow else 'deep', ' '.join('%s=%.5f'%(r['mode'],r['increment'] if r['mode']=='need' else r['FS']) for r in rows),flush=True)
    return rows


def verify_arc(r,n,detailed=False):
    """Direct midpoint sum, with cuts at all load and strength breaks."""
    a,b,xc,yc,R,H,inc,q,v=[r[k] for k in ('a','b','xc','yc','R','H','increment','q','v')]
    if detailed:
        x1=xc-np.sqrt(R*R-(yc-1.)**2)
        cuts=np.array([a,9.8,x1,r['L'],14.,16.,18.,20.,22.,24.,26.,28.,30.,33.,36.,b])
    else:
        cuts=[a,b]
        for d in [1.,0.]:
            if 0<=yc-d<=R:
                u=np.sqrt(max(0,R*R-(yc-d)**2))
                cuts.extend([xc-u,xc+u])
        cuts += [sign*point for point in (EDGE,30.,28.,18.,30.-2*H) for sign in [1,-1]]
        cuts=np.unique(np.clip(cuts,a,b))
        cuts=cuts[np.r_[True,np.diff(cuts)>1e-9]]
    assert np.min(np.diff(cuts))>0
    w=np.repeat(np.diff(cuts)/n,n)
    x=a+np.cumsum(w)-.5*w
    y=yc-np.sqrt(R**2-(x-xc)**2)
    si=(xc-x)/R
    co=(yc-y)/R
    z=np.maximum(-y,0.)
    up=np.maximum(y,0.)
    base=np.clip((30-np.abs(x))/2.,0.,H)
    d=np.minimum(1.,base)-np.minimum(1.,up)
    WT=(19.*d+FOAM*(base-up-d)) if r['light'] else 19.*(base-up)
    W=w*(WT+17*z+q*(np.abs(x)<=18.)+v*((np.abs(x)<=28.)&(y<=0)))
    T=np.where(y>0,W*co*MU,w*(10+1.5*z+inc*(np.abs(x)<=EDGE))/co)
    D=si*W
    if detailed and n==1:
        write('vac_slices',[dict(i=j+1,right=cuts[j+1],width=w[j],x=x[j],y=y[j],
                     sin=si[j],cos=co[j],W=W[j],T=T[j],D=D[j]) for j in range(len(w))])
        with (OUT/'vac_slices.tex').open('w',encoding='utf8') as fh:
            for j in range(len(w)):
                string='&'.join(f'${u:.4f}$' for u in [cuts[j+1],w[j],x[j],y[j],si[j],co[j]])
                string+='&'+'&'.join(f'${u:.2f}$' for u in [W[j],T[j],D[j]])
                fh.write(f'{j+1}&'+string+r'\\'+'\n')
    return dict(stage=r['stage'],shallow=r['shallow'],mode=r['mode'],count=len(w),
                W=W.sum(),T=T.sum(),D=D.sum(),FS=T.sum()/D.sum(),exact=r['FS'],
                diff=T.sum()/D.sum()-r['FS'])


def main():
    global EDGE
    res=[]
    for light,H,q,v in ([(False,h/4.,0.,0.) for h in range(1,11)]
                        +[(True,h/4.,0.,PAD) for h in range(4,25)]
                        +[(True,6.,LIFT,PAD),(True,6.,LIFT+10.,PAD)]):
        label=('light' if light else 'temp')+str(H)+'_q'+str(q)
        for sh in (False,True):
            res+=search(label,H,q,v,light,RET if light else (3. if H>2. else 0.),sh)
    write('vac_arcs',res)
    check=[verify_arc(r,1000) for r in res]
    assert max(abs(v['diff']) for v in check)<1.e-4
    write('vac_check',check)
    final=next(r for r in res if r['q']==LIFT+10. and r['mode']==RET and not r['shallow'])
    write('vac_convergence',[verify_arc(final,n,True) for n in (1,2,10,100,1000)])
    # Reduced verified effective width at the edge of the sealed working area.
    saved=EDGE
    try:
        reduced=[]
        for EDGE in [36.,33.,30.]:
            for sh in [False,True]:
                rows=search('edge',6.,LIFT+10.,PAD,True,RET,sh)
                reduced.extend(dict(width=2*EDGE,**r) for r in rows)
        write('vac_edge',reduced)
    finally:
        EDGE=saved

if __name__=='__main__':
    main()
