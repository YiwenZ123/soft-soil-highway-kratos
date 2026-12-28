"""附录 A 至 C 的初选工况。Python 3.9+ 和 NumPy。运行 python stage.py 生成同目录复核表。
m, kPa, kN/m, 月。坐标 x 向右、y 向上、地基深度 z 向下。
地基圆弧用普通条分法，钢筋、格栅均不计抗滑。填方分级沿原坡线向上。
桩体参数按原位试验目标试算，强度反算按目标 Fs 在全体候选弧上取最大。
"""
from pathlib import Path
from functools import lru_cache
import csv
import math
import numpy as np

OUT = Path(__file__).resolve().parent
PI = np.pi
ETA = PI / 16
BOUNDARY = 32.
MU = np.tan(np.deg2rad(38.))
CV = 1.e-9 * 2000. * 365 * 86400 / 9.81
DE, DW = 1.26, .208/PI
RATE = .031536
TARGET = 1.40
T0 = np.arange(6) + 12.5


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def top(x, h):
    return np.clip((30-np.abs(x))/2, 0., h)


def stress_parts(x, z):
    """条形荷载积分。两侧等宽，按半宽 w 积分矩形荷载的影响系数。"""
    z = np.maximum(z, 1.e-12)
    def primitive(w):
        return ((w-x)*np.arctan((w-x)/z)+(w+x)*np.arctan((w+x)/z))/PI
    def rectangle(w):
        p = (w+x)/z
        m = (w-x)/z
        return (np.arctan(p)+p/(1+p*p)+np.arctan(m)+m/(1+m*m))/PI
    halves = [primitive(30-2*h) for h in [0,1,2,3,4,5,6,7,8]]
    return [19/2*(f-g) for f,g in zip(halves, halves[1:])] + [rectangle(18)]


def degree(age, z, rk=4):
    if age <= 0:
        return np.zeros_like(z)
    odds = np.arange(1., 201., 2.)
    rem = np.sum(8/(PI*odds)**2 * np.exp(-(PI*odds)**2*CV*(age/12)/(4*20**2)))
    f = np.log(DE/DW)-.75+(rk-1)*np.log(3.)+PI*RATE*z*(40-z)/100.
    return 1.-rem*np.exp(-8*CV*(age/12)/(DE**2*f))


def effective(x,z,t,rk=4,preload=True):
    stress = stress_parts(x,z)
    total = sum(stress[j]*degree(t-tj,z,rk) for j,tj in enumerate(T0))
    if preload:
        for j,start in [(6,18),(7,20 if preload==2 else 18)]:
            total += stress[j]*(degree(t-start,z,rk)-degree(t-22,z,rk))
    total += stress[8]*(4*degree(t-23,z,rk)+10*degree(t-24,z,rk))
    # 无限延长 6、8 m 本级自重作用，完全固结的理想上界。
    if preload in (6,8):
        total=sum(stress[:preload])
    return np.where(np.abs(x)<=33,total,0.)


@lru_cache(maxsize=6)
def grid(t,rk,preload,step):
    x = np.linspace(0,33,round(33/step)+1)
    z = np.linspace(0,20,round(20/step)+1)
    return effective(x[None,:], z[:,None], t, rk, preload)


def interpolated(x,z,t,rk,preload,step):
    field = grid(t,rk,preload,step)
    u,v = np.abs(x)/step,np.maximum(0,z)/step
    i = np.minimum(u.astype(int),field.shape[1]-2)
    j = np.minimum(v.astype(int),field.shape[0]-2)
    u,v = u-i,v-j
    return ((1-v)*((1-u)*field[j,i]+u*field[j,i+1])+
            v*((1-u)*field[j+1,i]+u*field[j+1,i+1]))


@lru_cache(maxsize=4)
def gl(n):
    return np.polynomial.legendre.leggauss(n)


def geo(a,b,h,H):
    ya,yb = top(a,H),top(b,H)
    yc = ya+h
    xc = (a+b)/2+(ya-yb)*(yc-(ya+yb)/2)/(b-a)
    R = np.hypot(b-xc,yc-yb)
    w = np.sqrt(np.maximum(0., R*R-yc*yc))
    return ya,yb,xc,yc,R,xc-w,xc+w


def arc_terms(a,b,h,H,q,dcm,short=False):
    """分段原函数积分。与第 4.6 节相同，增加 0.5m 底层的重度差。"""
    ya,yb,xc,yc,R,L,U = geo(a,b,h,H)
    # 限制在指定高度以内的填方相当于一座更低的梯形。
    def fill(hi,gamma,surcharge):
        w = 30-2*hi
        def sub(y):
            r = np.minimum(hi,y)
            return yc*r*r/2-r**3/3+r*(yc*(y-r)-(y*y-r*r)/2)
        D = -gamma*(sub(ya)-sub(yb))/R
        def ant(x):
            t = x-xc
            r = np.sqrt(np.maximum(0.,R*R-t*t))
            return .5*(t*r+R*R*np.arcsin(np.clip(t/R,-1,1))), -r**3/3, R*R*t-t**3/3
        # 仅弧底标高在 (0, hi) 的土条参与该层的摩阻增量。
        dist = np.sqrt(np.maximum(0.,R*R-np.maximum(yc-hi,0.)**2))
        F = 0.
        for lo,up,A,B,p in ((-30,-w,15.,.5,0.),(-w,w,hi,0.,surcharge),(w,30,15.,-.5,0.)):
            s = np.maximum(a,lo)
            e = np.maximum(s,np.minimum(b,up))
            mid = (s+e)/2
            D += (e-s)*((gamma*(A+B*mid)+p)*(xc-mid)-gamma*B*(e-s)**2/12)/R
            for r0,r1 in ((xc-dist,L),(U,xc+dist)):
                x0 = np.maximum(s,r0)
                x1 = np.maximum(x0,np.minimum(e,r1))
                i0,i1,i2 = (v-u for u,v in zip(ant(x0),ant(x1)))
                F += MU/R*((gamma*(A+B*xc-yc)+p)*i0+gamma*B*i1+gamma*i2)
        return D,F
    D,F = fill(H,19.,q)
    if dcm:
        d1,f1 = fill(.5,2.,0.)
        D += d1
        F += f1
    theta = np.arcsin(np.clip((U-xc)/R,-1.,1.))
    soil = (10.-1.5*yc)*2*R*theta+1.5*R*(U-L)
    end = np.minimum(BOUNDARY if dcm else 33.,U)
    theta_e = np.arcsin(np.clip((end-xc)/R,-1.,1.))
    length = R*(theta_e+theta)
    soil_in = (10.-1.5*yc)*length+1.5*R*(end-L)
    # 深弧敏感性：桩端到滑弧的竖向距离不足 2 m 时，该段只取土强度。
    if short and dcm:
        d=np.sqrt(np.maximum(0.,R*R-(yc+18.)**2))
        lo=xc-d
        hi=np.maximum(lo,np.minimum(xc+d,end))
        omitted=R*(np.arcsin((hi-xc)/R)-np.arcsin((lo-xc)/R))
        length-=omitted
        soil_in-=(10-1.5*yc)*omitted+1.5*R*(hi-lo)
    return D,F,soil,length,soil_in,xc,yc,R,theta,theta_e


def gain(parts,t,rk,preload,step,n):
    """对排水区内弧长作 Gauss 积分。精算可直接代入条形积分，无需插值。"""
    _,_,_,length,_,xc,yc,R,theta,theta_e = parts
    if t<=12.5:
        return np.zeros_like(R)
    nodes,weights = gl(n)
    m = (theta_e-theta)/2
    w = (theta_e+theta)/2
    total = 0.
    for j,k in zip(nodes,weights):
        v = m+w*j
        x,z = xc+R*np.sin(v),R*np.cos(v)-yc
        value = (interpolated(x,z,t,rk,preload,step) if step else effective(x,z,t,rk,preload))
        total += k*value
    return total*length/2


def grids(aa,bb,hh,H,depth):
    # 批量过滤端点出露、弧深越界及嵌岩的候选弧。
    for k in range(0,len(aa),6):
        a,b,h = np.meshgrid(aa[k:k+6],bb,hh,indexing='ij')
        ok = b>a
        a,b,h = a[ok],b[ok],h[ok]
        ya,yb,xc,yc,R,L,U = geo(a,b,h,H)
        ok = ((yc>=yb)&(L>=a-1.e-9)&(L<=30.+1.e-9)&(U<=b+1.e-9)
              &(R-yc>=depth[0]-1.e-9)&(R-yc<=depth[1]+1.e-9))
        if ok.any():
            yield a[ok],b[ok],h[ok]


def scan(dcm,H,q,t,rk,preload,domain,modes,depth=(.6,20.),fine=False,short=False):
    best = {m:(np.inf,None) for m in modes}
    for a,b,h in grids(*domain,H,depth):
        s = arc_terms(a,b,h,H,q,dcm,short)
        D,F,soil,L,si,*_ = s
        R0 = F+soil-(ETA*si if dcm else 0.)
        gain_coeff = ETA*L if dcm else gain(s,t,rk,preload,.05 if fine else .1,32 if fine else 16)
        valid = D>1.e-6
        for mode in modes:
            if mode=='req':
                # 最大所需值，目标函数取负号后最小化。
                val = (R0-TARGET*D)/np.where(gain_coeff>1.e-9,gain_coeff,np.inf)
            else:
                val = (R0+mode*gain_coeff)/np.where(valid,D,1.)
            val = np.where(valid,val,np.inf)
            j = np.argmin(val)
            if val[j]<best[mode][0]:
                best[mode]=(float(val[j]),(float(a[j]),float(b[j]),float(h[j])))
    return best


def calc(stage,dcm,H,q,t,rk=4,preload=True,depth=(.6,20.),modes=None,short=False):
    if modes is None:
        modes = [0.,375.,750.,'req'] if dcm else [0.,.25,.30]+(['req'] if t>12.5 else [])
    domain = (np.arange(-30.,30.,1.),np.arange(14.,75.1,1.),np.arange(0.,100.1,1.))
    coarse = scan(dcm,H,q,t,rk,preload,domain,modes,depth,short=short)
    result = []
    for mode in modes:
        v0,par = coarse[mode]
        # 两级细化，若反算无需正增长则仅输出 0。
        if mode=='req' and v0>=0:
            continue
        for step,nh in [(.1,13),(.025,8)]:
            local = []
            for x,lo,hi in zip(par,[-30,14,0],[29.999,75,100]):
                xx = x+np.arange(-nh,nh+1)*step
                local.append(xx[(xx>=lo)&(xx<=hi)])
            val,par=scan(dcm,H,q,t,rk,preload,local,[mode],depth,True,short)[mode]
        a,b,h=par
        s=arc_terms(a,b,h,H,q,dcm,short)
        D,F,soil,L,si,xc,yc,R,_,_=s
        R0=F+soil-(ETA*si if dcm else 0.)
        gain_coeff=ETA*L if dcm else gain(s,t,rk,preload,None,96)
        strength=(TARGET*D-R0)/gain_coeff if mode=='req' else mode
        T=R0+strength*gain_coeff
        result.append(dict(stage=stage,month=t,H=H,q=q,mode=mode,rk=0 if dcm else rk,
                         preload=0 if dcm else int(preload),a=a,b=b,h=h,xc=xc,yc=yc,R=R,
                         depth=R-yc,D=D,F=F,soil=soil,inside=si,L=L,R0=R0,G=gain_coeff,
                         strength=strength,T=T,FS=T/D,coarse=-v0 if mode=='req' else v0,
                         refined=-val if mode=='req' else val))
    print(stage, ' '.join('%s=%.5f'%(r['mode'],r['strength'] if r['mode']=='req' else r['FS'])
                          for r in result),flush=True)
    return result


def main():
    global BOUNDARY, ETA
    pvd=[]
    for j in range(1,7):
        pvd+=calc('lift'+str(j),False,j,0.,11.5+j)
    for label,t,H,q,pre in [('18-',18,6,0,True),('18+',18,8,0,True),('22-',22,8,0,True),
                            ('22+',22,6,0,True),('23+',23,6,4,True),('24-',24,6,4,True),
                            ('24+',24,6,14,True),('36',36,6,14,True),('144',144,6,14,True),
                            ('23eq',23,6,4,False),('24eq',24,6,14,False)]:
        pvd+=calc(label,False,H,q,t,preload=pre)
    for label,t,H,q in [('17.5rk7',17.5,6,0),('18rk7',18,8,0),('24rk7',24,6,14)]:
        pvd+=calc(label,False,H,q,t,rk=7,modes=[.25,'req'])
    write('pvd_search.csv',pvd)
    trial=[]
    for tag,t,H,q,pre in [('18half',18,7,0,2),('20half',20,8,0,2),
                          ('24half',24,6,14,2),('H6fully',17.5,6,0,6),
                          ('H8fully',22,8,0,8)]:
        trial+=calc(tag,False,H,q,t,preload=pre,modes=[.25,.30,'req'])
    write('pvd_trials.csv',trial)
    dcm=[]
    for j in range(7):
        dcm+=calc('lift'+str(j),True,.5+5.5*j/6,0.,11.5+j if j else 12.)
    for t,q in [(23.,4.),(24.,14.)]:
        dcm+=calc(str(int(t))+'+',True,6.,q,t)
    write('dcm_search.csv',dcm)
    other=[]
    for dcm,H,q,t in [(True,6.,0.,17.5),(True,6.,4.,23.),(True,6.,14.,24.),
                      (False,6.,0.,17.5),(False,8.,0.,18.),(False,6.,14.,24.)]:
        tag=('D' if dcm else 'P')+str(t)
        other+=calc(tag+'shallow',dcm,H,q,t,depth=(.0001,.6),
                    modes=([375.,750.] if dcm else [.25]))
        if dcm:
            other+=calc(tag+'short',dcm,H,q,t,depth=(18.,20.),short=True,modes=[375.,750.,'req'])
    write('depth_tests.csv',other)
    # 附录 B 的 1.50 m 加密与路顶找补试算。
    BOUNDARY, ETA = 32.25, PI*.8**2/(4*1.5**2)
    try:
        dense=[]
        for q in [0.,1.9,14.,15.9]:
            dense+=calc('dense'+str(q),True,6.,q,24. if q>=14 else 18.)
        write('dcm_dense.csv',dense)
    finally:
        BOUNDARY, ETA = 32., PI/16


if __name__=='__main__':
    main()
