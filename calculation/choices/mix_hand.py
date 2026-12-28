"""DMM depth stress integration, analytical one-way consolidation and sensitivity.
Stress (kPa), distance (m), time (month at interface, year inside), displacement (mm).
"""
from stage import *
from math import asinh
from scipy.optimize import brentq
b=1-MIX
MC=MIX*EP+b*M
def MC_r(r):return MIX*EP*r+b*M
def cv(mc):return K*YEAR/GAMMA_W/(S+b/mc)
creep=20000*.0015*np.log10(10.5/.5)
rock=4*(1-.25**2)*10/(pi*1.e6)*(18*asinh(153/18)+153*asinh(18/153))*1000
def stress_z(x,z,key):
    h,d,p,v=key
    def F(t):return t*np.arctan(t/z)/pi
    def J(t):return (np.arctan(t/z)+z*t/(t*t+z*z))/pi
    def A(t):return .5*(F(30-x)+F(30+x)-F(30-2*t-x)-F(30-2*t+x))
    return 19*A(h)+2*A(d)+(p+v)*(J(18-x)+J(18+x))

def section(x=0,nz=20,N=100,extra=0.):
    dz=20./nz
    zz=np.arange(nz+1)*dz;z=zz[1:]-dz/2
    events=np.array([12.,*FILL,23.,24.])
    if extra:events=np.insert(events,7,22.5)
    loads=[]
    for t in events:
        if t==22.5:q=stress_z(x,z,(0,0,extra,0))
        else:q=stress_z(x,z,stage('mix',t,1))-stress_z(x,z,stage('mix',t,0))
        loads.append(q)
    loads=np.array(loads)
    W=loads.sum(1)*dz
    lam=(np.arange(N)+.5)*pi/20
    coef=2/20*loads@(-np.diff(np.cos(zz[:,None]*lam),axis=0)/lam)
    def settle(m,j=0,mc=MC):
        t=(m-events)/12.
        D=mc*S+b
        P=(coef/lam*np.exp(-lam**2*cv(mc)*np.maximum(t[:,None],0))).sum(1)/D
        P[t==0]=W[t==0]/D
        mask=(t>0)|((t==0)&(j==1))
        return np.where(mask,1000*(W-b*P)/mc,0.),np.where(mask,P,0.)
    return events,z,loads,W,lam,coef,settle
def main():
    print('constants',b,MC,cv(MC),S+b/MC,MC*S+b,creep,rock)
    E,z,L,W,la,C,calc=section()
    L18=section(18)[2]
    def rows():
        for i,z0 in enumerate(z):
            out=dict(i=i+1,z=z0)
            for k,A in [('center',L),('shoulder',L18)]:
                out.update({k+'_base':A[0,i], k+'_fill':A[1:7,i].sum(),k+'_pave':A[7,i],k+'_traffic':A[8,i],k+'_total':A[:,i].sum(),k+'_ds':A[:,i].sum()*1000/MC})
            yield out
    rr=list(rows())
    dump('mix_layers',rr)
    print('tenth',rr[9])
    with (BASE/'mix_rows.tex').open('w') as f:
        for r in rr:
            f.write(('{z:.1f}&{center_base:.2f}&{center_fill:.2f}&{center_pave:.2f}&{center_traffic:.2f}&{center_total:.2f}&{center_ds:.3f}&{shoulder_total:.2f}&{shoulder_ds:.3f}'+r'\\'+'\n').format(**r))
    print('sums',np.array([list(r.values()) for r in rr]).sum(0))
    pre,P0=calc(24);end,P1=calc(144)
    pulses=[]
    for i,t in enumerate(E):
        pulses.append(dict(month=t,W=W[i],q0=C[i,0],P24=P0[i],P144=P1[i],pre=pre[i],end=end[i],delta=end[i]-pre[i],ultimate=W[i]*1000/MC))
    dump('mix_pulses',pulses)
    print('pulse',*[' '.join(f'{v:.4f}' for v in a.values()) for a in pulses],sep='\n')
    print('pore sums',P0.sum(),P1.sum())
    print('term0-2',la[:3],C[-1,:3],C[-1,:3]/la[:3]*np.exp(-la[:3]**2*cv(MC)*10)/(MC*S+b))
    out=[]
    for x in np.arange(0.,18.001,.125):
        _,_,a,w,_,_,s=section(x)
        s0=s(24)[0].sum();s1=s(144)[0].sum()
        out.append(dict(x=x,pre=s0,post_jump=s(24,1)[0].sum(),end=s1,post=s1-s0,ultimate=w.sum()*1000/MC))
    dump('mix_cross',out);print('cross',out[0],out[-1],max(out,key=lambda r:r['post']))
    dump('mix_time',[dict(month=t,jump=j,s_center=calc(t,j)[0].sum(),p_avg=calc(t,j)[1].sum()/20) for t,j in times('mix')])
    def scenarios(r):
        mc=MC_r(r)
        inc=W.sum()*1000*(1/mc-1/MC)
        sec=b*M/mc*creep
        return dict(retained=r,modulus=mc,constant_post=(calc(144,0,mc)[0]-calc(24,0,mc)[0]).sum(),end_loss=inc,sec=sec,control=(end-pre).sum()+inc+sec+28.5)
    rmin=brentq(lambda r:scenarios(r)['control']-100,.1,1.)
    cases=[scenarios(r) for r in [1.,.9,.8,.7,.6,rmin,.5]]
    dump('mix_sensitivity',cases)
    for r in cases:print('sens',*[round(v,5) for v in r.values()])
    for x,n,ex in [(0,40,0),(0,80,0),(0,20,1.9),(18,20,1.9)]:
        s=section(x,n,extra=ex)[-1]
        print('check',x,n,ex,s(24)[0].sum(),s(144)[0].sum(),(s(144)[0]-s(24)[0]).sum())
    print('uniform',129*20000/MC)
    assert np.isclose(W.sum(),stress_z(0,z,(6,.5,4,10)).sum())
    assert abs(calc(10000)[0].sum()-W.sum()*1000/MC)<1e-5
if __name__=='__main__':main()
