"""Kratos Q2/Q1 constrained columns for checking the radial-only hand calculation.

Each 1 m cell has independent pressure DOFs, fixed lateral displacement,
a fixed lower face and uniform top traction from the strip stress history.
The 20 compressions are summed. This is a series of confined tests, not a
continuous 2-D foundation. Zero Darcy flux, including between cells. Each
drain is coupled to the specified vacuum by a distributed sink. Time in years.
Run after vac_hand.py to obtain the comparison against vac_section.csv.
"""
import numpy as np
from vac_hand import stress
from vacuum import ROOT, loads, rate, PEAK, M, S, write
from geo import element


def calculate():
    C, Q, _, B = element(1., 1.)
    # y=0 at the loaded face, y=1 at the fixed face; positive y is down.
    free=np.array([1,3,9,11,15,17])
    C=C[np.ix_(free,free)]
    Q=Q[free,:]
    f=np.array([1.,1.,4.,0.,0.,0.])/6.
    z=np.arange(.5,20.)
    x=np.arange(0.,18.00001,.125)
    L=(rate(z)*(S+1/M))[:,None,None]*B/S
    # Eliminate mechanical DOFs exactly, from
    # C_r du - Q dp = f dq;  Q.T du + B_r dp + dt L (p_mid + v) = 0.
    G=np.linalg.solve(C,Q)
    h=np.linalg.solve(C,f)
    D=B+Q.T@G
    jump=np.linalg.solve(D,-Q.T@h)
    np.testing.assert_allclose(jump,1/(1+M*S),atol=1e-11,rtol=0)
    print('beta',jump[0])
    I=np.broadcast_to(np.eye(4),(20,4,4))
    def propagate(r,days,n):
        dt=days/n/365.
        half=dt*L*.5
        step=np.linalg.solve(D/r+half,D/r-half)
        return np.linalg.matrix_power(step,n)
    # Shared midpoint pulses only. No hand-calculated pressure or strain enters.
    path=[]
    q=np.zeros((len(x),len(z))); v=0.
    for day,live in [(d,False) for d in range(1,731)]+[(730,True)]:
        key=loads(day,live)
        new=stress(x[:,None],z[None,:],key)
        path.append((day,new-q,v,key[-1]))
        q,v=new,key[-1]
    ref=np.genfromtxt(ROOT/'vac_section.csv',delimiter=',',names=True)
    np.testing.assert_allclose(x,ref['x'])
    rows=[]; curves=[]
    for n in (1,2,4,8):
        maps={r:propagate(r,.5,n) for r in (1,4)}
        p=np.zeros((len(z),4,len(x)))
        u=np.zeros((len(z),len(f),len(x)))
        for i,(day,dq,v0,v1) in enumerate(path):
            r=4 if day>PEAK else 1
            A=maps[r] if day>70 and i<730 else I
            # Second-order trapezoidal integration on both sides of each pulse.
            mid=A@(p+v0)-v0+jump[None,:,None]*dq.T[:,None,:]
            pn=A@(mid+v1)-v1
            u+=(G@(pn-p)+h[None,:,None]*dq.T[:,None,:])/r
            p=pn
            if i==729:
                u0=u.copy(); p0=p.copy()
        uj=u.copy()
        pn=propagate(4,3650.,7300*n)@p
        u+=G@(pn-p)/4
        def terms(displacement):
            return (f@displacement).T*1000.
        s0=terms(u0).sum(axis=1)
        immediate=terms(uj-u0).sum(axis=1)
        ds=terms(u-u0).sum(axis=1)
        error=ds-ref['delta']
        peak=ds.argmax()
        out=dict(substeps_per_half_day=n,dt_d=.5/n,x_m=x[peak],s730_mm=s0[peak],
            p9_5_kPa=p0[9,:,peak].mean(),instant_mm=immediate[peak],s4380_mm=(s0+ds)[peak],
            post_mm=ds[peak],hand_mm=ref['delta'][peak],error_mm=error[peak],
            max_abs_error_mm=np.abs(error).max(),relative_percent=100*error[peak]/ref['delta'][peak],
            edge_mm=ds[-1],beta=jump[0])
        print(out,flush=True)
        rows.append(out)
        curves.append(ds)
    assert np.max(np.abs(curves[-1]-curves[-2]))<.00005
    assert rows[-1]['max_abs_error_mm']<.00005
    write('vac_column',rows)


if __name__=='__main__':
    calculate()
