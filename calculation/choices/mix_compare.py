"""Matched 1-D checks of DMM consolidation with Kratos Q2/Q1 soil matrices.

Each square element represents a horizontal slice. Eliminate horizontal
displacements and equate vertical displacement and pore pressure at common
levels. Interface loads impose the 20 prescribed total-stress increments
from the hand calculation. A uniform profile isolates the stress assumption.
Run with the same environment as verify_fe.py.
"""
from math import pi
import numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import splu
from verify_fe import vert, block, element
from stage import dump, EP, M
import mix_hand as mh


def column(pitch, subdivisions, substeps, uniform=False, history=None):
    m = pi * .8**2 / (4 * pitch**2)
    b = 1 - m
    mc = m * EP + b * M
    extra = 1.9 if pitch == 1.50 else 0.
    if history is None:
        events, _, loads, _, _, _, _ = mh.section(extra=extra)
    else:
        assert not uniform
        events, loads=history
        assert np.allclose(events*substeps,np.rint(events*substeps),atol=1e-7,rtol=0)
    if uniform:
        loads[:] = np.array([10.5] + [19 * 5.5 / 6] * 6 +
                            ([extra] if extra else []) + [4., 10.])[:, None]
    h = 1 / subdivisions
    N = 20 * subdivisions
    C, Q, H, B = element(h, h)
    U = np.zeros((18, 3))
    U[1::2] = np.eye(3)[[0,0,2,2,0,1,2,1,1]]
    P = np.eye(2)[[0,0,1,1]]
    u = 2*np.arange(N)[:,None] + np.arange(3)
    p = np.arange(N)[:,None] + np.arange(2)
    def matrix(A, a, l, r, d):
        local = l.T @ A @ r
        shape = (int(a.max()+1), int(d.max()+1))
        return block(a,d,np.broadcast_to(local, (N, *local.shape)),shape)
    # bottom displacement and excess pore pressure on top are zero
    K = matrix(b*C + m*EP*vert(h),u,U,U,u)[:-1,:-1]
    Q = matrix(b*Q,u,U,P,p)[:-1,1:]
    H = matrix(b*H,p,P,P,p)[1:,1:]
    B = matrix(b*B,p,P,P,p)[1:,1:]
    def solver(dt):
        return splu(bmat([[K,-Q],[-Q.T,-B-dt*H]],format='csc'))
    jump, advance = solver(0.), solver(1/(12*substeps))
    forces = np.zeros(2*N)
    state = np.zeros(3*N)
    def step(factor):
        old = Q.T @ state[:2*N] + B @ state[2*N:]
        state[:] = factor.solve(np.r_[forces,-old])
    schedule = {round(t*substeps):s for t,s in zip(events,loads)}
    for k in range(min(schedule),144*substeps+1):
        if k > min(schedule):
            step(advance)
        if k == 24*substeps:
            pre = state[0]*1000
        if k in schedule:
            values = schedule[k]
            forces[::2*subdivisions] += h*np.diff(np.r_[0.,values])
            step(jump)
        if k == 24*substeps:
            after = state[0]*1000
    end = state[0]*1000
    # Independent analytical integration in time, with layerwise coefficients.
    z = np.arange(21)
    lam = (np.arange(100)+.5)*pi/20
    coef = .1 * loads @ (-np.diff(np.cos(z[:,None]*lam),axis=0)/lam)
    def analytical(month):
        t = (month-events)/12
        c = mh.K*mh.YEAR/mh.GAMMA_W/(mh.S+b/mc)
        pressure = (coef/lam*np.exp(-lam**2*c*np.maximum(t[:,None],0))).sum(1)/(mc*mh.S+b)
        return (loads.sum(1)-b*pressure)[t>0].sum()*1000/mc
    before, last = analytical(24), analytical(144)
    return dict(pitch_m=pitch, profile='uniform' if uniform else 'layered', dz_m=h,
                dt_month=1/substeps, pre_mm=pre, after_mm=after, end_mm=end, post_mm=end-pre,
                hand_pre_mm=before,hand_end_mm=last,hand_post_mm=last-before,
                diff_mm=end-pre-(last-before))


if __name__ == '__main__':
    rows = []
    for pitch in (1.60,1.50):
        for n,nt,uniform in [(1,2,False),(5,16,False),(10,64,False),(10,64,True)]:
            r = column(pitch,n,nt,uniform)
            print(r, flush=True)
            if n == 10:
                assert abs(r['diff_mm']) < .02
            rows.append(r)
    dump('mix_compare',rows)
