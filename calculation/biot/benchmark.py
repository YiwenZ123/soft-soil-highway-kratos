"""Constrained Biot column benchmark, m, kPa and years. Run with python -B benchmark.py.

Each 2D Kratos Q2/Q1 rectangle is restricted to the laterally invariant subspace:
ux=0, vertical displacement and excess pressure constant across the width at
each elevation. Kratos supplies the element matrices and solves the coupled
equations. No analytically calculated response is used as numerical input.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
import KratosMultiphysics as K
from geo import element, M, S, c, k, gw, YEAR

HEIGHT, WIDTH, LOAD = 20., 1., 100.
TIMES = (0., .5, 2., 5., 10., 12.)
N = 200
DT = 1./2000


def exact(t):
    """Single drainage, z measured downwards from the drained top.
    Itasca, One-Dimensional Consolidation, Eqs. (1)-(5), alpha=1.
    S is the inverse Biot modulus, not the 1D constrained storage.
    """
    storage = S + 1./M
    p0 = LOAD/(M*storage)
    cv = k*YEAR/(gw*storage)
    assert abs(cv-c) < 1.e-12
    if t == 0.:
        avg = mid = p0
    else:
        a = (np.arange(256)+.5)*np.pi
        decay = np.exp(-a*a*cv*t/HEIGHT**2)
        avg = 2*p0*np.sum(decay/a**2)
        mid = 2*p0*np.sum(decay*np.sin(.5*a)/a)
    return np.array([1000*HEIGHT*(LOAD-avg)/M, avg, mid])


def matrices(n):
    dz = HEIGHT/n
    C, Q, H, B = element(WIDTH, dz)
    # Local reduced columns ordered as (w_top, w_middle, w_bottom) and
    # (p_top, p_bottom); pressure field uses only corner nodes.
    U = np.zeros((18, 3))
    U[1::2] = np.eye(3)[[0,0,2,2,0,1,2,1,1]]
    P = np.eye(2)[[0,0,1,1]]
    Ce, Qe, He, Be = U.T@C@U, U.T@Q@P, P.T@H@P, P.T@B@P
    # Patch tests with a uniform pressure, vertical extension, and pressure gradient.
    z = np.array([0., .5*dz, dz])
    patch = [z@Ce@z, z@Qe@np.ones(2), z[::2]@He@z[::2], Be.sum()]
    np.testing.assert_allclose(np.array(patch)/(WIDTH*dz), [M, 1., k*YEAR/gw, S],
                               rtol=1.e-9, atol=1.e-14)
    # Interleaved global order [w0,p0,w1/2, w1,p1,w3/2, ..., wn,pn].
    ids = np.arange(n)[:,None]*3 + np.array([0,2,3,1,4])
    size = 3*n+2

    def assemble(local):
        return coo_matrix((np.tile(local.ravel(), n),
                           (np.repeat(ids,5,axis=1).ravel(), np.tile(ids,(1,5)).ravel())),
                          shape=(size,size)).tocsr()

    # Rows for pressure multiplied by -1. L x_new = f + history x_old,
    # where L = [[K, -Q],[-Q^T, -B - dt H]] before essential constraints.
    static = np.block([[Ce,-Qe],[-Qe.T,-Be]])
    permeation = np.zeros((5,5))
    permeation[3:,3:] = -He
    history = static.copy()
    history[:3] = 0.
    return assemble(static), assemble(permeation), assemble(history)


def linear_system(A, drained):
    # w_bottom=0. No flow is natural at base or sides. The instant of loading
    # is undrained everywhere; p_top=0 is imposed throughout the subsequent flow.
    free = np.ones(A.shape[0], dtype=bool)
    free[-2] = False
    if drained:
        free[1] = False
    a = A[free,:][:,free].tocsr()
    a.eliminate_zeros()
    a.sort_indices()
    m = a.shape[0]
    mat = K.CompressedMatrix(m,m)
    for i in range(m):
        for j in range(a.indptr[i], a.indptr[i+1]):
            mat[i,int(a.indices[j])] = float(a.data[j])
    solver = K.SkylineLUFactorizationSolver()
    solution = K.Vector(m,0.)
    print('SkylineLU', 'drained' if drained else 'undrained',
          'free DOFs', m, 'nonzeros', a.nnz)

    def solve(rhs):
        ok = solver.Solve(mat, solution, K.Vector(rhs[free].tolist()))
        if ok is False:
            raise RuntimeError("Kratos SkylineLU failed")
        state = np.zeros(A.shape[0])
        state[free] = np.asarray(solution)
        return state
    return solve, free


def sample(t, state, residual, active):
    p = state[1::3]
    # Exact integral of the piecewise linear excess pressure.
    avg = (.5*(p[0]+p[-1])+p[1:-1].sum())/(len(p)-1)
    fe = np.array([1000*state[0], avg, p[(len(p)-1)//2]])
    ref = exact(t)
    err = fe-ref
    print(f'{t:5.1f} a   FE {fe}   series {ref}   FE-series {err}')
    # Keep force (kN) and water-content (m^3) residuals separate for this
    # 1 m width and 1 m out-of-plane thickness. Ignore constrained rows.
    water = np.arange(len(state)) % 3 == 1
    r_force = np.max(abs(residual[active & ~water]))
    r_water = np.max(abs(residual[active & water]))
    assert r_force < 1.e-7 and r_water < 1.e-10 and np.all(np.isfinite(fe))
    np.testing.assert_array_less(abs(err), [.05,.005,.02])
    return [t,*fe,*ref,*err,r_force,r_water]


def main():
    K.ParallelUtilities.SetNumThreads(1)
    assert N % 2 == 0
    A, D, T = matrices(N)
    f = np.zeros(A.shape[0])
    f[0] = WIDTH*LOAD
    print(f'Q2/Q1 layers={N}, dz={HEIGHT/N} m, dt={DT} a, c={c} m^2/a')
    solve, active = linear_system(A, False)
    state = solve(f)
    rows = [sample(0., state, A@state-f, active)]
    L = A + DT*D
    solve, active = linear_system(L, True)
    step = 0
    for t in TIMES[1:]:
        last = round(t/DT)
        assert abs(t-last*DT) < 1.e-10
        while step < last:
            rhs = f + T@state
            state = solve(rhs)
            step += 1
        rows.append(sample(t, state, L@state-rhs, active))
    labels = ['settlement_mm','mean_p_kPa','mid_p_kPa']
    with Path(__file__).with_suffix('.csv').open('w', encoding='utf-8', newline='') as fp:
        out = csv.writer(fp)
        out.writerow(['years']+[tag+'_'+quantity for tag in ('fe','series','fe_minus_series')
                                for quantity in labels]+['max_force_residual_kN','max_water_residual_m3'])
        for row in rows:
            out.writerow([f'{value:.12g}' for value in row])


if __name__ == '__main__':
    main()
