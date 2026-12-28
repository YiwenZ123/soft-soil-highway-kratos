"""Eight staged load increments on the equivalent constrained column.
Only input stresses from layers.csv are used.  Kratos supplies the full
quadrature matrices. Time marching uses a sparse LU for a fixed step.
A drained boundary applies to positive time increments, not load jumps.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.sparse.linalg import splu
from scipy.sparse import diags
from benchmark import matrices
from geo import M, S, YEAR, k, gw

HERE = Path(__file__).resolve().parent
loads = np.genfromtxt(HERE.parent/'layers.csv', delimiter=',',skip_header=1)[:,1:4].mean(axis=0)
dq = np.r_[np.repeat(loads[0]/6,6),loads[1:]]
months = np.r_[np.arange(12.5,18),23.,24.]
def compute(storage,n=200,step=128):
    A,D,T=matrices(n)
    # Delete the pressure storage block only for the incompressible limit.
    if storage==0.:
        p=diags((np.arange(A.shape[0])%3==1).astype(float))
        B=p@A@p
        A=A-B
        T=T-B
    ids=np.delete(np.arange(A.shape[0]),-2)
    water=ids[ids!=1]
    def factor(K,I):
        return splu(K[I][:,I].tocsc())
    jump=factor(A,ids)
    wait=factor(A+D/(12*step),water)
    u=np.zeros(A.shape[0])
    f=np.zeros_like(u)
    def move(factor,I):
        rhs=(f+T@u)[I]
        u.fill(0.)
        u[I]=factor.solve(rhs)
    def exact(m,after=False):
        ages=(m-months)/12
        use=(ages>=0) if after else (ages>0)
        cv=k*YEAR/gw/(1/M+storage)
        freq=(np.arange(500)+.5)*np.pi
        remain=2*np.exp(-np.outer(ages[use]*cv/400,freq**2))@(1./freq**2)
        remain[ages[use]==0]=1.
        return 20000./M*dq[use]@(1-remain/(1+M*storage))
    rows=[]
    def record(m,stage):
        ref=exact(m,stage=='after')
        err=1000*u[0]-ref
        rows.append([storage,n,1/step,m,stage,float(f[0]),ref,1000*u[0],err])
    pulses={round(m*step):q for m,q in zip(months,dq)}
    for i in range(min(pulses),144*step+1):
        if i>min(pulses): move(wait,water)
        if i in pulses:
            record(i/step,'before')
            f[0]+=pulses[i]
            move(jump,ids)
            record(i/step,'after')
        elif i in (18*step,144*step): record(i/step,'end')
    a,b,c=np.array([r[-3:] for r in rows[-3:]])
    print(storage,'pre',a,'instant',b,'end',c,'post',c-a)
    assert abs((c-a)[2])<.02
    return rows
if __name__=='__main__':
    rows=compute(0.)+compute(S)
    with (HERE/'staged.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('storage,n,step_month,month,stage,q_kPa,series_mm,fe_mm,error_mm'.split(','))
        w.writerows(rows)
