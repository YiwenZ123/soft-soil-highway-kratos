"""Independent 3x3 Gaussian quadrature check on the Kratos templates."""
from geo import element,M,g,S,k,YEAR,gw
import numpy as np
def test(h,v):
    C,Q,H,B=element(h,v)
    xy=np.array([(-1,-1),(1,-1),(1,1),(-1,1),(0,-1),(1,0),(0,1),(-1,0),(0,0)])
    a,b=xy[:4].T
    def shape(y,i):
        L=np.array([.5*y*(y-1),1-y*y,.5*y*(1+y)])
        d=np.array([y-.5,-2*y,y+.5])
        return L[i+1],d[i+1]
    W=np.array([[M,M-2*g,0],[M-2*g,M,0],[0,0,g]])
    U=np.zeros_like(C);D=np.zeros_like(Q)
    R=np.zeros_like(H);J=np.zeros_like(B)
    pts,wt=np.polynomial.legendre.leggauss(3)
    for x,wx in zip(pts,wt):
        for z,wz in zip(pts,wt):
            L,A=shape(x,xy[:,0]);N,Z=shape(z,xy[:,1])
            grad=np.zeros((3,18))
            grad[0,::2]=grad[2,1::2]=2*A*N/h
            grad[1,1::2]=grad[2,::2]=2*L*Z/v
            F=(1+a*x)*(1+b*z)/4
            dF=np.array([a*(1+b*z)/h,b*(1+a*x)/v])/2
            dv=wx*wz*h*v/4
            U+=grad.T@W@grad*dv
            D+=np.outer(grad[0]+grad[1],F)*dv
            R+=dF.T@dF*(k*YEAR/gw)*dv
            J+=np.outer(F,F)*S*dv
    norms=[np.linalg.norm(A-B)/np.linalg.norm(B) for A,B in zip((C,Q,H,B),(U,D,R,J))]
    print('cell',h,v,'relative Frobenius errors K, Q, H, S',np.array(norms))
    assert max(norms)<1e-10
for h,v in [(1.5,.97),(.75,.485),(1.5,1.),(.75,.5),(1.,.1)]:test(h,v)
