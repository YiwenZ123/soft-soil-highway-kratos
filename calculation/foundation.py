"""Course design. SI units m, kN, kPa, yr; run with Python + numpy + scipy.
Displacement positive down. Square Mindlin elements with MITC edge shear interpolation.
"""
from pathlib import Path
from math import pi, tan, radians, exp, log, sqrt
import numpy as np
from scipy.sparse import coo_matrix, bmat, csc_matrix
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist
from scipy.special import roots_legendre
from numpy.polynomial.legendre import leggauss
out=Path(__file__).resolve().parent
def write(name,head,data):
    np.savetxt(out/name, np.asarray(data), fmt='%.8f', delimiter=',',header=head, comments='')
cv=1e-9*2000/9.81*365*86400
def pressure(x):
    return 19*np.clip((30-abs(x))/2,0,6)
def stress(x,z):
    # Boussinesq strip, Gauss integration with breakpoints.
    a,w=roots_legendre(96)
    def part(l,r,fn):
        t=(l+r+(r-l)*a)/2
        return np.sum((r-l)/2*w*fn(t)*2*z**3/pi/((x-t)**2+z**2)**2)
    def primitive(t):
        return (np.arctan((t-x)/z)+z*(t-x)/((t-x)**2+z*z))/pi
    uniform=primitive(18)-primitive(-18)
    return np.array([114*uniform+part(-30,-18,pressure)+part(18,30,pressure),4*uniform,10*uniform])
def U(t,H=20,cv=cv):
    # homogeneous initial pore pressure; mean vertical degree
    if t<=0: return 0.
    m=np.arange(1,600,2)
    return 1-sum(8/pi**2/m**2*np.exp(-(m*pi/2)**2*cv*t/H**2))
def base():
    stress_table=np.array([[z,*stress(0,z),*stress(18,z)] for z in np.arange(.5,20,1.)])
    write('layers.csv','z,fill0,pave0,live0,fill18,pave18,live18',stress_table)
    S=stress_table[:,1:].sum(axis=0)*.5 # mm
    print('cv, ultimate (mm)',cv,S)
    S=S[:3]
    print('z=1,5,9,13,17',np.array([stress(0,z) for z in [1,5,9,13,17]]))
    # 6 equal stress steps at midpoints of months 13..18, surface at month 23
    tf=(12.5+np.arange(6))/12
    def history(t,H=20,C=0):
        def combined(age):
            if age<=0:return 0.
            return 1-(1-U(age,H))*exp(-C*age)
        return np.array([S[0]*sum(combined(t-j) for j in tf)/6,S[1]*combined(t-23/12),S[2]*combined(t-2)])
    T=np.arange(0,12.001,1/12)
    de=1.05*1.2
    dw=2*(.1+.004)/pi
    F=log(de/dw)-.75+3*log(3)
    Cs=[0,8*cv/(de**2*F),8*cv/(de**2*(F+3*log(3)))]
    print('drain',de,dw,F,Cs)
    for H,C in [(20,0),(10,0),(20,Cs[1]),(20,Cs[2])]:
        b=history(2,H,C)
        a=history(12,H,C)
        print('Hdr,radial C, 2y,12y,post,components',H,C,b.sum(),a.sum(),(a-b).sum(),a-b)
    write('history.csv','yr,untreated,twosided,pvd,pvdslow',[[t,*[sum(history(t,H,C)) for H,C in [(20,0),(10,0),(20,Cs[1]),(20,Cs[2])]]] for t in T])
    # 1D finite-volume solution at cell centers, uniform initial excess head
    from scipy.linalg import eigh_tridiagonal
    n=200
    diag=-2*np.ones(n); diag[0]=-3; diag[-1]=-1
    e,v=eigh_tridiagonal(diag,np.ones(n-1))
    for t in [.5,2,10,12]:
        num=1-np.sum(v.sum(axis=0)**2*np.exp(e*cv*t/(20/n)**2))/n
        print('U(t), FVM',t,U(t),num)
    print('pvd average pre and U at operation travel',history(2,20,Cs[1]),U(10))
D=.8; area=pi*D**2/4; L=22.4; E=32.5e6; nu=.2; t=.6
wt=area*25
drag=pi*D*(500-10*.6-.75*.6**2)
dragint=pi*D*(23*(500-10*.6-.75*.6**2)-(6000-5*.6**2-.5*.6**3))
piles=np.array([(x,y) for x in np.arange(-30,30.1,3) for y in np.arange(1.5,18,3)])
p=len(piles)
def elem(h):
    # nodes counterclockwise. per node: w, bx, by. gamma = grad(w) - beta
    corner=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    def matrix(x,y):
        a,b=corner.T
        N=(1+a*x)*(1+b*y)/4; Nx=a*(1+b*y)/(2*h); Ny=b*(1+a*x)/(2*h)
        B=np.zeros((3,12)); S=np.zeros((2,12))
        B[0,1::3]=Nx; B[1,2::3]=Ny; B[2,1::3]=Ny; B[2,2::3]=Nx
        S[0,0::3]=Nx; S[1,0::3]=Ny; S[0,1::3]=-N; S[1,2::3]=-N
        return B,S,N
    Db=E*t**3/(12*(1-nu**2))*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    Ds=5/6*E*t/(2*(1+nu))
    ke=np.zeros((12,12))
    for x,y in corner/sqrt(3):
        B,_,N=matrix(x,y)
        Sx=sum((1+i*y)/2*matrix(0,i)[1][0] for i in (-1,1))
        Sy=sum((1+i*x)/2*matrix(i,0)[1][1] for i in (-1,1))
        S=np.array([Sx,Sy])
        ke+=(B.T@Db@B+Ds*S.T@S)*h*h/4
    return ke,Db@matrix(0,0)[0]
def plate(h):
    nx,ny=round(63/h),round(18/h)
    xv=np.linspace(-31.5,31.5,nx+1); yv=np.linspace(0,18,ny+1)
    x,y=np.meshgrid(xv,yv); n=x.size
    cells=np.arange(n).reshape(x.shape)[:-1,:-1].ravel()[:,None]+np.array([0,1,nx+2,nx+1])
    dofs=(cells[:,:,None]*3+np.arange(3)).reshape(-1,12)
    ke,B=elem(h)
    K=coo_matrix((np.tile(ke.ravel(),len(cells)),(np.repeat(dofs,12,axis=1).ravel(),
                         np.tile(dofs,(1,12)).ravel())),shape=(3*n,3*n)).tocsc()
    X=x.ravel()[cells].mean(1); Y=y.ravel()[cells].mean(1)
    f=np.zeros((3*n,2))
    for c,q in enumerate([4,14]):
        # exact bilinear load for linear span across each cell
        p1=pressure(X-h/2); p2=pressure(X+h/2)
        cent=15+pressure(X)+q*(abs(X)<18)
        for j,sign in enumerate([-1,1,1,-1]):
            np.add.at(f[:,c],3*cells[:,j],(cent+sign*(p2-p1)/6)*h*h/4)
    # reciprocal, uniform circular pile head traction, integrated by polar quadrature
    r,gw=leggauss(20); r=(r+1)*.2
    a=np.arange(128)*pi/64
    dx=(r[:,None]*np.cos(a)).ravel(); dy=(r[:,None]*np.sin(a)).ravel()
    weights=np.repeat(gw*.2*2*r/.4**2/128,len(a))
    W=np.zeros((n,p))
    for j,(x0,y0) in enumerate(piles):
        ix=(x0+31.5+dx)/h; iy=(y0+dy)/h
        i=ix.astype(int); k=iy.astype(int)
        for di in [0,1]:
            for dk in [0,1]:
                np.add.at(W[:,j],(i+di)+(k+dk)*(nx+1),
                    weights*(1-abs(ix-i-di))*(1-abs(iy-k-dk)))
    assert np.max(abs(W.sum(0)-1))<1e-10
    row,col=np.nonzero(W)
    W=coo_matrix((W[row,col],(3*row,col)),shape=(3*n,p)).tocsc()
    # single plate stiffness factorization, fixing three independent w DOFs.
    constrained=[0,3*nx,3*(n-1)]
    free=np.ones(3*n,dtype=bool); free[constrained]=False
    lu=splu(K[free,:][:,free].tocsc())
    def solver(F):
        v=np.zeros_like(F)
        v[free]=lu.solve(F[free])
        return v
    mode=np.zeros((3*n,3)); mode[0::3]=np.c_[np.ones(n),x.ravel(),y.ravel()]
    mode[1::3,1]=1; mode[2::3,2]=1
    P=W.T@mode
    A=np.empty((p,p))
    for k in range(0,p,8):
        A[:,k:k+8]=W.T@solver(W[:,k:k+8].toarray())
    V=solver(f)
    def solve(col,Er,groups,alpha,creep,fac,shrink):
        # Repeated adjacent panels with corresponding pile forces. Finite group at centre.
        G=np.zeros((p,p))
        for j in range(-groups,groups+1):
            dist=cdist(piles,piles+[0,18*j])
            dist[dist==0]=D/pi
            G+=(1-.25**2)/(pi*Er*1000*dist)
        C=G+np.eye(p)*L*(1+creep)/(E*area)
        d=G.sum(1)*(alpha*drag+wt*L)+(wt*L**2/2+alpha*dragint)*(1+creep)/(E*area)+L*shrink
        mat=np.block([[A/fac+C,-P],[P.T,np.zeros((3,3))]])
        sol=np.linalg.solve(mat,np.r_[W.T@V[:,col]/fac-d,mode.T@f[:,col]])
        R=sol[:p]
        u=solver(f[:,col]-W@R)/fac+mode@sol[p:]
        M=u[dofs]@B.T*fac
        assert np.max(abs(W.T@u-C@R-d))<1e-7
        assert abs(R.sum()-f[:,col].sum())<1.e-4
        return R,u[::3]*1e3,M
    return x.ravel(),y.ravel(),X,Y,solve
def run(h,details):
    x,y,X,Y,solve=plate(h)
    cases=[(1000,8,1,1.5,.25,.00015)]
    if details:
        cases+=[(1000,8,0,1.5,.25,.00015),(1000,8,.5,1.5,.25,.00015),
                (500,8,1,1.5,.25,.00015),(2000,8,1,1.5,.25,.00015),
                (1000,2,1,1.5,.25,.00015),(1000,27,1,1.5,.25,.00015),
                (500,27,1,2,.2,.0002),(300,27,1,2,.2,.0002),(1000,8,0,0,.5,0)]
    res=[]
    for i,(Er,groups,alpha,creep,fac,shrink) in enumerate(cases):
        r0,u0,m0=solve(0,Er,groups,0,0,.5,0)
        r1,u1,m1=solve(1,Er,groups,alpha,creep,fac,shrink)
        change=u1-u0
        M=np.maximum(np.abs(m0),np.abs(m1))
        eq=M[:,:2]+M[:,2:]
        loc=np.argmax(change)
        if i==0:
            print('h',h,'pre / late reactions',r0.sum(),r1.sum(),r0.min(),r0.max(),r1.min(),r1.max())
            print('M0/M1 abs extremes',abs(m0).max(axis=0),abs(m1).max(axis=0),'Wood-Armer envelope',eq.max(axis=0))
            print('max u0,u1,change x,y',u0.max(),u1.max(),change[loc],x[loc],y[loc])
            if details:
                mask=np.isclose(y,9)
                write('section.csv','x,before,after,post',np.c_[x[mask],u0[mask],u1[mask],change[mask]])
                write('reactions.csv','x,y,R0_kN,R1_kN',np.c_[piles,r0,r1])
                for s in [0,9,15,18,21,24,27,30]:
                    j=mask & np.isclose(x,s)
                    print(s, u0[j][0],u1[j][0],change[j][0],r1[np.isclose(piles[:,0],s)].max())
                print('slope across running width per 3m',np.max(abs(np.diff(np.interp(np.arange(-18,19,3),x[mask],change[mask])))))
                for a in [m0,m1]:
                    print('max/min and position',a.min(0),a.max(0),[(X[k],Y[k]) for k in np.argmax(abs(a),axis=0)])
        res.append([Er,18*(groups*2+1),alpha,creep,fac,shrink*1e6,u0.max(),u1.max(),change.max(),
                    change.max()+28.5,r1.min(),r1.max(),eq.max()])
    print(np.round(res,3))
    if details:write('scenarios.csv','Er_MPa,Length_m,alpha,creep,slab_ratio,shrink_micro,before_max_mm,after_max_mm,delta_max_mm,with_28.5_mm,Rmin,Rmax,Menv',res)
if __name__=='__main__':
    base()
    print('drag,integral,weight',drag,dragint,wt*L)
    run(.5,False)
    run(.375,False)
    run(.25,True)
    run(.1875,False)
    run(.15,False)
