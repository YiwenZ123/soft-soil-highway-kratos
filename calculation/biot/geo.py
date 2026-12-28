"""Kratos GeoMechanics Q2/Q1 template matrices. Units m, kPa, second."""
import numpy as np
import KratosMultiphysics as K
import KratosMultiphysics.GeoMechanicsApplication as G
V=K.KratosGlobals.GetVariable
YEAR=365*86400
k=1.e-9
gw=9.81
M,nu,nu_u=2000.,.35,.49
E=M*(1+nu)*(1-2*nu)/(1-nu)
g=E/(2*(1+nu))
Kd=E/(3*(1-2*nu))
Ku=2*g*(1+nu_u)/(3*(1-2*nu_u))
S=1/(Ku-Kd)
c=k*YEAR/gw/(1/M+S)
def geo(dx,dz):
    model=K.Model()
    mp=model.CreateModelPart("soil")
    mp.SetBufferSize(2)
    for v in 'DISPLACEMENT VELOCITY ACCELERATION VOLUME_ACCELERATION WATER_PRESSURE DT_WATER_PRESSURE HYDRAULIC_DISCHARGE REACTION REACTION_WATER_PRESSURE'.split():
        mp.AddNodalSolutionStepVariable(V(v))
    p=mp.CreateNewProperties(1)
    kv=k*1.e-6/gw
    for name,value in dict(YOUNG_MODULUS=E,POISSON_RATIO=nu,THICKNESS=1.,DENSITY_WATER=1.,DENSITY_SOLID=2.65,POROSITY=.5,BULK_MODULUS_SOLID=3.6e7,BULK_MODULUS_FLUID=.5/(S-.5/3.6e7),BIOT_COEFFICIENT=1.,PERMEABILITY_XX=kv,PERMEABILITY_YY=kv,PERMEABILITY_XY=0.,DYNAMIC_VISCOSITY=1.e-6,PERMEABILITY_CHANGE_INVERSE_FACTOR=0.,IGNORE_UNDRAINED=False).items():
        p.SetValue(V(name),value)
    p.SetValue(K.CONSTITUTIVE_LAW,K.KratosGlobals.GetConstitutiveLaw('GeoLinearElasticPlaneStrain2DLaw').Clone())
    xy=np.array([(0,0),(1,0),(1,1),(0,1),(.5,0),(1,.5),(.5,1),(0,.5),(.5,.5)])*[dx,dz]
    for i,(x,z) in enumerate(xy,1):
        node=mp.CreateNewNode(i,x,z,0.)
        for dof in [K.DISPLACEMENT_X,K.DISPLACEMENT_Y,K.DISPLACEMENT_Z,K.WATER_PRESSURE]:
            node.AddDof(dof)
    el=mp.CreateNewElement('SmallStrainUPwDiffOrderElement2D9N',1,list(range(1,10)),p)
    info=mp.ProcessInfo
    info[K.DOMAIN_SIZE]=2
    info[K.DELTA_TIME]=1.
    info[V('VELOCITY_COEFFICIENT')]=1.
    info[V('DT_PRESSURE_COEFFICIENT')]=1.
    el.Initialize(info)
    def lhs(t):
        info[V('DT_PRESSURE_COEFFICIENT')]=float(t)
        A=K.Matrix(); b=K.Vector()
        el.CalculateLocalSystem(A,b,info)
        return np.asarray(A).copy()
    a,b=lhs(0),lhs(1)
    C,Q=a[:18,:18],a[:18,18:]
    H=-a[18:,18:]
    B=(a-b)[18:,18:]
    x=xy[:4,0]
    u=np.c_[xy[:,0],np.zeros(9)].ravel()
    assert np.allclose(np.array([u@C@u,u@Q@np.ones(4),x@H@x,B.sum()])/(dx*dz),[M,1,k/gw,S],rtol=1e-8,atol=1e-17)
    assert np.allclose(a,a.T,atol=1e-9)
    a[18:,18:]*=YEAR
    return a,B

def element(dx,dz):
    """Full quadrature on a rectangular Q2/Q1 cell via Kratos subcell matrices.
    Kratos uses 2x2 Gauss by default. Restrict the same parent field to each
    quadrant, integrate there, then cancel the x^4 or z^4 quadrature error.
    Each integrand is at most cubic in the other direction. No x^4 z^4 term.
    """
    A,B=geo(dx,dz)
    R,b=geo(dx/2,dz/2)
    F=np.zeros_like(A)
    grid=np.array([(0,0),(2,0),(2,2),(0,2),(1,0),(2,1),(1,2),(0,1),(1,1)])
    def lag(x):
        return np.array([(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)])
    for I,J in grid[:4]//2:
        T=np.zeros_like(A)
        for i,(x,z) in enumerate((grid/2+[I,J])/2):
            l=lag(x)[grid[:,0]]*lag(z)[grid[:,1]]
            T[2*i,0:18:2]=T[2*i+1,1:18:2]=l
            if i<4:T[18+i,18:]=[(1-x)*(1-z),x*(1-z),x*z,(1-x)*z]
        F+=T.T@R@T
    Z=(16*F-A)/15
    C=Z[:18,:18]
    assert np.linalg.matrix_rank(C,tol=1.e-8)==15
    assert np.allclose(Z[:18,18:],A[:18,18:],atol=1.e-11)
    assert np.allclose(Z[18:,18:],A[18:,18:],atol=1.e-11)
    return C,Z[:18,18:],-Z[18:,18:],B

if __name__=='__main__':
    print('E,G,Kd,Ku,S,c',E,g,Kd,Ku,S,c)
    for dx,dz in [(1.5,.97),(.75,.485),(1.,.1)]:
        C,Q,H,B=element(dx,dz)
        print(dx,dz,'ranks',*[np.linalg.matrix_rank(a) for a in (C,Q,H,B)])
