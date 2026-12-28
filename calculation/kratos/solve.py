"""Quarter-panel verification in Kratos Multiphysics 10.4.0.
SI convention m, kN, kPa. u_z positive UP. No displacement or pile reaction
from the reference code is used as input. Matrix assembly in SciPy, element
evaluation and global sparse solution in Kratos. Run from any directory.
"""
from pathlib import Path
import argparse, json, time, math, sys, importlib.metadata as meta
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix, csr_matrix
import KratosMultiphysics as K
import KratosMultiphysics.StructuralMechanicsApplication as S
import KratosMultiphysics.LinearSolversApplication
K.ParallelUtilities.SetNumThreads(1)
OUT=Path(__file__).resolve().parent
T=.60; D=.80; E=32.5e6; NU=.20; LP=22.4; AREA=math.pi*D**2/4
POS=np.array([(x,y) for y in (1.5,4.5,7.5) for x in np.arange(0.,30.01,3.)])
SHARE=np.where(POS[:,0]==0,.5,1.)

# Input parameters, not fitted to the reference solution
CASES={'before':(4.,.50,0.,0.,0.),'traffic':(14.,.50,0.,0.,0.),
       'after':(14.,.25,1.,1.5,150.e-6)}
def compliance(stage,Er=1.e6,ng=8):
    q,fac,alpha,creep,eps=CASES[stage]
    # Each column is the response to one kN of force in the modelled part.
    # Mirror the unknowns in x=0 and y=9, but do not duplicate a centreline pile.
    G=np.zeros((33,33))
    for j,(a,b) in enumerate(POS):
        for x in np.unique([a,-a]):
            for y in [b,18.-b]:
                offsets=y+18.*np.arange(-ng,ng+1)
                r=np.hypot(POS[:,0,None]-x,POS[:,1,None]-offsets)
                kernel=np.where(r==0.,1./D,1./(math.pi*np.maximum(r,1.e-10)))
                G[:,j]+=(1.-.25**2)*kernel.sum(1)/Er
    # Integrate distributed negative skin friction with a separate Gauss rule.
    s,w=leggauss(8)
    depth=.6+(s+1)*9.7
    traction=alpha*math.pi*D*(10+1.5*depth)
    Qneg=9.7*w@traction
    Jneg=9.7*w@(traction*(23.-depth))
    W=25.*AREA*LP
    J=(1.+creep)/(E*AREA)
    d=G.sum(1)*(W+Qneg)+J*(W*LP/2+Jneg)+eps*LP
    C=(G+np.eye(33)*(LP*J))/SHARE[None,:]
    assert np.max(abs(C-C.T))<1e-16
    return C,d

def mesh(h,nz):
    nx=round(31.5/h); ny=round(9/h)
    assert max(abs(nx*h-31.5),abs(ny*h-9),abs(round(18/h)*h-18))<1e-10
    xv=np.linspace(0.,31.5,nx+1); yv=np.linspace(0.,9.,ny+1)
    x,y=np.meshgrid(xv,yv)
    zlevels=np.linspace(-T,0.,nz+1) if nz else [-T/2]
    xyz=np.array([(a,b,z) for z in zlevels for a,b in zip(x.ravel(),y.ravel())])
    corners=(np.arange(x.size).reshape(x.shape)[:-1,:-1].flatten()[:,None]
             +np.array([0,1,nx+2,nx+1]))
    cells=(np.vstack([np.hstack([corners,corners+x.size])+layer*x.size
                      for layer in range(nz)]) if nz else corners.copy())
    return xv,yv,xyz,corners,cells

def kratos_stiffness(xyz,cells,nz):
    """All cells evaluated on their Kratos geometries, unit stiffness multiplier."""
    model=K.Model(); mp=model.CreateModelPart("Panel");mp.SetBufferSize(2)
    mp.ProcessInfo[K.DOMAIN_SIZE]=3
    variables=[K.DISPLACEMENT,K.ROTATION,K.REACTION,K.REACTION_MOMENT,K.VOLUME_ACCELERATION,S.POINT_LOAD]
    for var in variables:mp.AddNodalSolutionStepVariable(var)
    prop=mp.CreateNewProperties(1)
    for var,value in [(K.YOUNG_MODULUS,E),(K.POISSON_RATIO,NU),(K.DENSITY,0.),(K.THICKNESS,T)]:
        prop.SetValue(var,value)
    prop.SetValue(K.CONSTITUTIVE_LAW,S.LinearElastic3DLaw() if nz else S.LinearElasticPlaneStress2DLaw())
    prop.SetValue(K.VOLUME_ACCELERATION,[0.,0.,0.])
    for j,(x,y,z) in enumerate(xyz):mp.CreateNewNode(j+1,x,y,z)
    for var,reac in [('DISPLACEMENT','REACTION'),('ROTATION','REACTION_MOMENT')]:
        for a in ('_X','_Y','_Z'):
            K.VariableUtils().AddDof(getattr(K,var+a),getattr(K,reac+a),mp)
    name='SmallDisplacementElement3D8N' if nz else 'ShellThickElement3D4N'
    pick=np.arange(24) if nz else np.array([6*i+j for i in range(4) for j in (2,3,4)])
    local=np.empty((len(cells),len(pick),len(pick)))
    lhs=K.Matrix();rhs=K.Vector()
    for i,row in enumerate(cells):
        el=mp.CreateNewElement(name,i+1,(row+1).tolist(),prop)
        el.Initialize(mp.ProcessInfo)
        el.CalculateLocalSystem(lhs,rhs,mp.ProcessInfo)
        assert lhs.Size1()==24
        local[i]=np.asarray(lhs)[np.ix_(pick,pick)]
    print(name, 'nodes',mp.NumberOfNodes(),'elements',mp.NumberOfElements(),
          'trace first reduced element stiffness',np.trace(local[0]),flush=True)
    dofs=(cells[:,:,None]*3+np.arange(3)).reshape(len(cells),-1)
    nel=dofs.shape[1]
    mat=coo_matrix((local.ravel(),(np.repeat(dofs,nel,axis=1).ravel(),np.tile(dofs,(1,nel)).ravel())),
                   shape=(3*len(xyz),)*2).tocsr()
    # 3D: ux=0 on x=0 and uy=0 on y=9. Plate: ry=0 and rx=0 there.
    active=np.ones((len(xyz),3),dtype=bool)
    active[xyz[:,0]==0,0 if nz else 2]=False
    active[xyz[:,1]==9,1]=False
    return model,mat,active.ravel()

def weights(xv,yv,xyz,nz):
    """Circle averaging in area coordinates. Centreline pile uses a half-disc."""
    h=xv[1]; C=np.zeros((len(xv)*len(yv),33))
    a,w=leggauss(36)
    radius=.5*D*np.sqrt((1+a)*.5)
    for j,(x,y) in enumerate(POS):
        theta=((np.arange(256)+.5)/256.-.5)*2*math.pi*SHARE[j]
        u=(x+np.outer(radius,np.cos(theta)).ravel())/h
        v=(y+np.outer(radius,np.sin(theta)).ravel())/h
        i=u.astype(int);k=v.astype(int)
        for di in (0,1):
            for dk in (0,1):
                val=(1.-abs(u-i-di))*(1.-abs(v-k-dk))*np.repeat(.5*w/256,256)
                np.add.at(C[:,j],i+di+(k+dk)*len(xv),val)
    np.testing.assert_allclose(C.sum(0),1.,atol=1e-12)
    rows,cols=np.nonzero(C)
    return coo_matrix((C[rows,cols],(rows*3+(2 if nz else 0),cols)),shape=(3*len(xyz),33)).tocsr()

def external(corners,xv,yv,xyz,nz,h,stage):
    """Load on upper face. Equivalent distributed plate weight applied at top."""
    rhs=np.zeros(3*len(xyz))
    for a in (-1/math.sqrt(3),1/math.sqrt(3)):
        for b in (-1/math.sqrt(3),1/math.sqrt(3)):
            N=np.array([(1-a)*(1-b),(1+a)*(1-b),(1+a)*(1+b),(1-a)*(1+b)])*.25
            x=xyz[corners,0]@N
            q=15.+19.*np.minimum(np.maximum((30.-x)*.5,0.),6.)+CASES[stage][0]*(x<=18.)
            for j in range(4):
                np.add.at(rhs,3*(corners[:,j]+nz*len(xv)*len(yv))+(2 if nz else 0),-q*N[j]*h*h/4.)
    return rhs

def kratos_solve(A,b):
    """Solve the symmetric positive definite displacement system by Kratos CG."""
    A=A.tocsr(); A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
    n=len(b); cm=K.CompressedMatrix(n,n)
    for i in range(n):
        for j in range(A.indptr[i],A.indptr[i+1]):
            cm[i,int(A.indices[j])]=float(A.data[j])
    vec=K.Vector(b.tolist()); solution=K.Vector(n,0.)
    solver=K.CGSolver(1.e-11,30000,K.DiagonalPreconditioner())
    print('Kratos solver',str(solver).splitlines()[0],'n',n,'nnz',A.nnz,flush=True)
    ok=solver.Solve(cm,solution,vec)
    v=np.array(solution,copy=True)
    residual=np.max(abs(A@v-b))
    print('Solve returned',ok,'unscaled residual infinity norm',residual,'iterations',solver.GetIterationsNumber(),flush=True)
    assert ok is not False and np.all(np.isfinite(v)) and residual<1.e-5
    return v

def reflect(a):
    a=np.concatenate([a[:,1:][:,::-1],a],axis=1)
    return np.vstack([a,a[-2::-1,:]])

def vtk(path,x,y,fields,z=(0.,)):
    with open(path,'w') as f:
        f.write('# vtk DataFile Version 3.0\nKratos plate top settlement (positive downward, mm)\nASCII\nDATASET RECTILINEAR_GRID\n')
        f.write(f'DIMENSIONS {len(x)} {len(y)} {len(z)}\n')
        for label,v in zip('XYZ',(x,y,z)):
            f.write(f'{label}_COORDINATES {len(v)} double\n')
            np.savetxt(f,np.asarray(v)[None,:],fmt='%.9g')
        f.write(f'POINT_DATA {len(x)*len(y)*len(z)}\n')
        for name,values in fields.items():
            f.write(f'SCALARS {name}_mm double 1\nLOOKUP_TABLE default\n')
            np.savetxt(f,values.ravel(),fmt='%.9f')

def run(h,nz,base,traffic=False,Er=1.e6,ng=8):
    start=time.perf_counter()
    print('Grid',h,'thickness divisions',nz,'name',base,'Er in kPa',Er,'length',18*(2*ng+1),'after',CASES['after'],flush=True)
    xv,yv,xyz,corners,cells=mesh(h,nz)
    model,mat,active=kratos_stiffness(xyz,cells,nz)
    mp=model['Panel']
    B=weights(xv,yv,xyz,nz)
    K0=mat[active,:][:,active]; Br=B[active,:]
    fields={}; solid_fields={}; reactions={}; data={'name':base,'Er_kPa':Er,'length_m':18*(2*ng+1),'after_params':CASES['after'],'h':h,'layers':nz,'nodes':len(xyz),'cells':len(cells)}
    for stage in (['before','traffic','after'] if traffic else ['before','after']):
        C,d=compliance(stage,Er,ng)
        f=external(corners,xv,yv,xyz,nz,h,stage)
        fac=CASES[stage][1]
        # Eliminate pile forces by the 33x33 pile flexibility matrix.
        Ci=np.linalg.inv(C)
        A=K0*fac+Br@csr_matrix(Ci)@Br.T
        b=f[active]-Br@(Ci@d)
        sol=kratos_solve(A,b)
        u=np.zeros(mat.shape[0]);u[active]=sol
        r=-Ci@(Br.T@sol+d)
        eq=max(abs((mat@u*fac-B@r-f)[active]))
        compat=max(abs(B.T@u+C@r+d))*1000.
        err=abs(r.sum()+f.sum())*4.
        total=118098 if stage=='before' else 124578
        assert abs(4*f.sum()+total)<1.e-6 and err<1.e-3 and compat<1.e-5 and eq<1.e-5
        full=r/SHARE
        assert min(full)>0
        if nz:
            for node,val in zip(mp.Nodes,u.reshape(-1,3)):
                node.SetSolutionStepValue(K.DISPLACEMENT,0,val.tolist())
        else:
            for node,(uz,rx,ry) in zip(mp.Nodes,u.reshape(-1,3)):
                node.SetSolutionStepValue(K.DISPLACEMENT,0,[0.,0.,uz])
                node.SetSolutionStepValue(K.ROTATION,0,[rx,ry,0.])
        displ=np.array([node.GetSolutionStepValue(K.DISPLACEMENT_Z) for node in mp.Nodes])
        ntop=len(xv)*len(yv)
        top=reflect(-1000.*displ[-ntop:].reshape(len(yv),len(xv)))
        if nz:
            solid_fields[stage]=np.stack([reflect(-1000.*a) for a in displ.reshape(nz+1,len(yv),len(xv))])
        fields[stage]=top;reactions[stage]=full
        data[stage]={'max_mm':float(top.max()),'min_mm':float(top.min()),'Rmax_kN':float(full.max()),
                     'Rmin_kN':float(full.min()),'total_kN':float(r.sum()*4),'unbalance_kN':float(err),
                     'eq':float(eq),'compat_mm':float(compat)}
        print(stage,data[stage],flush=True)
    fields['post']=fields['after']-fields['before']
    x=np.r_[-xv[:0:-1],xv];y=np.r_[yv,18.-yv[-2::-1]]
    post=fields['post'];iy,ix=np.unravel_index(post.argmax(),post.shape)
    data.update(delta=float(post.max()),minimum=float(post.min()),road=float(post.max()+28.50),
                xmax=float(x[ix]),ymax=float(y[iy]),mid=float(post[len(yv)-1,len(xv)-1]),
                shoulder=float(post[len(yv)-1,np.argmin(abs(x-18.))]))
    if traffic:data['traffic_only']=float((fields['traffic']-fields['before']).max())
    print('increment',data['delta'],'maximum at',x[ix],y[iy],'elapsed',time.perf_counter()-start,flush=True)
    np.savez_compressed(OUT/(base+'.npz'),x=x,y=y,**fields)
    if nz:
        solid_fields['post']=solid_fields['after']-solid_fields['before']
        vtk(OUT/(base+'.vtk'),x,y,solid_fields,np.linspace(-T,0.,nz+1))
        data['bottom_at_top_max_mm']=float(solid_fields['post'][0,iy,ix])
        data['bottom_max_mm']=float(solid_fields['post'][0].max())
    else:
        vtk(OUT/(base+'.vtk'),x,y,fields,[-T/2])
    np.savetxt(OUT/(base+'_piles.csv'),np.column_stack([POS,*reactions.values()]),delimiter=',',
               header='x_m,y_m,'+','.join('R_'+k+'_kN' for k in reactions),comments='',fmt='%.10f')
    (OUT/(base+'.json')).write_text(json.dumps(data,indent=2))
    return data
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=['all','smoke','shell','solid','sensitivity','refine'],default='all')
    case=parser.parse_args().case
    print('Python',sys.version)
    for pkg in ['KratosMultiphysics','KratosStructuralMechanicsApplication','KratosLinearSolversApplication','numpy','scipy']:
        print(pkg,meta.version(pkg))
    if case=='smoke':run(.75,0,'smoke');run(.75,1,'smoke3d')
    if case in ['all','shell']:
        for h,name in [(.5,'shell50'),(.375,'shell375'),(.25,'shell25')]: run(h,0,name,h==.25)
    if case in ['all','solid']:
        for h,layers,name in [(.5,2,'solid50'),(.375,2,'solid375'),(.25,3,'solid25')]:run(h,layers,name,h==.25)

    if case in ['all','refine']:
        run(.1875,4,'solid1875')
    if case in ['all','sensitivity']:
        CASES['after']=(14.,.25,0.,1.5,150.e-6)
        run(.25,0,'nodrag')
        CASES['after']=(14.,.20,1.,2.,200.e-6)
        for er in [500,300]:run(.25,0,'long'+str(er),Er=er*1000.,ng=27)
