"""20 one-metre layers, time subdivision and radial-only consolidation.
Each day is represented by a midpoint pulse. No vertical drainage.
Loads and drainage geometry are shared, no FE results enter this solution.
"""
import numpy as np
from vacuum import ROOT,loads,parts,PEAK,rate,M,S,write
def stress(x,z,key):
    def A(b):
        return ((b+x)*np.arctan((b+x)/z)+(b-x)*np.arctan((b-x)/z))/np.pi
    def I(b):
        a,c=(b+x)/z,(b-x)/z
        return (np.arctan(a)+a/(1+a*a)+np.arctan(c)+c/(1+c*c))/np.pi
    return sum(v*((A(30)-A(30-2*a))/2 if ty=='trap' else I(a)) for ty,a,v in parts(key))
def solve(nz=20,dx=.125):
    xs=np.arange(0,18.00001,dx); zs=(np.arange(nz)+.5)*20/nz
    x,z=xs[:,None],zs[None,:]
    q=np.zeros((len(xs),len(zs)));p=q.copy();e=q.copy()
    beta=1/(1+S*M)
    states={};history=[]
    prev=0.;vac=0.;lastkey=None
    for day,live in [(d,False) for d in range(1,731)]+[(730,True),(4380,True)]:
        key=loads(day,live);v=key[-1];r=4 if day>PEAK else 1
        if key!=lastkey:q1=stress(x,z,key)
        a=np.exp(-rate(z)*r*(day-prev)/730) if day>70 else 1.
        # One exact exponential update per half step around the load jump
        p1=(((p+vac)*a-vac)+beta*(q1-q)+v)*a-v
        e=e+(q1-q-(p1-p))*r**(-1)*1000/M*20/nz
        p,q,vac,prev,lastkey=p1,q1,v,day,key
        if day in [32,70,160,170,218,234,383,414,445,481,505,585,634,654,685,716,725,730,4380]:
            states[day,live]=(q.copy(),p.copy(),e.copy())
        history.append(dict(day=day,traffic=int(live),s0=e[0].sum(),s18=e[-1].sum(),
                  stress=q[0,round(nz/2)-1],p=p[0,round(nz/2)-1],eff=(q-p)[0,round(nz/2)-1]))
    a=states[730,False];b=states[4380,True];c=states[445,False]
    delta=b[2]-a[2]
    top=delta.sum(axis=1)
    print(nz,top.max(),xs[top.argmax()],top[-1], 'preconsolidation margin', ((c[0]-c[1])-(b[0]-b[1])).min())
    if nz!=20:return top.max()
    write('vac_handtime',history)
    write('vac_section',[dict(x=xx,s730=sa,s4380=sb,delta=dd) for xx,sa,sb,dd in zip(xs,a[2].sum(1),b[2].sum(1),top)])
    table=[dict(z=zz,peak=(c[0]-c[1])[0,i],q730=a[0][0,i],p730=a[1][0,i],
                q4380=b[0][0,i],p4380=b[1][0,i],ds=delta[0,i],edge=delta[-1,i]) for i,zz in enumerate(zs)]
    write('vac_layers',table)
    with (ROOT/'vac_layers.tex').open('w') as f:
        for row in table:
            f.write('&'.join(format(row[k],'.1f' if k=='z' else '.4f') for k in ('z','peak','q730','p730','q4380','ds','edge'))+r'\\'+'\n')
    print('rate',rate(9.5), 'beta',beta,'row',table[9])
    print('summed', {k:sum(row[k] for row in table) for k in table[0].keys()})
    return top.max()
if __name__=='__main__':
    assert abs(solve()-solve(80,.125))<.05
