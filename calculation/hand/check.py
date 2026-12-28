"""第 1、4 章的闭式积分与群桩逐项核算。只需 Python 标准库。
单元以 m、kPa、kN 计算，输出有名称的沉降列均为 mm。
只有 detail 中的第二条复核路线使用原模型反力，其余估算不依赖有限元。
"""
from pathlib import Path
from math import atan, pi, sqrt, log, hypot, sin, radians, ceil, exp
import csv
out=Path(__file__).resolve().parent

def write(name,columns,rows):
    with (out/(name+'.csv')).open('w', newline='') as f:
        w=csv.writer(f)
        w.writerow(columns.split())
        w.writerows(rows)

def load(name):
    with (out.parent/(name+'.csv')).open() as f:
        return [[float(x) for x in r] for r in list(csv.reader(f))[1:]]

def J(r,z): return (atan(r/z)+z*r/(r*r+z*z))/pi
def F(r,z): return r*atan(r/z)/pi
def stress(x,z):
    P=9.5*(F(30-x,z)+F(30+x,z)-F(18-x,z)-F(18+x,z))
    I=J(18-x,z)+J(18+x,z)
    return [P,4*I,10*I]
def layers():
    rows=[]
    for i in range(1,21):
        z=i-.5
        v=stress(0,z);w=stress(18,z)
        rows.append([i,z,*v,sum(v)/2,*w,sum(w)/2])
    write('layers_by_hand','i z F0 P0 V0 ds0_mm F18 P18 V18 ds18_mm',rows)
    for a,b in zip(rows,load('layers')):
        assert max(abs(k-l) for k,l in zip(a[1:5]+a[6:9],b))<1.e-7
    z=9.5
    print('K,J for z=9.5',[(r,F(r,z),J(r,z)) for r in [0,12,18,30,36,48]])
    for j in [2,6]:
        print('5th pair 10th row',rows[9][j:j+4])
        print('column sums', [sum(a[i] for a in rows) for i in range(j,j+4)])
        print('blocks', [sum(r[j+3] for r in rows[i:i+5]) for i in range(0,20,5)])
    print('cv',1e-9*2000/9.81*31536000)
D=.8; A=pi*D**2/4; u=pi*D; L=22.4; g=25*A; W=g*L
Q=u*(500-6.27); Jd=u*(23*(500-6.27)-(6000-5*.6**2-.5*.6**3))
EA=32.5e6*A
C=1000*(1-.25**2)/1e6 # rock flexibility multiplier incl. m to mm
def pile():
    head = 1.15 * 1287.0
    N=head+W+Q; Ra=(.36*A+.03*u*3)*12000
    print('A,u,g,W,Q,Jd,EA,weight moment',A,u,g,W,Q,Jd,EA,g*L**2/2)
    print('Qb,Nsoil',[u*b*7.19*(400-.36)/2 for b in [.15,.25]], (9-A)*7.19*19.4)
    print('N,Ra,freq,hreq,stress',N,Ra,N/(.36*A+.03*u*3), (N/12000-.36*A)/(.03*u),1.65*N/A/1000)
    H=(1-sin(radians(38)))*60*3/7; M=19.4*H
    Z=3.81*.5*12000*.8*M+4.84*H**2
    print('H,M,rad,hr',H,M,Z,(1.27*H+sqrt(Z))/(.5*.5*12000*.8))
    wp = (head*L+g*L**2/2+Jd)/EA*1000
    print('w_p(%.2f)' % head,wp)
    assert round(N,2)==3002.42 and round(1.65*N/A/1000,2)==9.86
    assert round(wp,3)==3.047
    print('isolated rock and neighbor',C*N/D,C*N/(3*pi))
    print('quantities',126*A*22.4,2142*A*22.4,680.4*17,4665.6*17,2142*22.4)
def shaft(R,t):
    return 1000*((1+1.5*t)*(R*L+g*L**2/2+t*Jd)/EA+L*t*150e-6)
def kernel(i,m):
    return 1/D if i==m==0 else 1/(3*pi*hypot(i,m))
def integ(i,a,b):
    return log((b+hypot(i,b))/(a+hypot(i,a)))/(3*pi)
def group():
    # Evaluate the first pile row of the middle panel at (0,1.5).
    rows=[]
    for i in range(11):
        # Exact tributary integral in x, including pavement boundary at x=18.
        l=3*i-1.5; r=l+3
        b=min(3,max(0,18-l))
        lo=max(18,l);hi=min(30,r)
        soil=114*b+(9.5/2*((30-lo)**2-(30-hi)**2) if hi>lo else 0)
        R0=3*(soil+45+4*b);R1=R0+30*b
        near=sum(kernel(i,m) for m in range(-3,4))
        tail=integ(i,3.5,48.5)+integ(i,3.5,53.5)
        exact=sum(kernel(i,m) for m in range(-48,54))
        n=1 if i==0 else 2
        w0=C*n*(near+tail)*(R0+W)
        w1=C*n*(near+tail)*(R1+W+Q)
        rows.append([i,3*i,b,soil,R0,R1,near,tail,near+tail,exact,w0,w1,w1-w0])
    write('group_by_hand','i x_m top_width_m fill_kN_m R0 R1 near far approx exact w0_mm w1_mm dw_mm',rows)
    assert all(abs(sum((1 if i==0 else 2)*r[4+t] for i,r in enumerate(rows))*6-target)<1.e-7 for t,target in enumerate((118098,124578)))
    for i in [0,6,10]: print('tributary',rows[i])
    for exact in [False,True]:
        totals=[]
        for t in [0,1]:
            rock=sum(C*(1 if i==0 else 2)*r[8+int(exact)]*(r[4+t]+W+t*Q) for i,r in enumerate(rows))
            wp=shaft(rows[0][4+t],t)
            totals.append(rock+wp)
            print('exact row sum?',exact,'stage,rock,pile,total',t,rock,wp,rock+wp)
        print('head change',totals[1]-totals[0])
def detail():
    reactions=load('reactions')
    rows=[]
    for b in range(-8,9):
        for x,y,r0,r1 in reactions:
            h=kernel(x/3,(y+18*b-1.5)/3)
            s0=C*h*(r0+W);s1=C*h*(r1+W+Q)
            rows.append([b,x,y+18*b,r0,r1,h,s0,s1,s1-s0])
    write('rock_2142','panel x_m y_m R0 R1 weight_inv_m w0_mm w1_mm dw_mm',rows)
    summary=[[j,*[sum(a[k] for a in rows if abs(a[0])==j) for k in [6,7,8]]] for j in range(9)]
    write('panels','abs_panel w0_mm w1_mm dw_mm',summary)
    central=next(r for r in reactions if r[0]==0 and r[1]==1.5)
    athead=[]
    for t in [0,1]:
        print('total reaction',sum(r[2+t] for r in reactions))
        rock=sum(a[6+t] for a in rows);wp=shaft(central[2+t],t)
        print('R,rock,wp,head',central[2+t],rock,wp,rock+wp)
        athead.append(rock+wp)
    s=load('scenarios')
    print('self',next(a for a in rows if a[1:3]==[0,1.5]))
    print('head change, offsets, correction',athead[1]-athead[0],s[0][6]-athead[0],s[0][7]-athead[1],s[0][8]-(athead[1]-athead[0]))
    d1,d2=s[7][9],s[8][9];m=(d2-d1)/(1/300-1/500);b=d1-m/500
    print('interpolation',d1,d2,m,b,m/(100-b))
if __name__=='__main__':
    layers();pile();group();detail()

def paper():
    # Translate the closed-form results into short, readable TeX tables.
    def rows(name):
        with (out/(name+'.csv')).open() as f:
            return [list(map(float,r)) for r in list(csv.reader(f))[1:]]
    def emit(name,table):
        (out/(name+'.tex')).write_text(''.join(' & '.join(a)+r' \\'+'\n' for a in table),encoding='utf8')
    table=[]
    for i,z,*v in rows('layers_by_hand'):
        table.append([str(int(i)),f'{z:.1f}']+[f'{n:.3f}' for n in v])
        if i in (5,10,15): table[-1][-1]+=r'\rule[-3pt]{0pt}{0pt}'
    emit('layer_rows',table)
    H=[]
    table=[]
    for i in range(12):
        near=sum(kernel(i,m) for m in range(-3,4))
        far1=integ(i,3.5,48.5);far2=integ(i,3.5,53.5)
        H.append(near+far1+far2)
        table.append([str(i),*[f'{v:.6f}' for v in [near,far1,far2,H[-1]]]])
    emit('weight_rows',table)
    table=[];values=[]
    for r in rows('group_by_hand'):
        i=int(r[0])
        a=H[i]*(1 if i==0 else 2)
        b=H[1] if i==0 else H[i-1]+H[i+1]
        v=[C*z*(r[4+t]+W+t*Q) for z in (a,b) for t in (0,1)]
        table.append([str(i),f'{a:.5f}',f'{b:.5f}',*[f'{n:.5f}' for n in v]])
        values.append([i,a,b,*v])
    emit('support_rows',table)
    write('support_sum','i h0 h3 w00_mm w01_mm w30_mm w31_mm',values)
    tot=[sum(v[j] for v in values) for j in range(3,7)]
    heads=[a+shaft([1197,1287][j%2],j%2) for j,a in enumerate(tot)]
    print('rock and heads 0,3',tot,heads)
    results=[]
    for t in (0,1):
        p=133+10*t
        D=.5/(1+t)*32.5e6*.6**3/(12*.96)
        T=.5/(1+t)*5/6*32.5e6*.6/2.4
        bend=1000*5*p*81/(384*D)
        shear=1000*p*9/(8*T)
        mean=(heads[t]+heads[t+2])/2
        trial=mean+bend+shear
        results.append([t,D,T,mean,bend,shear,trial])
        print('span',results[-1])
    write('strip','stage D T mean_mm bend_mm shear_mm mid_mm',results)
    print('midspan difference',results[1][-1]-results[0][-1])
    emit('panel_rows',[[str(int(r[0])),*[f'{a:.5f}' for a in r[1:]]] for r in rows('panels')])

if __name__=='__main__': paper()
