"""Common section and physical loading sequence for the two alternatives."""
from pathlib import Path
from math import pi,log
import csv
import numpy as np
BASE=Path(__file__).resolve().parent
YEAR=31536000
GAMMA_W=9.81
K=1.e-9
M=2000.
S=1./(22923.07692307692-1384.6153846153845)
QU=1500.
EP=83.4*QU
D=.8
SP=1.6
MIX=pi*D**2/(4*SP**2)
FILL=np.arange(12.5,18)
def dump(name,rows):
    with (BASE/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def drain_rate(z,ratio=4.,qw=100.,spacing=1.2):
    de=1.05*spacing
    fw=pi*K*YEAR*z*(40-z)/qw
    return 8*(K*YEAR*M/GAMMA_W)/(de**2*(log(de*pi/.208)-.75+(ratio-1)*log(3)+fw))
def times(kind,step=.5):
    events=[*FILL,23.,24.]+([18.,22.] if kind=='pvd' else [12.])
    for t in np.union1d(np.arange(0,144+step/2,step),events):
        yield t,0
        if t in events:yield t,1
def stage(kind,t,jump):
    t+=1.e-6 if jump else -1.e-6
    j=sum(t>=FILL)
    pad=0.
    if kind=='pvd':h=8. if 18<=t<22 else float(j)
    else:
        pad=.5 if t>=12 else 0.
        h=pad+5.5*j/6
    return h,pad,4.*(t>=23),10.*(t>=24)
def resultant(key):
    h,d,p,v=key
    return (60-2*h)*h*19+(60-2*d)*d*2+36*(p+v)
def trapezoid(x,h):return np.clip((30-np.abs(x))/2,0,h)
def stress(x,key):
    h,d,p,v=key
    return 19*trapezoid(x,h)+2*trapezoid(x,d)+(p+v)*(np.abs(x)<18)
