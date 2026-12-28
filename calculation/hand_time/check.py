"""分期固结手算复核。只需 Python 标准库。月份以开工为原点，长度 m，沉降 mm。"""
import csv
from math import exp, log, pi, fsum
from pathlib import Path

HERE = Path(__file__).resolve().parent
with (HERE.parent/'layers.csv').open(encoding='utf-8') as f:
    layers = list(csv.DictReader(f))
assert len(layers) == 20
Sf, Sp, Sv = [fsum(float(r[key]) for r in layers)*1000/2000
              for key in ('fill0','pave0','live0')]
loads = [Sf/6]*6 + [Sp, Sv]
months = [12.5+i for i in range(6)] + [23, 24]
cv = 1.e-9*2000/9.81*(365*86400)
de, dw = 1.05*1.2, 2*(.100+.004)/pi
F = {r:log(de/dw)-.75+(r-1)*log(3.) for r in (4,7)}
C = {r:8*cv/(de*de*F[r]) for r in F}
C[0] = 0.

def terms(age, hd=20):
    """age 为月数。列示 40 项，额外计算 20 项供 0.5 个月的短龄期检查。"""
    T = cv*age/12/hd**2
    return [8/(pi*j)**2*exp(-(pi*j)**2*T/4) for j in range(1,120,2)]

def degree(age, hd=20, smear=0):
    if age <= 0:
        return 0.
    return 1.-fsum(terms(age,hd))*exp(-C[smear]*age/12)

def ages(at, hd=20, smear=0):
    return [degree(at-m,hd,smear) for m in months]

def sums(at, hd=20, smear=0):
    amounts = [s*u for s,u in zip(loads,ages(at,hd,smear))]
    return [fsum(amounts[:6]),*amounts[6:],fsum(amounts)]

def show(values):
    print(' '.join(f'{v:.8f}' for v in values))

if __name__ == '__main__':
    print('Sf, Sp, Sv, Sf/6, cv, t90, de/dw, ln(de/dw), F4, C4, F7, C7')
    show([Sf,Sp,Sv,Sf/6,cv,.848*400/cv,de/dw,log(de/dw),F[4],C[4],F[7],C[7]])
    print('月龄, 单面Tv, 前4项, 第5至8, 第9至12, 第13至20, 第21至40, Uv')
    for age in (1,11.5,120,131.5):
        a = terms(age)
        show([age,cv*age/4800,*a[:4],sum(a[4:8]),sum(a[8:12]),sum(a[12:20]),
              sum(a[20:40]),degree(age)])
    for hd,r in ((20,0),(10,0),(20,4),(20,7)):
        print(f'排水距离 {hd} m, 涂抹比 {r} (0 表示无排水板)')
        print('加载月, 第24/144月固结度, 第24/144月沉降, 差值')
        for m,s,a,b in zip(months, loads, ages(24,hd,r), ages(144,hd,r)):
            show([m,a,b,s*a,s*b,s*(b-a)])
        print('月份, 填土平均固结度, 填土/路面/车载/合计沉降')
        for at in [18,22,23,24,36,60,84,144]:
            show([at,fsum(ages(at,hd,r)[:6])/6,*sums(at,hd,r)])
        print('工后填土/路面/车载/合计')
        show([b-a for a,b in zip(sums(24,hd,r),sums(144,hd,r))])
        if r:
            print('22 月末各级填土的固结度')
            show(ages(22,hd,r)[:6])
            uf = fsum(ages(22,hd,r)[:6])/6
            us = degree(4,hd,r)
            qs = (128-114*uf)/us
            print('填土平均固结度, 已转移应力, 4个月超载固结度, 预压值, 加土厚度')
            show([uf,114*uf,us,qs,qs/19])
    with (HERE.parent/'history.csv').open(encoding='utf-8') as f:
        history = list(csv.DictReader(f))
    for case,hd,r in (('untreated',20,0),('twosided',10,0),('pvd',20,4),('pvdslow',20,7)):
        error = max(abs(float(row[case])-sums(round(12*float(row['yr'])),hd,r)[-1])
                    for row in history)
        print(case,'与 history.csv 各月的最大沉降差 (mm)',error)
        assert error < 1.e-6
