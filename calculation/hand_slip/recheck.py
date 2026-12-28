"""第 4.6 节普通条分法复核。运行 python3 recheck.py，仅需 Python 标准库。

不导入 slip.py，不搜索圆心。取上级 slip.csv 所列控制弧，另对 slip.py
反算输出的两个给定圆作定弧验算。几何只适用于该节各弧（路顶入、
右侧地面出、地面左交点在路顶下方）。坐标 m、重度 kN/m³、应力 kPa、
力 kN/m。输出各表均在脚本所在目录，不覆盖上级计算文件。
"""
from pathlib import Path
import csv
from math import asin, hypot, isclose, pi, radians, sqrt, tan

ROOT = Path(__file__).resolve().parent
ETA, MU = pi * .8**2 / (4 * 3**2), tan(radians(38))


def write(name, rows):
    with (ROOT/name).open('w', encoding='utf-8', newline='') as dest:
        wr = csv.DictWriter(dest, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def geometry(a, b, h):
    yc = 6 + h
    xc = (a+b)/2 + 6*(yc-3)/(b-a)
    r = hypot(b-xc, yc)
    l = 2*xc-b
    assert 0 < a < l < 18 < xc < 31.5 < b and r-yc > .6
    return xc, yc, r, l


def exact(name, a, b, h, q, p):
    """对特定几何用力矩、原函数及圆心角独立求解。p=None 表示天然。"""
    xc, yc, r, l = geometry(a, b, h)
    eta = ETA if p is not None else 0.
    z_edge = sqrt(r*r-(31.5-xc)**2)-yc
    assert p is None or z_edge > .6
    # 驱动力按路顶矩形、肩外三角形、填土中弧下的扣除部分、板增重分解。
    roof = (19*6+q)*(18-a)*(xc-(a+18)/2)/r
    slope = 19*36*(xc-22)/r
    deduction = -19*(18*yc-72)/r
    plate = 0. if p is None else (25-17)/r * (
        yc*.6**2/2+.6**3/3+.6*(yc*(z_edge-.6)+(z_edge**2-.6**2)/2))
    D = roof+slope+deduction+plate
    # 填土弧上 W cos(beta) tan(phi) 的两个原函数。
    def primitives(x):
        t = x-xc
        g = sqrt(r*r-t*t)
        return (t*g+r*r*asin(t/r))/2, r*r*t-t**3/3

    A0, A1 = primitives(a)
    L0, L1 = primitives(l)
    fill = MU/r*((19*(6-yc)+q)*(L0-A0)+19*(L1-A1))

    # ∫su ds = (10−1.5yc)L + 1.5RΔx，仅加固区扣原桩位面积。
    def soil(x1, x2):
        length = r*(asin((x2-xc)/r)-asin((x1-xc)/r))
        return length, (10-1.5*yc)*length+1.5*r*(x2-x1)

    li, si = soil(l, 31.5)
    lo, so = soil(31.5, b)
    R0 = fill+(1-eta)*si+so
    target_p = (1.40*D-R0)/(eta*li) if eta else None
    pile = eta*li*p if eta else 0.
    total = R0+pile
    return dict(case=name, q_kPa=q, tau_p_kPa=p, a=a, b=b, h=h, xc=xc, yc=yc, radius=r,
                left=l, z_edge=z_edge, D_roof=roof, D_slope=slope, D_deduction=deduction,
                D_plate=plate, D=D, delta_I0=L0-A0, delta_I1=L1-A1, R_fill=fill,
                L_in=li, L_out=lo, U_in=si, U_out=so, R_in_soil=(1-eta)*si, R0=R0,
                R_pile=pile, R=total, FS=total/D, tau_required_kPa=target_p)


def hand_slices(xc, yc, r, left, b, n):
    """运营期控制弧的十五条手算，允许各条等分为 n 片核对收敛。"""
    plate_bottom = xc-sqrt(r*r-(yc+.6)**2)
    edges = [8.55, 10., left, plate_bottom, 13.5, 15., 18., 21., 24., 27.,
             30., 31.5, 33., 36., 39., b]
    rows = []
    for x0, x1 in zip(edges, edges[1:]):
        w = (x1-x0)/n
        for k in range(n):
            x = x0+(k+.5)*w
            y = yc-sqrt(r*r-(x-xc)**2)
            z = max(0., -y)
            top = min(6., max(0., (30-x)/2))
            sn = (xc-x)/r
            cs = sqrt(1-sn**2)
            fg = 19*(top-max(0., y))
            soft = 17*z
            plate = 8*min(z, .6) if x <= 31.5 else 0.
            surcharge = 14. if x <= 18 else 0.
            W = (fg+soft+plate+surcharge)*w
            layer = 'fill' if y>0 else ('treated' if x<=31.5 else 'natural')
            su = 10+1.5*z
            tau = (1-ETA)*su+ETA*600 if x<=31.5 else su
            T = W*cs*MU if y>0 else tau*w/cs
            rows.append(dict(i=len(rows)+1, left=x-w/2, right=x+w/2, width=w, x=x, y=y,
                             depth=z, layer=layer, sin_beta=sn, cos_beta=cs, length=w/cs,
                             q_fill=fg, q_soil=soft, q_plate=plate, q_surcharge=surcharge, W=W,
                             su_kPa=None if y>0 else su, tau_kPa=None if y>0 else tau,
                             T=T, D=W*sn))
    return rows


def main():
    with (ROOT.parent/'slip.csv').open(encoding='utf-8-sig', newline='') as src:
        rows = [{k:float(v) for k,v in r.items()} for r in csv.DictReader(src)]
    checks = []
    for row in rows:
        q, p = row['q_kPa'], row['tau_p_kPa_0_is_natural'] or None
        a, b, h = row['x_entry'], row['x_exit'], row['yc']-6.
        e = exact('fixed_circle', a, b, h, q, p)
        for field, reference in [('D','driving_kN_m'),('R','resisting_kN_m'),('FS','FS')]:
            assert isclose(e[field], row[reference], rel_tol=0., abs_tol=1.e-7)
        if p == 600. and q == 14.:
            op = e
        checks.append(e)
    # 来自 slip.py 对 F=1.40 所作的反算搜索。给定圆心参数后，先取桩贡献为零。
    for q, a, b, h in [(0.,10.875,39.15,3.875), (14.,9.05,40.425,4.975)]:
        e = exact('inverse_circle', a, b, h, q, 0.)
        check = exact('inverse_circle', a, b, h, q, e['tau_required_kPa'])
        assert isclose(check['FS'],1.4,abs_tol=1.e-10)
        checks.append(check)
    write('arc_terms.csv',checks)
    conv = []
    for n in (1,2,4,10,100):
        s = hand_slices(op['xc'],op['yc'],op['radius'],op['left'],op['b'],n)
        if n == 1:
            write('slices15.csv',s)
        W, R, D = (sum(t[col] for t in s) for col in ['W','T','D'])
        conv.append(dict(count=len(s),W=W,R=R,D=D,FS=R/D,relative_percent=100*(R/D/op['FS']-1)))
    write('convergence.csv',conv)
    assert abs(conv[-1]['FS']-op['FS']) < 1.e-6
    print('15 slices',conv[0])
    print('operating circle',op)
    print('strength in kPa', *(c['tau_required_kPa'] for c in checks[-2:]))


if __name__ == '__main__':
    main()
