"""路堤穿越地基圆弧的总应力筛算。Python 3 + numpy，长度 m、力 kN、应力 kPa。
运行 python slip.py，生成同目录 slip.csv。采用普通条分法的连续极限，
按几何和材料分段解析积分，另用离散土条校验。只计地基内的桩等效抗剪，
不计完整板抗弯、桩端嵌固等结构效应。只搜深度达到板底标高及以下的地基弧，
不用于替代浅层稳定、结构及长期有效应力分析。
"""
import csv
from pathlib import Path

import numpy as np

GF, GS, GB = 19., 17., 25.       # 填土、淤泥质土、板重度
H, SHOULDER, TOE = 6., 18., 30.
EDGE, T, BOTTOM = 31.5, 0.6, 20.
ETA = np.pi * 0.8**2 / (4 * 3**2)
TANPHI = np.tan(np.deg2rad(38))
CASES = [(q, p) for q in (0., 14.) for p in (None, 300., 450., 600., 900.)]


def height(x):
    return np.clip((TOE - np.abs(x)) / 2, 0, H)


def geometry(a, b, h):
    # a 入点横坐标，b 出点横坐标，h 圆心高出入点的距离。x 向右，y 向上。
    ya, yb = height(a), height(b)
    yc = ya + h
    xc = (a + b) / 2 + (ya-yb) * (yc - (ya+yb)/2) / (b-a)
    r = np.hypot(b-xc, yc-yb)
    span = np.sqrt(np.maximum(0., r**2 - yc**2))
    return ya, yb, xc, yc, r, xc-span, xc+span


def terms(a, b, h):
    """计算各分项。滑弧分为填土弧和软土弧，竖直条底切角满足 sinα=(xc-x)/R。
    W=条重+顶面竖荷载；分母积分 W sinα，分子填土 W cosα tanφ，软土 τ ds。
    """
    ya, yb, xc, yc, r, left, right = geometry(a, b, h)
    # 以 t=x-xc 为自变量。I0、I1、I2 分别积分 sqrt(R²−t²)、t sqrt(R²−t²)、R²−t²。
    def anti(x):
        t = x - xc
        z = np.sqrt(np.maximum(0., r**2 - t**2))
        return (0.5 * (t*z + r**2*np.arcsin(np.clip(t/r, -1., 1.))),
                -z**3/3, r**2*t - t**3/3)

    # 软土原重相对圆心对称，驱动力矩为零；填土条重扣去弧线以上程差中非土部分。
    drive = -GF * (yc * (ya**2-yb**2) / 2 - (ya**3-yb**3) / 3) / r
    dq = friction = fq = 0.
    # 分段表面 y=A+B*x，路面和车辆附加荷载仅在路顶宽度内。
    for lo, hi, A, B in ((-TOE, -SHOULDER, 15., .5),
                         (-SHOULDER, SHOULDER, H, 0.),
                         (SHOULDER, TOE, 15., -.5)):
        s = np.maximum(lo, a)
        u = np.maximum(s, np.minimum(hi, b))
        width, middle = u - s, (s + u) / 2
        drive += GF * width * ((A+B*middle)*(xc-middle) - B*width**2/12) / r
        if B == 0:
            dq = width * (xc-middle) / r
        # 抗滑摩阻仅积分底面位于填土中的条带 [a,left] 及 [right,b]。
        v = np.maximum(s, np.minimum(left, u))
        w = np.minimum(u, np.maximum(right, s))
        i0, i1, i2 = (b1-a1+d1-c1 for a1,b1,c1,d1 in
                      zip(anti(s),anti(v),anti(w),anti(u)))
        friction += TANPHI * GF * ((A + B*xc - yc)*i0 + B*i1 + i2) / r
        if B == 0:
            fq = TANPHI * i0 / r
    # 板增重为 (GB-GS)*min(弧深,T)，当右端未越板边时也关于圆心对称。
    end = np.minimum(EDGE, right)
    z = np.maximum(0., np.sqrt(np.maximum(0., r**2 - (end-xc)**2)) - yc)
    t = np.minimum(z, T)
    plate = (GB-GS)/r * (yc*t**2/2 + t**3/3 +
                         T*(yc*(z-t) + (z**2-t**2)/2))
    # 深度 z=R cosθ-yc，∫su ds=(10-1.5yc)L+1.5RΔx。板厚区也降为复合强度。
    theta = np.arcsin(np.clip((right-xc)/r, -1., 1.))
    whole = 2 * r * theta
    part = r * (theta + np.arcsin(np.clip((end-xc)/r, -1., 1.)))
    soil = (10 - 1.5*yc)*whole + 1.5*r*(right-left)
    inside = (10 - 1.5*yc)*part + 1.5*r*(end-left)
    return drive, dq, plate, friction, fq, soil, inside, part


def ratio(parts, q, p):
    drive, dq, plate, friction, fq, soil, inside, length = parts
    resistance = friction + q*fq + soil
    thrust = drive + q*dq
    if p is not None:
        # 仅加固区内改为 τ=η τp + (1−η)su，不重复计入原状土强度。
        resistance += ETA*(p*length-inside)
        thrust += plate
    return resistance / np.where(thrust > 1.e-7, thrust, np.inf), resistance, thrust


def search(aa, bb, hh, cases, target=None):
    """逐入点计算网格。可选 target 模式反求使所有滑弧达到目标 F 所需的等效桩抗剪。"""
    best = {key: (np.inf,) for key in cases}
    count = 0
    for a in aa:
        bs, hs = np.meshgrid(bb[bb > a], hh)
        _, yb, xc, yc, r, left, right = geometry(a, bs, hs)
        valid = ((yc >= yb) & (left <= TOE+1.e-10) & (left >= a-1.e-10)
                 & (right <= bs+1.e-10) & (r-yc <= BOTTOM+1.e-10) & (r-yc >= T-1.e-10))
        b, h = bs[valid], hs[valid]
        if b.size == 0:
            continue
        count += b.size
        parts = terms(a, b, h)
        for key in cases:
            fs, res, drive = ratio(parts, *key)
            if target is not None:
                # 此时 p=0 表示有板、有桩面积扣除、尚未计入等效桩抗剪。
                # 对每个圆，F 随 τp 线性增大，最大所需值为负号后的最小值。
                assert key[1] == 0
                fs = (res-target*drive)/(ETA*parts[-1])
            i = np.argmin(np.where(drive > 1.e-7, fs, np.inf))
            if drive[i] > 1.e-7 and fs[i] < best[key][0]:
                best[key] = (fs[i], a, b[i], h[i], res[i], drive[i])
    return best, count


def check_midpoints(a, b, h, q, p, n=100000):
    """独立等宽条分核算，显式计入各重度、板和土层，避免用积分结果自证。"""
    _, _, xc, yc, r, _, _ = geometry(a, b, h)
    w = (b-a)/n
    x = a + (np.arange(n) + .5)*w
    sin_a = (xc-x)/r
    cos_a = np.sqrt(1.-sin_a**2)
    y = yc - r*cos_a
    depth = np.maximum(0., -y)
    W = (GF*(height(x)-np.maximum(y, 0.)) + GS*depth +
         q*(np.abs(x) <= SHOULDER))*w
    tau = 10. + 1.5*depth
    if p is not None:
        treated = np.abs(x) <= EDGE
        W += (GB-GS)*np.minimum(depth, T)*treated*w
        tau += ETA*(p-tau)*treated
    bottom = np.where(y > 0., W*cos_a*TANPHI, tau*w/cos_a)
    return bottom.sum() / (W*sin_a).sum()


def run_search(cases, target=None):
    coarse, count = search(np.arange(-30., 30., .5), np.arange(18., 75.1, .5),
                           np.arange(0., 100.1, .5), cases, target)
    print('几何有效的粗网格圆数', count)
    rows = []
    for (q, p), (fs0, a, b, h, _, _) in coarse.items():
        # 各最小值附近 ±0.6 m、步长 0.025 m 加密。
        offset = np.arange(-24, 25)*.025
        aa = (a+offset)[(a+offset >= -30) & (a+offset < 30)]
        bb = (b+offset)[(b+offset >= 18) & (b+offset <= 75)]
        hh = (h+offset)[(h+offset >= 0) & (h+offset <= 100)]
        refined, _ = search(aa, bb, hh, [(q, p)], target)
        fs, a, b, h, res, drive = refined[(q, p)]
        ya, yb, xc, yc, r, left, right = geometry(a, b, h)
        if target is not None:
            check = check_midpoints(a, b, h, q, -fs)
            assert abs(check-target) < .0005
            print(f'F={target:g}, q={q:g} kPa, τp需求={-fs:.3f} kPa, '
                  f'入点x={a:.3f}, 出点x={b:.3f}, h={h:.3f}, 条分复核F={check:.5f}')
            continue
        check = check_midpoints(a, b, h, q, p)
        assert abs(check - fs) < .0005, (fs, check)
        row = [q, 0 if p is None else p, fs0, fs, a, ya, b, xc, yc, r, r-yc,
               left, res, drive, check, yb, right]
        rows.append(row)
        print(' '.join(f'{x:.5f}' for x in row))
    return rows


def main():
    rows = run_search(CASES)
    run_search([(0., 0.), (14., 0.)], target=1.40)
    with Path(__file__).with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['q_kPa','tau_p_kPa_0_is_natural','FS_coarse','FS',
                         'x_entry','y_entry','x_exit','xc','yc','R','max_depth',
                         'x_left_z0','resisting_kN_m','driving_kN_m','FS_slices',
                         'y_exit','x_right_z0'])
        writer.writerows([[f'{x:.8f}' for x in row] for row in rows])


if __name__ == '__main__':
    main()
