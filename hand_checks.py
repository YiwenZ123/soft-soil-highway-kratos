"""精简稿第 1 至 5 章手算复核。只用 Python 3 标准库，无需下载数据。

按设计参数重新求路中分层应力、固结、群桩及板带变形。
控制滑弧的分项力和有限元读数为给定中间值，见各案注释。
本脚本不执行滑弧搜索或 Kratos 求解，也不更改归档文件。
计量单位为 m、kN、kPa，输出的沉降为 mm。基准为第 24 月通车前。
"""
from math import asinh, atan, ceil, cos, exp, hypot, log, log10, pi, radians, sin, tan

LIMIT = 100.0
SOIL = 20
DEPTHS = [i + 0.5 for i in range(SOIL)]  # 20 层，每层 1 m
M = 2000.0
K = 1e-9 * 365 * 86400  # m/a
CV = K * M / 9.81
G = M * (1 - 2 * 0.35) / (2 * (1 - 0.35))
KU = 2 * G * (1 + 0.49) / (3 * (1 - 2 * 0.49))
STORAGE = 1 / (KU - (M - 4 * G / 3))
LIVE = 10
PAVING = 0.8 * (24 - 19)
FILL = 1000 * 6 * (LIVE / 40000 + 0.002) + 15
ROCK = (4000 * (1 - 0.25**2) * LIVE / (pi * 1e6)
        * (18 * asinh(153 / 18) + 153 * asinh(18 / 153)))
D = 0.8
AREA = pi * D**2 / 4
K0 = 1 - sin(radians(38))
FRICTION = tan(radians(25))


def check(name, value, target, digits=2, unit="mm"):
    """以报告末位的半个单位核对。失败返回非零退出码，python -O 下仍执行。"""
    if not abs(value - target) <= 0.5 * 10**(-digits) + 1e-10:
        raise SystemExit(f"复核失败  {name}  计算 {value:.10g}，报告 {target} {unit}")
    print(f"  {name}  {value:.{digits}f} {unit}".rstrip())


def require(condition, name):
    if not condition:
        raise SystemExit(f"未满足设计条件  {name}")


def summary(fs, target_fs, first, second, targets, labels):
    check("运营地基弧 Fs", fs, target_fs, 3, "")
    require(fs >= 1.4, "地基滑弧 Fs ≥ 1.40")
    # 各方案的两种路面结果按同点增量和各自附加项折算后取大。
    control = max(first, second)
    for name, value, target in zip(labels + ("十年控制值", "距限值余量"),
                                   (first, second, control, LIMIT - control), targets):
        check(name, value, target)
    require(control <= LIMIT, "十年路面沉降 ≤ 100 mm")


def strip(z, half_width=18):
    """均布条形荷载在中线处的附加应力系数。"""
    a = half_width / z
    return 2 * (atan(a) + a / (1 + a*a)) / pi


def wedge(z, height):
    """高 h、底宽 60 m、边坡 1:2 的梯形荷载，中线应力除以填料重度。"""
    b = 30 - 2 * height
    return (30 * atan(30 / z) - b * atan(b / z)) / pi


def common():
    print("\n第 1 章  天然地基与附加项")
    area = (36 + 60) * 6 / 2
    check("每延米运营荷载", 19 * area + (PAVING + LIVE) * 36, 5976, 0, "kN/m")
    check("单面排水固结系数", CV, 6.42936, 5, "m²/a")
    check("填体及预留", FILL, 28.50)
    check("方案一、二岩体车载响应", ROCK, 0.82385, 5)

    def degree(months):
        if months <= 0:
            return 0
        tv = CV * months / (12 * SOIL**2)
        return 1 - sum(8 / (j*pi)**2 * exp(-(j*pi)**2 * tv / 4)
                       for j in range(1, 120, 2))

    sf = 1000 / M * sum(19 * wedge(z, 6) for z in DEPTHS)
    factor = 1000 / M * sum(strip(z) for z in DEPTHS)
    pulses = [(12.5 + i, sf / 6) for i in range(6)] + [(23, PAVING * factor), (24, LIVE * factor)]
    post = sum(s * (degree(144 - t) - degree(24 - t)) for t, s in pulses)
    check("天然地基工后主固结沉降（超限）", post, 434.52)


def drain_rate(z):
    dw = 2 * (0.150 + 0.004) / pi
    de = 1.05 * 1.0
    well = pi * K * z * (2 * SOIL - z) / 100
    return 8 * CV / (de**2 * (log(de / dw) - 0.75 + 3 * log(3) + well))


def vacuum_layer(z):
    """第 1 至 730 天逐日递推，通车时突加车载，十年后取剩余孔压。"""
    beta = 1 / (1 + M * STORAGE)
    rate = drain_rate(z)
    p = q = suction = 0.0
    for day in range(1, 731):
        def ramp(start, end):
            return min(1, max(0, (day - start) / (end - start)))

        h = 0.5 * ramp(12, 32) + 2 * ramp(170, 234) - 1.5 * ramp(445, 481)
        core = 5 * ramp(505, 585)
        pavement = -7 * max(0, core - 4.2) + 16.8 * ramp(614, 634) + 2.4 * ramp(717, 725)
        new_q = (19 * wedge(z, h) + 7 * (wedge(z, 1 + core) - wedge(z, 1))
                 + 7 * 1.5 * ramp(481, 505) * strip(z, 28) + pavement * strip(z))
        new_suction = 65 * (ramp(70, 160) - ramp(445, 481))
        ratio = 1 if day <= 445 else 4
        a = 1 if day <= 70 else exp(-rate * ratio / 730)
        half_p = (p + suction) * a - suction
        p = (half_p + beta * (new_q - q) + new_suction) * a - new_suction
        q, suction = new_q, new_suction
    traffic = LIVE * strip(z)
    end_p = (p + beta * traffic) * exp(-4 * rate * 10)
    return 1000 * (traffic + p - end_p) / (4 * M)


def vacuum():
    print("\n第 2 章  塑料排水板真空联合预压")
    q = 19 + 7 * (4.2 + 1.5) + 24 * 0.8 + LIVE
    check("路中运营压力", q, 88.1, 1, "kPa")
    rate = drain_rate(SOIL)
    t95 = 365 * log(20) / rate
    hold = 445 - 234
    check("板底压差消散 95% 用时", t95, 124.5, 1, "天")
    check("足量联合预压", hold, 211, 0, "天")
    check("持荷后原压差剩余率", 100 * exp(-rate * hold / 365), 0.62, 2, "%")
    require((445 - 160) * 12 / 365 >= 6 and hold * 12 / 365 >= 4 and hold >= t95, "持荷时间")
    hand = sum(vacuum_layer(z) for z in DEPTHS)
    check("20 层路中地基增量", hand, 25.327720, 6)
    # 给定值见精简稿 2.2、2.3。三组二维读数来自 equal/vac_cases.csv。
    fs = (73.8926 + 489.6775 + 10 * 26.87675) / 533.2263
    check("同条件侧限柱差值（Kratos 减手算）", 25.327714172 - hand, -0.000006, 6)
    plane = ceil(100 * max(29.31517550, 29.32273460, 29.32010595)) / 100
    check("二维解取大并向上进位", plane, 29.33)
    creep = SOIL * 1000 * 0.0015 * log10(1 + 3650 / (730 - 445))
    check("次固结", creep, 34.2030, 4)
    extra = creep + ROCK + FILL
    summary(fs, 1.561, 1.2 * hand + extra, 1.2 * plane + extra,
            (93.92, 98.72, 98.72, 1.28), ("分层手算路面值", "二维解路面值"))


def mixed_layers(mc, b, cc):
    """29 级荷载，20 层中点应力，单面排水孔压级数取 100 项。"""
    days = [365 + 8*i for i in range(26)] + [20.5*365/12, 23*365/12, 730]
    old = [0.0] * SOIL
    p0 = p1 = 0.0
    for j, day in enumerate(days, 1):
        pad = 0.25 * min(j, 2)
        height = pad + 5.5 * max(0, min(j, 26) - 2) / 24
        q = 1.9 * (j >= 27) + PAVING * (j >= 28) + LIVE * (j == 29)
        new = [19 * wedge(z, height) + 2 * wedge(z, pad) + q * strip(z) for z in DEPTHS]
        pulse = [v - u for v, u in zip(new, old)]
        old = new
        for n in range(100):
            lam = (n + 0.5) * pi / SOIL
            integral = sum(s * (cos(lam*i) - cos(lam*(i + 1))) for i, s in enumerate(pulse))
            coeff = 2 * integral / (SOIL * lam**2 * (mc*STORAGE + b))
            if day < 730:
                p0 += coeff * exp(-cc * lam**2 * (730 - day) / 365)
            p1 += coeff * exp(-cc * lam**2 * (4380 - day) / 365)
    check("通车前孔压积分", p0, 732.3307, 4, "kN/m")
    check("十年末孔压积分", p1, 50.8154, 4, "kN/m")
    traffic = LIVE * sum(strip(z) for z in DEPTHS)
    return 1000 * (traffic + b * (p0 - p1)) / mc, sum(old)


def mixing():
    print("\n第 3 章  水泥搅拌桩复合地基")
    cell = 1.5**2
    m = AREA / cell
    b = 1 - m
    q = 21 * 0.5 + 19 * (5.5 + 0.1) + PAVING + LIVE
    weight = 2 * AREA * SOIL
    force = q * cell + weight
    capacity = min(pi * D * 5 * sum((4, 6, 8, 10)), 0.25 * 2800 * AREA)
    external = (capacity - weight) / cell + 0.1 * b * 20
    check("单桩作用", force, 314.63, 2, "kN")
    check("单桩承载力", capacity, 351.86, 2, "kN")
    check("可承担外荷载", external, 149.00, 2, "kPa")
    require(force <= capacity and q <= external, "单桩和复合地基承载力")
    tension = 1.5 * K0 * (19 * 5.5**2/2 + 19 * 5.5 * 0.5 + 21 * 0.5**2/2 + 15.9 * 6)
    length = 57/2 - 18
    anchor = 19 * (5.65 * length - length**2/4) * FRICTION
    check("格栅合计拉力需求", tension, 252.31, 2, "kN/m")
    check("单面摩擦抗力", anchor, 281.41, 2, "kN/m")
    require(tension / 2 <= 270 / 2 and tension <= anchor, "格栅拉力和锚固")
    qu = 1500
    mc = m * 83.4 * qu + b * M
    mr = 0.8 * m * 83.4 * qu + b * M
    cc = K / (9.81 * (STORAGE + b / mc))
    check("复合地基固结系数", cc, 44.186, 3, "m²/a")
    hand, w = mixed_layers(mc, b, cc)
    check("29 级路中地基增量", hand, 24.226886, 6)
    # 给定值见精简稿 3.2、3.3，分别为控制弧分项、侧限柱及二维路中位移。
    fs = (1014.51 + 6.17634 * qu/4) / 1303.03
    check("同条件侧限柱差值（Kratos 减手算）", 83.345844186 - 59.118858863 - hand, 0.000099, 6)
    plane = 87.314151 - 74.669426
    loss = 1000 * w * (1 / mr - 1 / mc)
    creep = SOIL * 1000 * 0.0015 * log10(1 + 3650 / (730 - 565)) * b * M / mr
    extra = loss + creep + 1000 * m * 2 * SOIL**2 / (2 * mr) + ROCK + FILL
    check("减刚、次固结、净增重、岩体及填体等合计", extra, 55.51478, 5)
    summary(fs, 2.556, hand + extra, plane + extra, (79.74, 68.16, 79.74, 20.26),
            ("分层手算路面值", "二维解路面值"))


def group_change(drag):
    """板端首排两支点岩体增量。近七排逐项求和，远排按等载积分。"""
    def influence(i):
        near = sum(1 / D if i == j == 0 else 1 / (3*pi*hypot(i, j)) for j in range(-3, 4))
        far = sum(log((v + hypot(i, v)) / (3.5 + hypot(i, 3.5))) for v in (48.5, 53.5))
        return near + far / (3*pi)

    total = 0
    for i in range(-10, 11):
        # 两时点恒载相同，岩体增量来自车载和不利拖曳。
        width = min(3, max(0, 18 - (abs(i) * 3 - 1.5)))
        delta = 3 * LIVE * width + drag
        total += delta * (influence(abs(i)) + influence(abs(i - 1))) / 2
    return 1000 * (1 - 0.25**2) * total / 1e6


def pile():
    print("\n第 4 章  嵌岩桩与全宽承载板")
    length = SOIL - 0.6 + 3
    reaction = 1.15 * (19 * 6 + PAVING + LIVE + 25 * 0.6) * 3**2
    drag = pi * D * (10 * (SOIL - 0.6) + 0.75 * (SOIL**2 - 0.6**2))
    force = reaction + 25 * AREA * length + drag
    capacity = (0.36 * AREA + 0.03 * pi * D * 3) * 12000
    check("全长负摩阻", drag, 1240.88, 2, "kN")
    check("单桩竖向作用", force, 3002.42, 2, "kN")
    check("嵌岩承载力", capacity, 4885.80, 2, "kN")
    require(force <= capacity and 1.65 * force / (1000 * AREA) <= 18.4, "单桩承载力与轴压")
    lateral = K0 * (19 * 6**2 / 2 + (PAVING + LIVE) * 6)
    sliding = 19 * 12 * 6 / 2 * FRICTION / lateral
    check("界面抗滑系数", sliding, 1.95, 2, "")
    steel = 1.65 * (250 + lateral * 0.6) * 1e6 / (0.9 * 510 * 330)
    provided = 1000 * pi * 22**2 / (90 * 4)
    check("每米板带需筋", steel, 3793, 0, "mm²")
    check("每米板带实配", provided, 4224, 0, "mm²")
    punching = 0.7 * 0.91 * 1.65 * 4 * (640 + 510) * 510 / 1000
    check("冲切相对余量", 100 * (punching / (1.65 * reaction) - 1), 0.97, 2, "%")
    require(sliding >= 1.50 and provided >= steel and punching >= 1.65 * reaction, "抗滑、配筋和冲切")
    rock = group_change(drag)
    drag_moment = 23 * drag - pi * D * (5 * (SOIL**2 - 0.6**2) + 0.5 * (SOIL**3 - 0.6**3))
    dead = 133 * 9 * length + 25 * AREA * length**2 / 2
    final = dead + LIVE * 9 * length + drag_moment
    shaft = 1000 * ((2.5 * final - dead) / (32.5e6 * AREA) + 150e-6 * length)

    def deflection(load, modulus):
        bending = modulus * 0.6**3 / (12 * (1 - 0.2**2))
        shear = (5/6) * modulus * 0.6 / (2 * (1 + 0.2))
        return 1000 * (5 * load * 3**4 / (384 * bending) + load * 3**2 / (8 * shear))

    span = rock + shaft + deflection(143, 8.125e6) - deflection(133, 16.25e6)
    check("两支点岩体平均增量", rock, 18.84410, 5)
    check("桩身增量", shaft, 8.48060, 5)
    check("简支板带跨中板面增量", span, 27.90516, 5)
    # 给定值见 4.2、4.3。跨中为 (1.5,1.5)，板端为 (1.5,0)，二者分开校验。
    fs = 1415.52 / 908.82
    check("跨中手算相对厚壳偏差（支承不同）", 100 * (span / 27.6337051422 - 1), 0.98, 2, "%")
    plate = 28.27066686
    shell = 49.6994904967 - 21.4272811707
    check("同点板端差值（厚壳减自编整板）", shell - plate, 0.001542, 6)
    # 板端已含岩体变形。另一个二维接触工况的 7.33 mm 不与此叠加。
    summary(fs, 1.558, plate + FILL, shell + FILL, (56.77, 56.77, 56.77, 43.23),
            ("自编整板路面值", "厚壳路面值"))


if __name__ == "__main__":
    print("精简稿手算复核  ·  以报告显示精度核对，控制值采用未舍入结果比较")
    print("给定中间值为控制滑弧分项力、整板和 Kratos 读数。程序不运行有限元求解。")
    common()
    vacuum()
    mixing()
    pile()
    print("\n复核通过。结果仅对应本课程设计的假设和给定模型读数。")
