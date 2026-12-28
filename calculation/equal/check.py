"""Assemble and check the three design cases from the archived solver outputs.
Run with Python + NumPy from any directory. Units are mm, m, kN, kPa and
days. Initial screening and sensitivity runs do not enter design envelopes.
"""
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 100.
COMMON = 1000 * (6 * 10 / 40000 + 6 * .002) + 15
ROCK = (4 * (1 - .25**2) * 10 / (math.pi * 1e6) *
        (18 * math.asinh(153 / 18) + 153 * math.asinh(18 / 153)) * 1000)


def read(name):
    with (ROOT / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def select(rows, **filters):
    def matches(row):
        return all(row[k] == v if isinstance(v, str) else float(row[k]) == v
                   for k, v in filters.items())
    item, = [r for r in rows if matches(r)]
    return item


def col(rows, name):
    return np.array([float(r[name]) for r in rows])


def near(a, b, tol=1e-6):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hand_peak(name, start, end, delta):
    rows = read(name)
    d = col(rows, end) - col(rows, start)
    near(d, col(rows, delta))
    near(col(rows, 'x')[[0, -1]], [0, 18])
    near(col(rows, 'x')[d.argmax()], 0)
    return float(d.max())


def plane(name):
    # Subtract at each original ground surface node before searching the road.
    rows = read(name)
    pre = select(rows, month=24, jump=0)
    live = select(rows, month=24, jump=1)
    end = select(rows, month=144, jump=0)
    near([float(r['day']) for r in (pre, live, end)], [730, 730, 4380])
    near(float(live['q0_kPa']) - float(pre['q0_kPa']), 10)
    peak = float(end['max_post_mm'])
    near(float(end['s0_mm']) - float(pre['s0_mm']), peak)
    near(float(end['xmax_m']), 0)
    with np.load(ROOT / (name + '.npz')) as grid:
        near(grid['month'], col(rows, 'month'))
        near(grid['jump'], col(rows, 'jump'))
        i = np.flatnonzero((grid['month'] == 24) & (grid['jump'] == 0)).item()
        near(grid['z'][0], 0)
        x = grid['x']
        s = grid['settlement_mm'][:, 0, :].astype(float)
        dx = s[-1] - s[i]
        near(s[:, 0], col(rows, 's0_mm'), .0002)  # float32 archive
        near(dx[abs(x) <= 18].max(), peak, .0002)
        near(x[abs(x) <= 18][dx[abs(x) <= 18].argmax()], 0)
    return peak, rows


def rates(rows, kind, months, limits, expected):
    # Use the last construction state for each day except the traffic jump.
    day = {}
    for r in rows:
        d = float(r['day'])
        if abs(d - round(d)) < 1e-7 and (d < 730 or (d == 730 and int(r['jump']) == 0)):
            day[round(d)] = r
    daily = [day[i] for i in range(731)]
    peaks = [np.abs(np.diff(col(daily, k))).max() for k in ('s0_mm', 'ux_toe_mm')]
    stages = [select(rows, **{kind: t, 'jump': 0}) for t in months]
    changes = np.diff(col(stages, 's0_mm'))
    actual = np.r_[peaks, changes]
    near(actual, expected)
    require(np.all(np.abs(actual) <= limits), '施工日速率或铺面前月沉降超限')
    print(kind, 'construction rates, two months', actual)


def stability(rows, resist='T', drive='D'):
    factor = col(rows, resist) / col(rows, drive)
    near(factor, col(rows, 'FS'))
    require(factor.min() >= 1.40, '分期滑弧稳定系数不足')
    return factor.min()


def vacuum():
    h = hand_peak('equal/vac_section', 's730', 's4380', 'delta')
    layers = read('equal/vac_layers')
    near(col(layers, 'z'), np.arange(.5, 20))
    delta = (col(layers, 'q4380') - col(layers, 'p4380')
             - col(layers, 'q730') + col(layers, 'p730')) * 1000 / (4 * 2000)
    near(delta, col(layers, 'ds'))
    near(delta.sum(), h)
    column = read('equal/vac_column')
    near(float(column[-1]['post_mm']), h, .00001)
    require(abs(float(column[-1]['max_abs_error_mm'])) < .00001, '排水板同条件柱误差')
    require(np.all(np.diff(col(column, 'max_abs_error_mm')) < 0), '柱解未收敛')
    history = read('equal/vac_handtime')
    near(float(select(history, day=4380, traffic=1)['s0']) -
         float(select(history, day=730, traffic=0)['s0']), h)
    base, rows = plane('equal/vac_time')
    cases = read('equal/vac_cases')
    mesh = [select(cases, case=k) for k in ('design', 'halfday', 'fine')]
    near(float(mesh[0]['post']), base)
    near(col(mesh, 'x'), 0)
    rates(rows, 'day', [654, 685, 716], [10, 5, 3, 3],
          [float(mesh[0][k]) for k in ('center_maxday', 'toe_maxday', 'before1', 'before2')])
    for k, bound in [('d1', 5), ('d2', 5), ('center_maxday', 10), ('side_maxday', 5),
                     ('before1', 3), ('before2', 3)]:
        require(abs(col(mesh, k)).max() <= bound, k)
    for k, bound in [('d1', 5), ('d2', 5), ('before1', 3), ('before2', 3)]:
        require(1.2 * abs(col(mesh, k)).max() <= bound, '修正后沉降速率超限')
    require(col(mesh, 'stress_margin').min() > 0, '再加载有效应力超过预压峰值')
    hold = col(rows, 'day')[np.isclose(col(rows, 'vacuum_kPa'), 65)]
    near([hold.min(), hold.max()], [160, 445])
    creep = 30 * math.log10(1 + 3650 / (730 - hold.max()))
    bound = math.ceil(100 * col(mesh, 'post').max()) / 100
    arcs = [r for r in read('equal/vac_arcs') if r['mode'] ==
            ('10.0' if int(r['light']) else '3.0' if float(r['H']) > 2 else '0.0')]
    require(len(arcs) == 66, '真空联合预压滑弧阶段缺失')
    print('vacuum FS', stability(arcs), 'mesh', col(mesh, 'post'))
    return summarize('塑料排水板真空联合预压与轻质填筑', 0,
                     [('分层手算', h, '20层径向固结，再加载模量比4'),
                      ('二维渗流固结', bound, '基准、半日步及细网格取大，向上取至0.01 mm')],
                     [93.92, 98.72], creep=creep, rock=ROCK, factor=1.20)


def mixing():
    h = hand_peak('choices/mix_final_cross', 'pre', 'end', 'post')
    row = select(read('choices/mix_final'), r=.8)
    pulses = read('choices/mix_final_pulses')
    near(col(pulses, 'day')[:26], np.arange(365, 566, 8))
    near(col(pulses, 'month')[26:], [20.5, 23, 24])
    m = math.pi * .8**2 / (4 * 1.5**2)
    b = 1 - m
    mc = m * 125100 + b * 2000
    mr = m * 125100 * .8 + b * 2000
    W = col(pulses, 'W')
    for t in (24, 144):
        s = np.where(col(pulses, 'month') < t, 1000 * (W - b * col(pulses, f'P{t}')) / mc, 0.)
        near(s, col(pulses, f's{t}'))
    near(col(pulses, 's144') - col(pulses, 's24'), col(pulses, 'ds'))
    near(col(pulses, 'ds').sum(), h)
    check = select(read('choices/mix_final_column'), pitch_m=1.5)
    near(h, float(check['hand_post_mm']))
    near(h, float(check['post_mm']), .005)
    fe, rows = plane('choices/fe_mix_final')
    rates(rows, 'month', [21, 22, 23], [10, 5, 3, 3],
          [float(row[k]) for k in ('max_day_ds', 'max_day_du', 'last1', 'last2')])
    loss = W.sum() * 1000 * (1 / mr - 1 / mc)
    creep = 30 * math.log10(1 + 3650 / (730 - 565)) * b * 2000 / mr
    weight = 1000 * m * 2 * 20**2 / (2 * mr)
    near([mr, h, fe, loss, creep, weight, ROCK, COMMON],
         [float(row[k]) for k in ('Mr_kPa', 'hand', 'FE', 'loss', 'creep', 'weight', 'rock', 'fill')])
    arcs = [r for r in read('choices/mix_final_arcs')
            if r['stage'].startswith('weight') and r['mode'] in ('375.0', '750.0')]
    require(len(arcs) == 60, '搅拌桩滑弧阶段缺失')
    print('mix FS including shallow and deep arcs', stability(arcs))
    totals = summarize('水泥搅拌桩复合地基', 0,
                       [('分层手算', h, '桩距1.50 m，刚度保持率80%，29级荷载'),
                        ('Kratos二维等效模型', fe, '同一加载历程，长期附加项按手算同值计入')],
                       [79.74, 68.16], creep=creep, rock=ROCK, loss=loss, weight=weight)
    near([r[11] for r in totals], [float(row['road_hand']), float(row['road_FE'])])
    return totals


def pile():
    ref = select(read('scenarios'), Er_MPa=1000, Length_m=306, alpha=1,
                 creep=1.5, slab_ratio=.25, shrink_micro=150)
    plate = float(ref['delta_max_mm'])
    near(plate + COMMON, float(ref['with_28.5_mm']))
    summary = read('kratos/summary')
    for case in ('solid25', 'solid1875', 'shell25'):
        with np.load(ROOT / 'kratos' / (case + '.npz')) as grid:
            x, y = grid['x'], grid['y']
            delta = grid['after'] - grid['before']
            near(delta, grid['post'])
            peak = delta[:, abs(x) <= 18].max()
            near(peak, delta[np.flatnonzero(np.isclose(y, 0)).item(),
                             np.flatnonzero(np.isclose(x, 1.5)).item()])
            item = select(summary, case=case)
            near(peak, float(item['post_mm']))
            near(peak + COMMON, float(item['control_mm']))
            near(peak, plate, .05)
            if case == 'shell25':
                shell = peak
    stages = read('kratos/pile_stages')
    require(len(stages) == 26, '桩板滑弧阶段缺失')
    print('pile FS', stability(stages, 'resisting_kN_m', 'driving_kN_m'))
    history = read('kratos/pile_daily')
    daily = [r for r in history if r['day_since_12']]
    near(col(daily, 'day_since_12'), np.arange(366))
    for k, limit in [('center_mm', 10), ('toe_ux_mm', 5), ('outside_ux_mm', 5)]:
        require(np.abs(np.diff(col(daily, k))).max() <= limit, k)
    months = [select(history, month=t, after_jump=0) for t in (21, 22, 23)]
    before = np.diff(col(months, 'center_mm'))
    near(before, [0.000054, 0.000051], .0000005)
    print('pile: months 21 to 23 before paving (mm)', before)
    require(np.abs(before).max() <= 3, '桩板铺面前沉降超限')
    load = 'embankment_pavement_traffic_kN_m'
    near(float(select(history, month=24, after_jump=1)[load]) -
         float(select(history, month=24, after_jump=0)[load]), 36 * 10)
    return summarize('嵌岩桩与全宽板', 1.5,
                     [('自编整板有限元', plate, '板端，全长不利拖曳，岩体与徐变已在模型中计入'),
                      ('Kratos厚壳', shell, '同一板端，0.25 m网格，岩体与徐变已在模型中计入')],
                     [56.77, 56.77])


def summarize(route, x, methods, expected, *, factor=1., creep=0., loss=0., weight=0., rock=0.):
    rows = []
    for method, d, note in methods:
        total = factor*d + creep + loss + weight + rock + COMMON
        rows.append([route, method, x, d, factor, factor*d, creep, loss, weight, rock, COMMON, total])
    values = [r[-1] for r in rows]
    near(values, expected, .005)   # Published totals rounded to 0.01 mm
    control = max(values)
    require(control <= LIMIT, route + '工后十年沉降超限')
    print(route, values, 'control', control, 'margin', LIMIT - control)
    for r, (_, _, note) in zip(rows, methods):
        r.extend([control, LIMIT - control, '是' if r[-1] == control else '否', note])
    return rows



def make_tables(results):
    """Recreate the two tables in 5.2 directly from columns and nodal fields."""
    # Lower-face restrained columns / instantaneous zero-time jumps.
    vac = select(read('equal/vac_column'), substeps_per_half_day=8)
    mix = select(read('choices/mix_final_column'), pitch_m=1.5)
    vref, mref, pref = [results[i][3] for i in (0, 2, 4)]
    near(float(vac['hand_mm']), vref)
    near(float(mix['hand_post_mm']), mref)
    near(float(vac['s4380_mm']) - float(vac['s730_mm']), float(vac['post_mm']))
    near(float(mix['end_mm']) - float(mix['pre_mm']), float(mix['post_mm']))
    strip = read('hand/strip')
    span = float(strip[1]['mid_mm']) - float(strip[0]['mid_mm'])

    def node(case, y):
        with np.load(ROOT / 'kratos' / (case + '.npz')) as grid:
            i = np.flatnonzero(np.isclose(grid['y'], y)).item()
            j = np.flatnonzero(np.isclose(grid['x'], 1.5)).item()
            return float(grid['after'][i,j] - grid['before'][i,j])

    pairs = [
        ('vac:kratos', '一　径向排水侧限单元', '路中', '分层手算', vref,
         float(vac['post_mm']), '同条件校验'),
        ('mix:verify', '二　搅拌桩分层柱', '路中', '分层手算', mref,
         float(mix['post_mm']), '同条件校验'),
        ('hand:samepoint', '三　跨中板带与厚壳', '(1.5,1.5)', '简支板带手算', span,
         node('shell25',1.5), '同点对照，支承边界不同'),
        ('pile:envelope', '三　板端整板与厚壳', '(1.5,0)', '自编整板单元', pref,
         node('shell25',0), '同点模型对照'),
        ('hand:samepoint', '三　板端整板与实体', '(1.5,0)', '自编整板单元', pref,
         node('solid25',0), '同点模型对照'),
        ('hand:samepoint', '三　板端与加密实体', '(1.5,0)', '自编整板单元', pref,
         node('solid1875',0), '同点模型对照')]
    here = ROOT / 'equal'
    near(pairs[3][5], results[5][3])
    # The midspan models have different supports. Verify the reported
    # percentage without using it as an engineering acceptance criterion.
    near(100*(span / node('shell25',1.5) - 1), .982, .0005)
    with (ROOT / '三方案手算与Kratos同点复核.csv').open('w',newline='',encoding='utf-8-sig') as csvfile, \
         (here / 'method_rows.tex').open('w') as tex:
        writer = csv.writer(csvfile)
        writer.writerow(['校验对象','位置（m）','参照方法','参照值（mm）','Kratos单元解（mm）',
                         '数值解减参照值（mm）','校验类型','正文标签'])
        for link, title, xy, method, a, b, kind in pairs:
            writer.writerow([title, xy, method, f'{a:.10f}', f'{b:.10f}', f'{b-a:.10f}', kind, link])
            tex.write(r'\hyperref['+link+']{'+title+'}'+f'&{a:.6f}&{b:.6f}&'+
                      '$'+f'{b-a:+.6f}'+'$'+r'\\'+'\n')
    with (here / 'total_rows.tex').open('w') as tex:
        for i,(link,title) in enumerate([('vac:sum','一　排水板联合预压'),
                                         ('mix:finalsum','二　搅拌桩复合地基'),
                                         ('pile:envelope','三　嵌岩桩与全宽板')]):
            a,b = results[2*i][11],results[2*i+1][11]
            def display(value):
                num=f'{value:.5f}'
                return r'\textbf{'+num+'}' if value==max(a,b) else num
            tex.write(r'\hyperref['+link+']{'+title+'}&'+display(a)+'&'+display(b)+
                      f'&$' + f'{b-a:+.5f}' + f'$&{LIMIT-max(a,b):.5f}'+r'\\'+'\n')


def main():
    results = vacuum() + mixing() + pile()
    make_tables(results)
    header = ['技术路线', '计算方法', '距中线（m）', '地基或支承增量取值（mm）', '增量放大系数',
              '放大后增量（mm）', '另计次固结（mm）', '另计刚度损失（mm）', '另计成桩净增重（mm）',
              '另计岩体车载变形（mm）', '填体变形与预留（mm）', '工后十年路面沉降（mm）',
              '本方案控制值（mm）', '本方案距100 mm限值的余量（mm）', '是否控制本方案', '计算条件与判读']
    with (ROOT / '三方案工后沉降复核.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in results:
            writer.writerow([*r[:2], *(f'{v:.8f}' for v in r[2:-2]), *r[-2:]])


if __name__ == '__main__':
    main()
