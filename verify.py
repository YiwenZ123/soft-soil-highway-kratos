"""从逐级荷载、节点场、稳定表复核精简稿。无需 Kratos，不修改归档。"""
import argparse
import csv
import importlib.util
import contextlib
import io
from pathlib import Path
import shutil
import tempfile

try:
    import numpy as np
except ImportError:
    raise SystemExit("请先执行 python -m pip install numpy")

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'calculation'
TOTALS = '三方案工后沉降复核.csv'
POINTS = '三方案手算与Kratos同点复核.csv'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-5):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)


def compare_tables(ref, actual):
    for name, cols in [(TOTALS, range(2, 14)), (POINTS, range(3, 6))]:
        a, b = rows(ref / name), rows(actual / name)
        if len(a) != 6 or len(b) != 6:
            raise ValueError(f'{name} 缺少行')
        for old, new in zip(a, b):
            if list(old) != list(new):
                raise ValueError(f'{name} 列名不符')
            for j, k in enumerate(old):
                if j in cols:
                    close(float(new[k]), float(old[k]))
                elif new[k] != old[k]:
                    raise ValueError(f'{name} 第 {j+1} 列不符')


def check_section(folder, name, target):
    records = rows(folder / 'biot' / (name + '.csv'))
    with np.load(folder / 'biot' / (name + '.npz'), allow_pickle=False) as g:
        months, jump, surf = g['month'], g['jump'], g['surf_mm']
        close(months, [float(r['month']) for r in records])
        close(jump, [int(r['stage'] == 'after') for r in records])
        close([months[0], months[-1]], [0., 144.])
        k, = np.flatnonzero((months == 24) & (jump == 0))
        close([months[k+1], jump[k+1]], [24,1])
        close(surf[:, 0], [float(r['center_mm']) for r in records], 2e-4)
        p10 = [np.interp(10.,g['z'][::2], p[:,0]) for p in g['p_kPa']]
        close(p10, [float(r['p10_kPa']) for r in records], 2e-4)
        post = (surf[k:] - surf[k]).max(axis=1)
        close(post, [float(r['post_max_mm']) for r in records[k:]], 2e-4)
        close(post[-1], target, 2e-4)
        return post[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ARCHIVE,
                        help='指定独立复算的 calculation 路径，默认检查归档')
    parser.add_argument('--verbose', action='store_true', help='同时显示各分项的未舍入读数')
    args = parser.parse_args()
    path = args.results.resolve()
    if not __debug__:
        parser.error('请关闭 Python 优化模式。')
    # equal/check.py 的原始入口会输出两张表。在临时副本上执行以保持归档只读。
    spec = importlib.util.spec_from_file_location('checks', ARCHIVE/'equal'/'check.py')
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    with tempfile.TemporaryDirectory() as work:
        c.ROOT = Path(work)
        for f in path.rglob('*'):
            if f.suffix in ('.csv', '.npz') and f.name not in (TOTALS, POINTS):
                dest = c.ROOT / f.relative_to(path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f,dest)
        with contextlib.redirect_stdout(io.StringIO()) as capture:
            c.main()
        if args.verbose:
            print(capture.getvalue(), end='')
        compare_tables(ARCHIVE, c.ROOT)
        if path != ARCHIVE:
            compare_tables(path, c.ROOT)
        totals = rows(c.ROOT / TOTALS)
        points = rows(c.ROOT / POINTS)
        v = c.select(c.read('equal/vac_arcs'),stage='light6.0_q23.6',
                     shallow=0,mode='10.0')
        m = c.select(c.read('choices/mix_final_arcs'),stage='weight29',mode='375.0')
        s = c.select(c.read('kratos/pile_stages'), lift=24,q_kPa=14.)
        fs = [float(x['FS']) for x in (v,m,s)]
        close(fs, [1.561,2.556,1.558], .0005)
        natural = check_section(c.ROOT,'natural',370.994446)
        slab = check_section(c.ROOT,'base',7.333208)
        print(f'\n天然地基工后增量 {natural:.5f} mm，桩板二维接触模型 {slab:.5f} mm')
        print('精简稿表 5.1    路面工后十年沉降 / mm    运营地基滑弧 Fs')
        for i in range(3):
            r = totals[2*i]
            peak = float(r['本方案控制值（mm）'])
            print(f'方案{i+1}    控制值 {peak:.2f}    余量 {100-peak:.2f}    Fs {fs[i]:.3f}')
        print('\n同点或同条件对照，单位 mm')
        for r in points:
            print(r['校验对象'],r['参照值（mm）'],r['Kratos单元解（mm）'])
        print('\n复核通过。两张对照表的计算列与报告归档一致。')


if __name__ == '__main__':
    main()
