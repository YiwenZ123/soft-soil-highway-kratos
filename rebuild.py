"""在独立目录从源码复算三方案。默认不读取任何归档数值。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
# 每一步单独启动，避免两个 stage.py 以及 Kratos 模型的全局状态互相覆盖。
STEPS = [
    ('天然地基与 0.25 m 整板', '.', '-c',
     'import foundation as f; f.base(); f.run(.25, True)'),
    ('桩板滑弧', '.', 'slip.py'),
    ('分层及群桩手算', 'hand', 'check.py'),
    ('分期沉降', 'hand_time', 'check.py'),
    ('条分法复核', 'hand_slip', 'recheck.py'),
    ('Kratos 土单元积分', 'biot', 'check_geo.py'),
    ('侧限柱校验', 'biot', 'benchmark.py'),
    ('分级荷载校验', 'biot', 'staged.py'),
    ('天然地基和桩板渗流固结', 'biot', 'coupled.py', 'base', 'natural'),
    ('桩板路面施工荷载', 'biot', 'paving.py'),
    ('方案一 · 二维固结及时间、网格加密', 'equal', '-c',
     "import vacuum as v; v.write('vac_cases',[v.solve(save=True),"
     "v.solve('halfday',step=.5),v.solve('fine',h=.5)])"),
    ('方案一 · 分层手算', 'equal', 'vac_hand.py'),
    ('方案一 · 同条件柱解', 'equal', 'vac_column.py'),
    ('方案一 · 分期稳定', 'equal', 'vac_stability.py'),
    ('方案二 · 29 级荷载、二维断面、柱解和稳定', 'choices', '-c',
     'import mix_final as m; m.design(); m.column_check(); m.stability()'),
    ('方案三 · 24 次填筑与沉降速率', 'kratos', 'pile_daily.py'),
    ('方案三 · 分级滑弧稳定', 'kratos', 'pile_stages.py'),
    ('方案三 · 厚壳、实体及加密实体', 'kratos', '-c',
     "import solve as s; s.run(.25,0,'shell25',True); s.run(.25,3,'solid25',True);"
     "s.run(.1875,4,'solid1875')"),
    ('板面位移、桩反力与汇总', 'kratos', 'plot.py'),
    ('三方案路面沉降与同点复核', 'equal', 'check.py'),
    ('排水板和搅拌桩离线查看器', 'choices', 'build_viewer.py'),
    ('天然地基和桩板离线查看器', 'biot', 'viewer.py'),
]
CHARTS = [
    ('重绘排水板云图与三方案曲线', 'equal', 'plots.py'),
    ('重绘搅拌桩云图', 'choices', '-c', 'import mix_final as m; m.charts()'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--charts', action='store_true', help='额外重绘中文图件，需中文字体')
    args = parser.parse_args()
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('请关闭 Python 优化模式，保留求解器断言。')
    parent = ROOT / 'runs'
    parent.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='rebuild-', dir=parent))
    calc = work / 'calculation'
    print(f'复算目录 {work}', flush=True)
    (work / 'figures').mkdir()
    # 仅复制模型代码和 HTML 空白模板，不向新工作目录复制任何结果。
    for src in (ROOT / 'calculation').rglob('*'):
        if src.suffix == '.py' or src.name == 'viewer_template.html':
            dst = work / src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUTF8='1',
               MPLBACKEND='Agg')
    todo = STEPS + (CHARTS if args.charts else [])
    start = time.monotonic()
    for i, (label, subdir, *cmd) in enumerate(todo, 1):
        path = work / f'step-{i:02d}.log'
        print(f'[{i:02d}/{len(todo)}] {label}  ({time.monotonic()-start:.1f} s)', flush=True)
        with path.open('w',encoding='utf-8') as log:
            print(label, subdir, *cmd, file=log, flush=True)
            status = subprocess.run([sys.executable, '-X','utf8','-u','-B',*cmd],
                                    cwd=calc/subdir, env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
        if status.returncode:
            print(path.read_text(encoding='utf-8',errors='replace')[-2200:], file=sys.stderr)
            raise SystemExit(f'{label} 未完成，详见 {path}')
    print(f'计算完成，共用时 {time.monotonic()-start:.1f} s。正在与报告基准核对。',flush=True)
    subprocess.run([sys.executable, '-X','utf8','-B',str(ROOT/'verify.py'),
                    '--results',str(calc)], env=env,check=True)


if __name__ == '__main__':
    main()
