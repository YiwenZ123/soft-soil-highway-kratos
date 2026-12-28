"""Fellenius screening of the 24 fill levels and two crest surcharges.
The temporary envelope is a level lift with sides at 1:2 and toes x=±30.
Uses slip.py's existing geometry and integration, at a variable shoulder.
"""
from pathlib import Path
import csv
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import slip

def scan():
    rows=[]
    old=slip.H,slip.SHOULDER
    try:
        for j in range(1,25):
            slip.H=j*.25
            slip.SHOULDER=30-2*slip.H
            cases=[(0.,600.)] if j!=24 else [(0.,600.),(4.,600.),(14.,600.)]
            for row in slip.run_search(cases):
                rows.append([j,slip.H,slip.SHOULDER,*row])
    finally:
        slip.H,slip.SHOULDER=old
    assert abs(rows[-1][6]-1.55753244)<1.e-6
    assert abs(rows[23][6]-1.71077)<1.e-5
    assert min(a[6] for a in rows)>1.40
    return rows

if __name__=='__main__':
    rows=scan()
    with (ROOT/'pile_stages.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['lift','height_m','shoulder_m','q_kPa','tau_p_kPa','FS_coarse','FS',
                         'x_entry','y_entry','x_exit','xc','yc','R','max_depth',
                         'x_left_z0','resisting_kN_m','driving_kN_m','FS_slices',
                         'y_exit','x_right_z0'])
        writer.writerows(rows)
