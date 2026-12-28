"""Loading check with the coupled Section (Kratos Q2/Q1 and SciPy).

Leave room for pavement. Use 24 weekly lifts of the actual soil load.
Volumes are for the full width. The solver represents half the section.
The monthly and daily readouts are sampled separately to avoid mixing
fractions of days when taking the maximum daily increment.
Execute after setting up the Kratos environment as for biot/coupled.py.
"""
from pathlib import Path
import sys,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'biot'))
from coupled import Section

def simulate():
    model=Section()
    slab=model.fs.copy()
    fill=model.ff.copy() - 19*.8*model.fv
    # All loads on the slab from lifts and pavement are now applied through
    # the nodal slab load vector. At 23+ the solver also adds its own 4 kPa.
    model.ff[:]=0.
    assert np.isclose(2*fill.sum(),4924.8)
    events={9.,12.,23.,24.}
    days={12.+d*12/365:d for d in range(366)}
    lifts={12.+7*i*12/365:i for i in range(1,25)}
    events.update(lifts)
    records=[]
    prev=0.; n=0
    toe=np.flatnonzero(model.x==30).item()
    x33=np.flatnonzero(model.x==33).item()
    for t in sorted(set(map(float,range(145)))|set(days)):
        for jump in range(1+int(t in events)):
            if jump and t in lifts:n=lifts[t]
            paved=t>23 or t==23 and jump
            model.fs=slab+n/24*fill+float(paved)*19*.8*model.fv
            rec,fields=model.solve(t,round((t-prev)/12,13),bool(jump))
            prev=t
            assert (paved and rec['road_kPa']==4) or (not paved and rec['road_kPa']==0)
            q=2*(model.fs.sum()-slab.sum()+model.fv.sum()*(rec['road_kPa']+rec['traffic_kPa']))
            assert np.isclose(q,4924.8*n/24+691.2*paved+36.*rec['traffic_kPa'])
            # Daily series starts just after slab self-weight. Read before traffic.
            day=days.get(t,'')
            if t in events and (jump if t==24 else not jump):day=''
            records.append(dict(month=t,after_jump=jump,day_since_12=day,lift=n,
                embankment_pavement_traffic_kN_m=q,center_mm=rec['center_mm'],
                toe_ux_mm=fields['ux_mm'][0,toe],outside_ux_mm=fields['ux_mm'][0,x33],
                p10_kPa=rec['p10_kPa'],post_max_mm=rec['post_max_mm'],
                eq_kN=rec['half_reaction_error_kN'],bal_m3=rec['balance_m3']))
    return records

def check(rows):
    days=[r for r in rows if r['day_since_12']!='']
    assert [r['day_since_12'] for r in days]==list(range(366))
    for label,num in [('fill',183),('with pavement',365)]:
        for name in ['center_mm','toe_ux_mm','outside_ux_mm']:
            q=np.array([r[name] for r in days[:num+1]])
            v=np.abs(np.diff(q))
            i=int(v.argmax())
            print(label,name,'day',i+1,'from',q[i],'to',q[i+1],'change',v[i])
            assert v.max()< (10 if name=='center_mm' else 5)
    s=[next(r['center_mm'] for r in rows if r['month']==m and not r['after_jump']) for m in (21,22,23)]
    print('21 to 23 before paving',s,np.diff(s))
    print('post maximum',rows[-1]['post_max_mm'])
    assert np.max(np.abs(np.diff(s)))<3
    assert abs(rows[-1]['post_max_mm']-7.33324)<.003
    assert max(r['eq_kN'] for r in rows)<1e-5
    assert max(r['bal_m3'] for r in rows)<1e-8

if __name__=='__main__':
    rows=simulate()
    check(rows)
    with (ROOT/'pile_daily.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
