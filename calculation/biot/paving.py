"""Alternative construction schedule for the pile-supported cross-section.

Withhold 0.8 m of soil across the 36 m crest from the six equal increments.
At 23+ the same total pressure is reached by laying 0.8 m of pavement.
The plate, rock, pile-soil contact, time grid and hydraulic BCs are unchanged.
"""
import csv
import numpy as np
from coupled import Section, out, write_csv
def main():
    section=Section()
    full=section.ff.copy()
    reserved=full-19*.8*section.fv
    assert np.isclose(2*reserved.sum(),4924.8)
    records=[]
    with (out/'base.csv').open() as f:
        reference=list(csv.DictReader(f))
    for a in reference:
        m,dt=float(a['month']),float(a['step_y'])
        jump=a['stage']=='after'
        laid=(m>23.) or (m==23. and jump)
        section.ff=full if laid else reserved
        rec,fields=section.solve(m,dt,jump)
        placed=float(a['fill_kPa'])/114
        q=2*(section.ff.sum()*placed+section.fv.sum()*(float(a['road_kPa'])+float(a['traffic_kPa'])))
        rec['soil_pavement_traffic_kN_m']=q
        rec['surface_pavement_kPa']=19.2 if laid else 0.
        rec['soil_center_kPa']=(114. if laid else 114.-15.2)*placed - (15.2 if laid else 0.)
        rec['baseline_center_mm']=float(a['center_mm'])
        rec['baseline_post_mm']=float(a['post_max_mm'])
        # Pressure indicators in the original solver are for the reference schedule.
        del rec['fill_kPa'],rec['road_kPa']
        rec['x1p5_mm']=float(fields['surf_mm'][2])
        records.append(rec)
        if m in (18,22,23,24,144):print(m,rec['stage'],q,rec['center_mm'],rec['x1p5_mm'],rec['post_max_mm'],rec['p10_kPa'])
    assert abs(q-5976.)<1.e-8
    write_csv('paving',records)
if __name__=='__main__':
    main()
