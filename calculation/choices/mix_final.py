"""Scheme 2. Daily wet-mixed column design, hand series and Kratos Q2/Q1.
Run from the same environment as choices/verify_fe.py. Distances in m,
pressures in kPa, time in months at interfaces, years internally.
"""
import numpy as np
import importlib.util
from stage import BASE, M, S, EP, dump, YEAR, GAMMA_W, K
import mix_hand as mh
import verify_fe as fe
m=np.pi*.8**2/(4*1.5**2)
b=1.-m
mc=m*EP+b*M
cc=K*YEAR/GAMMA_W/(S+b/mc)
# Last longitudinal section. Maximum ordinate updates are the same 0.1 m
# correction bound as the pilot section, placed before the observation window.
events=np.r_[(365.+8*np.arange(26))*12/365,20.5,23.,24.]
def state(t,j):
    n=np.searchsorted(events,t,side='right' if j else 'left')
    pad=.25*min(n,2)
    h=pad+5.5*max(0,min(n,26)-2)/24
    return h,pad,float(n>=27)*1.9+float(n>=28)*4,float(n>=29)*10.
ts=np.unique(np.r_[np.arange(731)*12/365,events,21.,22.,np.arange(24.5,144.01,.5)])
schedule={(t,0):state(t,0) for t in ts}
schedule.update({(t,1):state(t,1) for t in events})
def hand(x=0.,nz=20):
    dz=20./nz
    zz=np.arange(nz+1)*dz
    z=zz[1:]-dz/2
    loads=np.array([mh.stress_z(x,z,state(t,1))-mh.stress_z(x,z,state(t,0)) for t in events])
    W=loads.sum(1)*dz
    lam=(np.arange(100)+.5)*np.pi/20
    coef=2/20*loads@(-np.diff(np.cos(zz[:,None]*lam),axis=0)/lam)
    def at(t):
        a=(t-events)/12.
        P=(coef/lam*np.exp(-lam**2*cc*np.maximum(a[:,None],0))).sum(1)/(mc*S+b)
        return np.where(a>0,1000*(W-b*P)/mc,0.),np.where(a>0,P,0.)
    pre,P0=at(24);end,P1=at(144)
    if x==0 and nz==20:
        dump('mix_final_pulses',[dict(month=t,day=t*365/12,W=W[j],P24=P0[j],P144=P1[j],s24=pre[j],s144=end[j],ds=end[j]-pre[j]) for j,t in enumerate(events)])
        for idx in [[0,1],np.arange(2,26),[26],[27],[28],np.arange(29)]:
            print('hand',*[float(a[idx].sum()) for a in [W,P0,P1,pre,end,end-pre]])
    return dict(x=x,pre=pre.sum(),end=end.sum(),post=(end-pre).sum(),W=W.sum())
def design():
    xs=[hand(x) for x in np.arange(0,18.01,.125)]
    dump('mix_final_cross',xs)
    assert max(xs,key=lambda u:u['post'])['x']==0
    ph=xs[0]['post']
    W=xs[0]['W']*1000.
    print(xs[0],xs[-1],hand(0,80))
    assert abs(ph-hand(0,80)['post'])<.005
    fe.run('mix_final','mix',dense=True,schedule=schedule,save=True)
    rows=np.genfromtxt(BASE/'fe_mix_final.csv',names=True,delimiter=',')
    def at(t,j=0):return rows[(rows['month']==t)&(rows['jump']==j)][0]
    for t in [565*12/365,20.5,21,22,23,24,60,144]:
        for j in ([0,1] if t in events else [0]):
            r=at(t,j)
            print('FE',t,j,*[float(r[k]) for k in ['s0_mm','s18_mm','p10_kPa','pmax','max_post_mm','surface_drain_m3_m','ux_toe_mm']])
    # Use each calendar day after any loads that day, omitting the opening jump.
    daily=rows[(abs(rows['day']-np.rint(rows['day']))<1e-7)&(rows['month']<=24)]
    daily=daily[np.r_[daily['month'][:-1]!=daily['month'][1:],False]]
    daily=np.r_[daily,rows[(rows['month']==24)&(rows['jump']==0)]]
    assert len(daily)==731
    ds=np.diff(daily['s0_mm'])
    du=np.abs(np.diff(daily['ux_toe_mm']))
    for dx in (ds,du):
        n=dx.argmax()
        print('peak',n+1,dx[n],daily['s0_mm'][n:n+2],daily['ux_toe_mm'][n:n+2])
    ds1=at(22)['s0_mm']-at(21)['s0_mm']
    ds2=at(23)['s0_mm']-at(22)['s0_mm']
    assert ds.max()<10 and du.max()<5 and ds1<3 and ds2<3
    pf=rows[-1]['max_post_mm']
    age=(24-565*12/365)/12
    free=30*np.log10(1+10/age)
    def row(r):
        mr=m*EP*r+b*M
        loss=W*(1/mr-1/mc)
        sec=free*b*M/mr
        weight=1000*m*2*20**2/(2*mr)
        other=loss+sec+weight+mh.rock+28.5
        return dict(r=r,Mr_kPa=mr,hand=ph,FE=pf,loss=loss,creep=sec,weight=weight,rock=mh.rock,
                    fill=28.5,road_hand=ph+other,road_FE=pf+other,margin=100-ph-other,soil_stress=130.9*M/mr,
                    max_day_ds=ds.max(),max_day_du=du.max(),last1=ds1,last2=ds2,free_creep=free)
    result=[row(r) for r in (1.,.9,.8,.75,.70,.65,.6)]
    dump('mix_final',result)
    rmin=( (W+free*b*M+1000*m*2*20**2/2)/(100-ph-mh.rock-28.5+W/mc)-b*M)/(m*EP)
    print('rmin',rmin,'free',free, 'design',result[2])
    assert abs(row(rmin)['road_hand']-100)<1e-7
    assert result[2]['road_FE']<=result[2]['road_hand']<100
def column_check():
    from mix_compare import column
    z=np.arange(.5,20.,1.)
    loads=np.array([mh.stress_z(0,z,state(t,1))-mh.stress_z(0,z,state(t,0)) for t in events])
    row=column(1.50,10,730,history=(events,loads))
    assert abs(row['diff_mm'])<.005
    dump('mix_final_column',[row])
    print('column',row,flush=True)

def stability():
    """Direct import keeps the stability and loading modules named stage separate."""
    spec=importlib.util.spec_from_file_location('slip_mix_final',BASE.parent/'alt_stability/stage.py')
    slip=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slip)
    slip.BOUNDARY=32.25
    slip.ETA=m
    raw=slip.arc_terms
    def weighted(a,b0,h,H,q,dcm,short=False):
        D,F,soil,L,si,xc,yc,R,theta,theta_e=raw(a,b0,h,H,q,dcm,short)
        # Upper bound: charge the entire added weight on driving columns only.
        left=xc-R*np.sin(theta)
        end=np.minimum(xc,slip.BOUNDARY)
        D=D+(2*m*20)/(2*R)*np.maximum((xc-left)**2-(xc-end)**2,0)
        return D,F,soil,L,si,xc,yc,R,theta,theta_e
    rows=[]
    for i,t in enumerate(events[1:],2):
        h,_,p,v=state(t,1)
        rows.extend(slip.calc('step'+str(i),True,h,p+v,t,modes=[375.,750.,'req']))
    for case in ('nominal','weight'):
        if case=='weight':
            slip.arc_terms=weighted
            for i,t in enumerate(events[1:],2):
                h,_,p,v=state(t,1)
                rows.extend(slip.calc('weight'+str(i),True,h,p+v,t,modes=[375.,750.,'req']))
        for depth,short,name in [((.0001,.6),False,'shallow'),((18.,20.),True,'deep')]:
            rows.extend(slip.calc(case+name,True,6.,15.9,24.,depth=depth,modes=[375.,750.],short=short))
    dump('mix_final_arcs',rows)
    assert min(r['FS'] for r in rows if r['mode']!='req')>1.40

def charts():
    import subprocess
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
    from matplotlib import font_manager as fm
    fonts={f.name for f in fm.fontManager.ttflist}
    zh=next((n for n in ['Arial Unicode MS','Noto Sans CJK SC','Microsoft YaHei','SimHei','STHeiti'] if n in fonts),None)
    if not zh:
        ff=subprocess.check_output(['kpsewhich','FandolHei-Regular.otf'],text=True).strip()
        fm.fontManager.addfont(ff)
        zh=fm.FontProperties(fname=ff).get_name()
    plt.rcParams.update({'font.family':['DejaVu Sans',zh],'font.size':8.4,'text.color':'black','axes.labelcolor':'black',
        'axes.edgecolor':'#6b8794','axes.linewidth':.6,'pdf.fonttype':42,'axes.titlelocation':'left','axes.titlesize':9})
    seq=LinearSegmentedColormap.from_list('water',['#eff6f5','#b5dfdb','#5fb9b6','#187e96','#284d75','#162c52'])
    therm=LinearSegmentedColormap.from_list('total',['#fff5cf','#ffd492','#ee9454','#be5029','#813538'])
    div=LinearSegmentedColormap.from_list('delta',['#18527b','#78bfc7','#f8f7ef','#f1ab69','#ac3c29'])
    a=dict(np.load(BASE/'fe_mix_final.npz'))
    def ix(t,j=0):return np.where((a['month']==t)&(a['jump']==j))[0].item()
    w=a['settlement_mm'];pr=a['p']
    x=a['x'];z=a['z']
    fig,axes=plt.subplots(2,2,figsize=(6.95,3.9),layout='constrained')
    plots=[(w[ix(24)],'通车前累计沉降（mm）',therm),(w[-1]-w[ix(24)],'工后十年沉降增量（mm）',seq),
           (pr[ix(24,1)],'通车加载后超孔压（kPa）',seq),(pr[-1],'运营十年末超孔压（kPa）',seq)]
    for i,(ax,(v,title,cmap)) in enumerate(zip(axes.ravel(),plots)):
        xx,zz=(x,z) if i<2 else (x[::2],z[::2])
        sub=v[:,xx<=48]
        lo,hi=min(0.,sub.min()),sub.max()
        if lo<-.05:cmap=div;norm=TwoSlopeNorm(vmin=lo,vcenter=0.,vmax=hi)
        else:norm=Normalize(vmin=0,vmax=hi)
        mesh=ax.pcolormesh(xx,zz,v,cmap=cmap,norm=norm,shading='gouraud',rasterized=True)
        ax.axvline(18,c='#60788a',ls=(0,(3,3)),lw=.65)
        ax.axvline(32.25,c='#60788a',ls=':',lw=.9)
        ax.set(xlim=(0,48),ylim=(20,0),yticks=[0,10,20],xticks=[0,12,18,30,40,48])
        if i>=2:ax.set_xlabel('距路中 (m)',labelpad=1)
        if i%2==0:ax.set_ylabel('深度 (m)',labelpad=1)
        ax.set_title(title,pad=3)
        ticks=np.linspace(0,hi,4) if lo>=-.05 else ([lo,0,hi/2,hi] if -lo<hi else [lo,lo/2,0,hi])
        cb=fig.colorbar(mesh,ax=ax,pad=.02,aspect=14,ticks=ticks)
        cb.ax.set_yticklabels([f'{v:.1f}' for v in ticks],fontsize=7.2)
    fig.savefig(BASE.parents[1]/'figures'/'mix_final.pdf',dpi=265,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
if __name__=='__main__':
    design()
    charts()
    column_check()
    stability()
