"""Regenerate Kratos result maps directly from nodal output and tabulate checks."""
from pathlib import Path
import json, csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
root=Path(__file__).resolve().parent
figs=root.parent.parent/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'axes.edgecolor':'#31546E',
  'axes.labelcolor':'black','text.color':'black','xtick.color':'black','ytick.color':'black',
  'axes.linewidth':.55,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.8,
  'ytick.major.size':2.8,'pdf.fonttype':42,'axes.unicode_minus':True})
cmap=LinearSegmentedColormap.from_list('settlement',['#1C355D','#175C88','#208B9A','#54B8AD',
  '#A7D4AB','#E7E4A5','#FFD578','#F5A25B','#DA653B','#9F3323'],256)
def save(fig,name):
    fig.savefig(figs/(name+'.pdf'),dpi=330,facecolor='white',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
solid=np.load(root/'solid25.npz');shell=np.load(root/'shell25.npz')
x=solid['x'];y=solid['y']
assert np.allclose(solid['after']-solid['before'],solid['post'])
def panel(fig,pos,a,bounds,ticks,letter,tx,tk=True):
    ax=fig.add_axes(pos)
    lo,hi=bounds
    # A regular nodal field at 0.25 m spacing, bilinear colour interpolation only.
    im=ax.pcolormesh(x,y,a,shading='gouraud',cmap=cmap,vmin=lo,vmax=hi,rasterized=True)
    vals=np.array(ticks);vals=vals[(vals>a.min()+.15)&(vals<a.max()-.15)]
    ax.contour(x,y,a,levels=vals,colors='white',alpha=.52,linewidths=.43)
    for s in (-18,18):ax.axvline(s,c='#2b3143',lw=.85,ls=(0,(3,2)))
    ax.set(xticks=[-30,-18,-9,0,9,18,30],yticks=[0,4.5,9,13.5,18],ylabel='$y$  (m)')
    ax.set_yticklabels(['0','4.5','9','13.5','18'])
    if tk:ax.set_xlabel('$x$  (m)',labelpad=2.)
    ax.text(0,1.065,letter+'   '+tx,transform=ax.transAxes,fontsize=9.1,fontweight='bold')
    ax.text(1,1.065,f'{a.min():.2f} – {a.max():.2f} mm',ha='right',transform=ax.transAxes,fontsize=8.7)
    box=fig.add_axes([pos[0]+pos[2]+.022,pos[1],.018,pos[3]])
    cb=fig.colorbar(im,cax=box,ticks=ticks)
    cb.ax.tick_params(labelsize=8,length=2.4,pad=2)
    return ax
fig=plt.figure(figsize=(6.26,6.26))
for i,(k,lim,ticks,t) in enumerate([
    ('before',(13.,22.),[13,15,17,19,21,22],r'$s(2^-)$'),
    ('after',(34.,50.),[34,38,42,46,50],r'$s(12)$'),
    ('post',(20.5,28.5),[21,23,25,27,28.5],r'$\Delta s = s(12)-s(2^-)$')]):
    ax=panel(fig,[.082,.718-i*.328,.809,.231],solid[k],lim,ticks,'('+chr(97+i)+')',t,i==2)
    if i==2:
        ax.scatter([-1.5,1.5,-1.5,1.5],[0,0,18,18],s=15,facecolor='#182f4e',edgecolor='white',linewidth=.65,clip_on=False,zorder=3)
save(fig,'kratos_maps')
# Zoom in on the transverse joint, data only from solid25.
fig=plt.figure(figsize=(6.22,2.27));ax=fig.add_axes([.08,.185,.791,.764])
sel=np.abs(x)<=9;sy=y<=6;zz=solid['post'][sy][:,sel]
im=ax.pcolormesh(x[sel],y[sy],zz,shading='gouraud',cmap=cmap,vmin=27.1,vmax=28.25,rasterized=True)
cs=ax.contour(x[sel],y[sy],zz,levels=[27.3,27.5,27.7,27.9,28.1],colors='#102f40',alpha=.84,linewidths=.46)
ax.clabel(cs,inline=True,colors='black',fmt='%.1f',fontsize=7.1,manual=[(-7.9,2.85),(-4.5,2.0),(4.25,1.05),(2.6,.5),(-1.5,.26)])
for xc in range(-9,10,3):
    for yc in (1.5,4.5):
        ax.add_patch(Circle((xc,yc),.4,fill=False,lw=.9,ls=(0,(2,1)),edgecolor='white'))
ax.scatter([-1.5,1.5],[0,0],zorder=5,clip_on=False,facecolor='white',edgecolor='#152C4A',lw=.85,s=21)
ax.set(xlim=(-9,9),ylim=(0,6),xticks=range(-9,10,3),yticks=[0,1.5,3,4.5,6],ylabel='$y$  (m)',xlabel='$x$  (m)')
cb=fig.colorbar(im,cax=fig.add_axes([.893,.185,.018,.764]),ticks=[27.1,27.3,27.5,27.7,27.9,28.1,28.25])
cb.ax.set_yticklabels(['27.1','27.3','27.5','27.7','27.9','28.1','28.25'])
save(fig,'kratos_joint')
# Read the independent reference section only after Kratos results exist.
ref=np.loadtxt(root.parent/'section.csv',skiprows=1,delimiter=',')
assert np.allclose(x,ref[:,0])
i0=np.argmin(abs(y-9.))
ss=shell['post'][i0];so=solid['post'][i0];ds=ss-ref[:,3];do=so-ref[:,3]
print('section errors: maxabs, RMS (mm)')
for u in (ds,do):print(np.max(abs(u)),np.sqrt(np.mean(u**2)),x[np.argmax(abs(u))])
m=solid['post']-shell['post']
print('3D-Shell maxabs, rms, min, max',np.max(abs(m)),np.sqrt(np.mean(m*m)),m.min(),m.max())
print('means',solid['post'].mean(),shell['post'].mean())
q1=np.loadtxt(root/'solid25_piles.csv',skiprows=1,delimiter=',')
q2=np.loadtxt(root/'shell25_piles.csv',skiprows=1,delimiter=',')
r=np.loadtxt(root.parent/'reactions.csv',skiprows=1,delimiter=',')
rp={(a,b):v for a,b,u,v in r}
rows=[]
for v,w in zip(q1,q2):
    a,b=v[:2];assert np.allclose(w[:2],v[:2])
    for t in ([a,-a] if a else [a]):
        for h in [b,18.-b]:
            rows.append([t,h,rp[t,h],w[-1],v[-1]])
full=np.array(sorted(rows))
assert len(full)==126
print('force: sums all, max diff from reference',full.sum(0)[2:],np.max(abs(full[:,3:]-full[:,2:3]),axis=0))
for name,hdr,a in [('profiles','x_m,ref_mm,shell_mm,solid_mm,shell_minus_ref_mm,solid_minus_ref_mm',np.c_[x,ref[:,3],ss,so,ds,do]),
                    ('forces','x_m,y_m,R_ref_kN,R_shell_kN,R_solid_kN',full)]:
    np.savetxt(root/(name+'.csv'),a,delimiter=',',fmt='%.9f',header=hdr,comments='')
names=['shell50','shell375','shell25','solid50','solid375','solid25','solid1875','nodrag','long500','long300']
with open(root/'summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('case,h_m,nz,quarter_nodes,quarter_elements,before_mm,after_mm,post_mm,control_mm,Rmax_kN,max_force_imbalance_kN'.split(','))
    for name in names:
        p=root/(name+'.json')
        if not p.exists(): continue
        d=json.loads(p.read_text())
        w.writerow([name,d['h'],d['layers'],d['nodes'],d['cells'],d['before']['max_mm'],d['after']['max_mm'],d['delta'],d['road'],d['after']['Rmax_kN'],max(d[k]['unbalance_kN'] for k in ('before','after'))])
print('solid max location',np.unravel_index(np.argmax(solid['post']),solid['post'].shape))
