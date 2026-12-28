"""Rebuild the charts in Chapter 2 and the three-design timeline from raw results."""
from pathlib import Path
import numpy as np
import subprocess
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm,Normalize
from matplotlib import font_manager as fm
d=Path(__file__).resolve().parent
out=d.parents[1]/'figures'
# Matplotlib PDF type 42 needs a TrueType font. Keep the TeX fallback as paths.
available = {f.name for f in fm.fontManager.ttflist if f.fname.lower().endswith('.ttf')}
zh = next((n for n in ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei'] if n in available), None)
font_type = 42 if zh else 3
if not zh:
    ff = subprocess.check_output(['kpsewhich', 'FandolHei-Regular.otf'], text=True).strip()
    fm.fontManager.addfont(ff)
    zh = fm.FontProperties(fname=ff).get_name()
navy='#163d57';green='#006d70';warm='#ad4a28';grey='#516e7c'
plt.rcParams.update({'font.family':['DejaVu Sans',zh],'font.size':8.7,'axes.edgecolor':'#658599',
    'axes.labelcolor':'black','text.color':'black','xtick.color':'black','ytick.color':'black','axes.linewidth':.6,
    'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'pdf.fonttype':font_type,'legend.frameon':False,'lines.linewidth':1.45,'axes.titlelocation':'left','axes.titlesize':9})
def read(n):return np.genfromtxt(d/(n+'.csv'),names=True,delimiter=',')
def save(fig,n):
    fig.savefig(out/(n+'.pdf'),dpi=270,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
a=np.load(d/'vac_time.npz')
w=a['settlement_mm'];p=a['p'];x=a['x'];z=a['z']
fig,axes=plt.subplots(3,2,figsize=(6.94,5.15),layout='constrained')
thermal=LinearSegmentedColormap.from_list('total',['#fff7e1','#f4cd92','#e17b40','#9e3b21','#592740'])
sea=LinearSegmentedColormap.from_list('sea',['#ecf7f6','#a3d5d5','#4daba4','#1b7881','#143a5d'])
div=LinearSegmentedColormap.from_list('div',['#a84021','#f8c483','#fbfbf4','#80c9d1','#174877'])
for i,(ax,(vals,title,cmap)) in enumerate(zip(axes.ravel(),[
    (w[445],'卸载前累计沉降（mm）',thermal),(w[730],'通车前累计沉降（mm）',thermal),
    (p[234],'临时填至 2.5 m，超孔压（kPa）',div),(p[445],'卸载前超孔压（kPa）',div),
    (p[731],'通车瞬间超孔压（kPa）',div),(w[-1]-w[730],'工后十年地基增量（mm）',sea)])):
    xx,zz=(x,z) if vals.shape==w[0].shape else (x[::2],z[::2])
    sub=vals[:,xx<=48]
    mn,mx=sub.min(),sub.max()
    if i<2:mn,mx=-100,1200
    if i in (2,3):mn,mx=-66,10
    if cmap==div:
        norm=TwoSlopeNorm(0,min(mn,-.01),max(mx,.01))
        ticks=[-65,-32,0,10] if i<4 else [-8,0,5,9]
    else:norm=Normalize(mn,mx);ticks=[-100,300,700,1100] if i<2 else [0,10,20,29]
    g=ax.pcolormesh(xx,zz,vals,cmap=cmap,norm=norm,shading='gouraud',rasterized=True)
    for xx in (18,36):ax.axvline(xx,c=grey,ls=(0,(3,3)),lw=.6)
    ax.set(xlim=(0,48),ylim=(20,0),yticks=[0,10,20],xticks=[0,12,18,30,36,48])
    if i>=4:ax.set_xlabel('距路中（m）',labelpad=1)
    if i%2==0:ax.set_ylabel('深度（m）',labelpad=1)
    ax.set_title('（'+str(i+1)+'）'+title,pad=3)
    cb=fig.colorbar(g,ax=ax,pad=.02,aspect=14,ticks=ticks)
    cb.ax.tick_params(labelsize=7.3)
    print(title,mn,mx,sub.min(),sub.max())
save(fig,'vac_maps')
r=read('vac_time');q=read('vac_handtime')
fig,axes=plt.subplots(2,1,figsize=(6.87,3.45),layout='constrained',sharex=True)
for ax in axes:
    ax.set_xlim(0,730)
    ax.axvspan(234,445,color=green,alpha=.08)
    ax.axvspan(445,481,color=warm,alpha=.09)
    ax.set_xticks([0,70,160,234,340,445,481,585,654,730])
    ax.grid(axis='y',color=grey,alpha=.19,lw=.5)
axes[0].plot(r['day'][:731],r['q0_kPa'][:731],color=navy,label='路中自重及铺面')
axes[0].plot(r['day'][:731],r['vacuum_kPa'][:731],color=warm,label='排水板等效吸力')
axes[0].text(338,75,'满载保持 211 天',c='black',ha='center')
axes[0].set(ylabel='压力（kPa）',ylim=(-3,92))
axes[0].legend(loc='upper left',fontsize=8.0,ncol=1)
axes[1].plot(r['day'][:731],r['s0_mm'][:731],color=navy,label='二维路中')
axes[1].plot(q['day'][:730],q['s0'][:730],color=warm,ls='--',label='分层路中')
axes[1].plot(r['day'][:731],r['s18_mm'][:731],color=green,ls=':',label='二维路肩')
axes[1].set(xlabel='开工后天数',ylabel='累计沉降（mm）',ylim=(-30,1250))
axes[1].legend(loc='lower right',ncol=3,fontsize=8)
save(fig,'vac_time')
fig,axs=plt.subplots(1,3,figsize=(6.9,2.25),layout='constrained')
for ax,data,time,col,title in zip(axs,[r,read('../choices/fe_mix_final'),read('../kratos/pile_daily')],['month']*3,['s0_mm','s0_mm','center_mm'],['方案一　地基表面','方案二　地基表面','方案三　承载板']):
    ax.plot(data[time],data[col],c=green)
    ax.set_title(title)
    ax.set(xlim=(0,25),xlabel='开工后月数',xticks=range(0,25,6))
    ax.grid(color=grey,alpha=.20,lw=.55)
    ax.axvline(24,color=warm,ls='--',lw=.65)
axs[0].set_ylabel('路中累计沉降（mm）')
save(fig,'equal_time')
