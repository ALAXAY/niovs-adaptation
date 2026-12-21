"""Build manuscript figures. Run python plots.py from any folder."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter,MultipleLocator
D=Path(__file__).resolve().parent
DATA=D/'data'
OUT=D/'figures'
OUT.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Times New Roman','DejaVu Serif'],'font.size':11,
    'axes.labelsize':11,'axes.titlesize':11.5,'axes.edgecolor':'0.25','axes.linewidth':.66,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.grid':True,
    'grid.color':'#d8dce0','grid.linewidth':.5,'xtick.labelsize':10,'ytick.labelsize':10,
    'lines.markersize':4.5,'lines.linewidth':1.38,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'legend.fontsize':10.3,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'path',
    'mathtext.fontset':'stix','axes.unicode_minus':True})
units=['beijing_A','hil_A']
labels=['(a)   Beijing / A','(b)   hil / A']
colors=['#141414','#244c68','#7a7568','#565b63']
def start(height=2.86,bt=.255,top=.882):
    fig,axs=plt.subplots(1,2,figsize=(6.65,height))
    fig.subplots_adjust(left=.087,right=.985,bottom=bt,top=top,wspace=.202)
    for i,ax in enumerate(axs):
        ax.set_title(labels[i],pad=5)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.1f}'))
    return fig,axs
def save(fig,idx):
    for suffix in ('png','svg','pdf'):
        fig.savefig(OUT/('fig'+str(idx)+'.'+suffix),dpi=430,facecolor="white",pad_inches=.01)
    plt.close(fig)
fig,axs=start(2.82,.287)
for i,(tag,ax) in enumerate(zip(units,axs)):
    d=pd.read_csv(DATA/('latency_'+tag+'.csv'))
    d=d[(d['rep']==0)&(d['mode']=='packet')]
    for j,(method,label,style) in enumerate(zip(['NIOVS','GraFITi','MSAGNN'],['NIOVS','GraFITi','MSAGNN'],['o-','s--','^-.'])):
        q=[5,10,20,30,40,50,60,70,80,90,95,99]
        y=np.percentile(d[d.method==method].total_ns/1.e6,q)
        ax.plot(q,y,style,color=colors[j],mfc=colors[j] if j==0 else 'white',label=label,ms=4.3)
    ax.set_ylim(0,2.31)
    ax.set_xlim(0,103)
    ax.set_xticks([5,25,50,75,95])
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.set_xlabel('Percentile, %',labelpad=2)
axs[0].set_ylabel('Interval processing time, ms',labelpad=4)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.52,-.02),handlelength=2.6)
save(fig,1)
fig,axs=start(2.63,.205,.88)
df=pd.read_csv(D/'diagnostics/paired_periods.csv')
for i,(tag,ax) in enumerate(zip(units,axs)):
    a=df[df.dataset==tag]
    delta=1000*(np.sqrt(a.mse1.values)-np.sqrt(a.mse0.values))
    xx=1+np.arange(len(delta))
    ax.axhline(0,c='0.25',lw=.86)
    for flag,style in [(True,'o'),(False,'v')]:
        k=(delta>=0)==flag
        ax.vlines(xx[k],0,delta[k],color=colors[1] if flag else '#494949',lw=.57)
        ax.plot(xx[k],delta[k],style,mfc=colors[1] if flag else 'white',mec=colors[1] if flag else '#303030',ms=2.7 if flag else 3.8,mew=.72)
    ax.set_ylim(-3.,7.7)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:str(int(x)).replace('-','−')))
    ax.set_xlim(0,len(delta)+2)
    ax.set_xticks([1,15,30,45,60] if i==0 else [1,30,60,90,120,148])
    ax.set_xlabel('Period number',labelpad=1.5)
axs[0].set_ylabel('RMSE change, $10^{-3}$',labelpad=5)
save(fig,2)
d=pd.read_csv(DATA/'rmse.csv')
fig,axs=start(3.36,.302,.888)
for i,(tag,ax) in enumerate(zip(units,axs)):
    ordered=[s+'_h'+str(j) for s in ('outage','restore') for j in [6,12,18,24]]
    df=d[d.unit==tag]
    x=np.arange(6,49,6)
    ax.axvspan(0,24,color='#f0f1f2',zorder=-3)
    ax.axvline(24,color='0.32',lw=.86,linestyle=':')
    ax.set_xlim(3.9,50)
    ax.set_ylim(0,.93)
    for j,(m,label,style) in enumerate(zip(['NIOVS','GRIN',['GraFITi','MSAGNN'][i],'NIOVS'],
            ['NIOVS','GRIN',['GraFITi','MSAGNN'][i],'NIOVS, no outage'],['o-','s--','^-.','x:'])):
        f=df[df.method==m].set_index('phase').loc[ordered]
        y=f.base.values if j==3 else f.affected.values
        ax.plot(x,y,style,color=colors[j],mfc=colors[j] if j==0 else 'white',label=label,ms=5 if j in (0,3) else 4.5,lw=1.5 if j==0 else 1.22)
    ax.set_xticks(x)
    ax.set_xlabel('Time since the start of the outage, h',labelpad=2)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.272),handlelength=2.05,columnspacing=.85,handletextpad=.42,borderaxespad=0.,labelspacing=.28,fontsize=9.7)
axs[0].set_ylabel('Station RMSE',labelpad=5)
save(fig,3)

