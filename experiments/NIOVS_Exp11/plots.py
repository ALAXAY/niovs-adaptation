"""Optional publication graphs from the calculated tables."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
navy='#172E41'
teal='#00695F'
grey='#445D6D'
tan='#9D461E'
import pandas as pd
out=Path(__file__).resolve().parent/'out'
def tab(f):return pd.read_csv(out/(f+'.csv'))
rates=tab('latency');race=tab('timing_comparison');q=tab('quality');qc=tab('quality_comparison')
def one(frame,**attrs):
    for k,v in attrs.items():frame=frame[frame[k]==v]
    assert len(frame)==1,attrs
    return frame.iloc[0]
def fmt(x,n=3):
    return f'{float(x):.{n}f}'.replace('-','−')
def span(r):
    return fmt(r.lo_pct,1)+' … '+fmt(r.hi_pct,1)
def speed(size,method='NIOVS',area='US',op='NIOVS',seed=2026):
    return one(rates,region=area,sites=size,method=method,operator=op,scope='all',seed=seed)
def rtime(size,area='US',op='NIOVS',seed=2026,metric='total'):
    return one(race,region=area,sites=size,operator=op,seed=seed,metric=metric)
def rm(name='NIOVS',scope='h6',seed=2026):
    return one(q,seed=seed,method=name,scope=scope)
def cq(scope='h6',ref='min_nn',seed=2026):
    return one(qc,seed=seed,ref=ref,scope=scope)
def name(m):
    return {'NIOVS':'NIOVS','Grouped':'NIOVS, grouped'}.get(m,m)
def savefig(fig,f,y):
    fig.savefig(out/(f+'.png'),dpi=320,facecolor='white')
    fig.savefig(out/(f+'.pdf'),facecolor='white')
    plt.close(fig)
def plotstyle(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',which='major',color='#CCDADB',linewidth=.6)
    ax.tick_params(labelsize=8.4,length=0,colors=navy,pad=4)
    for k,sp in ax.spines.items():
        sp.set_color('#9BB0B5');sp.set_linewidth(.6)
        if k in ('top','right'):sp.set_visible(False)
def drawscale(y):
    fig,ax=plt.subplots(figsize=(7.05,2.41))
    fig.subplots_adjust(left=.077,right=.975,top=.93,bottom=.30)
    dims=[25,50,100,200]
    for meth,col,marker,sty in [('NIOVS',teal,'o','-'),('MSAGNN',tan,'s','--'),('GraFITi','#365B95','D','-.')]:
        ys=[speed(u,meth).total_p50_ms for u in dims]
        ax.plot(range(4),ys,label=name(meth),color=col,marker=marker,linewidth=1.8,markersize=4.7,linestyle=sty)
    ax.set_xticks(range(4),list(map(str,dims)))
    ax.set_yscale('log',base=2)
    ticks=[2,4,8,16,32,64,128]
    ax.set_yticks(ticks,[str(x) for x in ticks]);ax.set_ylim(1.6,166)
    ax.set_xlim(-.1,3.1);ax.set_ylabel('Time, ms',fontsize=9,color=navy)
    ax.set_xlabel('Number of stations after the connection',fontsize=8.8,color=navy,labelpad=3)
    plotstyle(ax)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',fontsize=8.7,ncol=3,frameon=False,labelcolor=navy,bbox_to_anchor=(.5,-.024))
    return savefig(fig,'epa_scale',y)
def figureaccuracy(y):
    fig,ax=plt.subplots(figsize=(7.05,2.08))
    fig.subplots_adjust(left=.101,right=.983,top=.935,bottom=.298)
    for i,(meth,col) in enumerate([('NIOVS',teal),('GRIN','#365B95'),('MSAGNN',tan),('partial','#94A6AE')]):
        v=[rm(meth,'clock_'+str(j)).rmse for j in (0,6,12,18)]
        ax.bar(np.arange(4)+(i-1.5)*.189,v,width=.173,color=col,label='Partial mean' if meth=='partial' else name(meth))
    ax.set_xticks(range(4),['00:00','06:00','12:00','18:00'])
    ax.set_ylabel('RMSE, µg/m³',fontsize=8.8,color=navy)
    ax.set_xlabel('Connection hour, UTC',fontsize=8.8,color=navy,labelpad=3)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:fmt(y,1)))
    plotstyle(ax)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',fontsize=8.3,ncol=4,frameon=False,labelcolor=navy,bbox_to_anchor=(.5,-.039))
    return savefig(fig,'uk_clock',y)
if __name__=='__main__':
    drawscale(0)
    figureaccuracy(0)
