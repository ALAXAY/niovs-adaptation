"""Build the three article figures from the archived data."""
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle,Polygon,FancyBboxPatch
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
out=root/'supp'/'figures';out.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.4})
def save(fig,i):
    for ext in ['pdf','svg','png']:fig.savefig(out/f'fig{i}.{ext}',dpi=420,facecolor='white')
    plt.close(fig)
def draw():
    f=plt.figure(figsize=(6.6,5.22))
    ax=f.add_axes([0,0,1,1]);ax.set_xlim(0,660);ax.set_ylim(522,0);ax.axis('off')
    def lb(x,y,s,sz=10,bd=False):
        ax.text(x,y,s,va='center',ha='center',linespacing=1.04,fontsize=sz,fontweight='bold' if bd else 'normal')
    def box(x,y,w,h,s,sz=10,round=False,grey=False):
        xy=(x-w/2,y-h/2)
        p=FancyBboxPatch(xy,w,h,boxstyle='round,pad=0,rounding_size=12',lw=.84) if round else Rectangle(xy,w,h,lw=.84)
        p.set_edgecolor('#222');p.set_facecolor('#eceff1' if grey else 'white');ax.add_patch(p);lb(x,y,s,sz)
    def line(*pts):
        if len(pts)>2:ax.plot([p[0] for p in pts[:-1]],[p[1] for p in pts[:-1]],color='#222',lw=.83)
        ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',lw=.83,color='#222',mutation_scale=9,shrinkA=0,shrinkB=.2))
    box(330,18,376,30,'Start of the interval. Check of the station set',10.6,True,True)
    ax.plot([113,547],[48,48],lw=.83,c='#222');ax.plot([330,330],[33,48],lw=.83,c='#222')
    for x,t in [(113,'Station exclusion'),(330,'Set unchanged'),(547,'Station connection')]:
        line((x,48),(x,64));box(x,77,202,26,t,10.2,grey=True);line((x,90),(x,104))
    box(113,132,202,56,'Selection of buffers of\nactive stations and of the\nlink submatrix')
    box(330,132,202,56,'Graph kept unchanged,\nalso during a\ncommunication outage')
    box(547,132,202,56,'Empty buffer.\nKnown links or\ntheir computation by (14)')
    ax.plot([113,113,547,547],[160,174,174,160],lw=.83,c='#222')
    line((330,160),(330,191))
    box(330,209,487,36,'Reception of messages up to time $t$. Memory update (5)-(7)',10.3)
    line((330,227),(330,241))
    box(330,259,487,36,'Grouping by reference time (25). Time alignment (26)',10.3)
    line((330,277),(330,291))
    box(330,309,487,36,'Estimates by (2), (9)-(12). Weight sum (15) for nodes without reference and packets',10.3)
    line((330,327),(330,343))
    ax.add_patch(Polygon([(330,343),(476,378),(330,413),(184,378)],facecolor='white',edgecolor='#222',lw=.85))
    lb(330,377,'For station $i$:\n$s_i^*=-1$,  $k_i=0$,  $A_i^*>\\varepsilon$ ?',10.3)
    line((184,378),(153,378),(153,428));line((476,378),(507,378),(507,428))
    lb(130,391,'No',10.7,True);lb(534,391,'Yes',10.7,True)
    box(153,446,267,36,'Initial estimate (2) kept',10.2)
    box(507,446,267,36,'Weighted estimate of neighbours by (16)',10.2)
    ax.plot([153,153,507,507],[464,477,477,464],lw=.83,c='#222')
    line((330,477),(330,489));box(330,503,466,28,'Output of estimates of all stations. Measurement memory kept',10.3,True,True)
    save(f,1)
def style(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',lw=.55,color='#c3c8ce')
    ax.tick_params(labelsize=10, length=2,pad=3)
    ax.spines[['top','right']].set_visible(False)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x,p:'%g'%x))
def outage():
    df=pd.read_csv(root/'source/outages.csv')
    fig,axes=plt.subplots(1,2,figsize=(6.7,2.52),sharey=True)
    fig.subplots_adjust(left=.092,right=.985,bottom=.33,top=.86,wspace=.14)
    for ax,t,tag in zip(axes,('Beijing/A (a)','hil/A (b)'),('beijing_A','hil_A')):
        style(ax)
        d=df[df.tag==tag].sort_values('h')
        ax.set_xlim(5,49);ax.set_xticks(range(6,49,6));ax.set_ylim(0,1.1)
        ax.set_yticks(np.arange(0,1.01,.25));ax.set_title(t,fontsize=11,pad=3)
        ax.axvline(24,lw=.78,ls=':',color='#696969')
        for m,s,ls,col,k in [('s','Initial NIOVS','--','#585858','rmse_ref'),('o','NIOVS with fallback estimation','-','#111','rmse_reserve')]:
            ax.plot(d.h,d[k],marker=m,color=col,linestyle=ls,ms=4.1,label=s,mfc='white' if m=='s' else col)
    axes[0].set_ylabel('RMSE',fontsize=11)
    fig.text(.54,.149,'Outage duration, h',ha='center',fontsize=10.6)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.015),frameon=False,ncol=2,fontsize=10.2)
    save(fig,2)
def uk():
    df=pd.read_csv(root/'source/quality.csv')
    fig,ax=plt.subplots(figsize=(6.7,2.6));fig.subplots_adjust(left=.095,right=.992,bottom=.32,top=.945)
    style(ax)
    for idx,(m,lab,col,pat) in enumerate([('NIOVS','NIOVS','#333333',''),('GRIN','GRIN','white','////'),('MSAGNN','MSAGNN','#b9c0c5',''),('partial','Partial mean','white','...')]):
        vals=[df.loc[(df.seed==2026)&(df.method==m)&(df.scope=='clock_'+str(j)),'rmse'].item() for j in (0,6,12,18)]
        ax.bar(np.arange(4)+(idx-1.5)*.192,vals,width=.17,label=lab,color=col,edgecolor='black',linewidth=.6,hatch=pat)
    ax.set_xticks(range(4),['00:00','06:00','12:00','18:00']);ax.set_ylabel('RMSE, µg/m³',fontsize=11)
    ax.set_ylim(0,2.5);ax.set_yticks(np.arange(0,2.51,.5));ax.set_xlabel('Station connection time, UTC',fontsize=10.8,labelpad=3)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.017),ncol=4,frameon=False,fontsize=10.1,columnspacing=1.5,handletextpad=.55)
    save(fig,3)
if __name__=='__main__':draw();outage();uk()

