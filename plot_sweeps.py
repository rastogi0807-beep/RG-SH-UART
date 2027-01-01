"""Publication-ready OriginPro-style plots of computed subject-level summaries."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
P=Path(__file__).resolve().parent
S=pd.read_csv(P/'results/scenario_summary.csv',dtype={'level':str})
F=P/'figures';F.mkdir(exist_ok=True)
font='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':11,'axes.labelsize':12,'axes.titlesize':12,'axes.linewidth':1.4,
 'axes.spines.top':True,'axes.spines.right':True,'axes.edgecolor':'black','axes.facecolor':'white','figure.facecolor':'white',
 'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
 'xtick.major.size':4,'ytick.major.size':4,'xtick.major.width':1.2,'ytick.major.width':1.2,
 'xtick.major.pad':4,'ytick.major.pad':4,'xtick.labelsize':10.8,'ytick.labelsize':10.8,
 'legend.fontsize':10.5,'legend.frameon':False,'legend.handlelength':2.6,'pdf.fonttype':42,'savefig.facecolor':'white'})
colors={'Full EKF':'#0066CC','Robust full':'#EF8700','Default SH-UADT':'#008F47','Adaptive SH-UADT':'#843AC2','RG-SH-UADT':'#D50029'}
markers={'Full EKF':'s','Robust full':'^','Default SH-UADT':'D','Adaptive SH-UADT':'v','RG-SH-UADT':'o'}
styles={'Full EKF':'--','Robust full':'-.','Default SH-UADT':':','Adaptive SH-UADT':(0,(4,1.5,1,1.5)),'RG-SH-UADT':'-'}
methods=list(colors)
def one(arm,stem):
 d=S[S.arm==arm]
 fig,axs=plt.subplots(2,3,figsize=(10,5.8),layout='constrained')
 for j,(test,title,xlab,levels) in enumerate([('noise','Noise','Noise SD multiplier',[.5,1,1.5,2,3]),
                ('fault','Sensor faults','Injected faults',['none','single','multiple']),
                ('loss','Packet loss','Independent packet loss',[0,.1,.2,.3,.5,.7])]):
  b=d[d.test==test].copy()
  b['key']=[str(float(x)) if test!='fault' else x for x in b.level];keys=[str(float(x)) if test!='fault' else x for x in levels]
  for i,(metric,yl) in enumerate([('direct_nrmse','Direct-channel NRMSE'),('energy_mJ','Energy (mJ)')]):
   ax=axs[i,j];ax.grid(False);ax.set_title('('+('abcdef'[i*3+j])+')',loc='left',pad=6)
   if i==0:ax.set_title(title,pad=6)
   if j==0:ax.set_ylabel(yl)
   if i==1:ax.set_xlabel(xlab)
   for m in methods:
    q=b[b.method==m].set_index('key').loc[keys]
    y=q[metric].to_numpy();lo=q[metric+'_lower'].to_numpy();hi=q[metric+'_upper'].to_numpy()
    yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)]
    if test=='fault':
     pos=np.arange(3)+(methods.index(m)-2)*.157
     ax.bar(pos,y,width=.153,color=colors[m],edgecolor='black',linewidth=.55,label=m,
      yerr=yerr if i==0 else None,error_kw={'elinewidth':.75,'capsize':2,'capthick':.75,'ecolor':'#111111'},zorder=2)
    else:
     # Coincident energy lines are deliberately shown using only one of each exact pair.
     # See caption/README; both original series remain in the data and in the fault bars.
     if i==1 and m in ('Robust full','Adaptive SH-UADT'):continue
     rgb=colors[m]
     ax.errorbar(np.asarray(levels,float),y,yerr=yerr if i==0 else None,
       color=rgb,label=m,linestyle=styles[m],marker=markers[m],
       mfc=rgb if m=='RG-SH-UADT' else 'white',mec=rgb,ms=4.8,mew=1.1,
       lw=2.0 if m=='RG-SH-UADT' else 1.65,elinewidth=.75,capsize=2,capthick=.75,zorder=3 if m=='RG-SH-UADT' else 2)
   if i==0 and test=='fault': ax.set_ylim(bottom=0)
   if i==1: ax.set_ylim(0,245)
   if test=='fault':ax.set_xticks(range(3),['None','BP','Multiple']);ax.set_xlim(-.52,2.52)
   else:
    ax.set_xticks(levels,[f'{x:g}' for x in levels]);ax.set_xlim(min(levels)-(.12 if test=='noise' else .026),max(levels)+(.12 if test=='noise' else .026))
   ax.tick_params(top=True,right=True,direction='in')
   if i==0:ax.tick_params(labelbottom=True)
 h,l=axs[0,0].get_legend_handles_labels()
 fig.legend(h,l,loc='outside upper center',ncol=3,columnspacing=1.8,handletextpad=.6)
 for ext in ['png','pdf']:
  fig.savefig(F/(stem+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.10)
 plt.close(fig)
one('Fresh cohort','Figure_07_RG_SH_UADT_Fresh')
one('Original repeat','Figure_07_RG_SH_UADT_Original_Repeat')
print('600 dpi export complete; font:',font)
