"""Synthetic feature-level physiological digital-twin experiment; not clinical software."""
from pathlib import Path
import numpy as np
from scipy.stats import norm, chi2, t as student
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import pandas as pd
import json
P=Path(__file__).resolve().parent; F=P/'figures'; F.mkdir(exist_ok=True)
DT=1.; T=180; BASE=np.array([75.,70.,1.,92.5,97.]); SCALE=np.array([15.,15.,.25,15.,2.])
NAMES=['HR','SV','SVR','MAP','SpO2']; UNITS=['bpm','mL','mmHg s/mL','mmHg','percentage points']
G=['ECG','PPG','BP','SpO2']; CH=[[0],[1,2],[3,4],[5]]
COST=np.array([.08,.22,.65,.30]) # hypothetical mJ per sensed/transmitted group attempt
R0=np.array([.10,.16,.20,.18,.20,.22])**2
Q=np.array([.085,.065,.046,.075,.045])**2
A=np.array([.982,.988,.991,1.,.990])
# Feature offsets / scales: HR, PPG HR, optical pulse proxy, MAP, pressure-pulse amplitude, SpO2.
def obs(x,c=1.5,ppg=1.):
    z=x*SCALE+BASE
    h,s,r,mp,o=np.moveaxis(z,-1,0); pulse=s/c
    return np.stack([(h-75)/15,(h-75)/15,(pulse*np.sqrt(np.maximum(r,.2))*ppg-70/1.5)/10,(mp-92.5)/15,(pulse-70/1.5)/10,(o-97)/2],axis=-1)
def jac(x):
    n=len(x); H=np.zeros((n,6,5))
    H[:,0,0]=H[:,1,0]=H[:,3,3]=H[:,5,4]=1
    phys=x*SCALE+BASE; r=np.maximum(phys[:,2],.2); H[:,2,1]=np.sqrt(r); H[:,2,2]=phys[:,1]*.25/(30*np.sqrt(r)); H[:,4,1]=1
    return H
def step(x,c=1.5,drive=0.):
    z=x*A; h,s,r,mp,o=np.moveaxis(x*SCALE+BASE,-1,0)
    a=np.exp(-DT/(np.maximum(r,.25)*c)); target=5+r*h*s/60
    z[:,3]=(a*mp+(1-a)*target-BASE[3])/15
    return z
def fjac(x):
    n=len(x); J=np.broadcast_to(np.diag(A),(n,5,5)).copy()
    h,s,r,mp,o=np.moveaxis(x*SCALE+BASE,-1,0); r=np.maximum(r,.25); a=np.exp(-DT/(1.5*r)); target=5+r*h*s/60
    J[:,3,0]=(1-a)*r*s/60
    J[:,3,1]=(1-a)*r*h/60
    J[:,3,2]=.25/15*((1-a)*h*s/60+a*(mp-target)*DT/(1.5*r*r))
    J[:,3,3]=a;return J
def simulate(n,seed,noise=1.,loss=.12,fault='multiple',common=True):
    rng=np.random.default_rng(seed); X=np.zeros((n,T,5)); X[:,0]=rng.normal(0,[.5,.45,.4,.35,.35],(n,5))
    c=rng.uniform(1.25,1.8,n); g=rng.uniform(.90,1.10,n)
    for k in range(1,T):
        x=step(X[:,k-1],c)
        # unmodelled transient HR / vascular / oxygen shifts, with patient-specific amplitudes
        x[:,0]+=.14*np.exp(-((k-46)/13)**2)-.085*np.exp(-((k-140)/15)**2)
        x[:,1]+=.07*np.sin(2*np.pi*k/62);x[:,2]+=.06*np.exp(-((k-90)/18)**2)
        x[:,4]-=.08*np.exp(-((k-104)/15)**2)
        x+=rng.normal(0,np.sqrt(Q)*1.05,(n,5)); X[:,k]=np.clip(x,[-2.2,-2.3,-2.2,-3,-4],[3.5,3,3,4,1.4])
    Y=np.stack([obs(X[:,k],c,g) for k in range(T)],1)
    Y+=rng.normal(size=Y.shape)*np.sqrt(R0)*noise
    # persistent, weak drift on optical proxy for model mismatch
    Y[:,:,2]+=rng.normal(0,.13,(n,1))*np.linspace(0,1,T)
    available=rng.random((n,T,4))>=loss
    if common:
        # Markov common outage; expected burst 5 s; independent loss above is additional
        bad=np.zeros(n,dtype=bool)
        for k in range(T):
            p=rng.random(n);bad=np.where(bad,p<.80,p<.025);available[:,k,:]&=~bad[:,None]
    failed=np.zeros((n,T,4),bool)
    if fault in ['single','multiple']:
        failed[:,60:120,2]=True
        Y[:,60:120,3]+=2.8;Y[:,60:120,4]+=1.8
    if fault=='multiple':
        failed[:,80:135,1]=True;available[:,80:135,1]=False
        failed[:,95:135,0]=True;Y[:,95:135,0]-=2.2
    return X,Y,available,failed,c,g
def filter_batch(Y,avail,method='Proposed',maxgroups=3,threshold=.20):
    n,T,_=Y.shape;x=np.zeros((n,5));Pmat=np.broadcast_to(np.eye(5)*.65,(n,5,5)).copy()
    est=np.empty((n,T,5));sd=np.empty_like(est);active=np.zeros((n,T,4),bool);rej=np.zeros_like(active);used=np.zeros_like(active)
    qual=np.ones((n,4)); strikes=np.zeros((n,4),int); quarantine=np.zeros((n,4),bool); age=np.zeros((n,4));factor=np.ones(n)
    robust=method in ['Proposed','Robust full','No adaptation','No scheduling']; adaptive=method in ['Proposed','No gating','No adaptation']; qadapt=method in ['Proposed','Robust full','No gating','No scheduling']
    for k in range(T):
        J=fjac(x); x=step(x);Pmat=J@Pmat@J.transpose(0,2,1)+np.eye(5)[None]*Q[None,None,:]*(factor[:,None,None] if qadapt else 1.)
        H=jac(x)
        if adaptive:
            # independent group expected covariance-reduction proxy (not exact joint D-optimality);
            # reserve rotating probe and greedily rank by benefit / sqrt(cost).
            score=[]
            for g,inds in enumerate(CH):
                h=H[:,inds,:]; ph=Pmat@h.transpose(0,2,1); var=np.einsum('nki,nik->nk',h,ph)+R0[inds]
                value=(np.sum(ph**2,axis=1)/var).sum(axis=1)
                score.append(value*(.15+.85*qual[:,g])/np.sqrt(COST[g]) + .018*np.minimum(age[:,g],15))
            score=np.stack(score,1);score=np.where(quarantine,score*.08,score)
            probe=(k//2)%4
            if k%2==0:score[:,probe]+=1e3
            rank=np.argsort(-score,axis=1); take=np.zeros((n,4),bool)
            for z in range(maxgroups):
                ii=rank[:,z]; take[np.arange(n),ii]=True if z==0 else ((score[np.arange(n),ii]>threshold) | (np.trace(Pmat,axis1=1,axis2=2)>.8))
        elif method=='Round robin':
            take=np.ones((n,4),bool);take[:,k%4]=False
        else:take=np.ones((n,4),bool)
        active[:,k]=take; age+=1; age[take]=0
        nis_all=np.zeros((n,4));valid_count=np.zeros(n)
        for g,inds in enumerate(CH):
            delivered=take[:,g]&avail[:,k,g]
            # prior group NIS proxy, each component standardized with marginal predictive variance
            yhat=obs(x);H=jac(x);h=H[:,inds,:]; ph=Pmat@h.transpose(0,2,1)
            innov=Y[:,k,inds]-yhat[:,inds]; S=h@ph+np.diag(R0[inds])[None]
            nis=np.einsum('ni,ni->n',innov,np.linalg.solve(S,innov[:,:,None])[:,:,0]);nis_all[:,g]=np.where(delivered,nis/len(inds),0)
            bad=nis>chi2.ppf(.995,len(inds))
            if robust:
                strikes[:,g]=np.where(delivered,np.where(bad,np.minimum(strikes[:,g]+1,4),np.maximum(strikes[:,g]-1,0)),strikes[:,g])
                quarantine[:,g]=np.where(strikes[:,g]>=2,True,np.where(strikes[:,g]==0,False,quarantine[:,g]))
                accept=delivered&~bad&~quarantine[:,g]
            else:accept=delivered
            rej[:,k,g]=delivered&~accept;used[:,k,g]=accept
            qual[:,g]=np.where(take[:,g],.90*qual[:,g]+.10*(accept.astype(float)),qual[:,g])
            valid_count+=accept
            # sequential EKF update using scalar features, Joseph covariance algebra
            for j in inds:
                h=jac(x)[:,j,:];ph=np.einsum('nij,nj->ni',Pmat,h);var=np.einsum('ni,ni->n',h,ph)+R0[j]
                gain=ph/var[:,None]*accept[:,None];innovation=Y[:,k,j]-obs(x)[:,j]
                x=x+gain*innovation[:,None];Pmat=Pmat-gain[:,:,None]*ph[:,None,:]-ph[:,:,None]*gain[:,None,:]+var[:,None,None]*gain[:,:,None]*gain[:,None,:]
            x=np.clip(x,[-2.4,-2.5,-2.4,-4,-5],[4,4,4,5,1.5])
        if qadapt:
            # adapt process spread to missingness and accepted innovation magnitude, capped
            nisa=(nis_all*used[:,k]).sum(1)/np.maximum(valid_count,1)
            desired=np.clip(1+.45*(4-valid_count)+.12*np.maximum(nisa-1,0),1,3.5)
            factor=.85*factor+.15*desired
        Pmat=(Pmat+Pmat.transpose(0,2,1))/2
        est[:,k]=x;sd[:,k]=np.sqrt(np.maximum(np.diagonal(Pmat,axis1=1,axis2=2),1e-12))
    return est,sd,active,rej,used
def measures(X,result):
    est,sd,active,rej,used=result;err=est-X
    return {'nrmse':np.sqrt(np.mean(err[:,15:]**2,axis=(1,2))), 'rmse':np.sqrt(np.mean((err[:,15:]*SCALE)**2,axis=1)), 'energy':(active*COST).sum((1,2)), 'coverage':(np.abs(err[:,15:])<=1.96*sd[:,15:]).mean((1,2))}
def ci(a):
    a=np.asarray(a);m=a.mean(0);d=student.ppf(.975,len(a)-1)*a.std(0,ddof=1)/np.sqrt(len(a));return m,m-d,m+d
def save(fig,i):
    fig.tight_layout(pad=1.25);fig.savefig(F/f'fig{i:02}.png',dpi=600,bbox_inches='tight');fig.savefig(F/f'fig{i:02}.pdf',bbox_inches='tight');plt.close(fig)
plt.rcParams.update({'font.family':'serif','font.serif':['Tinos','Liberation Serif','DejaVu Serif'],'font.size':11,'axes.labelweight':'bold','axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':9})
COL=['#0072B2','#D55E00','#009E73','#7B3294','#666666']
def panel(i,xx,series,xlab,ylab,labels=None):
    fig,ax=plt.subplots(figsize=(6.4,3.25))
    for j,y in enumerate(series):ax.plot(xx,y,'o-',ms=4,lw=1.7,color=COL[j%len(COL)],label=labels[j] if labels else None)
    ax.set(xlabel=xlab,ylabel=ylab);ax.grid(alpha=.18)
    if labels:ax.legend(frameon=False,ncol=2)
    save(fig,i)
def main():
    # strict split by virtual cohort; fixed design and calibration quantiles before test
    cal=simulate(48,1001); cresult=filter_batch(cal[1],cal[2]); ratios=np.abs(cresult[0][:,15:]-cal[0][:,15:])/cresult[1][:,15:]
    levels=np.array([.5,.6,.7,.8,.9,.95,.99]); quants=np.quantile(ratios,levels,axis=(0,1))
    test=simulate(120,2001); X,Y,avail,failed,c,g=test
    methods=['EKF full','Round robin','Robust full','Proposed']; res={m:filter_batch(Y,avail,m) for m in methods}; met={m:measures(X,r) for m,r in res.items()}; print('benchmark',[(m,float(v['nrmse'].mean()),float(v['energy'].mean())) for m,v in met.items()],flush=True)
    E=res['Proposed'][0]-X;SD=res['Proposed'][1]; raw=[]; calibrated=[]
    for level,qv in zip(levels,quants):
        raw.append((np.abs(E[:,15:])<=norm.ppf((1+level)/2)*SD[:,15:]).mean());calibrated.append((np.abs(E[:,15:])<=qv*SD[:,15:]).mean())
    rows=[]
    for m,v in met.items():
        for j in range(len(X)): rows.append(dict(method=m,trial=j,nrmse=v['nrmse'][j],energy_mJ=v['energy'][j],coverage=v['coverage'][j],**{f'RMSE_{a}':v['rmse'][j,i] for i,a in enumerate(NAMES)}))
    pd.DataFrame(rows).to_csv(P/'benchmark_trials.csv',index=False)
    # Figure 1 reproduce requested workflow, own vector schematic
    fig,ax=plt.subplots(figsize=(6.5,6.0));ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis('off')
    labs=[('Virtual physiological patient','Hemodynamic state and oxygenation surrogate'),('Virtual biomedical sensors','ECG, PPG, BP and SpO₂ features'),('Sensor and communication impairments','Noise, drift, faults and burst loss'),('Uncertainty-aware digital twin','Prediction, innovation checks and covariance'),('Self-healing adaptive controller','Sensor selection, quarantine and probes'),('Monitoring estimates and uncertainty','Accuracy, reliability and energy')]
    for i,(a,b) in enumerate(labs):
        y=9.15-i*1.58;ax.add_patch(FancyBboxPatch((.45,y-.51),7.8,1.02,boxstyle='round,pad=.08',fc='#F6F8FA',ec='#334155',lw=1.3));ax.text(4.35,y+.18,a,ha='center',va='center',weight='bold');ax.text(4.35,y-.20,b,ha='center',va='center',fontsize=10)
        if i<5:ax.annotate('',(4.35,y-1.03),(4.35,y-.56),arrowprops={'arrowstyle':'->','lw':1.3})
    ax.plot([8.3,9.3,9.3],[2.83,2.83,7.57],color='#007C83',lw=1.5);ax.annotate('',(8.27,7.57),(9.3,7.57),arrowprops={'arrowstyle':'->','color':'#007C83','lw':1.5});ax.text(9.55,5.2,'Adaptive activation',rotation=90,va='center',color='#007C83');save(fig,1)
    # Fig 2 Windkessel circuit
    fig,ax=plt.subplots(figsize=(6.5,3));ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off');ax.add_patch(Circle((1.4,2.5),.55,fill=False,lw=1.6));ax.annotate('',(1.4,2.86),(1.4,2.16),arrowprops={'arrowstyle':'->'});ax.text(.6,2.5,'Qin',ha='right');ax.plot([1.4,1.4,8.5],[3.05,4,4],color='black');ax.plot([1.4,1.4,8.5],[1.95,1,1],color='black');ax.plot([4.7,4.7],[4,2.75],color='black');ax.plot([4.15,5.25],[2.75,2.75],color='black',lw=2);ax.plot([4.15,5.25],[2.35,2.35],color='black',lw=2);ax.plot([4.7,4.7],[2.35,1],color='black');ax.text(5.45,2.55,'C',va='center',weight='bold');ax.plot([8.5,8.5],[4,3.5],color='black');ys=np.linspace(3.5,1.5,9);xs=np.array([8.5,8.2,8.8,8.2,8.8,8.2,8.8,8.2,8.5]);ax.plot(xs,ys,color='black');ax.plot([8.5,8.5],[1.5,1],color='black');ax.text(9,2.5,'R',weight='bold');ax.text(4.8,4.35,'Mean arterial pressure P',ha='center');ax.text(4.8,.55,'Venous pressure Pv',ha='center');save(fig,2)
    # Figure 3 virtual signals: display ECG/PPG illustrative wave shape and state trajectories separate
    fig,axs=plt.subplots(2,2,figsize=(6.5,4.5)); tt=np.linspace(0,5,1001); hr=(X[0,20,0]*15+75);phase=(tt*hr/60)%1
    ecg=.12*np.exp(-((phase-.17)/.045)**2)-.14*np.exp(-((phase-.36)/.025)**2)+np.exp(-((phase-.40)/.022)**2)-.22*np.exp(-((phase-.44)/.025)**2)+.24*np.exp(-((phase-.68)/.10)**2)
    pp=(phase**2)*np.exp(-9*phase);pp/=pp.max(); pp*=1+.08*np.sin(2*np.pi*.23*tt)
    axs[0,0].plot(tt,ecg);axs[0,0].set(title='(a) Illustrative ECG',ylabel='Normalized amplitude',xlabel='Time (s)');axs[0,1].plot(tt,pp,color=COL[1]);axs[0,1].set(title='(b) Illustrative PPG',xlabel='Time (s)')
    phys=X[0]*SCALE+BASE;axs[1,0].plot(phys[:,3]);axs[1,0].set(title='(c) Mean BP',xlabel='Time (s)',ylabel='mmHg');axs[1,1].plot(phys[:,4]);axs[1,1].set(title='(d) Oxygen saturation',xlabel='Time (s)',ylabel='%');save(fig,3)
    # 4 local physiological sensitivity, exact equilibrium MAP/PP
    mul=np.linspace(.7,1.3,13);fig,axs=plt.subplots(1,2,figsize=(6.5,3.2))
    axs[0].plot(mul,5+87.5*mul,'o-',label='HR, SV or R (coincident)',color=COL[0]);axs[0].plot(mul,np.full_like(mul,92.5),'--',label='C only',color=COL[1]);axs[0].set(xlabel='Parameter multiplier',ylabel='Steady MAP (mmHg)',title='(a) Equilibrium')
    axs[1].plot(mul,70/1.5*mul,'o-',label='SV',color=COL[0]);axs[1].plot(mul,70/1.5/mul,'s-',label='C',color=COL[1]);axs[1].plot(mul,np.full_like(mul,70/1.5),'--',label='HR or R',color=COL[2]);axs[1].set(xlabel='Parameter multiplier',ylabel='Pulse pressure proxy (mmHg)',title='(b) Pulse amplitude')
    for ax in axs: ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.18)
    save(fig,4)
    # 5 estimate and intervals first cohort
    fig,axs=plt.subplots(2,1,figsize=(6.5,5),sharex=True)
    for ax,j in zip(axs,[0,3]):
        truth=X[0,:,j]*SCALE[j]+BASE[j];e=res['Proposed'][0][0,:,j]*SCALE[j]+BASE[j]; w=quants[5,j]*SD[0,:,j]*SCALE[j]
        ax.plot(truth,color='black',lw=1.3,label='Synthetic truth');ax.plot(e,color=COL[0],label='Twin estimate');ax.fill_between(np.arange(T),e-w,e+w,color=COL[0],alpha=.18,label='Calibrated 95% interval');ax.axvspan(60,120,color=COL[1],alpha=.09);ax.set_ylabel(f'{NAMES[j]} ({UNITS[j]})');ax.grid(alpha=.15)
    axs[0].legend(ncol=3,frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01));axs[1].set_xlabel('Time (s)');save(fig,5)
    # sweeps with same seeds within and across alternatives
    sweep=[]
    for typ,vals in [('noise',[.5,1,1.5,2,3]),('fault',['none','single','multiple']),('loss',[0,.1,.2,.3,.5,.7])]:
        for val in vals:
            par={typ:val};a=simulate(36,3001,**par)
            for m in ['EKF full','Robust full','Proposed']:
                v=measures(a[0],filter_batch(a[1],a[2],m));sweep.append(dict(test=typ,level=str(val),method=m,nrmse=float(v['nrmse'].mean()),energy=float(v['energy'].mean())))
        print('finished',typ,flush=True)
    S=pd.DataFrame(sweep);S.to_csv(P/'sensitivity.csv',index=False)
    for num,typ,vals,xlab in [(6,'noise',[.5,1,1.5,2,3],'Measurement noise SD multiplier'),(7,'fault',['none','single','multiple'],'Fault scenario'),(8,'loss',[0,.1,.2,.3,.5,.7],'Independent packet loss probability')]:
        labels=['EKF full','Robust full','Proposed'];panel(num,vals,[S[(S.test==typ)&(S.method==m)].nrmse for m in labels],xlab,'Normalized RMSE',labels)
    # figure 9 activation and failed periods, sample
    fig,axs=plt.subplots(2,1,figsize=(6.5,3.9),sharex=True);axs[0].imshow(res['Proposed'][2][0].T,aspect='auto',interpolation='nearest',cmap='Blues',vmin=0,vmax=1);axs[1].imshow(failed[0].T,aspect='auto',interpolation='nearest',cmap='Oranges',vmin=0,vmax=1)
    for a,l in zip(axs,['(a) Activation attempts','(b) Injected faults (evaluation only)']):a.set(yticks=range(4),yticklabels=G,title=l)
    axs[1].set_xlabel('Time (s)');save(fig,9)
    # Figure 10 energy vs error, budget variations
    trade=[]
    for cap in [1,2,3,4]:
        for th in [.07,.20,.40]:
            r=filter_batch(Y,avail,'Proposed',cap,th);v=measures(X,r);trade.append(dict(cap=cap,threshold=th,energy=float(v['energy'].mean()),nrmse=float(v['nrmse'].mean())))
    V=pd.DataFrame(trade);V.to_csv(P/'energy_tradeoff.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.5,3.25))
    for cap,z in V.groupby('cap'):ax.scatter(z.energy,z.nrmse,label=f'Cap {cap}',s=45)
    ax.scatter(met['Robust full']['energy'].mean(),met['Robust full']['nrmse'].mean(),color='black',marker='*',s=100,label='Robust full');ax.set(xlabel='Mean energy per 180 s (mJ)',ylabel='Normalized RMSE');ax.legend(frameon=False,ncol=3);ax.grid(alpha=.2);save(fig,10)
    panel(11,levels*100,[levels*100,np.array(raw)*100,np.array(calibrated)*100],'Nominal marginal coverage (%)','Observed pooled coverage (%)',['Ideal','Raw Gaussian','Empirically calibrated'])
    # recovery after BP bias ceases at t=120; require 5 successive MAP error below 0.5 normalized (~7.5mmHg)
    times={}
    for m,r in res.items():
        z=np.abs(r[0][:,:,3]-X[:,:,3])<=.5; rr=np.full(len(X),60)
        for k in range(120,T-4): rr=np.where((rr==60)&z[:,k:k+5].all(1),k-120,rr)
        times[m]=rr
    fig,ax=plt.subplots(figsize=(6.5,3.25))
    for m,rr in times.items():
        xs=np.arange(60);ax.step(xs,[(rr<=k).mean() for k in xs],where='post',label=m)
    ax.set(xlabel='Time since BP restoration (s)',ylabel='Fraction recovered');ax.legend(frameon=False,ncol=2);ax.grid(alpha=.2);save(fig,12)
    # 13 state-specific RMSE compare normalized by known fixed scales
    fig,ax=plt.subplots(figsize=(6.5,3.5));x=np.arange(5)
    for j,m in enumerate(methods):ax.bar(x+(j-1.5)*.19,met[m]['rmse'].mean(0)/SCALE,width=.19,label=m,color=COL[j])
    ax.set(xticks=x,xticklabels=NAMES,ylabel='State RMSE / reference scale');ax.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,1.01));save(fig,13)
    # 14 ablation, same test
    ab={}
    for m in ['Proposed','No gating','No adaptation','No scheduling']:
        v=met[m] if m in met else measures(X,filter_batch(Y,avail,m));ab[m]={'nrmse':float(v['nrmse'].mean()),'energy':float(v['energy'].mean())}
    fig,ax=plt.subplots(figsize=(6.5,3.25));ax.barh(list(ab),[v['nrmse'] for v in ab.values()],color=COL[:4]);ax.invert_yaxis();ax.set_xlabel('Normalized RMSE');save(fig,14)
    # 15 MC confidence intervals across independent virtual subjects, paired point estimates
    fig,axs=plt.subplots(1,2,figsize=(7,3.4))
    out={}
    for j,m in enumerate(methods):
        out[m]={}
        for ax,key,yl in [(axs[0],'nrmse','Normalized RMSE'),(axs[1],'energy','Energy (mJ)')]:
            mean,lo,hi=ci(met[m][key]);out[m][key]=[float(mean),float(lo),float(hi)];ax.errorbar(j,mean,yerr=[[mean-lo],[hi-mean]],fmt='o',capsize=4,color=COL[j]);ax.set(xticks=range(4),xticklabels=['Full EKF','Round robin','Robust full','Proposed'],ylabel=yl);ax.tick_params(axis='x',rotation=30);ax.grid(alpha=.2)
        out[m]['rmse']=met[m]['rmse'].mean(0).tolist();out[m]['recovery_median_capped']=float(np.median(times[m]));out[m]['recovery_fraction']=float((times[m]<60).mean())
    save(fig,15)
    pair=ci(met['EKF full']['nrmse']-met['Proposed']['nrmse'])
    summary={'methods':out,'calibration_levels':levels.tolist(),'raw_coverage':raw,'calibrated_coverage':calibrated,'q95':quants[5].tolist(),'ablation':ab,'paired_EKF_minus_proposed':list(map(float,pair)),'activation_fraction':res['Proposed'][2].mean((0,1)).tolist(),'test_n':len(X),'calibration_n':len(cal[0]),'T':T,'mean_realized_packet_loss':float(1-avail.mean()),'mean_rejection_fraction':float(res['Proposed'][3].mean()),'energy_cost_mJ':COST.tolist()}
    (P/'summary.json').write_text(json.dumps(summary,indent=2));np.savez_compressed(P/'data.npz',truth=X,observations=Y,availability=avail,failures=failed,calibration_truth=cal[0],calibration_y=cal[1],calibration_avail=cal[2],estimate=res['Proposed'][0],std=SD,active=res['Proposed'][2],used=res['Proposed'][4],quantiles=quants)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
