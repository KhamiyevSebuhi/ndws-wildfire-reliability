"""Validation and internal development graphics, figures use raw run CSVs."""
from .common import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.prop_cycle':mpl.cycler(color=['#136989','#C34D25','#128467','#794D9C','#93520A','#114277','#903765','#7c8318','#333333'])})
def fig(n=1,m=1,w=7.1,h=3):
    return plt.subplots(n,m,figsize=(w,h),layout='constrained')
def publish(name):
    plt.savefig(F/(name+'.pdf'),bbox_inches='tight')
    plt.savefig(F/(name+'.png'),dpi=215,bbox_inches='tight')
    plt.close()
def label(ax):
    ax.legend(frameon=False,fontsize=8)
def arch():
    _,a=fig(h=4.3)
    a.set(xlim=(0,10),ylim=(0,6))
    a.axis('off')
    for j,(title,labels) in enumerate([
       ('A   Early resolution',['12 × 64²','7 × 7 stem\nstride 1 or 2','Pool or\nidentity','Residual\nstages','Skip decoder\n1 logit']),
       ('B   Conditional heads',['Fire map\n3², 9² counts','Residual\ninput','U-Net\ndecoder','Persistence /\nmodulated','Route by\ndetection']),
       ('C   Token mixing',['8² skip\n256 channels','1 × 1 reduce\n64 channels','Depthwise\n3 × 3','Attention\nor MLP','0.1 residual\nskip + pool'])]):
        y=4.3-2*j
        a.text(0,y+1.15,title,weight='bold',color='#173a50')
        for i,s in enumerate(labels):
            x=2.04*i+.02
            a.add_patch(FancyBboxPatch((x,y),1.65,.87,boxstyle='round,pad=0.04',fc=['#e4f2f5','#fcf1de','#e3f4e9'][j],ec='#527080'))
            a.text(x+.825,y+.44,s,ha='center',va='center',fontsize=8)
            if i<4:a.annotate('',xy=(x+2,y+.44),xytext=(x+1.66,y+.44),arrowprops=dict(arrowstyle='->',color='#173a50'))
    publish('architectures')
def main():
    arch()
    allruns=rows(R/'per_run.csv')
    m=read(R/'selection.json')['leader']
    models=['unet',m]
    vals=[r for r in allruns if r['stage']=='confirm']
    def find(n,pr='P1',s=42):
        return next(r for r in vals if r['model']==n and r['protocol']==pr and int(r['seed'])==s)
    def pred(n):
        return np.load(RUN/find(n)['id']/'pred.npy',mmap_mode='r')
    x,y=split('val')
    _,axes=fig(m=2)
    for ax,pr in zip(axes,['P1','P2']):
        for n in models:
            lines=np.array([[float(r['ap']) for r in rows(RUN/find(n,pr,s)['id']/'history.csv')] for s in [42,43,44]])
            l,=ax.plot(468*np.arange(1,15),lines.mean(0),label=n)
            ax.fill_between(468*np.arange(1,15),lines.min(0),lines.max(0),alpha=.14,color=l.get_color())
        ax.set(title=pr+'   •   mean and seed range',xlabel='Optimizer updates',ylabel='Validation AP')
        label(ax)
    publish('learning')
    _,axes=fig(m=3,h=3.2)
    for ax,k,title in zip(axes,['ap','new_ap','recall_0.01'],['Overall AP','New-fire AP','Recall at 1%']):
        for i,pr in enumerate(['P1','P2']):
            for s in [42,43,44]:
                z=[float(find(n,pr,s)[k]) for n in models]
                ax.plot([i*3,i*3+1],z,'o-',ms=4,label=str(s) if not i else None,color=['#136989','#c34d25','#128467'][s-42])
        ax.set(title=title,xticks=[0,1,3,4],xticklabels=['P1 U','P1 C','P2 U','P2 C'])
        ax.tick_params(axis='x',labelsize=7)
    axes[0].legend(fontsize=7,frameon=False)
    plt.gcf().supxlabel('Paired seeds    •    U = Standard U-Net    C = '+m,fontsize=9)
    publish('paired')
    _,axes=fig(m=2)
    for ax,v,title in zip(axes,[y!=-1,(y!=-1)&(x[:,11]==0)],['Overall','New fire']):
        for n in models:
            p=pred(n)[v]
            t=(y[v]==1)[np.argsort(-p,kind='stable')]
            tp=np.cumsum(t)
            z=np.sort(p)[::-1]
            ends=np.r_[np.flatnonzero(z[1:]!=z[:-1]),len(z)-1]
            idx=ends[np.unique(np.geomspace(1,len(ends),800).astype(int)-1)]
            ax.plot(tp[idx]/tp[-1],tp[idx]/(idx+1),label=n,lw=1)
        ax.set(title=title+'   •   P1 seed 42',xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1))
        label(ax)
    publish('pr_curves')
    _,a=fig(h=3)
    z=rows(R/'validation_strata.csv')
    for n in models:
        data=np.array([[float(t[k]) for k in ['near','mid','far']] for t in z if t['model']==n and t['protocol']=='P1'])
        a.errorbar([0,1,2],data.mean(0),yerr=data.std(0,ddof=1),fmt='o-',capsize=4,label=n)
    a.set(xticks=[0,1,2],xticklabels=['(0, 2]','(2, 5]','>5'],xlabel='Distance to observed fire (pixels)',ylabel='P1 new-fire AP ± seed SD')
    label(a);publish('distance')
    _,a=fig(h=4)
    abl=[v for v in rows(R/'ablation_results.csv') if v['stage']=='dev']
    names=[v['treatment'].replace('recipe_internal_','').replace('_42','')+' − '+v['control'] for v in abl]
    values=[float(v['ap']) for v in abl]
    a.barh(names,values,color=['#136989' if v>0 else '#c34d25' for v in values])
    a.axvline(0,color='black',lw=.6)
    a.set(xlabel='Internal development AP difference, seed 42')
    publish('ablations')
    # Same two deterministic indices for both models. Extremes illustrate errors only.
    _,axes=fig(2,4,h=3.8)
    valid=y!=-1
    missed=((pred(m)<.5)&(y==1)).sum((1,2))
    false=((pred(m)>=.5)&(y==0)).sum((1,2))
    for ax,i,kind in zip(axes,[np.argmax(missed),np.argmax(false)],['Most FN','Most FP']):
        for j,(sub,t,title) in enumerate(zip(ax,[x[i,11],y[i],pred('unet')[i],pred(m)[i]],['Previous','Target','U-Net',m])):
            sub.imshow(np.ma.masked_where(t<0 if j<2 else ~valid[i],t),cmap='inferno',vmin=0,vmax=1,interpolation='nearest')
            sub.set(xticks=[],yticks=[])
            if j==0:sub.set_ylabel(kind+' #'+str(i))
            if ax is axes[0] or i==np.argmax(missed):sub.set_title(title)
    plt.gcf().supxlabel('P1 seed 42   •   black = 0, yellow = 1, white = unknown',fontsize=9)
    publish('failure_cases')
    _,axes=fig(m=2,h=3.8)
    eff=rows(R/'efficiency_summary.csv')
    for a,k,title in zip(axes,['cuda1_ms','cuda32_allocated'],['GPU B1 median (ms)','GPU B32 allocated (MiB)']):
        a.barh([r['model'] for r in eff],[float(r[k]) for r in eff])
        a.set(xlabel=title)
    publish('efficiency')
    _,axes=fig(2,2,h=6.6)
    summary=rows(R/('all_summaries.csv' if (R/'all_summaries.csv').exists() else 'multiseed_summary.csv'))
    for a,stage,title in zip(axes.flat,['screen','archive','P1','P2'],['Development, seed 42','Historical, AP-selected','P1, fixed updates','P2, fixed updates']):
        pts=[]
        if stage=='archive':
            for r in rows(ROOT/'results/phase6c/summary.csv'):
                if r['device']=='cuda' and r['interval']=='forward' and r['precision']=='fp32' and r['batch']=='1' and r['ap_seeds']=='3':
                    pts.append((float(r['median_ms']),float(r['validation_ap']),r['configuration'].replace('ResNet18 U-Net ','R ').replace('ImageNet','IN').replace('SegFormer-B0','S').replace(' shared LR','')))
        else:
            for r in summary:
                if stage=='screen' and r['stage']!='screen':continue
                if stage!='screen' and (r['stage'] not in ['confirm','ablate'] or r['protocol']!=stage):continue
                latency=next(float(t['cuda1_ms']) for t in eff if t['model']==r['model'])
                pts.append((latency,float(r['ap']),r['model']))
        best=-1;front=[]
        for j,(lat,ap,k) in enumerate(sorted(pts)):
            a.scatter(lat,ap,color='#136989',s=20)
            dx,dy={'route':(-36,-9),'propagate':(4,-2),'R IN frozen':(6,-10),'R IN full':(6,1),'R scratch':(6,0),'stride1':(-36,6),'resnet':(-30,5),'local':(3,4),'attention':(3,3),'S scratch':(-36,7),'S IN':(-22,5),'direct':(2,-12)}.get(k,(3,4))
            a.annotate(k,(lat,ap),xytext=(dx,dy),textcoords='offset points',fontsize=7)
            if ap>best:front.append((lat,ap));best=ap
        a.plot(*zip(*front),color='#c34d25',lw=.9,zorder=1)
        a.set(title=title,xlabel='GPU B1 median (ms)',ylabel='AP')
        a.margins(.19,.17)
    publish('pareto')
if __name__=='__main__':main()

