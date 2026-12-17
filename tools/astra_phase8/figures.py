"""Rebuild the Phase 8 publication panels from frozen tabular evidence."""
from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FIG.mkdir(parents=True,exist_ok=True)
navy='#173552';teal='#008778';orange='#C05A25';blue='#3B6AB2';gray='#65778C'
colors=[navy,teal,orange,blue]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':navy,'axes.titleweight':'bold','text.color':navy,'pdf.fonttype':42,
    'axes.edgecolor':'#9AAFC2','axes.titlepad':12,'axes.axisbelow':True})
def output(f,name):
    for ext in ['pdf','png']:
        atomic(FIG/(name+'.'+ext),lambda file:f.savefig(file,format=ext,dpi=160,bbox_inches='tight',pad_inches=.22),True)
    plt.close(f)
def architecture():
    f,axs=plt.subplots(2,1,figsize=(10,5.4),layout='constrained')
    for ax in axs:
        ax.set(xlim=(0,12),ylim=(0,4));ax.axis('off')
    def box(x,y,t,c=navy,w=2.4):
        ax.add_patch(FancyBboxPatch((x-w/2,y-.43),w,.86,boxstyle='round,pad=.04,rounding_size=.09',fc=c,ec='none'))
        ax.text(x,y,t,ha='center',va='center',color='white',fontsize=9)
    def link(x,y,z,v):
        ax.annotate('',(z,v),(x,y),arrowprops=dict(arrowstyle='->',lw=1.3,color=gray))
    ax=axs[0];ax.set_title('A   Wildfire-PE-Net    /    routing by observed previous state',loc='left')
    box(1.3,2,'12 rasters\n64 × 64');box(4.3,2,'Shared U-Net\nthrough 16 × 16')
    link(2.5,2,3.1,2)
    for y,t,c in [(3.35,'Persistence  /  1',teal),(.65,'Expansion  /  0',orange)]:
        box(7.5,y,t,c,2.75);link(5.5,2,6.1,y);link(8.9,y,9.5,2)
        link(7.5,y+(.43 if y<2 else -.43),7.5,2+(-.46 if y<2 else .46))
    box(7.5,2,'Mean features\nFallback  /  −1',blue,2.75)
    link(8.9,2,9.5,2);box(10.75,2,'Select logit\nper pixel')
    ax=axs[1];ax.set_title('B   Wildfire-EMS-Net    /    environmental modulation of native fire features',loc='left')
    box(1.3,3.3,'Environment\n6 + 3 + 2',teal);box(4.4,3.3,'Three stems\n32 × 32',teal)
    box(1.3,1.95,'Previous fire',orange);box(4.4,1.95,'Fire stem\n64 × 64',orange)
    box(1.3,.6,'All 12 rasters');box(4.4,.6,'Joint first block')
    for y in [.6,1.95,3.3]:link(2.5,y,3.2,y)
    box(7.55,2.6,'Affine modulation\n+ projection',blue,2.7)
    for y in [1.95,3.3]:link(5.6,y,6.2,2.6)
    box(7.55,.6,'Residual sum',navy,2.7);link(7.55,2.15,7.55,1.06);link(5.6,.6,6.19,.6)
    box(10.75,.6,'U-Net to logit');link(8.9,.6,9.5,.6)
    output(f,'architecture')
def trends():
    f,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for color,recipe in zip(colors,['standard','lower','focal','long']):
        h=[rows(RUN/f'opt_fit_unet_{recipe}_{s}'/'history.csv') for s in [42,43]]
        for ax,key in zip(axs,['loss','ema']):
            a=np.array([[(int(t['steps']),float(t[key])) for t in g if t[key]] for g in h])
            x=a[0,:,0];v=a[:,:,1]
            ax.plot(x,v.mean(0),color=color,label=recipe,lw=2)
            ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.14)
            ax.grid(axis='y',alpha=.22);ax.set_xlabel('Optimizer updates')
    axs[0].set_yscale('log');axs[0].set_title('Training objective  /  scales differ')
    axs[1].set_title('Development AP  /  EMA, two seeds');axs[1].legend(frameon=False,ncol=2,fontsize=8)
    output(f,'optimization')
def strip(ax,data,names,key,title,cl):
    for i,g in enumerate(data):
        v=np.array([float(t[key]) for t in g])
        ax.scatter(v,np.full(len(v),i),s=25,facecolors='white',edgecolors=cl[i],zorder=2)
        ax.scatter(v.mean(),i,s=48,marker='D',color=cl[i],zorder=3)
    ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.margins(.12,.1)
    ax.set_title(title);ax.grid(axis='x',alpha=.3)
def figures():
    a=rows(R/'refit_strata.csv')
    keys=[('reference','unet','P1'),('paired','unet','P1'),('paired','ems','P1'),('ablate','mixed','P1'),('followup','pe_plain','P1'),('followup','capacity','P1'),('followup','binary','P1'),('paired','unet','P2'),('paired','ems','P2')]
    names=['P1  Short raw','P1  U-Net','P1  EMS','P1  Mixer','P1  PE','P1  Capacity','P1  Binary','P2  U-Net','P2  EMS']
    cl=[gray,navy,teal,blue,orange,blue,blue,navy,teal]
    data=[[t for t in a if (t['stage'],t['model'],t['protocol'])==k] for k in keys]
    assert all(len(g)==3 for g in data)
    f,axs=plt.subplots(1,3,figsize=(11,4.3),layout='constrained')
    for j,(ax,key,title) in enumerate(zip(axs,['ap','new_ap','recall_0.01'],['Overall AP','New-fire AP','Recall at 1%'])):
        strip(ax,data,names if j==0 else ['']*9,key,title,cl)
        ax.axvline([.31232,.26285,.29086][j],ls='--',color=gray,lw=1)
    f.supxlabel('Reused validation     ○  seed     ◆  mean     – –  historical mean (different selection)',fontsize=10)
    output(f,'seed_comparisons')
    f,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    g=rows(R/'screen_runs.csv');arms=['unet','binary','strata','heads','pe','capacity','pe_plain','ems','mixed']
    for j,key in enumerate(['ap','new_ap']):
        values=[[float(t[key])-float(next(r[key] for r in g if r['model']=='unet' and r['seed']==t['seed'])) for t in g if t['model']==m] for m in arms]
        ax=axs[j];ax.axvline(0,color=gray,ls='--')
        strip(ax,[[{key:v} for v in pair] for pair in values],arms if not j else ['']*9,key,['Overall AP change','New-fire AP change'][j],[navy,gray,blue,blue,orange,blue,orange,teal,blue])
    f.supxlabel('Development only    /    paired change from U-Net at seeds 42 and 43',fontsize=10)
    output(f,'ablations')
    f,ax=plt.subplots(figsize=(8,3.6),layout='constrained')
    ks=['small','near','far','existing','unknown','front','windy','sparse']
    for i,(b,t) in enumerate([(1,2),(7,8),(1,4)]):
        v=np.array([[float(u[k])-float(r[k]) for k in ks] for u,r in zip(data[t],data[b])])
        ax.bar(np.arange(len(ks))+(i-1)*.25,v.mean(0),width=.24,color=[teal,blue,orange][i],label=names[t])
    ax.set_xticks(range(len(ks)),ks);ax.axhline(0,lw=.8,color=navy)
    ax.set_title('Validation AP change from matched U-Net');ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.09))
    output(f,'strata')
    f,ax=plt.subplots(figsize=(8,3.4),layout='constrained')
    g=rows(R/'ensemble_results.csv')
    for t in dict.fromkeys(r['group'] for r in g):
        v=[float(r['ap']) for r in g if r['group']==t]
        ax.plot(v,[t,t],color=gray)
        for j,z in enumerate(v):ax.scatter(z,t,color=[teal,orange][j],marker=['o','x'][j])
    ax.axvline(.32384,color=gray,ls='--');ax.set_title('Ensemble AP    /    probability (circle) and logit (cross)')
    ax.set_xlabel('Reused validation   ·   dashed line marks the historical U-Net ensemble');ax.grid(axis='x',alpha=.22)
    output(f,'ensembles')
    eff={t['case']:float(t['cuda1_ms']) for t in rows(R/'efficiency_summary.csv')}
    f,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
    points=[(eff[m],np.mean([float(t['ap']) for t in group]),names[i]) for i,((_,m,_),group) in enumerate(zip(keys,data))]
    points.extend((eff[r['group'].replace('P2','P1')],float(r['ap']),r['group']) for r in g if r['method']=='prob')
    best=-1;line=[]
    for x,y,n in sorted(points,key=lambda r:(r[0],-r[1])):
        if y>best:line.append((x,y));best=y
    ax.step(*zip(*line),where='post',ls='--',lw=1,color=gray)
    for i,(x,y,n) in enumerate(points):
        ax.scatter(x,y,color=cl[i] if i<9 else teal,marker='o' if i<9 else 'D')
        ax.annotate(str(i+1),(x,y),xytext=(4,4 if i%2 else -10),textcoords='offset points',fontsize=8)
        ax.text(1.03,1-.066*i,str(i+1)+'   '+n,transform=ax.transAxes,fontsize=9)
    ax.set(xlabel='Median GPU latency per tile (ms)',ylabel='Reused validation AP')
    ax.set_title('Single models and probability ensembles');ax.grid(alpha=.2);ax.margins(.1,.12)
    output(f,'pareto')
if __name__=='__main__':
    architecture();trends();figures()
