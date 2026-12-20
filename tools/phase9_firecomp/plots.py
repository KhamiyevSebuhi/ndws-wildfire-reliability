from .diagnostics import *
from tools.phase8_multistream.figures import plt,navy,teal,orange,gray,blue
F=P('report/figures/phase9_firecomp')
def publish(f,n):
 for ext in ('png','pdf'):
  atomic(F/f'{n}.{ext}',lambda b:f.savefig(b,format=ext,bbox_inches='tight',pad_inches=.2,dpi=155),True)
 plt.close(f)
def main():
 f,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
 for mixed,c,label in [(False,navy,'NDWS'),(True,orange,'Mixed')]:
  r=read(archive(mixed)/'metrics.json')
  h=r['history'];a=np.cumsum([t['optimizer_steps'] for t in h])
  v=[t['val']['auc_pr'] for t in h]
  axes[0].plot(a,v,color=c,label=label)
  j=r['best_epoch']-1;axes[0].scatter(a[j],v[j],color=c)
  axes[1].plot(a,[t['train_loss'] for t in h],color=c,label=label+' train')
  axes[1].plot(a,[t['val']['loss'] for t in h],color=c,ls='--',label=label+' validation')
 for ax,t in zip(axes,['A1 validation AP  /  markers at peaks','Masked focal loss']):
  ax.set_title(t);ax.set_xlabel('Optimizer updates');ax.legend(frameon=False,ncol=2,fontsize=8);ax.grid(axis='y',alpha=.2)
 publish(f,'convergence')
 a=rows(R/'paired.csv')
 f,axes=plt.subplots(1,3,figsize=(10,3.4),layout='constrained')
 for ax,key,t in zip(axes,['ap','new_ap','recall_0.01'],['Overall AP','New-fire AP','Recall at 1%']):
  g=[r for r in a if r['reference']=='Ubase']
  for i,r in enumerate(g):
   z=float(r[key]);c=teal if i<3 else blue
   ax.plot([0,z],[i,i],lw=2,color=c);ax.scatter(z,i,color=c)
  ax.set_yticks(range(6),[t['seed'] for t in g]);ax.invert_yaxis();ax.axvline(0,color=gray,lw=.9)
  ax.axhline(2.5,color=gray,lw=.6,ls='--');ax.grid(axis='x',alpha=.2);ax.set_title(t);ax.margins(.14,.13)
  if key=='ap':ax.set_xticks([0,.005,.010,.015]);ax.axvline(.01,color=orange,ls=':')
  ax.tick_params(axis='x',labelsize=8)
 f.supxlabel('Transfer minus NDWS-only U-Net   /   primary seeds above, additional seeds below',fontsize=10)
 publish(f,'transfer')
 f,axes=plt.subplots(1,2,figsize=(9.6,3.5),layout='constrained')
 a=rows(R/'u_spatial.csv')
 for ax,k,t in zip(axes,['ap','recall'],['Within-region AP','Recall under global 1% alerts']):
  areas=['outside','far','adjacent','unknown','small']
  for i,m in enumerate(('Ubase','Utransfer')):
   v=[np.mean([float(r[k]) for r in a if r['region']==s and r['name'].startswith(m)]) for s in areas]
   ax.barh(np.arange(len(areas))+.32*i,v,height=.31,color=[navy,teal][i],label=['NDWS','Transfer'][i])
  ax.set_yticks(np.arange(5)+.16,areas);ax.invert_yaxis();ax.set_title(t);ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,fontsize=8,loc='upper right')
 f.supxlabel('Assessment tiles within reused validation   /   U-Net means at seeds 42–44',fontsize=10)
 publish(f,'spatial')
 f,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
 g=rows(R/'neutralization.csv')
 for i,(m,label,c) in enumerate(zip(['F0_42_best','F1_42_best','Ubase_42','Utransfer_42'],['A1','Mixed A1','U-Net','Transfer'],[navy,orange,blue,teal])):
  v=[float(t['ap']) for t in g if t['name']==m]
  axes[0].bar(np.arange(5)+i*.2,v[0]-np.array(v[1:]),width=.19,label=label,color=c)
 axes[0].set_xticks(np.arange(5)+.3,['Weather','Terrain*','Veg.*','All env.','Fire'],fontsize=8);axes[0].legend(frameon=False,fontsize=8)
 axes[0].set_title('AP lost after neutralization')
 for i,t in enumerate(rows(R/'ensemble.csv')+rows(R/'u_ensembles.csv')):
  axes[1].scatter(float(t['ap']),i,color=teal if i<5 else blue,s=45)
 axes[1].set_yticks(range(7),['Historical','Trio','Pair','A1 pair','Historical + F1','U-Net','Transfer'])
 axes[1].set_title('Ensemble AP');axes[1].grid(axis='x',alpha=.25)
 f.supxlabel('* Terrain includes population. Vegetation includes drought and energy release.',fontsize=9)
 publish(f,'diagnostics')
if __name__=='__main__':main()
