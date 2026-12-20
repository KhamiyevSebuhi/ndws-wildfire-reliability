from .inventory import *
from tools.phase8_multistream.figures import plt,navy,teal,orange,gray,blue
F=P('report/figures/phase10_final')
def publish(f,n):
 for ext in ('png','pdf'):atomic(F/f'{n}.{ext}',lambda b:f.savefig(b,format=ext,bbox_inches='tight',pad_inches=.2,dpi=145),True)
 plt.close(f)
def main():
 f,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
 for d,c,label in [(original(42),navy,'NDWS'),(archive(True),orange,'22,511'),(source(),teal,'32,952')]:
  r=read(d/'metrics.json');h=r['history'];x=np.cumsum([t['optimizer_steps'] for t in h])
  for ax,k,title in zip(axes,['auc_pr','f1'],['Validation AP','F1 at 0.5']):
   y=[t['val'][k] for t in h];j=r['best_epoch']-1
   ax.plot(x,y,color=c,label=label);ax.scatter(x[j],y[j],color=c)
   ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(axis='y',alpha=.2)
 axes[0].legend(frameon=False,ncol=3,fontsize=8,loc='lower right')
 f.supxlabel('SegFormer-B0, seed 42   /   markers show AP-selected epochs',fontsize=10)
 publish(f,'convergence')
 f,axes=plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
 a=rows(R/'paired.csv')
 for ax,k,title in zip(axes,KEYS[:3],['Overall AP','New-fire AP','Recall at 1%']):
  for j,(b,c,label) in enumerate([('T0',navy,'vs NDWS'),('T1',teal,'vs earlier transfer')]):
   g=[t for t in a if t['reference']==b]
   ax.scatter([float(t[k]) for t in g],np.arange(6)+.23*j,color=c,label=label)
  ax.set_yticks(np.arange(6)+.115,[t['seed'] for t in g]);ax.invert_yaxis()
  ax.axvline(0,color=gray);ax.axhline(2.6,color=gray,ls='--',lw=.7)
  if k=='ap':ax.axvline(.01,color=orange,ls=':')
  ax.set_title(title);ax.locator_params(axis='x',nbins=4);ax.tick_params(axis='x',labelsize=8);ax.margins(.16,.12)
 f.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
 f.suptitle('Expanded transfer minus matched controls',fontweight='bold')
 publish(f,'transfer')
 f,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 a=rows(R/'environment.csv');g=rows(R/'spatial.csv')
 for j,(m,label,c) in enumerate([('F0','Original A1',navy),('F1','Earlier mix',blue),('expanded','Expanded mix',orange),('Utransfer','Earlier transfer',gray),('T2','Expanded transfer',teal)]):
  def v(data,col,n,k):return np.mean([float(t[k]) for t in data if t['name'].startswith(m+'_') and t[col]==n])
  drop=[v(a,'intervention','intact','ap')-v(a,'intervention',z,'ap') for z in ['weather','terrain','vegetation_drought','environment','previous']]
  loc=[v(g,'region',z,'recall') for z in ['outside','far','unknown','adjacent','small']]
  for ax,vals in zip(axes,[drop,loc]):ax.barh(np.arange(5)+.16*j,vals,height=.15,color=c,label=label)
 for ax,title,names in zip(axes,['AP loss under neutralization','Assessment recall at 1% global alerts'],[['Weather','Terrain + pop.','Vegetation*','All env.','Previous fire'],['Outer','Far','Unknown','Adjacent','Small tiles']]):
  ax.set_yticks(np.arange(5)+.32,names);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_title(title)
 f.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False,fontsize=9)
 publish(f,'reliability')
 f,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
 a=rows(R/'ensembles.csv');eff={r['case']:r for r in rows(R/'efficiency.csv')}
 for i,t in enumerate(a):
  k=t['group'];x=float(eff[k]['gpu1_ms']);y=float(t['ap'])
  ax.scatter(x,y,color=teal if i>=2 else navy,s=60)
  label=['Historical','Trio','Transfer × 3','Historical + T2','Density + T2','Trio + T2','Trio + A1'][i]
  ax.annotate(label,(x,y),xytext=(6,5 if i!=0 else -13),textcoords='offset points',fontsize=9)
 ax.set(xlabel='Batch-one GPU latency (ms)',ylabel='Validation AP');ax.set_title('Equal-probability ensembles')
 ax.grid(alpha=.2);ax.margins(.3,.15);publish(f,'ensemble_cost')
if __name__=='__main__':main()
