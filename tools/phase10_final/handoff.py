from .base import *
def main():
 d=source();c=yaml.safe_load((d/'config.yaml').read_text());a=read(d/'metrics.json')
 assert c==dict(loadcfg(),run_dir=d.as_posix()) and sha(d/'config.yaml')==read(R/'launch.json')['config']
 h=a['history'];assert len(h)==30 and all(t['optimizer_steps']==1029 and t['samples_seen']==32928 for t in h)
 assert a['best_epoch']==1+int(np.argmax([t['val']['auc_pr'] for t in h]))
 net=model();assert init_info(net)==read(R/'audit.json')['initial']
 plan=np.concatenate([batches(c,j) for j in range(1,31)])
 meta=summary(plan)
 assert meta['updates']==30870
 x,y=get('val',M)
 oldrows=[r for r in rows(old.R/'primary.csv') if r['seed']=='42']
 rec=[]
 for tag in ('best','terminal'):
  net.load_state_dict(checkpoint(d/'best.pt') if tag=='best' else checkpoint(d/'last.pt')['model'])
  l=loaders(c)['val'];assert list(l.sampler)==list(range(1877))
  p,z=tr.validate(net,l,y,device,False,tr.masked_focal,check_logits=True)
  target=a['val'] if tag=='best' else h[-1]['val']
  assert p.shape==(1877,64,64) and p.dtype==np.float32 and all(abs(target[k]-z[k])<1e-7 for k in target)
  fp=None
  if tag=='best':
   v=np.load(d/'val_pred.npy');assert v.dtype=='f2' and np.array_equal(p.astype('f2'),v)
   fp=rank(v,y)['ap']
  storepred('expanded_'+tag,p)
  rec.append(dict(name='expanded_42',seed=42,policy=tag,steps=30870,samples=987840,epoch=a['best_epoch'] if tag=='best' else 30,seconds=read(R/'time_expanded.json')['seconds'],fp16_ap=fp,replay_error=z['auc_pr']-target['auc_pr'],**measure(p,x,y)))
 resources=rows(R/'resource.csv')
 proof=dict(**meta,files={p.name:sha(p) for p in d.iterdir()},initial=read(R/'audit.json')['initial'],fp16_exact=True,validation=1877,ordered=True,package=read(R/'audit.json')['package'],device_used_mib=max([int(t['device_used_mib']) for t in resources] or [0]),host_peak_bytes=max([int(t['python_peak_working_set_bytes']) for t in resources] or [0]))
 save(R/'expanded.json',proof)
 output=oldrows+rec
 for t in output:
  t['examples_per_second']=float(t['samples'])/float(t['seconds'])
  t['training_size']={'F0_42':14979,'F1_42':22511,'expanded_42':32952}[t['name']]
 table(R/'comparison.csv',output)
 out=P('handoff/phase10_sebuhi');out.mkdir(parents=True)
 for k in ['config.yaml','metrics.json']:shutil.copyfile(d/k,out/k);assert sha(d/k)==sha(out/k)
 shutil.copyfile(R/'comparison.csv',out/'comparison.csv');save(out/'verification.json',proof)
 lines=['# Ferid • SegFormer-B0 A1, seed 42','', 'Identical initial weights and 1,877 NDWS validation tiles. Each run had 30 validation looks. Rankings use FP32, with global alerts at 1% of valid targets. New-fire AP uses known previous zero.','', '| Training rows | Updates | Selected epoch | AP | New AP | F1 at .5 | Recall at 1% |','|---|---|---|---|---|---|---|']
 for r in output[::2]:
  lines.append('| '+' | '.join([str(r[k]) for k in ['training_size','steps','epoch']]+[format(float(r[k]),'.5f') for k in ['ap','new_ap','f1','recall_0.01']])+' |')
 lines+=['','Expanded training includes 17,973 supplemental mask pairs with neutral environmental channels. Equal epochs use different optimization budgets. These selected checkpoints reuse validation. The CSV includes terminal checkpoints separately. No test data used.','', 'Attribution: Huot et al. NDWS (https://arxiv.org/abs/2112.02447) and FireComp (https://huggingface.co/datasets/justuskarlsson/FireComp), CC BY 4.0. Masks aggregated to NDWS resolution by the supplied package.']
 atomic(out/'summary.md',lambda f:f.write('\n'.join(lines).encode()))
 sums=''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()))
 atomic(out/'SHA256SUMS.txt',lambda f:f.write(sums.encode()))
 path=out.parent/'ferid_segformer_firecomp_32952_results.zip'
 with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():z.write(p,p.name)
 with zipfile.ZipFile(path) as z:
  assert len(z.namelist())==6 and z.testzip() is None
  for p in out.iterdir():assert z.read(p.name)==p.read_bytes()
  for line in z.read('SHA256SUMS.txt').decode().splitlines():
   key,name=line.split('  ');assert hashlib.sha256(z.read(name)).hexdigest()==key
 save(R/'handoff.json',dict(metrics=sha(out/'metrics.json'),archive=sha(path)))
 print(path.resolve(),(out/'metrics.json').resolve(),rec[0]['ap'],rec[0]['new_ap'],flush=True)
if __name__=='__main__':main()
