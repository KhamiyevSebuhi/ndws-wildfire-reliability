"""Recheck local evidence without updating model parameters."""
from .inventory import *
def freeze(p,data):
 if p.exists():assert read(p)==json.loads(json.dumps(data)),p
 else:save(p,data)
def main():
 assert torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5060 Laptop GPU'
 assert not sys.flags.optimize
 a=read(R/'audit.json');b=read(R/'expanded.json');d=source();z=read(R/'handoff.json')
 assert sha(ROOT.parent/'Downloads/ndws_firecomp_team_32952.zip')==a['package']
 for p,h in a['members'].items():assert sha(P(p))==h
 for p,h in a['arrays'].items():assert sha(M/p)==h
 for p in ('train_x.npy','train_y.npy','val_x.npy','val_y.npy','stats.json'):assert sha(N/p)==sha(ROOT/N/p)
 assert all(sha(d/k)==h for k,h in b['files'].items())
 path=P('configs')/(d.name+'.yaml')
 assert sha(path)==sha(d/'config.yaml')==read(R/'launch.json')['config']
 c=yaml.safe_load(path.read_text());assert c==dict(loadcfg(),run_dir=d.as_posix())
 assert z['metrics']==sha(d/'metrics.json')
 for tag,fn,out,result in [('prior','firecomp','phase9_sebuhi',read(old.R/'handoff.json')),('current','firecomp_32952','phase10_sebuhi',z)]:
  p=P('handoff')/f'ferid_segformer_{fn}_results.zip'
  assert sha(p)==result['archive']
  with zipfile.ZipFile(p) as f:
   assert f.testzip() is None and len(f.namelist())==6
   for k in f.namelist():assert f.read(k)==(p.parent/out/k).read_bytes()
   for line in f.read('SHA256SUMS.txt').decode().splitlines():
    h,n=line.split('  ');assert hashlib.sha256(f.read(n)).hexdigest()==h
   assert hashlib.sha256(f.read('metrics.json')).hexdigest()==result['metrics']
 print('Source and handoffs verified',flush=True)
 states=read(old.R/'archive_replay.json')
 net=model();assert init_info(net)==a['initial']=={k:states[0][k] for k in ['state','decoder']}
 assert all(states[1][k]==v for k,v in a['initial'].items())
 histories=[]
 for i,base in enumerate([original(42),archive(True),d]):
  actual=read(base/'metrics.json');h=actual['history']
  assert len(h)==30 and sum(t['optimizer_steps'] for t in h)==[14040,21090,30870][i]
  for t in h:histories.append(dict(size=[14979,22511,32952][i],epoch=t['epoch'],steps=t['optimizer_steps'],samples=t['samples_seen'],loss=t['train_loss'],ap=t['val']['auc_pr'],f1=t['val']['f1'],selected=t['epoch']==actual['best_epoch']))
 if not (R/'history.csv').exists():table(R/'history.csv',histories)
 plan=np.concatenate([batches(c,j) for j in range(1,31)])
 assert all(b[k]==v for k,v in json.loads(json.dumps(summary(plan))).items())
 x,y=get('val',M);l=loaders(c)['val']
 assert list(l.sampler)==list(range(1877))
 for tag in ('best','terminal'):
  state=checkpoint(d/'best.pt') if tag=='best' else checkpoint(d/'last.pt')['model']
  net.load_state_dict(state);p,q=tr.validate(net,l,y,device,False,tr.masked_focal,check_logits=True)
  assert np.array_equal(p,pred('expanded_'+tag)) and p.dtype==np.float32 and p.shape==(1877,64,64)
  if tag=='best':assert np.array_equal(p.astype('f2'),np.load(d/'val_pred.npy'))
  target=actual['val'] if tag=='best' else h[-1]['val']
  assert all(abs(target[k]-q[k])<1e-7 for k in target)
 registry=[dict(name='expanded',path=d.as_posix(),config=c,info=b)]
 print('A1 verified',flush=True)
 for t in rows(R/'new_jobs.csv'):
  n=t['name'];w=U/n;s=int(t['seed']);k=n.split('_')[0];u=k=='T2'
  spec=read(w/'config.json');r=read(w/'metrics.json')
  assert sum(t['steps'] for t in r['history'])+spec.get('prior',0)==spec['updates']
  if k=='fork':
   assert spec['parent']==sha(U/('e%d.pt'%(spec['prior']//1029)))
   seq=plan[:spec['updates']]
  else:
   torch.manual_seed(s);m=UNET().cuda() if u else model(s)
   seq=sequence(k,s);j=spec['prefix_steps']
   assert spec['initial']==digest({k:v.cpu() for k,v in m.state_dict().items()})
   assert spec['data']==sha(R/'audit.json') and spec['suffix']==mat(seq[j:])
   for ref in (['Ubase','Utransfer'] if u else ['F3']):
    pathref=old.U/f'{ref}_{s}'/'config.json';base=read(pathref)
    q=prior.make_plan(ref,s)
    assert np.array_equal(q[j:],seq[j:]) and mat(q)==base['sampler']
    assert all(spec[f]==base[f] for f in ['seed','initial','loss','optimizer','schedule','updates','lr','decay'])
   assert sha(pathref)==spec['reference_config']
   if u and s<=44:assert spec['suffix']==read(old.U/f'Ushort_{s}/config.json')['sampler']
  assert all(spec[key]==v for key,v in json.loads(json.dumps(summary(seq))).items())
  scores=replay(w)
  assert all(abs(float(t[key])-scores[key])<1e-9 for key in KEYS)
  registry.append(dict(name=n,path=w.as_posix(),config=spec,files={p.name:sha(p) for p in w.iterdir()},peak_allocated_mib=r['peak_mib']))
  print(n,'exact',flush=True)
 ledger=read(R/'ledger.json')
 assert set(ledger['timers'])==set(t['name'] for t in registry)
 assert abs(ledger['total']+ledger['reserve']+ledger['remaining']-43200)<1e-6
 assert abs(ledger['total']-sum(ledger['timers'].values())-read(old.R/'ledger.json')['total'])<1e-6
 files={p.as_posix():sha(p) for p in sorted(U.iterdir()) if p.is_file()}
 path=C/'registry.json'
 freeze(path,dict(source=read(R/'launch.json'),audit=sha(R/'audit.json'),jobs=registry,files=files,ledger=ledger))
 print('Registry verified',sha(path))
if __name__=='__main__':main()
