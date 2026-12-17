"""Phase 9 transfer and matched continuation with isolated output and budget checks."""
from .base import *
from tools.phase9_firecomp import training as prior
import math
def fireplan(s,n):
 return np.concatenate([np.random.default_rng(np.random.SeedSequence([9003,s,j])).permutation(17973)[:17952].reshape(-1,32)+14979 for j in range(n//561+1)])[:n]
def sequence(k,s):
 u=k=='T2';p=2184 if u else 4680
 base=prior.make_plan('Utransfer' if u else 'F3',s)
 a=np.concatenate([fireplan(s,p),base[p:]])
 assert np.array_equal(a[p:],base[p:]) and a[:p].min()>=14979
 return a
def score(d,net,opt,h,c,start):
 save_state(d,net,opt,h,c)
 p,y=val(net)
 assert all(int(s['step'])==c['updates'] for s in opt.state.values())
 atomic(d/'terminal.pt',lambda f:torch.save(net.state_dict(),f))
 storepred(d.name,p)
 z=tr.compute_metrics(p,y)
 save(d/'metrics.json',dict(val=z,history=h,peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20))
 charge(d.name,time.monotonic()-start)
 print(d.name,z['auc_pr'],flush=True)
def fork(n):
 j,steps=divmod(n,1029)
 d=U/f'fork_{n}';d.mkdir();start=time.monotonic();charge(d.name,0,125)
 path=U/f'e{j}.pt';h=checkpoint(path);c=h['config']
 assert len(h['history'])==j and c==dict(loadcfg(),run_dir=source().as_posix())
 net=model();opt=tr.build_optimizer(net,c)
 plan=np.concatenate([batches(c,i) for i in range(1,j+2)])[:n]
 spec=dict(**summary(plan),seed=42,parent=sha(path),prior=j*1029)
 save(d/'config.json',spec)
 restore(net,opt,h);it=iter(loaders(c,j+1)['train'])
 counts=dict(optimizer_steps=0,samples_seen=0)
 def run(seq):return tr.train_epoch(net,seq,opt,device,False,tr.masked_focal,counts=counts)
 loss=run(itertools.islice(it,steps));assert counts['optimizer_steps']==steps
 cpu,gpu=torch.get_rng_state(),torch.cuda.get_rng_state()
 score(d,net,opt,[dict(loss=loss,steps=steps)],spec,start)
 torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu);run(it)
 assert counts['optimizer_steps']==1029
 p,y=val(net);z=tr.compute_metrics(p,y)['auc_pr']
 expected=read(source()/'metrics.json')['history'][j]['val']['auc_pr']
 save(d/'agreement.json',dict(epoch=j+1,ap=z,expected=expected,delta=z-expected))
 charge(d.name,time.monotonic()-start)
def cache():
 x,y=get('train',M)
 a=torch.empty((14979,12,64,64),device=device);stats=data.load_stats(N)
 for i in range(0,len(a),96):a[i:i+96].copy_(torch.from_numpy(data.normalize(x[i:min(i+96,len(a))],stats)))
 return a,torch.tensor(y[:,None],device=device),torch.tensor(x[14979:,11]==1,device=device)
def transfer(k,s,pack):
 d=U/f'{k}_{s}';d.mkdir();start=time.monotonic();u=k=='T2'
 charge(d.name,0,220 if u else 850);torch.cuda.reset_peak_memory_stats()
 plan=sequence(k,s);prior_steps=2184 if u else 4680
 torch.manual_seed(s);np.random.seed(s)
 net=UNET().cuda() if u else model(s)
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001) if u else tr.build_optimizer(net,cfg)
 initial=digest({k:v.cpu() for k,v in net.state_dict().items()})
 ref=old.U/f'{"Utransfer" if u else "F3"}_{s}'/'config.json'
 assert initial==read(ref)['initial']
 c=dict(arm=k,seed=s,initial=initial,**summary(plan),suffix=mat(plan[prior_steps:]),prefix_steps=prior_steps,optimizer='AdamW',lr=.001,decay=.0001,loss='bce3' if u else 'focal',schedule='cosine' if u else 'fixed',data=sha(R/'audit.json'),reference_config=sha(ref))
 save(d/'config.json',c)
 a,b,fire=pack
 idx=torch.tensor(plan,device=device);w=torch.tensor(3.,device=device)
 assert (b!=-1).flatten(1).any(1)[idx].any(1).all()
 history=[]
 for j,block in enumerate(idx.split(468)):
  rate=lr(dict(lr=.001,blocks=14),j) if u else .001
  for group in opt.param_groups:group['lr']=rate
  net.train();total=torch.zeros((),device=device)
  for step,ix in enumerate(block.unbind(),j*468):
   if step<prior_steps:
    x=torch.zeros((32,12,64,64),device=device);x[:,11]=fire.index_select(0,ix-14979)
   else:x=a.index_select(0,ix)
   y=b.index_select(0,ix);v=y!=-1;t=(y==1).float()
   opt.zero_grad(set_to_none=True)
   z=net(x)
   loss=(tr.masked_bce(z,t,v,w) if u else tr.masked_focal(z,t,v))/v.sum()
   loss.backward();opt.step();total+=loss.detach()
  assert torch.isfinite(total)
  history.append(dict(block=j+1,steps=len(block),loss=float(total)/len(block),lr=rate,fire=int((block>=14979).sum())))
  save_state(d,net,opt,history,c)
  charge(d.name,time.monotonic()-start)
  if j%5==4:print(d.name,j+1,round(time.monotonic()-start),flush=True)
 score(d,net,opt,history,c,start)
def replay(d):
 c=read(d/'config.json');a=read(d/'metrics.json');state=checkpoint(d/'terminal.pt')
 net=UNET().cuda() if d.name.startswith('T2_') else model(c['seed'])
 net.load_state_dict(state);last=checkpoint(d/'last.pt')
 assert c==json.loads(json.dumps(last['config'])) and all(torch.equal(last['model'][k],v) for k,v in state.items())
 assert all(int(v['step'])==c['updates'] for v in last['optimizer']['state'].values())
 p,y=val(net);assert np.array_equal(p,np.load(U/(d.name+'.npy')))
 z=measure(p,get('val')[0],y)
 assert abs(z['ap']-a['val']['auc_pr'])<1e-9
 return dict(name=d.name,seed=c['seed'],policy='terminal',steps=c['updates'],samples=c['updates']*32,seconds=read(R/f'time_{d.name}.json')['seconds'],**z)
def effect(g,b):
 keys=['ap','new_ap','recall_0.01','f1']
 a=[{k:float(t[k])-float(r[k]) for k in keys} for t,r in zip(g,b)]
 m={k:np.mean([t[k] for t in a]) for k in keys}
 m['wins']=sum(t['ap']>0 for t in a)
 m['passes']=bool(m['ap']>=.010 and m['wins']>=2 and m['new_ap']>=-.005 and m['recall_0.01']>0)
 return m
def priorrow(k,s):
 return next(r for r in rows(old.R/'all_runs.csv') if r['name']==f'{k}_{s}' and r['policy']=='terminal')
def main():
 guard()
 assert (R/'handoff.json').exists()
 out=[]
 for n in (14040,21090):
  if not (U/f'fork_{n}'/'agreement.json').exists():fork(n)
  out.append(replay(U/f'fork_{n}'))
 table(R/'forks.csv',out)
 pack=cache()
 def trial(k,s):
  transfer(k,s,pack)
  t=replay(U/f'{k}_{s}');out.append(t);return t
 g=[trial('T2',s) for s in (42,43,44)]
 results={k:effect(g,[priorrow(k,s) for s in (42,43,44)]) for k in ('Ubase','Utransfer')}
 save(R/'promotion.json',results);print(results,flush=True)
 if any(m['passes'] for m in results.values()):
  for s in (101,202,303):trial('T2',s)
 t=trial('Atransfer',42);b=priorrow('F0',42)
 if t['ap']>=float(b['ap'])+.01 and t['ap']>float(priorrow('F3',42)['ap']) and t['new_ap']>=float(b['new_ap'])-.005 and t['recall_0.01']>float(b['recall_0.01']):
  for s in (43,44):trial('Atransfer',s)
 table(R/'new_jobs.csv',out)
if __name__=='__main__':main()
