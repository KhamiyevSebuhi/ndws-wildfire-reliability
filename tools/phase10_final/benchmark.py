from .analysis import *
import random
@torch.inference_mode()
def main():
 torch.set_num_threads(4)
 jobs={n:[n] for n in ('hist42','density','direct','F0_42_best','F1_42_best','expanded_best','Utransfer_42','T2_42')}
 jobs.update(read(R/'ensemble_members.json'))
 x,y=get('val')
 q=torch.tensor(data.normalize(x[:32],data.load_stats(N)))
 out=[]
 for case,names in jobs.items():
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  nets=[network(n)[0] for n in names]
  def run(x):
   a=[net(x).sigmoid() for net in nets]

   return sum(a)/len(a)
  z=q.cuda()
  for net,name in zip(nets,names):
   diff=np.abs(net(z).sigmoid()[:,0].cpu().numpy()-pred(name)[:32]).max()
   assert diff<1e-5,(name,diff)
  row=dict(case=case,passes=len(names),params=sum(p.numel() for net in nets for p in net.parameters()),state_bytes=sum(p.numel()*p.element_size() for net in nets for p in net.state_dict().values()))
  for n in (1,32):
   torch.cuda.reset_peak_memory_stats()
   for i in range(20):run(z[:n])
   events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(64)]
   for a,b in events:a.record();b.record()
   torch.cuda.synchronize()
   for a,b in events:a.record();run(z[:n]);b.record()
   torch.cuda.synchronize()
   v=[a.elapsed_time(b) for a,b in events]
   row.update({f'gpu{n}_ms':np.median(v),f'gpu{n}_tps':1000*n/np.mean(v),f'peak{n}_mib':torch.cuda.max_memory_allocated()/2**20,f'reserved{n}_mib':torch.cuda.max_memory_reserved()/2**20})
  ref=run(z[:1]).cpu()
  for net in nets:net.cpu()
  row['max_cpu_gpu']=float((ref-run(q[:1])).abs().max())
  for n in [1,8]:
   for _ in range(6):run(q[:n])
   ts=[]
   for i in range(15):
    start=time.perf_counter();run(q[:n]);ts.append((time.perf_counter()-start)*1000)
   row.update({f'cpu{n}_ms':np.median(ts),f'cpu{n}_tps':n*1000/np.mean(ts)})
  out.append(row);print(case,row['gpu1_ms'],flush=True)
 table(R/'efficiency.csv',out,True)
if __name__=='__main__':main()
