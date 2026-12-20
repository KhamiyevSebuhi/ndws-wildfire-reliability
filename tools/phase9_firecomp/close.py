"""Check immutable evidence, record complete registry and provenance."""
from .robust import *
def main():
 m=read(R/'pre_recovery.json')
 assert all(sha(P(k))==h for k,h in m['files'].items())
 a=P('results/phase8_multistream')
 h=read(a/'artifact_hashes.json')
 assert all(sha(P(k))==v for k,v in h.items())
 checks=rows(a/'checkpoint_verification.csv')
 assert len(checks)==59 and max(float(r['max_error']) for r in checks)==0
 z=read(R/'handoff.json')
 assert sha(P('handoff/ferid_segformer_firecomp_results.zip'))==z['archive']
 assert sha(archive(True)/'metrics.json')==sha(P('handoff/phase9_sebuhi/metrics.json'))==z['metrics']
 for p,v in read(R/'audit.json')['files'].items():assert sha(M/p)==v
 reg=read(R/'archive_replay.json')
 for row in reg:
  for k,v in row['files'].items():assert sha(P(row['path'])/k)==v
  row['config']=yaml.safe_load((P(row['path'])/'config.yaml').read_text())
  row['policy']='best and terminal'
  row['updates']=(row['ndws']+row['firecomp'])//32
  if row['name']=='F1_42':row['launch']=read(R/'launch.json')['revision']
 first=read(R/'terminal_replay.json')
 second=read(R/'secondary_replay.json')
 assert len(first)==11 and len(second)==15
 for row in first+second:
  d=U/row['name'];c=read(d/'config.json')
  for k,v in row['files'].items():assert sha(d/k)==v
  arm,s=d.name.split('_');s=int(s)
  plan=make_plan(arm,s)
  if arm=='F2':
   assert mat(plan[-683:])==c['sampler']
   c.update(initial=reg[1]['state'],revision=read(R/'launch.json')['revision'])
  else:assert mat(plan)==c['sampler']
  if arm=='extended':plan=np.concatenate([batches(cfg,j) for j in range(1,31)]+[plan])
  assert len(plan)==c['updates']
  row.update(config=c,order=mat(plan),policy='terminal',firecomp=int((plan>=14979).sum()),ndws=int((plan<14979).sum()),updates=len(plan),peak_mib=read(d/'metrics.json')['allocated'])
  reg.append(row)
 by={r['name']:r for r in reg}
 for s in [42,43,44,101,202,303]:
  assert by[f'Ubase_{s}']['config']['initial']==by[f'Utransfer_{s}']['config']['initial']
 for s in [42,43,44]:
  assert by[f'F3_{s}']['config']['initial']==by[f'F0_{s}']['state']
  t,i=[make_plan(k,s) for k in ('Utransfer','Uinterleave')]
  assert np.array_equal(t[:2184],i[::3]) and np.array_equal(t[2184:],i.reshape(-1,3,32)[:,1:].reshape(-1,32))
 assert len(reg)==len(by)==30
 save(P('configs/phase9_firecomp/registry.json'),reg)
 local={p.as_posix():sha(p) for p in U.iterdir() if p.is_file()}
 save(R/'additional_hashes.json',local)
 receipt=dict(original=481,phase7=428,phase7_checkpoints=88,phase8_snapshot=len(m['files']),phase8_checkpoints=sum(k.endswith('.pt') for k in h),phase8_endpoints=59,phase8_max_error=0,phase8_trainings=51,tests=91,protected_mismatches=0,official_test_access=False,remote_writes=False)
 save(a/'verification_receipt.json',receipt)
 save(R/'verification_receipt.json',dict(**receipt,phase9_new_jobs=27,additional_continuation_checks=1,comparisons_including_archives=len(reg),phase9_fp32_endpoints=len(rows(R/'all_runs.csv')),export_cast_mismatches=0,run_digest=sha(P('configs/phase9_firecomp/registry.json')),handoff=z,ledger=read(R/'ledger.json'),replay=read(R/'fork_check.json'),status='PROMISING BUT INCONCLUSIVE'))
 print('Verified',len(reg),len(local))
if __name__=='__main__':main()
