from tools.phase9_firecomp.base import *
target=P('results/phase10_final/preservation.json')
if target.exists():
 files=read(target)['files']
 assert all(sha(P(k))==v for k,v in files.items())
 print(len(files),'prior hashes intact');sys.exit()
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()=='a10f1b14113b1d8f71c7a1b82e4fd866bfa510fc'
old=read(R/'ledger.json')
assert abs(sum(old['timers'].values())-old['phase9'])<1e-6 and abs(43200-old['total']-120-old['remaining'])<1e-6
assert abs(sum(read(p)['seconds'] for p in R.glob('time_*.json'))-old['phase9'])<1e-6
items=[P(k) for k in ['run.ps1','mixed_ndws.py','MIXED_NDWS.md','firecomp_ndws_masks.npz','handoff/ferid_segformer_firecomp_results.zip']]
items+=list(P('configs').glob('segformer_ndws_firecomp_*.yaml'))
for root in [M,N,P('handoff/phase9_sebuhi'),P(read(R/'F1.json')['path'])]+[P(base)/name for base in ['docs','tools','results','configs','report/figures','runs'] for name in ['phase8_multistream','phase9_firecomp']]:
 if root==N:items+=[N/k for k in ['train_x.npy','train_y.npy','val_x.npy','val_y.npy','stats.json']]
 else:items+=[p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
files={p.as_posix():sha(p) for p in sorted(items)}
for k,v in (read(R/'pre_recovery.json')['files']|read(P('results/phase8_multistream/artifact_hashes.json'))|read(R/'additional_hashes.json')).items():assert files[k]==v,k
for row in read(P('configs/phase9_firecomp/registry.json')):
 for k,h in row['files'].items():
  p=P(row['path'])/k if 'path' in row else U/row['name']/k
  assert sha(p)==h
assert files['handoff/ferid_segformer_firecomp_results.zip']==read(R/'handoff.json')['archive']
save(target,dict(files=files,ledger=old,base='a10f1b14113b1d8f71c7a1b82e4fd866bfa510fc'))
print(len(files),old['remaining'])
