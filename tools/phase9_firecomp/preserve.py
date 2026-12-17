from pathlib import Path as P
import subprocess,json,hashlib,sys
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
manifest=P('results/phase9_firecomp/pre_recovery.json')
if manifest.exists():
 m=read(manifest)
 for k,h in m['files'].items():assert sha(P(k))==h,k
 print('verified original Phase 8 bytes',len(m['files']))
else:
 assert git('rev-parse','HEAD')=='99954dba7d95a600aa7a67d126b13f6c066fcf74'
 assert git('branch','--show-current')=='feat/ferid-astra-phase8'
 assert not git('branch','--list','feat/ferid-firecomp-advanced-research')
 files={p.as_posix():sha(p) for root in ('tools','results','report/figures','docs','runs') for p in sorted((P(root)/'astra_phase8').rglob('*')) if p.is_file()}
 runs={}
 for p in P('runs/astra_phase8').glob('*/result.json'):
  d=p.parent;r=read(p);c=read(d/'config.json')
  assert r['id']==c['id']==d.name and r['seconds']==read(d/'timer.json')['seconds']
  assert all((d/f).exists() for f in ('best.pt','last.pt','history.csv'))
  assert len((d/'history.csv').read_text().splitlines())==1+c['blocks']
  runs[d.name]=r['seconds']
 assert len(runs)==51 and len(list(P('runs/astra_phase8').glob('*/timer.json')))==51
 m=dict(head=git('rev-parse','HEAD'),before=git('status','--porcelain','-uall'),files=files,runs=runs,phase8=sum(runs.values()),phase7=read(P('results/astra_phase8/preservation_manifest.json'))['previous_seconds'],decision='All 51 jobs finished. No running training, no pending retries. Independently replay before close.')
 with manifest.open('x') as f:json.dump(m,f,indent=1)
 print(len(files),m['phase8'],43200-m['phase7']-m['phase8'])
 if '--rename' in sys.argv:
  before=git('status','--porcelain','-uall')
  git('branch','-m','feat/ferid-firecomp-advanced-research')
  assert git('rev-parse','HEAD')==m['head'] and git('status','--porcelain','-uall')==before
  print(git('branch','--show-current'),flush=True)
  assert all(sha(P(k))==v for k,v in files.items())
