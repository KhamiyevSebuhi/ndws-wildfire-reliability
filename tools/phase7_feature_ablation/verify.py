from pathlib import Path
import hashlib,json,zipfile,shutil,subprocess
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
m=read('results/phase6a/validation_handoff_manifest.json')
files={p.as_posix():sha(p) for d in ['runs','configs','results','docs','report','handoff','src','tools','tests'] for p in sorted(Path(d).rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
for p in ['train_x.npy','train_y.npy','val_x.npy','val_y.npy','stats.json']:
 p=Path('data/processed')/p
 files[p.as_posix()]=sha(p)
for k,v in m['validation_reconstruction_hashes'].items():assert files[k]==v['sha256'],k
assert len(set(r['run_id'] for r in m['runs']))==25
for r in m['runs']:
 for name,h in r['artifact_sha256'].items():
  p=Path(r['checkpoint']['path']).with_name(name).as_posix()
  assert files[p]==h,p
for receipt in ['results/phase5a_handoff_receipt.json','results/phase6a/verification_receipt.json']:
 a=read(receipt)
 assert files[a['archive']]==a['sha256']
 with zipfile.ZipFile(a['archive']) as z:
  assert len(z.namelist())==a['archive_members'] and z.testzip() is None
  if a['archive_members']==103:assert json.loads(z.read('manifest.json'))==m
head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert head=='e2da9f7dec8a3b1c2b4413062f0621b72424bb31'
old=read('../ndws-astra/results/astra_phase7/preservation_manifest.json')
assert old['sha256']==files
assert not subprocess.check_output(['git','status','--porcelain'])
assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()==old['original']
print('verified',len(files),head)

