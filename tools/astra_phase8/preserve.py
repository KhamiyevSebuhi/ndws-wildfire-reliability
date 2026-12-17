from pathlib import Path
import hashlib, json, csv, subprocess, shutil, os, sys
a=Path('../ndws-astra').resolve()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git','-c','safe.directory='+a.as_posix(),'-C',str(a),*args],text=True).strip()
assert git('branch','--show-current')=='feat/ferid-astra-advanced-research'
assert git('rev-parse','HEAD')=='f520cf8aff3e926a2cf644a86540c8f7a50e4dd0' and not git('status','--porcelain')
r=a/'results/astra_phase7';runs=a/'runs/astra_phase7'
ids=[v['id'] for v in csv.DictReader((r/'all_runs.csv').open()) if v['stage']!='archive']
hashes={p.relative_to(a).as_posix():sha(p) for d in [a/'docs/astra_phase7',r,a/'report/figures/astra_phase7',a/'tools/astra_phase7',runs/'replay',*[runs/k for k in ids]] for p in sorted(d.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
hashes['runs/astra_phase7/elapsed.txt']=sha(runs/'elapsed.txt')
known=read(r/'astra_hashes.json')|read(r/'direct_p2_hashes.json')
for k,v in known.items():assert hashes[k]==(v if isinstance(v,str) else v['sha256']),k
assert len(ids)==len(set(ids))==44 and sum(k.endswith('.pt') for k in hashes)==88
sec=sum(map(float,(runs/'elapsed.txt').read_text().splitlines()))+sum(read(runs/k/'timing.json')['seconds'] for k in ids if k.startswith('fresh'))
assert abs(sec-8638.5603617)<.01
print(len(hashes),len(known),len(ids),sec,43200-sec,shutil.disk_usage('.'),flush=True)
p=dict(phase7=git('rev-parse','HEAD'),original=read(r/'preservation_manifest.json')['head'],original_sha256=read(r/'preservation_manifest.json')['sha256'],phase7_sha256=hashes,runs=ids,previous_seconds=sec)
if len(sys.argv)>1:assert read(Path(sys.argv[1]))==p
else:
 with (Path(os.environ['TEMP'])/'phase8-preserve-f520cf8.json').open('x') as f:json.dump(p,f,indent=1)

