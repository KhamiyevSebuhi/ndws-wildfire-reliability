"""Observe the unchanged PowerShell job. Save an immutable epoch 19 copy for F2."""
from .base import *
def main():
 assert (R/'smoke.json').exists() and not list(P('runs').glob('segformer_ndws_firecomp_*'))
 for k,h in read(R/'audit.json')['members'].items():assert sha(P(k))==h
 for k,h in read(R/'audit.json')['files'].items():assert sha(M/k)==h
 command=['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(P('run.ps1').resolve()),'-Model','Ferid','-Python',sys.executable]
 save(R/'launch.json',dict(command=command,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','status','--porcelain'],text=True),start=time.ctime()))
 start=time.monotonic();live('F1',0)
 with (R/'launcher.txt').open('x') as f:
  with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as p:
   for line in p.stdout:
    elapsed=time.monotonic()-start
    live('F1',elapsed)
    print(round(elapsed,1),line.strip(),file=f,flush=True);print(line.strip(),flush=True)
    if line.startswith('Device:'):
     path,=P('configs').glob('segformer_ndws_firecomp_*.yaml')
     d=P('runs')/path.stem
     c=yaml.safe_load(path.read_text())
     if c!=dict(cfg,data_dir=M.as_posix(),run_dir=d.as_posix()):
      p.terminate();raise ValueError('config')
     save(R/'F1.json',dict(path=d.as_posix(),config=sha(path)))
    if line.startswith('Epoch 19/'):
     shutil.copyfile(d/'last.pt',U/'e19.pt')
     assert len(checkpoint(U/'e19.pt')['history'])==19
   assert p.wait()==0
 live('F1',time.monotonic()-start)
 assert (d/'metrics.json').exists()
if __name__=='__main__':main()
