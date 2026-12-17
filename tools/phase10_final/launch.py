"""Observe the unchanged launcher. Copy boundary checkpoints without modifying the trainer."""
from .base import *
import threading
def sample(stop,start):
 with (R/'resource.csv').open('x') as f:
  print('second,device_used_mib,python_peak_working_set_bytes',file=f)
  while not stop.is_set():
   try:
    gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=6).strip())
    host=int(subprocess.check_output(['powershell','-NoProfile','-Command','(Get-Process python | Measure-Object PeakWorkingSet64 -Maximum).Maximum'],text=True,timeout=10).strip())
    print(time.monotonic()-start,gpu,host,sep=',',file=f,flush=True)
   except Exception as e:print(str(e),flush=True)
   stop.wait(12)
def main():
 assert not list(P('runs').glob('segformer_ndws_firecomp_32952_*'))
 for k,h in read(R/'audit.json')['members'].items():assert sha(P(k))==h
 for k,h in read(R/'audit.json')['arrays'].items():assert sha(M/k)==h
 command=['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(P('run_32952.ps1').resolve()),'-Model','Ferid','-Python',sys.executable]
 start=time.monotonic();charge('expanded',0,2600)
 stop=threading.Event()
 thread=threading.Thread(target=sample,args=(stop,start),daemon=True);thread.start()
 with (R/'launcher.txt').open('x') as f:
  with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as p:
   for line in p.stdout:
    elapsed=time.monotonic()-start
    charge('expanded',elapsed)
    print(round(elapsed,1),line.strip(),file=f,flush=True);print(line.strip(),flush=True)
    if line.startswith('Device:'):
     path,=P('configs').glob('segformer_ndws_firecomp_32952_*.yaml')
     d=P('runs')/path.stem
     c=yaml.safe_load(path.read_text())
     if c!=dict(loadcfg(),run_dir=d.as_posix()):p.terminate();raise ValueError('configuration')
     save(R/'launch.json',dict(command=command,path=d.as_posix(),config=sha(path),base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    for j in [13,20]:
     if line.startswith(f'Epoch {j}/'):
      path=U/f'e{j}.pt'
      assert not path.exists()
      shutil.copyfile(d/'last.pt',path)
      assert len(checkpoint(path)['history'])==j
   assert p.wait()==0
 charge('expanded',time.monotonic()-start);stop.set();thread.join()
 assert (d/'metrics.json').exists()
if __name__=='__main__':main()
