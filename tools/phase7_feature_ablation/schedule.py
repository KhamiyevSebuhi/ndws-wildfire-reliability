"""Exploratory schedule interaction after observing unstable control seed."""
from .common import read,save,R,RUN
from .engine import data,run
from .registry import spec
import sys
def enroll():
    trials=[]
    for m in ('unet','density'):
        for s in (42,43,44):
            c=spec('confirm',m,s,'P1',schedule='cosine',blocks=14)
            c.update(id=c['id'].replace('confirm_','schedule_'),stage='schedule',control='P1 constant '+m,hypothesis='Does cosine reduce endpoint instability and change the architecture contrast?',promotion='exploratory only',rejection='keep all')
            trials.append(c)
    save(R/'schedule_registry.json',trials)
if __name__=='__main__':
    if 'enroll' in sys.argv:
        enroll()
    else:
        pack=data('P1')
        for c in read(R/'schedule_registry.json'):
            run(c,pack,resume='--resume' in sys.argv and (RUN/c['id']/'last.pt').exists())

