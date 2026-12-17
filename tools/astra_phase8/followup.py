"""Secondary, frozen before inspecting full-data outcomes."""
from .stages import register,execute,specification,summarize
from .common import *
import sys
tasks=[]
for m in ('pe_plain','capacity','binary'):
    for seed in (42,43,44):
        c=specification('followup',m,'P1',seed,'long','ema')
        c.update(weighted=False,control='unet',promotion='secondary only, no changes to primary selection')
        tasks.append(c)
register(R/'followup_registry.json',tasks)
if '--run' in sys.argv:
    assert (R/'multiseed_summary.csv').exists()
    a=execute(tasks)
    table(R/'followup.csv',a)
    table(R/'followup_summary.csv',summarize(a,['model']))
