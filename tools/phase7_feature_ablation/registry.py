from .models import CONTROLS
from .common import *
screen=list(CONTROLS)
def spec(stage,model,seed=42,protocol='internal',loss='bce3',schedule='constant',blocks=5):
 name=f'{stage}_{protocol}_{model}_{loss}_{schedule}_{seed}'
 return dict(id=name,stage=stage,model=model,control=CONTROLS[model] or ('unet' if model!='unet' else 'self'),protocol=protocol,seed=seed,loss=loss,scheduler=schedule,blocks=blocks,updates_per_block=381 if protocol=='internal' else 468,batch_size=32,optimizer='AdamW',lr=.001,weight_decay=.0001,initialization='torch manual seed, scratch',inputs='12 normalized NDWS, observed fire pooling inside density and propagate',changed_variables=stage+' '+model+' '+loss+' '+schedule+' '+protocol,hypothesis={'screen':'H5 H6 and sampling ablations','recipe':'fixed loss or cosine sensitivity','confirm':'H2 H3 H4 H5','native':'P2 stats effect','ablate':'component contribution' }[stage],primary='terminal pooled AP',secondary=['new AP','recall at 1%','F1'],selection='terminal for comparisons, save first strict max for reference',expected_mib=4800,promotion='development rank under preregistration margins',rejection='report all including failed margin',precision='fp32')
def enroll():
 reg=[spec('screen',m) for m in screen]
 for model in screen:
  reg.extend([spec('recipe',model,loss='focal'),spec('recipe',model,schedule='cosine')])
  for seed in [42,43,44]:
   for protocol in ['P1','P2']:
    reg.append(spec('confirm',model,seed,protocol,blocks=14))
  reg.append(spec('native',model,42,'P2native',blocks=14))
  reg.append(spec('ablate',model,42,'P1',blocks=14))
 save(R/'experiment_registry.json',dict(historical='historical_queue.json',conditional_templates=reg,execution='screen all, recipe and confirm only U-Net and single leading candidate, ablate only matched control when distinct, native U-Net and leader'))
if __name__=='__main__':enroll()

