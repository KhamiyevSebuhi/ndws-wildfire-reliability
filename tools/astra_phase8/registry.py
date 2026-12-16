"""Conditional templates resolved only using development results."""
from .common import *
FP="22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d"
RECIPES={'standard':('bce3',.001,14),'focal':('focal',.001,14),
         'lower':('bce3',.0005,14),'long':('bce3',.001,21)}
ARMS={
 'unet':('unet',False,'shared optimized reference'),
 'binary':('unet',False,'does retaining the previous unknown state help?'),
 'strata':('unet',True,'extra gradient mass for observed expansion positives'),
 'heads':('strata',True,'do separate readouts help?'),
 'pe':('heads',True,'do specialized decoding paths help?'),
 'capacity':('strata',True,'does matched generic decoder capacity explain PE?'),
 'pe_plain':('unet',False,'decoder without specialized supervision'),
 'ems':('mixed',False,'does modality grouping improve over generic fusion?'),
 'mixed':('unet',False,'do projection and modulation help by themselves?')}
def specification(stage,model,protocol,seed,recipe,policy):
    loss,lr,blocks=RECIPES[recipe]
    control,stratified,hyp=ARMS[model]
    if stage=='opt':
        control='standard raw'
        hyp='stability from EMA, loss, lower rate or longer schedule'
    return dict(id=f'{stage}_{protocol}_{model}_{recipe}_{seed}',stage=stage,model=model,control=control,
        hypothesis=hyp,protocol=protocol,seed=seed,recipe=recipe,loss=loss,weighted=stratified,lr=lr,
        blocks=blocks,batch=32,block_steps=468,updates=468*blocks,presentations=14976*blocks,
        input='11 train-normalized plus '+('binary detection' if model=='binary' else 'raw previous -1,0,1'),
        optimizer='AdamW',decay=.0001,schedule='block cosine to 10%',initialization='scratch torch seed',
        policy=policy,selection='terminal only. Dev peaks diagnostic',precision='FP32 cuDNN TF32 on',
        primary='AP',secondary=['new_ap','recall_0.01','f1','far','small'],fingerprint=FP,
        estimated_seconds=blocks*(22 if model in ('ems','pe','pe_plain','mixed') else 17),
        expected_peak_mib=4800,promotion='preregistration.md paired rule',rejection='report all failures and no substitution')
def main():
    old=read(R/'preservation_manifest.json')
    budget=43200-old['previous_seconds']
    assert budget>34000
    save(R/'compute_budget.json',dict(total_seconds=43200,previous_seconds=old['previous_seconds'],
         remaining_at_start=budget,phase8_guard=21000,code_freeze_guard='2026-12-17T23:00:00+04:00'))
    runs=[specification('opt','unet','fit',s,k,'both') for k in RECIPES for s in (42,43)]
    save(R/'experiment_registry.json',dict(recipes=RECIPES,arms=ARMS,initial=runs,selection='preregistration.md',
        dependencies=['screen_registry.json','final_registry.json'],design='resolve recipe then architecture using fit/dev only'))
if __name__=='__main__':main()

