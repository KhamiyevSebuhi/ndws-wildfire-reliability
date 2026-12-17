from pathlib import Path
import json
from statistics import mean
p=Path('runs/wsts_h7')
models=['archive','standard','random','block','temporal']
modes=['clean','random','block','temporal']
def read(g,c,m,i=0):
    return json.loads((p/'results'/str(g)/f'{c}_{m}_{i}.json').read_text())
def table(title,cols,rows):
    print('\n## '+title+'\n')
    print('| '+' | '.join(cols)+' |')
    print('|'+'---|'*len(cols))
    for row in rows:
        print('| '+' | '.join(map(str,row))+' |')
def summary(c,m,groups,metric='ap'):
    n=3 if c=='2023_remaining' and m!='clean' else 1
    data=[read(g,c,m,i) for g in groups for i in range(n)]
    assert all(d['audit']==data[i%n]['audit'] for i,d in enumerate(data))
    assert len({d['pooled'][a]['positives'] for d in data for a in models})==1
    fmt='.6f' if metric=='ap' else '.1f'
    return [format(mean(d['pooled'][a][metric] for d in data),fmt) for a in models]
def report():
    print("""# H7 Missing observation training

Primary AP-new uses valid new pixels beyond five pixels from current detections with no detection at that pixel in the preceding four days. All comparisons use the original scoring region, labels and crop. Results use previously examined development cohorts.

Train the fixed-band model on 566 windows from 95 events for 680 updates with batches of eight, dropout 0.15 and the same cosine schedule. Select by clean 2018 validation AP within 5% of minimum weighted BCE. Archive is the retained baseline. Standard uses H5 unaveraged reruns. Each alternative attempts masking on 25% of training draws. Random removes each current detection with probability 0.25. Block hides a 32 by 32 area around a random detection, adjusted at the crop edge. Temporal clears one of four historical days. Recompute current proximity and clear hidden detection times. Missing observations have no separate indicator.

Each stress condition attempts masking on every window using identical draws across models. Severity differs. In the first additional 2023 block draw 101 of 191 windows lose all current detections. These simulations do not establish performance under real clouds. The primary cohort has 877 positive pixels. Average metrics over two three-seed ensembles and three mask draws per stress condition, one clean evaluation per ensemble. Hits use 29,975 alerts. Distant hits beyond 15 pixels share that budget.""")
    cols=['Input',*models]
    for metric in ['ap','hits','far_hits','far_alerts']:
        table('Additional 2023 '+metric,cols,([m,*summary('2023_remaining',m,[0,1],metric)] for m in modes))
    table('Transfer AP by seed group A (42-44) and B (45-47)', ['Cohort',*cols],
          ([c+' '+label,m,*summary(c,m,[g])] for c in ['2023_remaining','validation','2023_original','2022','2016'] for g,label in enumerate('AB') for m in modes))
    table('Event folds with seed 48', ['Input','AP aggregation',*models],
          ([m,k,*[f"{v:.6f}" for v in values]] for m in modes for k in ['pooled','mean','drop']
           for values in [[read('cv','cv',m)[k][a]['ap'] if k=='pooled' else read('cv','cv',m)[k][a] for a in models]]))
    print('\nMean weights the three held folds equally. Drop excludes the event with most positives from pooled predictions.')
    table('Additional 2023 paired AP differences against archive, 95% event bootstrap intervals, first draw only (2000 resamples)', ['Group','Input',*models[2:]],
          ([label,m,*[' to '.join(f'{x:+.6f}' for x in read(g,'2023_remaining',m)['pooled'][a]['ci_archive']) for a in models[2:]]] for g,label in enumerate('AB') for m in modes))
    train=json.loads((p/'training.json').read_text())
    rows=[]
    for a in models[1:]:
        runs=[train[f'seed_{i}'][a] for i in range(42,48)]
        selected=[next(v for v in r['curve'] if v['step']==r['selected']) for r in runs]
        rows.append([a,', '.join(str(i) for i,r in enumerate(runs,42) if r['warning']),sum(train[f'fold_{i}'][a]['warning'] for i in range(3)),*[f"{mean(v[s]['ap'] for v in group):.6f}" for group in [selected,[r['curve'][-1] for r in runs]] for s in ('train','val')]])
    table('Mean individual AP and late divergence',['Training','Flagged seeds','Flagged folds','Selected train','Selected val','Final train','Final val'],rows)
    print("""
A warning means train AP improved while validation AP fell or train BCE improved while validation BCE worsened over the final interval. Four checkpoints give limited resolution. Selection uses validation, so selected validation AP can be optimistic.

Reproduce with saved controls and data by running python -m docs.wsts_h7, python -m docs.wsts_h7_eval and python -m docs.wsts_h7_repeat in order. [Training curves](../runs/wsts_h7/training.json) and [evaluations](../runs/wsts_h7/results/).""")
if __name__=='__main__':
    report()
