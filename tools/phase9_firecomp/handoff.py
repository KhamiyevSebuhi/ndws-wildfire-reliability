from .score import *
def handoff():
 d=archive(True)
 out=P('handoff/phase9_sebuhi');out.mkdir(parents=True)
 for k in ('metrics.json','config.yaml'):
  shutil.copyfile(d/k,out/k);assert sha(d/k)==sha(out/k)
 records=rows(R/'per_run.csv')
 a=[r for r in records if r['seed']=='42' and r['name'] in ['F0_42','F1_42','extended_42','F2_42','F3_42']]
 table(out/'comparison.csv',a)
 report="""# Ferid • SegFormer-B0 • seed 42

The original metrics.json and config.yaml are unchanged. Both runs start from the same pinned ImageNet model. Validation is the same 1,877 NDWS tiles. Only the 7,532 additional training examples have neutral environmental channels. The original 14,979 training rows keep all duplicates.

| 30 epochs | Updates | Selected epoch | Overall AP | New AP | F1 (.5) | Recall at 1% |
|---|---:|---:|---:|---:|---:|---:|
| NDWS | 14040 | 9 | .26939 | .23193 | .07756 | 26.81% |
| Mixed | 21090 | 3 | .26170 | .22267 | .01536 | 25.66% |

The new-fire population requires raw previous zero and a valid target. Ranking uses restored FP32 probabilities. Recall uses floor(1% of all valid pixels), sharing boundary ties. F1 depends on score scale. Neither validation-selected result is an independent estimate.

Terminal AP at 14,040 updates was .22816 original versus .23396 in a resumed mixed fork. An independent fork reached .23462. GPU training is not bitwise deterministic. At 21,090 updates the continued original reached .21460 versus .21550 mixed. The primary result provides no basis to replace A1. The comparison CSV reports incremental wall seconds on continuation rows and total updates including their parent states.

Credit Huot et al., Next Day Wildfire Spread (https://arxiv.org/abs/2112.02447), and FireComp (https://huggingface.co/datasets/justuskarlsson/FireComp), both CC BY 4.0. FireComp masks were aggregated to the NDWS grid by the supplied package. No weights or datasets are included.
"""
 atomic(out/'summary.md',lambda f:f.write(report.encode()))
 checks=next(r for r in read(R/'archive_replay.json') if r['name']=='F1_42')
 save(out/'verification.json',dict(source=d.name,files=checks['files'],initial=checks['state'],decoder=checks['decoder'],sampler=checks['order'],fp32_ap=float(a[2]['ap']),fp16_cast_exact=True,train=22511,val=1877,official_test_access=False,package_sha256=read(R/'audit.json')['package']))
 sums=''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()))
 atomic(out/'SHA256SUMS.txt',lambda f:f.write(sums.encode()))
 path=out.parent/'ferid_segformer_firecomp_results.zip'
 with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):z.write(p,p.name)
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None and len(z.namelist())==6
  for p in out.iterdir():assert z.read(p.name)==p.read_bytes()
 print(sha(path),sha(out/'metrics.json'))
 save(R/'handoff.json',dict(archive=sha(path),metrics=sha(out/'metrics.json'),members=6))
if __name__=='__main__':handoff()
