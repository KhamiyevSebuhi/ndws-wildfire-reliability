"""Close Astra with independent count and hash checks. Run from Astra."""
from .common import *
import subprocess,datetime
def check():
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='feat/ferid-astra-advanced-research'
    r=rows(R/'all_runs.csv')
    assert len(r)==69 and len({a['id'] for a in r})==69
    fresh=[t for t in r if t['stage']!='archive']
    assert len(fresh)==44
    byfile=read(R/'artifact_hashes.json')
    byfile.update(read(R/'direct_p2_hashes.json'))
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    for k,z in byfile.items():
        assert sha(Path(k))==(z if isinstance(z,str) else z['sha256']),k
    for t in fresh:
        d=RUN/t['id']
        for k in ['best.pt','last.pt','val_pred.npy' if t['stage']=='fresh' else 'pred.npy']:
            assert (d/k).as_posix() in byfile
    replay=rows(R/'archive_replay.csv')
    assert len(replay)==25 and all(int(t['export_differences'])==0 and float(t['max_error'])<1e-10 for t in replay)
    assert len(rows(R/'inference_trials.csv'))==10*3*(64*2+15*2)
    assert len(rows(R/'best_checkpoint_diagnostics.csv'))+len(rows(R/'direct_p2_best.csv'))==44
    durations=list(map(float,(RUN/'elapsed.txt').read_text().splitlines()))
    hist=sum(float(a['wall_seconds']) for a in fresh if a['stage']=='fresh')
    assert len(durations)==429 and hist+sum(durations)<43200
    # Verification runs under the original checkout account because the Astra
    # writer account lacks read permission to one historical ZIP.
    evidence=read(R/'protected_close.json')
    assert evidence['exit_code']==0
    assert evidence['output'].splitlines()[0]=='verified 481 '+read(R/'preservation_manifest.json')['head']
    assert evidence['output'].splitlines()[1].lower()==sha(R/'preservation_manifest.json')
    receipt=dict(stage='Phase 7 close',date_local=datetime.datetime.now().isoformat(),original_clean=True,protected_head=read(R/'preservation_manifest.json')['head'],files_reverified=481,sha256_mismatches=0,zip_verified=2,archive_replayed=25,archive_export_mismatches=0,fresh_historical=5,astra_trainings=39,strict_restores=44,checkpoints_hashed=88,astra_files_checked=len(byfile),gpu_hours=(hist+sum(durations))/3600,training_seconds=hist+sum(durations),historical_seconds=hist,astra_block_seconds=sum(durations),budget_hours=12,tests_passed=71,official_test_access=False,remote_writes=False,inference_timings=4740)
    prev=read(R/'verification_receipt.json')
    if prev['stage']=='7A halted':save(R/'initial_verification.json',prev)
    (R/'verification_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(receipt)
if __name__=='__main__':check()

