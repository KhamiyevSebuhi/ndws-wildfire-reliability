"""Matched three-epoch fine tuning of NDWS-only and mixed checkpoints on NDWS."""
from .ndws_32952_compare import OUT,BASE,MIX,read
from src.train import train
import yaml

if __name__=="__main__":
    for folder,source in [("fine",MIX),("control_fine",BASE)]:
        cfg=yaml.safe_load((BASE/"config.yaml").read_text())
        assert read(source/"metrics.json")["best_new_epoch"]>=1
        run=OUT/folder
        cfg.update(initial_weights=(source/"selected_by_ap_new"/"best.pt").as_posix(),
                   run_dir=run.as_posix(),learning_rate=.0001,epochs=3,patience=3)
        if (run/"metrics.json").exists():
            assert yaml.safe_load((run/"config.yaml").read_text())==cfg
            continue
        print(source,flush=True)
        train(cfg,resume=(run/"last.pt").is_file())
