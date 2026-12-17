"""Matched NDWS + FireComp continuation. All inputs, optimizer steps and seeds are paired."""
from .ndws_32952_compare import MIX,OUT,read
from src.train import train
import yaml

if __name__=="__main__":
    for graph in (True,False):
        cfg=yaml.safe_load((MIX/"config.yaml").read_text())
        assert read(MIX/"metrics.json")["best_new_epoch"]==4
        run=OUT/("graph_mixed" if graph else "plain_mixed")
        cfg.update(initial_weights=(MIX/"selected_by_ap_new"/"best.pt").as_posix(),
                   run_dir=run.as_posix(),learning_rate=.0001,epochs=3,patience=3)
        if graph:
            cfg.update(ndws_band_context=True,graph_lr=.001)
        if (run/"metrics.json").exists():
            assert yaml.safe_load((run/"config.yaml").read_text())==cfg
            continue
        print(run,flush=True)
        train(cfg,resume=(run/"last.pt").is_file())
