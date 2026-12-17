"""Train both H1 runs with the same seed and a fixed 10-epoch comparison window."""
from pathlib import Path
import sys
import yaml
from src.train import train

def launch(name, config, destination):
    cfg = yaml.safe_load(Path(config).read_text())
    run = Path(destination)/('h1_'+name)
    cfg.update(encoder_fusion="fire_environment_gate", epochs=10, patience=10,
               data_dir="data/"+("processed" if name=="ndws" else "ndws_firecomp_32952"),
               run_dir=run.as_posix())
    if (run/"metrics.json").exists():
        assert yaml.safe_load((run/"config.yaml").read_text())==cfg
        return
    train(cfg,resume=(run/"last.pt").exists())

if __name__=="__main__":
    for name in sys.argv[1:] or ["mixed","ndws"]:
        assert name in ("mixed","ndws")
        launch(name,"runs/unet_focal_distance_aux_count/config.yaml","runs/ndws_32952_audit")
