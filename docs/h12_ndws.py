"""H1.2 fixed protocol. One dropout strength, three paired NDWS seeds."""
import torch
import yaml
from .h11_ndws import OUT, SEEDS, cached_data, config, training

ROOT = OUT / "h12_ndws"
def directory(seed,h1):
    return ROOT / f"{'h1' if h1 else 'base'}_{seed}"

def settings(seed,h1):
    return dict(config(seed,h1), spatial_dropout=0.15, run_dir=directory(seed,h1).as_posix())

if __name__ == "__main__":
    torch.set_num_threads(3)
    training.make_loaders = cached_data()
    for seed in SEEDS:
        for h1 in (False,True):
            folder = directory(seed,h1)
            cfg = settings(seed,h1)
            print(folder,flush=True)
            if not (folder/"metrics.json").is_file():
                training.train(cfg,resume=(folder/"last.pt").is_file())
            assert yaml.safe_load((folder/"config.yaml").read_text()) == cfg
