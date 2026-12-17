"""Exploratory comparison after inspecting validation trajectories."""
import json
import shutil
from .wsts_v1_ssl import CONTROL, OUT, SEEDS, datasets, combine, evaluate_all


def main():
    _,val = datasets()
    root = OUT/"diagnostic"
    original = json.loads((OUT/"training.json").read_text())
    variants = {}
    for name,source,meta,step in [
        ("baseline340",CONTROL/"dropout",original["control"],340),
        ("baseline680",CONTROL/"dropout",original["control"],680),
        ("ssl340",OUT/"masked_day",original["variants"]["masked_day"],340)]:
        rows = {seed:dict(meta["seeds"][str(seed)],selected=step) for seed in SEEDS}
        for seed in SEEDS:
            dest = root/name/f"seed_{seed}"
            dest.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(source/dest.name/f"step_{step}.pt",dest/"best.pt")
        variants[name] = dict(validation=combine(rows,source,val))
    report = dict(control=original["control"],variants=variants,winner="exploratory only")
    (root/"training.json").write_text(json.dumps(report,indent=2))
    evaluate_all(root)


if __name__=="__main__":
    main()
