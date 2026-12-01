"""One-command reproduction of the whole pipeline.

    python -m src.reproduce               # data -> tests -> EDA -> baselines -> every configs/*.yaml model
    python -m src.reproduce --final-test  # + the one-time test evaluation (day 7 / final check)
    python -m src.reproduce --skip-train  # only Səbuhi's part (fast)

Steps are skipped automatically when their input is missing (e.g. no src/train.py yet).
If data/raw has no TFRecords, they are downloaded first (~2.2 GB, see src/download_data.py).
"""

import argparse
import subprocess
import sys
from pathlib import Path

PY = sys.executable


def run(args):
    print(f"\n=== {' '.join(args)}", flush=True)
    subprocess.run([PY, *args], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--force-prepare", action="store_true", help="re-convert the data even if it exists")
    a = p.parse_args(argv)

    if not any(Path("data/raw").rglob("*.tfrecord*")):
        run(["-m", "src.download_data"])
    if a.force_prepare or not Path("data/processed/stats.json").exists():
        run(["-m", "src.prepare_data"])
    run(["-m", "pytest", "-q", "tests"])
    run(["-m", "src.eda"])
    run(["-m", "src.baselines", "--config", "configs/baselines.yaml"])

    model_cfgs = sorted(c for c in Path("configs").glob("*.yaml") if c.name != "baselines.yaml")
    if not a.skip_train and Path("src/train.py").exists():
        for cfg in model_cfgs:
            run(["-m", "src.train", "--config", str(cfg)])
    elif model_cfgs and not a.skip_train:
        print("[reproduce] src/train.py not found yet - skipping model training")

    if a.final_test:
        run(["-m", "src.baselines", "--config", "configs/baselines.yaml", "--final-test"])
        if Path("src/evaluate.py").exists():
            run(["-m", "src.evaluate", "--split", "test"])
    print("\n[reproduce] done. Tables: results/, figures: report/figures/")


if __name__ == "__main__":
    main()
