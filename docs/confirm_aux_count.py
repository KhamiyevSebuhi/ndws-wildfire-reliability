"""Run the paired auxiliary-count confirmation from the repository root."""

import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import yaml


ROOT = Path("runs/aux_count_confirmation")
TRAIN_CONFIGS = {
    "baseline": Path("configs/unet_focal_distance_checkpoint_audit.yaml"),
    "aux_count": Path("configs/unet_focal_distance_aux_count.yaml"),
}
FIRST_PAIR = (Path("runs/unet_focal_distance_checkpoint_audit"), Path("runs/unet_focal_distance_aux_count"))


def read_metrics(run):
    return json.loads((run / "metrics.json").read_text(encoding="utf-8"))


def train_run(name, seed):
    cfg = yaml.safe_load(TRAIN_CONFIGS[name].read_text(encoding="utf-8"))
    run = ROOT / f"{name}_seed_{seed}"
    cfg.update(seed=seed, run_dir=run.as_posix())
    config_path = ROOT / f"{run.name}.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if (run / "metrics.json").is_file() and len(read_metrics(run)["history"]) == cfg["epochs"]:
        return run
    resume = ["--resume"] if (run / "last.pt").is_file() else []
    print(f"Training {name}, seed {seed}.", flush=True)
    subprocess.run([sys.executable, "-u", "-m", "src.train", "--config", str(config_path), *resume],
                   check=True)
    return run


def summarize_pair(seed, runs, expected_holdout):
    metrics = [read_metrics(run) for run in runs]
    if any(metric["holdout_tiles"] != expected_holdout for metric in metrics):
        raise ValueError(f"Seed {seed} uses a different held-out validation partition.")
    baseline, aux_count = (metric["holdout_ap_new"]["selected_by_ap_new"] for metric in metrics)
    return {"seed": seed, "baseline_ap_new": baseline, "aux_count_ap_new": aux_count,
            "delta_ap_new": aux_count - baseline}


def write_summary(pairs):
    summary = {
        "pairs": pairs,
        "mean_baseline_ap_new": mean(pair["baseline_ap_new"] for pair in pairs),
        "mean_aux_count_ap_new": mean(pair["aux_count_ap_new"] for pair in pairs),
        "mean_paired_delta_ap_new": mean(pair["delta_ap_new"] for pair in pairs),
    }
    temporary = ROOT / "summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ROOT / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    holdout = read_metrics(FIRST_PAIR[0])["holdout_tiles"]
    pairs = [summarize_pair(42, FIRST_PAIR, holdout)]
    write_summary(pairs)
    for seed in (43, 44):
        runs = [train_run(name, seed) for name in TRAIN_CONFIGS]
        comparison = ROOT / f"seed_{seed}_holdout.txt"
        with comparison.open("w", encoding="utf-8") as output:
            subprocess.run([sys.executable, "-u", "-m", "src.evaluate_spread", "--checkpoint-holdout",
                            *(str(run) for run in runs)], stdout=output, check=True)
        pairs.append(summarize_pair(seed, runs, holdout))
        write_summary(pairs)


if __name__ == "__main__":
    main()
