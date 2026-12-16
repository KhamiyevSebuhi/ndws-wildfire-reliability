"""Optional comparison with Huot et al. (2022), Table II.

Reads existing metrics.json files only. It never runs inference, selects a
threshold, or opens the held-out test data.
"""

import argparse
import csv
import json
from pathlib import Path


# Percentages in Table II, converted to fractions for comparison with our metrics.
PAPER = {
    "neural_network": {"auc_pr": .284, "precision": .336, "recall": .431},
    "random_forest": {"auc_pr": .225, "precision": .263, "recall": .469},
    "logistic_regression": {"auc_pr": .198, "precision": .325, "recall": .353},
    "persistence": {"auc_pr": .115, "precision": .357, "recall": .273},
}
DEFAULT_MAP = {
    "persistence": "persistence",
    "logreg": "logistic_regression",
    "logreg_nbr": "logistic_regression",
    "phase4_unet_focal_fp32_seed42": "neural_network",
    "phase4_unet_focal_fp32_seed43": "neural_network",
    "phase4_unet_focal_fp32_seed44": "neural_network",
}
SOURCE = "https://arxiv.org/pdf/2112.02447#page=10"
FIELDS = ["run", "paper_model", "split", "our_auc_pr", "paper_auc_pr",
          "our_precision", "paper_precision", "our_recall", "paper_recall"]


def comparison_rows(runs_dir, split, model_map):
    rows = []
    for run, paper_model in model_map.items():
        path = Path(runs_dir) / run / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing run metrics: {path}")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if split not in metrics:
            raise ValueError(f"{path} has no {split!r} metrics; run the normal evaluation first")
        actual, reference = metrics[split], PAPER[paper_model]
        rows.append({
            "run": run, "paper_model": paper_model, "split": split,
            **{f"our_{key}": actual[key] for key in ("auc_pr", "precision", "recall")},
            **{f"paper_{key}": reference[key] for key in ("auc_pr", "precision", "recall")},
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--map", action="append", metavar="RUN=PAPER_MODEL",
                        help="override/add a run mapping; paper models: " + ", ".join(PAPER))
    args = parser.parse_args(argv)
    model_map = DEFAULT_MAP.copy()
    for item in args.map or []:
        if "=" not in item:
            parser.error("--map must be RUN=PAPER_MODEL")
        run, paper_model = item.split("=", 1)
        if not run or paper_model not in PAPER:
            parser.error(f"invalid --map {item!r}; paper model must be one of {', '.join(PAPER)}")
        model_map[run] = paper_model

    rows = comparison_rows(args.runs_dir, args.split, model_map)
    output = Path(args.results_dir) / f"huot2022_benchmark_{args.split}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output} ({len(rows)} runs). Paper: {SOURCE}")
    if args.split == "val":
        print("Exploratory only: paper Table II is on its test split, not this validation split.")
    print("Paper PR-AUC convention and decision thresholds are not fully specified; values are contextual references.")


if __name__ == "__main__":
    main()
