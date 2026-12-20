"""Cross-check the published validation summary using only versioned CSV and JSON."""
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
FINAL = RESULTS / "phase10_final"


def rows(name):
    with (FINAL / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def one(records, **criteria):
    match, = [row for row in records if all(row[k] == v for k, v in criteria.items())]
    return match


def check(condition, label):
    if not condition:
        raise ValueError(label)


def verify():
    master = read(FINAL / "master.json")
    jobs = rows("inventory.csv")
    endpoints = rows("per_run.csv")
    counts = Counter(row["phase"] for row in jobs)
    check(counts == master["inventory"]["by_phase"] ==
          {"0-6": 25, "7": 44, "8": 51, "9": 27, "10": 10}, "phase counts")
    by_job = {(row["phase"], row["id"]): int(row["endpoints"]) for row in jobs}
    check(len(by_job) == len(jobs) == 157, "job identities")
    check(Counter((r["phase"], r["id"]) for r in endpoints) == by_job, "endpoint counts")
    check(len(endpoints) == 167, "endpoints")
    print("157 completed jobs, 167 primary endpoints")

    audit = read(FINAL / "audit.json")["domain"]
    previous = read(RESULTS / "phase9_firecomp/audit.json")["identity"][-1]
    n = audit["unique_pairs"] + sum(int(t["n"]) - 1 for t in rows("duplicates.csv"))
    check((n, n - previous, audit["unique_dates"], n - audit["unique_pairs"]) ==
          (17973, 10441, 661, 42) and audit["exact_previous_prefix"], "supplement")
    p1, p2 = rows("../phase7_feature_ablation/protocol_comparison.csv")[:2]
    check((int(p1["n"]), int(p2["n"]), int(p1["positive"]) - int(p2["positive"])) ==
          (14979, 14555, 73405), "duplication controls")

    for group, protocol, reference in [
        ("Standard U-Net", "P1 historical", ("0.31232", "0.26285")),
        ("density confirm bce3 constant", "P2", ("0.31202", "0.26418")),
    ]:
        sample = [t for t in endpoints if t["phase"] in ("0-6", "7") and
                  t["group"] == group and t["protocol"] == protocol and
                  not t["id"].startswith("fresh_")]
        check(sorted(t["seed"] for t in sample) == ["42", "43", "44"], group)
        values = tuple(f"{mean(float(t[k]) for t in sample):.5f}" for k in ("ap", "new_ap"))
        check(values == reference, group)
        print(group, *values)

    transfer = rows("transfer.csv")
    paired = rows("paired.csv")
    seeds = ("42", "43", "44", "101", "202", "303")
    scores = {arm: [one(transfer, seed=s, arm=arm) for s in seeds] for arm in ("T0", "T1", "T2")}
    for arm in scores:
        check(all(int(t["steps"]) == 6552 for t in scores[arm]), arm)
        print(arm, "six-seed AP", round(mean(float(t["ap"]) for t in scores[arm]), 5))
    for control in ("T0", "T1"):
        for metric in ("ap", "new_ap"):
            changes = []
            for i, seed in enumerate(seeds):
                diff = float(scores["T2"][i][metric]) - float(scores[control][i][metric])
                saved = one(paired, treatment="T2", reference=control, seed=seed)
                check(isclose(diff, float(saved[metric]), abs_tol=1e-12), seed)
                changes.append(diff)
            pooled = one(master["paired_summary"], treatment="T2", reference=control,
                         cohort="pooled descriptive")
            check(isclose(mean(changes), pooled[metric], abs_tol=1e-12), metric)
            if control == "T0":
                check(min(changes) > 0, metric)
            print("T2 minus", control, metric, "primary / additional / pooled",
                  *(f"{mean(g):+.5f}" for g in (changes[:3], changes[3:], changes)))

    for name in ("historical", "trio", "trio_A1"):
        row = one(rows("ensembles.csv"), group=name)
        other = one(master["ensembles"], group="P10 " + name)
        for k in ("ap", "new_ap", "recall_0.01", "f1"):
            check(float(row[k]) == other[k], name)
        print(name, *(f"{float(row[k]):.5f}" for k in ("ap", "new_ap")),
              f"{float(row['recall_0.01']):.2%}")
    selected = one(rows("comparison.csv"), name="expanded_42", policy="best")
    check(int(selected["steps"]) == 30870 and int(selected["epoch"]) == 10, "expanded A1")
    print("Expanded A1", *(f"{float(selected[k]):.5f}" for k in ("ap", "new_ap", "f1")),
          f"{float(selected['recall_0.01']):.2%}")


if __name__ == "__main__":
    verify()
