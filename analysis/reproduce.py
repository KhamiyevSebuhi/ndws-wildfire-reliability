"""Recompute the paper's two-ensemble comparison from frozen validation pixels."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from .comparison import audit, evaluate_maps, original_inputs
from .inputs import digest
from .refresh import OUT

BUNDLE = Path(__file__).with_name("validation.npz")
SHA256 = "608c47e9328730d22789a231b696aaf0b209297b4a39002fafc3dee03521cad0"


def load_bundle(path, hashes):
    """Verify the archive before loading and the two original NPY files after decoding."""
    if digest(path) != SHA256:
        raise ValueError("Wrong validation.npz SHA-256. Restore the original validation bundle.")
    with np.load(path, allow_pickle=False) as data:
        inputs = dict(data)
    for name in ("NDWS_v1", "trio_A1"):
        buf = io.BytesIO()
        np.save(buf, inputs[name], allow_pickle=False)
        if hashlib.sha256(buf.getbuffer()).hexdigest() != hashes[name]:
            raise ValueError(f"Prediction hash mismatch: {name}")
    return inputs


def check_record(actual, expected, path="comparison"):
    """Require the full published structure. Counts are exact, floats use absolute tolerance."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{path}: different fields")
        return sum(check_record(actual[k], v, f"{path}.{k}") for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path}: different array length")
        return sum(check_record(actual[i], v, f"{path}[{i}]") for i, v in enumerate(expected))
    if isinstance(expected, float):
        if (type(actual) not in (int, float) or not math.isfinite(actual)
                or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f"{path}: {actual} vs {expected}")
        return 1
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{path}: {actual} vs {expected}")
    return int(type(expected) is int)


def print_results(record):
    print(f"\nNDWS validation: {record['fit']} fit / {record['assessment']} assessment tiles")
    for name, model in record["models"].items():
        m = model["assessment"]
        recall = model["strata"]["distance/over_5px"]["recall"]
        print(f"{name}: AP {m['ap']:.5f}, F1 {m['selected_f1']:.5f}, "
              f"distant AP {m['far_ap']:.5f}, distant recall {recall:.2%}, "
              f"Brier {m['raw_brier']:.6f} -> {m['scaled_brier']:.6f}")
    rows = {(r["group"], r["reserve"]): r for r in record["models"]["trio_A1"]["budgets"]
            if r["budget"] == .02}
    far = "location/outside/over_5px"
    lost = rows["overall", 0]["tp"] - rows["overall", .1]["tp"]
    print(f"Four-model ensemble, 2% alerts, 0% -> 10% reserve: "
          f"{rows[far, 0]['tp']:g} -> {rows[far, .1]['tp']:g} of {rows[far, 0]['fires']} "
          f"distant outer detections, {lost:g} fewer correct alerts overall.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-originals", type=Path, metavar="TRIO_NPY",
                        help="Also reconstruct all inputs from the original local NDWS files.")
    args = parser.parse_args()
    expected = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
    inputs = load_bundle(BUNDLE, expected["prediction_sha256"])
    reference = expected["release_metrics"]
    if args.check_originals:
        raw, reference = original_inputs(args.check_originals)
        if inputs.keys() != raw.keys():
            raise ValueError("Different validation inputs")
        for key, value in inputs.items():
            np.testing.assert_array_equal(value, raw[key], err_msg=key, strict=True)
        print("All inputs match the original files.", flush=True)
    record = evaluate_maps(inputs, reference)
    audit(record)
    # Normalize NumPy scalars exactly as in the original JSON export.
    count = check_record(json.loads(json.dumps(record, allow_nan=False)), expected)
    print_results(record)
    print(f"Verified {count} numeric values against results/reliability/comparison.json.")


if __name__ == "__main__":
    main()
