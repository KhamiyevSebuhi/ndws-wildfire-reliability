"""Collect the archived research checks even without private local artifacts."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.setdefault("ASTRA_SOURCE", str(ROOT)))

# Only skip the tests that need unpublished inputs when those inputs are absent.
LOCAL_INPUTS = {
    "phase8_multistream": {
        "test_unknown_and_alignment": SOURCE / "data/processed/stats.json",
    },
    "phase9_firecomp": {
        "test_source_order": ROOT / "firecomp_ndws_masks.npz",
        "test_order_and_validation": ROOT / "data/ndws_firecomp_mixed/val_x.npy",
        "test_sampler": ROOT / "data/ndws_firecomp_mixed/train_x.npy",
        "test_smoke_evidence": SOURCE / "runs/phase5f/preflight.json",
    },
    "phase10_final": {
        "test_counts": ROOT / "data/ndws_firecomp_32952/train_x.npy",
        "test_data": ROOT / "firecomp_ndws_masks_32952.npz",
        "test_suffix": ROOT / "runs/phase10_final/T2_42/config.json",
        "test_handoff": ROOT / "handoff/ferid_segformer_firecomp_32952_results.zip",
    },
}


def pytest_runtest_setup(item):
    inputs = LOCAL_INPUTS.get(item.path.parent.name, {})
    path = inputs.get(item.name.split("[")[0])
    if path is not None and not path.is_file():
        pytest.skip(f"Requires local research artifact {path.name}")
