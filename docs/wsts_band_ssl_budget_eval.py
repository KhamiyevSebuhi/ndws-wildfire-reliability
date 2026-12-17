"""Evaluate both 1020-update protocols and the existing 680-step control."""
import json
from .wsts_band_ssl_budget import OUT
from .wsts_exposure_eval import evaluate, BANDS

if __name__=="__main__":
    baseline = json.loads((BANDS/"training.json").read_text())["variants"]["bands"]
    roots = {"566":BANDS/"bands","direct":OUT/"direct","ssl":OUT/"ssl"}
    evaluate(OUT,roots,("566","direct"),baseline)
