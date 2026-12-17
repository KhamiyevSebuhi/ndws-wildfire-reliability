"""Recheck both controls, including per-seed weight correction for counts."""
import json
import numpy as np
from .wsts_band_count_light import OUT, PRIOR
from .wsts_exposure_eval import evaluate, BANDS


def main():
    roots = {"bands":BANDS/"bands","bands_count":PRIOR/"bands_count","light":OUT/"light"}
    evaluate(OUT,roots,("bands","bands_count"))
    old = json.loads((PRIOR/"evaluation.json").read_text())
    new = json.loads((OUT/"evaluation.json").read_text())
    for name,row in new.items():
        for key in ("bands","bands_count"):
            ref = old[name][key]
            np.testing.assert_allclose(row[key]["ap"],ref["ap"],atol=1e-8)
            np.testing.assert_allclose(row[key]["counts"]["mae"],ref["counts"]["mae"],atol=1e-6)
            assert row[key]["hits"]==ref["top_1pct_hits"]
    print("Both saved controls reproduced across all cohorts.")


if __name__=="__main__":
    main()
