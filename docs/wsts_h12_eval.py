"""Score H12 and the archived and matched controls with H11 budgets."""
import sys
from .wsts_h10_eval import evaluate, CASES
from .wsts_h12 import OUT, MODES, checkpoint


if __name__ == "__main__":
    for group in sys.argv[1:] or ("cv", "0", "1"):
        for cohort in (["cv"] if group == "cv" else CASES):
            evaluate(group, cohort, output=OUT, modes=MODES,
                     checkpoint=checkpoint, reference="hybrid")
