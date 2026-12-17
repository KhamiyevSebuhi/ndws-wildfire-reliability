"""H11 paired evaluation including an identical far-alert budget."""
import sys
from .wsts_h10_eval import evaluate, CASES
from .wsts_h11 import OUT, WEIGHTS, checkpoint


if __name__=="__main__":
    for group in sys.argv[1:] or ("cv","0","1"):
        for cohort in (["cv"] if group=="cv" else CASES):
            evaluate(group,cohort,output=OUT,modes=WEIGHTS,checkpoint=checkpoint,reference="0.25")
