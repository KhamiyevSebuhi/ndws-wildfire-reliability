"""Repeat the additional 2023 perturbations with two independent mask draws."""
import sys
from .wsts_h7_eval import run,CASES,MODES,load

if __name__=="__main__":
    path,wind,year = CASES["2023_remaining"]
    data = load(path,(year,),len(list(path.glob(f"{year}_fire_*.npz"))),wind)
    for group in sys.argv[1:] or ["0","1"]:
        for repeat in (1,2):
            for mode in MODES:
                run(group,"2023_remaining",mode,repeat,data)
