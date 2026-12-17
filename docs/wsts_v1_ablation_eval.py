"""Evaluate additional V1 variants with matched three-seed controls."""
from .wsts_v1_ablation import V1Ablation, MODES, OUT
from .wsts_v1_variants_eval import main

if __name__ == "__main__":
    main(modes=MODES, model_factory=V1Ablation, output=OUT)
