# Component effects

Development AP at seeds 42 and 43 averaged .45206 on ordinary U-Net. Expansion weighting fell to .43917 and three readouts to .43570. Separate late decoders reached .45596 with weighting, beating the same loss alone by .01679 and comparable generic capacity (.44490). Ordinary-loss PE reached .46704. EMS .46932 exceeded unconstrained input mixing .46232. These development effects include substantial seed variation.

On P1, ordinary PE lost .00497 versus U-Net and .00204 versus ordinary capacity. PE's seed range .26584–.29929 exposes its instability. The near-matched mixer exceeded EMS by .00276. Binary previous state gained .00446 against the signed control, with small-tile AP falling .00665. Inputs carry identical source variables. No evidence supports extra derived channels. [Paired effects](../../results/phase8_multistream/ablation_results.csv) include both stages.
