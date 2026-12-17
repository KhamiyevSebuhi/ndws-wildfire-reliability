"""Count available graph sources by window on the additional 2023 cohort."""
import json
import numpy as np
from .wsts_full_distance import NEW_2023, load, far_mask, past_fire, verify_sample
from .wsts_fire_graph import OUT

if __name__ == "__main__":
    manifest,_ = verify_sample()
    data = load(NEW_2023,(2023,),len(manifest["sample"]),NEW_2023,False)
    x,y,_ = data
    active = x[:,0].reshape(len(y),16,8,16,8).any((2,4)).sum((1,2))
    pos = (y==1) & far_mask(data) & ~past_fire(data)
    assert len(y)==191 and pos.sum()==877
    result = {}
    for k in range(1,5):
        subset = np.minimum(active,4)==k
        result[k] = {"windows":int(subset.sum()), "positives":int(pos[subset].sum())}
    print(result)
    (OUT/"source_counts.json").write_text(json.dumps(result,indent=2))
