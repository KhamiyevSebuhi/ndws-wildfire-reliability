"""Compare identical fine-tuning pools with and without masked-day initialization."""
import json
import numpy as np
from .wsts_ssl_expanded import EXP, OLD, OUT
from .wsts_v1_count_pairs_eval import (evaluate, CONTROL, BANDS, GraphUNet, BandGraph,
    DATA,WIND,NEW_2023,DATA_2023,DATA_2022,DATA_2016)


if __name__=="__main__":
    training = json.loads((OUT/"training.json").read_text())
    training["bands"] = json.loads((BANDS/"training.json").read_text())["variants"]["bands"]
    models = [("v1",CONTROL/"dropout",GraphUNet),("bands",BANDS/"bands",BandGraph),
              ("ssl566",OLD/"masked_day",GraphUNet),("v1_798",EXP/"plus_40",GraphUNet),
              ("ssl798_to566",OUT/"ssl798_to566",GraphUNet),("ssl798",OUT/"ssl798",GraphUNet)]
    cases = {"validation":(DATA,WIND,2018),"2023_remaining":(NEW_2023,NEW_2023,2023),
             "2023_original":(DATA_2023,DATA_2023,2023),"2022":(DATA_2022,WIND,2022),
             "2016":(DATA_2016,DATA_2016,2016)}
    refs = {"ssl798_to566":["ssl566"],"ssl798":["v1_798","ssl798_to566"]}
    results = {}
    for name,case in cases.items():
        row = evaluate(name,*case,training,models=models,extra_references=refs)
        for key,root,ref in (("v1_798",EXP,"plus_40"),("ssl566",OLD,"masked_day")):
            prior = json.loads((root/"evaluation.json").read_text())
            np.testing.assert_allclose(row[key]["ap"],prior[name][ref]["ap"],atol=1e-8)
        results[name] = row
        (OUT/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))
