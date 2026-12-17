import numpy as np
from docs.wsts_ssl_replicate_eval import breakdown


def test_event_counts_keep_global_budget_and_strict_distance():
    scores = np.zeros(400)
    scores[:5] = [1,.9,.8,.7,.6]
    truth = np.ones(400,dtype=bool)
    truth[1] = False
    proximity = np.ones(400)
    proximity[:5] = [1/17,0,1/16,1/20,0]
    event = np.zeros(400,dtype=int)
    event[2:4] = 1
    result = breakdown(scores,proximity,truth,np.arange(400),event,["a","b","c"])
    assert result["a"] == dict(positives=2, alerts=2, hits=1)
    assert result["b"] == dict(positives=1, alerts=1, hits=1)
    assert result["c"] == dict(positives=0, alerts=0, hits=0)
