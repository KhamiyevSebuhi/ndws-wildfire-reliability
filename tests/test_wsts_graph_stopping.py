from docs.wsts_graph_replication import early


def curve(*values):
    return [{"step":170*(i+1),"val":{"ap":v}} for i,v in enumerate(values)]


def test_stopping_ignores_warmup_and_later_rebound():
    assert early(curve(.9,.2,.1,.8))==340
    assert early(curve(.1,.2,.4,.3))==510


def test_stopping_ties_and_increasing_curves():
    assert early(curve(.9,.1,.1,.3))==340
    assert early(curve(.1,.2,.3,.4))==680
    assert early(curve(.1,.2,.3))==510
