from docs.wsts_798_duration import divergence


def check(train_ap, val_ap, train_bce, val_bce):
    def row(a,b,c,d):
        return {"train":{"ap":a,"loss":c},"val":{"ap":b,"loss":d}}
    return divergence({"curve":[row(.05,.06,.15,.15),row(train_ap,val_ap,train_bce,val_bce)]})


def test_divergence_flags_opposing_directions():
    assert check(.06,.05,.14,.14)
    assert check(.06,.07,.14,.16)
    assert not check(.06,.07,.14,.14)
    assert not check(.04,.05,.16,.17)
