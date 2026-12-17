"""Repeat only Shared on the second pre-existing group, without retuning."""
from .wsts_mtl_repeat import h, fit, train_data

SEEDS = (45, 46, 47)

if __name__ == "__main__":
    d, z = train_data()
    v = h.load(h.DATA, (2018,), 12, h.WIND)
    assert set(v[2]).isdisjoint(d[2])
    val = h.prepare(v)
    for seed in SEEDS:
        fit(d, z, val, f"seed_{seed}", seed, "shared")
