"""Masked segmentation metrics (team interface).

    from src.metrics import compute_metrics
    m = compute_metrics(prob, y, valid, threshold=0.5)
    # {'precision', 'recall', 'f1', 'iou', 'auc_pr', 'tp', 'fp', 'fn', 'tn', 'n_valid', 'pos_rate'}

* prob:  predicted fire probability in [0, 1] (apply sigmoid to logits first!)
* y:     labels; 1 fire, 0 no fire (-1 unknown is also accepted and ignored)
* valid: bool mask, False = ignore this pixel. None -> all pixels with y != -1.
Arrays may be numpy or torch, any matching shape, e.g. (N, 1, 64, 64).

All metrics are pooled over every valid pixel of the whole split (micro average),
the standard choice for NDWS. A pixel is predicted "fire" when prob >= threshold.

auc_pr is average precision, implemented with exactly the same definition as
sklearn.metrics.average_precision_score (tests/test_metrics.py checks this
whenever scikit-learn is importable).
"""

import numpy as np


def _np(a):
    if a is None:
        return None
    if hasattr(a, "detach"):  # torch tensor
        a = a.detach().float().cpu().numpy() if a.dtype.is_floating_point else a.detach().cpu().numpy()
    return np.asarray(a)


def _flatten(prob, y, valid):
    prob, y, valid = _np(prob), _np(y), _np(valid)
    if prob.size != y.size:
        raise ValueError(f"prob has {prob.size} values but y has {y.size} (shapes {prob.shape} vs {y.shape})")
    prob, y = prob.reshape(-1).astype(np.float64), y.reshape(-1)
    v = y != -1
    if valid is not None:
        if valid.size != y.size:
            raise ValueError(f"valid has {valid.size} values but y has {y.size}")
        v &= valid.reshape(-1).astype(bool)
    if np.isnan(prob[v]).any():
        raise ValueError("prob contains NaN")
    return prob[v], (y[v] == 1)


def _counts(pred, label):
    tp = int(np.sum(pred & label)); fp = int(np.sum(pred & ~label))
    fn = int(np.sum(~pred & label)); tn = int(np.sum(~pred & ~label))
    return tp, fp, fn, tn


def _div(a, b):
    return float(a) / b if b > 0 else 0.0


def scores_from_counts(tp, fp, fn):
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    return {"precision": precision, "recall": recall,
            "f1": _div(2 * tp, 2 * tp + fp + fn), "iou": _div(tp, tp + fp + fn)}


def average_precision(scores, labels):
    """Area under the precision-recall curve, step-wise (= sklearn average_precision_score).
    AP = sum_k (R_k - R_{k-1}) * P_k over distinct score thresholds, high to low."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    n_pos = labels.sum()
    if n_pos == 0:
        return float("nan")
    precision, recall, _ = _pr_curve(scores, labels)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _pr_curve(scores, labels):
    order = np.argsort(-scores, kind="mergesort")
    s, l = scores[order], labels[order]
    idx = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]  # last index of each distinct score
    tps = np.cumsum(l)[idx].astype(np.float64)
    fps = (idx + 1) - tps
    return tps / (tps + fps), tps / max(tps[-1], 1), s[idx]


def compute_metrics(prob, y, valid=None, threshold=0.5):
    p, label = _flatten(prob, y, valid)
    tp, fp, fn, tn = _counts(p >= threshold, label)
    out = scores_from_counts(tp, fp, fn)
    out.update(auc_pr=average_precision(p, label), tp=tp, fp=fp, fn=fn, tn=tn,
               n_valid=int(label.size), pos_rate=_div(label.sum(), label.size), threshold=float(threshold))
    return out


def best_f1_threshold(prob, y, valid=None):
    """Threshold that maximizes F1. Choose it on VALIDATION only, then apply it to test."""
    p, label = _flatten(prob, y, valid)
    if label.sum() == 0:
        return 0.5, 0.0
    precision, recall, thr = _pr_curve(p, label)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    k = int(np.argmax(f1))
    return float(thr[k]), float(f1[k])


def bootstrap_ci(prob, y, valid=None, threshold=0.5, n_boot=1000, alpha=0.05, seed=0, with_auc_pr=False):
    """95% CI by resampling TILES (axis 0) with replacement.

    Needs per-tile arrays: prob/y/valid of shape (N, ...). Returns {metric: (low, high)}.
    auc_pr is optional because it needs a sort per resample (slow for large N).
    """
    prob, y, valid = _np(prob), _np(y), _np(valid)
    n = prob.shape[0]
    v = (y != -1) if valid is None else (valid.astype(bool) & (y != -1))
    pred = (prob >= threshold) & v
    lab = (y == 1) & v
    flat = lambda a: a.reshape(n, -1)
    tp_t = (flat(pred) & flat(lab)).sum(1); fp_t = (flat(pred) & ~flat(lab)).sum(1)
    fn_t = (~flat(pred) & flat(lab)).sum(1)
    rng = np.random.default_rng(seed)
    keys = ["precision", "recall", "f1", "iou"] + (["auc_pr"] if with_auc_pr else [])
    res = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = scores_from_counts(tp_t[idx].sum(), fp_t[idx].sum(), fn_t[idx].sum())
        for k in keys[:4]:
            res[k].append(s[k])
        if with_auc_pr:
            vv = flat(v)[idx].reshape(-1)
            res["auc_pr"].append(average_precision(flat(prob)[idx].reshape(-1)[vv], flat(lab)[idx].reshape(-1)[vv]))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {k: tuple(float(x) for x in np.nanpercentile(vals, q)) for k, vals in res.items()}
