# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Metrics: Eq. (16) robustness drop, Eq. (17) P@k/R@k, Eq. (18) deletion/insertion AUC, Eq. (19) base-rate
precision, Eq. (20) ECE, plus macro-F1, MCC, ROC-AUC, TPR at fixed FPR, pointing accuracy, bootstrap CIs."""
import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, roc_curve


def robustness_drop(clean, perturbed):
    return clean - perturbed                                                     # Eq. (16)


def precision_recall_at_k(e, gt, k):
    top = np.argsort(-e, 1)[:, :k]
    hit = np.take_along_axis(gt, top, 1).sum(1)
    keep = gt.sum(1) > 0
    return float((hit[keep] / k).mean()), float((hit[keep] / gt.sum(1)[keep]).mean())   # Eq. (17)


def pointing_accuracy(e, gt):
    keep = gt.sum(1) > 0
    return float(gt[keep][np.arange(keep.sum()), e[keep].argmax(1)].mean())


def curve_auc(values):
    """Eq. (18): trapezoid AUC of a model-score curve sampled at fractions 0..1."""
    t = np.linspace(0, 1, len(values))
    return float(np.trapezoid(values, t))


def base_rate_precision(tpr, fpr, pi):
    return tpr * pi / (tpr * pi + fpr * (1 - pi))                               # Eq. (19)


def ece(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1); out = 0.0                            # Eq. (20)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def tpr_at_fpr(y, score, fpr_target):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.interp(fpr_target, fpr, tpr))


def summary(y, score, pred=None, average="macro"):
    pred = (score >= 0.5).astype(int) if pred is None else pred
    out = dict(macro_f1=f1_score(y, pred, average=average), mcc=matthews_corrcoef(y, pred))
    if len(np.unique(y)) == 2 and score.ndim == 1:
        out.update(roc_auc=roc_auc_score(y, score), tpr_fpr1=tpr_at_fpr(y, score, 0.01), tpr_fpr01=tpr_at_fpr(y, score, 0.001))
    return out


def bootstrap_ci(fn, *arrays, n=1000, seed=0, level=0.95):
    rng = np.random.default_rng(seed); N = len(arrays[0]); vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        try:
            vals.append(fn(*[a[idx] for a in arrays]))
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)
