# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Evidence localization (Eq. 12), split-conformal evidence sets (Eqs. 13-14) and the hash-chained ledger (Eq. 15)."""
import hashlib, json, math
import numpy as np
import torch


def integrated_gradients(f, x, baseline, steps=32):
    """Midpoint-rule IG of scalar f (batched) w.r.t. x (B, D) from baseline (D,) or (B, D)."""
    x = x.detach(); baseline = baseline.expand_as(x).detach()
    total = torch.zeros_like(x)
    for s in range(steps):
        t = (s + 0.5) / steps
        xi = (baseline + t * (x - baseline)).requires_grad_(True)
        out = f(xi).sum()
        total += torch.autograd.grad(out, xi)[0]
    return (x - baseline) * total / steps


def region_relevance(attr, regions, weight=None):
    """Eq. (12): sum |attribution| over each region's coordinates, times the modality fusion weight.
    attr (B, D) numpy; regions: dict name -> list of column indices; weight (B,) or None."""
    names = list(regions)
    e = np.stack([np.abs(attr[:, regions[n]]).sum(1) for n in names], 1)
    if weight is not None:
        e = e * weight[:, None]
    return names, e


def rank_normalise(e, rng=None):
    """Within-sample rank normalisation to [0, 1], ties broken at random (keeps the conformal upper bound)."""
    rng = rng or np.random.default_rng(0)
    jitter = rng.uniform(0, 1e-9, size=e.shape)
    r = np.argsort(np.argsort(e + jitter, 1), 1)
    return r / max(e.shape[1] - 1, 1)


def conformal_threshold(e_cal, gt_cal, alpha):
    """Eq. (13): s_i = min relevance over true regions; q_hat = k-th smallest, k = floor((n+1) alpha).
    gt_cal: boolean (n, R) masks with >= 1 true region per row."""
    keep = gt_cal.any(1)
    s = np.where(gt_cal[keep], e_cal[keep], np.inf).min(1)
    n = len(s); k = math.floor((n + 1) * alpha)
    return (-np.inf if k == 0 else np.sort(s)[k - 1]), n


def evidence_set(e, q_hat):
    return e >= q_hat


def coverage(e_test, gt_test, q_hat):
    """Empirical coverage of Eq. (14) and mean set size."""
    keep = gt_test.any(1); G = evidence_set(e_test[keep], q_hat)
    covered = (~gt_test[keep] | G).all(1)
    return float(covered.mean()), float(G.sum(1).mean()), int(keep.sum())


class Ledger:
    """Eq. (15): h_i = SHA-256(canonical(e_i) || h_{i-1}); append-only JSON-lines file."""
    def __init__(self, path, model_hash):
        self.path = path; self.head = hashlib.sha256(f"FIMLoc-genesis|{model_hash}".encode()).hexdigest()
        self.genesis = self.head; open(path, "w").close()

    @staticmethod
    def canon(entry):
        return json.dumps(entry, sort_keys=True, separators=(",", ":"), default=float)

    def append(self, entry):
        self.head = hashlib.sha256((self.canon(entry) + self.head).encode()).hexdigest()
        if getattr(self, "_fh", None) is None:
            self._fh = open(self.path, "a")
        self._fh.write(json.dumps({"entry": entry, "h": self.head}, default=float) + "\n")
        return self.head

    def close(self):
        if getattr(self, "_fh", None) is not None:
            self._fh.flush(); self._fh.close(); self._fh = None

    @staticmethod
    def verify(path, genesis):
        """Replay the chain; returns (ok, index of first mismatch or -1)."""
        h = genesis
        with open(path) as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                h = hashlib.sha256((Ledger.canon(rec["entry"]) + h).encode()).hexdigest()
                if h != rec["h"]:
                    return False, i
        return True, -1


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()
