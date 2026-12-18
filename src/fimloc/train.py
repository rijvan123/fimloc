# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Training utilities: out-of-fold reliability targets (Eq. 4 inputs), the FIMLoc training loop (Algorithm 1,
lines 3-16), and baselines R0 (LightGBM, XGBoost), R1 (early, late, stacking, ungated attention, modality dropout)."""
import hashlib, io, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from . import model as M


def oof_reliability(Xs, y, groups, avail, k=5, seed=0):
    """r_{i,m} = 1 if a single-modality model trained on the other folds gives p(true class) >= 0.5 (Algorithm 1, line 1).
    Uses LightGBM per modality; folds are group-aware so dumps/variants of one sample never straddle folds."""
    import lightgbm as lgb
    r = np.zeros((len(y), len(Xs)), np.float32)
    for m, X in enumerate(Xs):
        for tr, te in GroupKFold(k).split(X, y, groups):
            trm = tr[avail[tr, m] > 0]
            if len(np.unique(y[trm])) < 2:
                continue
            clf = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, verbose=-1, random_state=seed).fit(X[trm], y[trm])
            p = clf.predict_proba(X[te])
            cls = {c: i for i, c in enumerate(clf.classes_)}
            r[te, m] = np.array([p[j, cls[y_]] >= 0.5 if y_ in cls else 0 for j, y_ in zip(range(len(te)), y[te])], np.float32)
    return r * avail


def fit_fimloc(model, Xs, iotas, avail, y, r, fam=None, var=None, packer=None, pair=(0, 1), epochs=20, bs=512,
               lr=1e-3, lam=(0.1, 0.1, 0.1, 1.0), dropout_rate=0.1, gate=True, seed=0, log=None, class_w=None):
    """Joint training (Eq. 11): L_cls + l1 L_con + l2 L_var - l3 L_obf (via GRL) + l4 L_int, with modality dropout."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    T = lambda a: torch.as_tensor(a)
    Xs_t = [T(x).float() for x in Xs]; io_t = [T(i).float() for i in iotas]
    av = T(avail).float(); yt = T(y).long(); rt = T(r).float()
    ft = T(fam).long() if fam is not None else None; vt = T(var).long() if var is not None else None
    pt = T(packer).long() if packer is not None else None
    opt = torch.optim.Adam(model.parameters(), lr=lr); n = len(y)
    for ep in range(epochs):
        model.train(); perm = rng.permutation(n); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            a = av[b].clone()
            if dropout_rate > 0:   # modality dropout (keep at least one modality per sample)
                drop = (torch.rand_like(a) < dropout_rate) & (a > 0)
                keep_one = (a - drop.float()).sum(1) > 0
                a = torch.where(keep_one[:, None], a - drop.float(), a)
            out = model([x[b] for x in Xs_t], [i_[b] for i_ in io_t], a, gate=gate)
            loss = M.cls_loss(out, yt[b], ft[b] if ft is not None else None, class_w)
            if lam[0] > 0 and len(Xs) > 1:
                u, v = model.proj(out["H"][:, pair[0]]), model.proj(out["H"][:, pair[1]])
                nu = (out["g"][:, pair[0]] * out["g"][:, pair[1]]) if gate else (a[:, pair[0]] * a[:, pair[1]])
                loss = loss + lam[0] * M.infonce_weighted(u, v, nu.detach())
            if lam[1] > 0 and ft is not None and vt is not None:
                loss = loss + lam[1] * M.supcon_variant(model.proj(out["z"]), ft[b], vt[b])
            if lam[2] > 0 and pt is not None and model.adv is not None:
                loss = loss + M.adversary_loss(model, out["z"], pt[b], eta=lam[2])
            if lam[3] > 0 and gate:
                loss = loss + lam[3] * M.integrity_loss(model.integrity, [i_[b] for i_ in io_t], av[b], rt[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if log is not None:
            log.append({"epoch": ep, "loss": tot / n})
    return model


@torch.no_grad()
def predict(model, Xs, iotas, avail, gate=True):
    model.eval()
    out = model([torch.as_tensor(x).float() for x in Xs], [torch.as_tensor(i).float() for i in iotas],
                torch.as_tensor(avail).float(), gate=gate)
    return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}


def model_hash(model, config):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    return hashlib.sha256(buf.getvalue() + json.dumps(config, sort_keys=True).encode()).hexdigest()


# ---------------- baselines
def r0_gbdt(X_tr, y_tr, X_te, kind="lgbm", seed=0):
    if kind == "lgbm":
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, verbose=-1, random_state=seed)
    else:
        import xgboost as xgb
        clf = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, random_state=seed, n_jobs=4)
    clf.fit(X_tr, y_tr)
    return clf, clf.predict_proba(X_te)


def r1_late_fusion(Xs_tr, y_tr, Xs_te, avail_te, seed=0, stacking=False, Xs_va=None, y_va=None, avail_va=None):
    """Late fusion: average per-modality probabilities over available modalities; stacking: logistic meta-model."""
    import lightgbm as lgb
    P_te, P_va = [], []
    for m, (Xtr, Xte) in enumerate(zip(Xs_tr, Xs_te)):
        clf = lgb.LGBMClassifier(n_estimators=200, verbose=-1, random_state=seed).fit(Xtr, y_tr)
        P_te.append(clf.predict_proba(Xte)); P_va.append(clf.predict_proba(Xs_va[m]) if Xs_va is not None else None)
    P_te = np.stack(P_te, 1) * avail_te[:, :, None]
    if not stacking:
        return P_te.sum(1) / np.clip(avail_te.sum(1, keepdims=True), 1, None)
    P_va = np.stack(P_va, 1) * avail_va[:, :, None]
    meta = LogisticRegression(max_iter=1000).fit(P_va.reshape(len(P_va), -1), y_va)
    return meta.predict_proba(P_te.reshape(len(P_te), -1))


class EarlyFusion(nn.Module):
    """R1 early fusion: concatenation of all modality inputs (missing modalities zeroed) into one MLP."""
    def __init__(self, d_in, n_classes, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)
