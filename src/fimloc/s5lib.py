# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 experiment library: fusion variants (FIMLoc and the R1/R2 comparators at matched size), a window-level API-call
encoder whose regions are the localization windows, the joint training loop of Algorithm 1, temperature scaling,
SIMULATED missing/tamper perturbations and the evaluation metrics of Sect. 4.5."""
import math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import model as M, metrics as MT

torch.set_num_threads(2)


# ------------------------------------------------------------------ encoders
class WindowSeqEncoder(nn.Module):
    """f_4: tokens (B, L) -> mean token embedding per window of W calls -> 1-D CNN over windows -> attention pool.
    The windows are the M4 localization regions (S2 record, Sect. 5), so IG on window embeddings gives e(r) directly."""
    def __init__(self, vocab, emb=32, d=128, W=16, k=3):
        super().__init__()
        self.W = W; self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, d, k, padding=k // 2); self.att = nn.Linear(d, 1)
        self.last_att = None

    def windows(self, tok):
        B, L = tok.shape; e = self.emb(tok).view(B, L // self.W, self.W, -1)
        n = (tok.view(B, L // self.W, self.W) > 0).sum(2, keepdim=True).clamp_min(1)
        return e.sum(2) / n, (tok.view(B, L // self.W, self.W) > 0).any(2)

    def from_windows(self, we, wmask):
        h = F.relu(self.conv(we.transpose(1, 2))).transpose(1, 2)
        s = self.att(h).squeeze(-1).masked_fill(~wmask, -1e9)
        a = torch.softmax(s, 1); self.last_att = a
        return (a.unsqueeze(-1) * h).sum(1)

    def forward(self, tok):
        we, wm = self.windows(tok)
        return self.from_windows(we, wm)


# ------------------------------------------------------------------ fusion model (FIMLoc and comparators)
class FusionModel(M.FIMLoc):
    """fusion = 'gated' (FIMLoc, Eq. 5 with temperature beta), 'attn' (beta = 0, ungated attention),
    'moe' (learned per-sample weighting from all embeddings), 'evid' (evidential / Dempster-Shafer fusion),
    'concat' (intermediate concatenation). Missing modalities are masked by a_m in every variant."""
    def __init__(self, encoders, k_dims, n_classes=2, n_packers=0, d=128, beta=1.0, proj=64, fusion="gated"):
        super().__init__(encoders, k_dims, n_classes=n_classes, n_packers=n_packers, d=d, beta=beta, proj=proj)
        self.kind = fusion; Mn = len(encoders)
        if fusion == "moe":
            self.scorer = nn.Sequential(nn.Linear(Mn * d, 64), nn.ReLU(), nn.Linear(64, Mn))
        if fusion == "evid":
            self.ev = nn.ModuleList([nn.Linear(d, n_classes) for _ in range(Mn)])
        if fusion == "concat":
            self.cat = nn.Linear(Mn * d, d)

    def forward(self, xs, iotas, avail, gate=True, wsub=None):
        H = torch.stack([f(x) for f, x in zip(self.enc, xs)], 1) * avail.unsqueeze(-1)
        g = self.integrity(iotas, avail) if (gate and self.kind == "gated") else avail
        if self.kind in ("gated", "attn"):
            if self.kind == "attn":
                s = (H @ self.fusion.q / math.sqrt(self.fusion.d)).masked_fill(avail == 0, -1e9)
                alpha = torch.softmax(s, 1); z = (alpha.unsqueeze(-1) * H).sum(1)
            else:
                z, alpha = self.fusion(H, g, avail)
            return dict(H=H, g=g, alpha=alpha, z=z, logits=self.det(z), fam=None)
        if self.kind == "moe":
            s = self.scorer(H.flatten(1)).masked_fill(avail == 0, -1e9); alpha = torch.softmax(s, 1)
            z = (alpha.unsqueeze(-1) * H).sum(1)
            return dict(H=H, g=g, alpha=alpha, z=z, logits=self.det(z), fam=None)
        if self.kind == "concat":
            z = F.relu(self.cat(H.flatten(1)))
            return dict(H=H, g=g, alpha=avail / avail.sum(1, keepdim=True).clamp_min(1), z=z, logits=self.det(z), fam=None)
        # evidential fusion (trusted multi-view classification): per-modality Dirichlet evidence, reduced DS combination
        ev = [F.softplus(h(H[:, m])) * avail[:, m:m + 1] for m, h in enumerate(self.ev)]
        K = ev[0].shape[1]; b, u = None, None
        for e in ev:
            S = (e + 1).sum(1, keepdim=True); bm, um = e / S, K / S
            if b is None:
                b, u = bm, um; continue
            C = (b.unsqueeze(2) * bm.unsqueeze(1)).sum((1, 2)) - (b * bm).sum(1)
            den = (1 - C).clamp_min(1e-6).unsqueeze(1)
            b = (b * bm + b * um + u * bm) / den; u = (u * um) / den
        S = K / u.clamp_min(1e-6); alpha_d = b * S + 1
        z = H.sum(1) / avail.sum(1, keepdim=True).clamp_min(1)
        return dict(H=H, g=g, alpha=avail / avail.sum(1, keepdim=True).clamp_min(1), z=z, logits=torch.log(alpha_d / alpha_d.sum(1, keepdim=True)),
                    fam=None, ev=ev, alpha_d=alpha_d)


def edl_loss(alpha, y, K, anneal):
    """Evidential (Dirichlet) cross-entropy with annealed KL to the uniform Dirichlet."""
    Y = F.one_hot(y, K).float(); S = alpha.sum(1, keepdim=True)
    ce = (Y * (torch.digamma(S) - torch.digamma(alpha))).sum(1)
    at = Y + (1 - Y) * alpha; St = at.sum(1, keepdim=True)
    kl = torch.lgamma(St).squeeze(1) - math.lgamma(K) - torch.lgamma(at).sum(1) + ((at - 1) * (torch.digamma(at) - torch.digamma(St))).sum(1)
    return (ce + anneal * kl).mean()


class InputMLP(nn.Module):
    """Early fusion (concatenated inputs + availability flags) and single-modality networks."""
    def __init__(self, d_in, n_classes, hidden=384, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, n_classes))
        self.adv = None

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------ training (Algorithm 1)
def _batches(n, bs, rng):
    p = rng.permutation(n)
    for i in range(0, n, bs):
        yield p[i:i + bs]


def to_t(a):
    t = torch.as_tensor(a)
    return t if t.dtype in (torch.int32, torch.int64) else t.float()


def fit_fusion(model, Xs, iotas, avail, y, r=None, fam=None, var=None, packer=None, pair=(0, 1), epochs=12, bs=512, lr=1e-3,
               lam=(0.1, 0.1, 0.1, 1.0), dropout_rate=0.1, gate=True, seed=0, weight_decay=1e-5, nu_rule="product", class_w=None):
    """Eq. (11): L_cls + l1 L_con + l2 L_var - l3 L_obf (GRL, malicious samples only) + l4 L_int, with modality dropout."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xs_t = [to_t(x) for x in Xs]; io_t = [to_t(i) for i in iotas]; av = to_t(avail); yt = torch.as_tensor(y).long()
    rt = to_t(r) if r is not None else None
    ft = torch.as_tensor(fam).long() if fam is not None else None; vt = torch.as_tensor(var).long() if var is not None else None
    pt = torch.as_tensor(packer).long() if packer is not None else None
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay); n = len(y); K = int(yt.max()) + 1
    is_g = getattr(model, "kind", None) == "gated" and gate
    log = []
    for ep in range(epochs):
        model.train(); tot = 0.0; t0 = time.time()
        for b in _batches(n, bs, rng):
            bt = torch.as_tensor(b); a = av[bt].clone()
            if dropout_rate > 0:
                drop = (torch.rand_like(a) < dropout_rate) & (a > 0)
                keep = (a - drop.float()).sum(1) > 0
                a = torch.where(keep[:, None], a - drop.float(), a)
            out = model([x[bt] for x in Xs_t], [i_[bt] for i_ in io_t], a, gate=gate)
            if model.kind == "evid":
                an = min(1.0, ep / 5)
                loss = edl_loss(out["alpha_d"], yt[bt], K, an) + sum(edl_loss(e + 1, yt[bt], K, an) for e in out["ev"]) / len(out["ev"])
            else:
                loss = F.cross_entropy(out["logits"], yt[bt], weight=class_w)
            if lam[0] > 0 and len(Xs) > 1:
                u, v = model.proj(out["H"][:, pair[0]]), model.proj(out["H"][:, pair[1]])
                if is_g:
                    gs, gd = out["g"][:, pair[0]], out["g"][:, pair[1]]
                    nu = gs * gd if nu_rule == "product" else torch.minimum(gs, gd)
                else:
                    nu = a[:, pair[0]] * a[:, pair[1]]
                loss = loss + lam[0] * M.infonce_weighted(u, v, nu.detach())
            if lam[1] > 0 and ft is not None and vt is not None:
                loss = loss + lam[1] * M.supcon_variant(model.proj(out["z"]), ft[bt], vt[bt])
            if lam[2] > 0 and pt is not None and model.adv is not None:
                mal = yt[bt] == 1
                if mal.any():
                    loss = loss + M.adversary_loss(model, out["z"][mal], pt[bt][mal], eta=lam[2])
            if lam[3] > 0 and is_g and rt is not None:
                loss = loss + lam[3] * M.integrity_loss(model.integrity, [i_[bt] for i_ in io_t], av[bt], rt[bt])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        log.append({"epoch": ep, "loss": tot / n, "s": round(time.time() - t0, 1)})
    return log


def fit_mlp(model, X, y, epochs=12, bs=512, lr=1e-3, seed=0, packer=None, eta=0.0, adv_eps=0.0, weight_decay=1e-5):
    """Early-fusion / single-modality / R2 networks: CE, optional feature-space adversarial training (FGSM, eps in
    standardised units, SIMULATED) and optional packer adversary through gradient reversal (domain-adversarial)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xt = to_t(X); yt = torch.as_tensor(y).long(); pt = torch.as_tensor(packer).long() if packer is not None else None
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay); log = []
    for ep in range(epochs):
        model.train(); tot = 0.0
        for b in _batches(len(y), bs, rng):
            bt = torch.as_tensor(b); x = Xt[bt]
            if adv_eps > 0:
                xa = x.clone().requires_grad_(True)
                g = torch.autograd.grad(F.cross_entropy(model(xa), yt[bt]), xa)[0]
                x = torch.cat([x, (x + adv_eps * g.sign()).detach()]); yy = torch.cat([yt[bt], yt[bt]])
            else:
                yy = yt[bt]
            if pt is not None and eta > 0:
                hdn = model.net[:-1](x); logits = model.net[-1](hdn)
                loss = F.cross_entropy(logits, yy)
                mal = yt[bt] == 1
                if mal.any():
                    loss = loss + F.cross_entropy(model.adv(M.grl(hdn[:len(bt)][mal], eta)), pt[bt][mal])
            else:
                loss = F.cross_entropy(model(x), yy)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        log.append({"epoch": ep, "loss": tot / len(y)})
    return log


@torch.no_grad()
def predict_fusion(model, Xs, iotas, avail, gate=True, bs=4096):
    model.eval(); outs = {"logits": [], "g": [], "alpha": [], "z": []}
    for i in range(0, len(avail), bs):
        o = model([to_t(x[i:i + bs]) for x in Xs], [to_t(v[i:i + bs]) for v in iotas], to_t(avail[i:i + bs]), gate=gate)
        for k in outs:
            outs[k].append(o[k].numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


@torch.no_grad()
def predict_mlp(model, X, bs=8192):
    model.eval()
    return np.concatenate([model(to_t(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])


def fit_temperature(logits, y):
    """Temperature scaling on validation logits (DR4); returns T > 0."""
    lg = torch.as_tensor(logits).float(); yt = torch.as_tensor(y).long(); t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)
    def cl():
        opt.zero_grad(); l = F.cross_entropy(lg / t.exp(), yt); l.backward(); return l
    opt.step(cl)
    return float(t.exp())


def softmax_np(lg, T=1.0):
    z = lg / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------ evaluation
def thr_at_fpr(p_val, y_val, fpr=0.01):
    """Decision threshold fixed on validation benign files (no test information)."""
    b = np.sort(p_val[y_val == 0])
    return float(b[min(len(b) - 1, int(math.ceil((1 - fpr) * len(b))) - 1)]) if len(b) else 0.5


def det_metrics(y, p, tau1, tau01):
    """Binary detection metrics; p = calibrated P(malicious)."""
    pred = (p >= 0.5).astype(int)
    out = dict(macro_f1=MT.f1_score(y, pred, average="macro"), mcc=MT.matthews_corrcoef(y, pred))
    if len(np.unique(y)) == 2:
        out.update(roc_auc=MT.roc_auc_score(y, p), tpr_fpr1=MT.tpr_at_fpr(y, p, 0.01), tpr_fpr01=MT.tpr_at_fpr(y, p, 0.001))
        conf = np.maximum(p, 1 - p); out["ece"] = MT.ece(conf, (pred == y).astype(float))
        out["fpr_at_val_tau1"] = float((p[y == 0] >= tau1).mean())
    out["recall_at_val_tau1"] = float((p[y == 1] >= tau1).mean()) if (y == 1).any() else float("nan")
    out["recall_at_val_tau01"] = float((p[y == 1] >= tau01).mean()) if (y == 1).any() else float("nan")
    return {k: float(v) for k, v in out.items()}


def base_rate_metrics(y, p, tau1, pis=(0.01, 0.05, 0.10), reps=5, seed=0):
    """P-base-rate: keep all benign test files, resample malicious ones to rate pi; AUPRC, precision and recall at the
    validation threshold, and the Eq. (19) precision from the full-test TPR/FPR."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed); ben = np.where(y == 0)[0]; mal = np.where(y == 1)[0]; out = {}
    tpr = float((p[mal] >= tau1).mean()); fpr = float((p[ben] >= tau1).mean())
    for pi in pis:
        n_mal = int(round(pi / (1 - pi) * len(ben))); ap, pr, rc = [], [], []
        for _ in range(reps):
            idx = np.r_[ben, rng.choice(mal, min(n_mal, len(mal)), replace=False)]
            yy, pp = y[idx], p[idx]; ap.append(average_precision_score(yy, pp))
            pos = pp >= tau1; pr.append(float(yy[pos].mean()) if pos.any() else 0.0); rc.append(float(pos[yy == 1].mean()))
        out[str(pi)] = dict(auprc=float(np.mean(ap)), precision_at_tau=float(np.mean(pr)), recall_at_tau=float(np.mean(rc)),
                            eq19_precision=float(MT.base_rate_precision(tpr, fpr, pi)) if (tpr + fpr) > 0 else 0.0, n_mal=n_mal)
    return out


# ------------------------------------------------------------------ memory throttle (shared 16 GB workspace)
import os as _os, fcntl as _fc, random as _rnd


def _avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) / 1048576
    return 99.0


def job_gate(need_gb, heavy=False, lockdir=os.environ.get("FIMLOC_WORK", "work")):
    """Serialise job starts (one start every 45 s), wait for enough free memory, and allow one high-memory (tree) job at
    a time across all worker processes. Returns the held heavy-lock file (close it after the job) or None."""
    hv = None
    if _os.environ.get("FIMLOC_NOGATE"):
        return None
    if heavy:
        hv = open(_os.path.join(lockdir, "heavy.lock"), "w"); _fc.flock(hv, _fc.LOCK_EX)
    with open(_os.path.join(lockdir, "start.lock"), "w") as st:
        _fc.flock(st, _fc.LOCK_EX)
        while _avail_gb() < need_gb:
            time.sleep(15 + _rnd.random() * 5)
        time.sleep(25)
    return hv
