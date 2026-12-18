# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""FIMLoc model: modality encoders (Eq. 2), integrity model (Eqs. 3-4), integrity-gated attention fusion (Eqs. 5-6),
detection/family heads (Eq. 7), integrity-weighted InfoNCE (Eq. 8), variant SupCon (Eq. 9),
packer adversary with gradient reversal (Eq. 10) and the total objective (Eq. 11)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    """f_m for vector modalities (M1, M2, M3, M5)."""
    def __init__(self, d_in, d=128, hidden=256, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, d))

    def forward(self, x):
        return self.net(x)


class SeqEncoder(nn.Module):
    """f_4 for API-call sequences: token embedding + 1-D CNN + attention pooling.
    Input: LongTensor (B, L) of API token ids (0 = padding)."""
    def __init__(self, vocab=5000, emb=64, d=128, k=5):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, d, k, padding=k // 2)
        self.att = nn.Linear(d, 1)

    def forward(self, tok):
        h = F.relu(self.conv(self.emb(tok).transpose(1, 2))).transpose(1, 2)   # (B, L, d)
        s = self.att(h).squeeze(-1).masked_fill(tok == 0, -1e9)
        return (torch.softmax(s, 1).unsqueeze(-1) * h).sum(1)


class IntegrityModel(nn.Module):
    """g_m = a_m * sigmoid(w_m^T iota_m + b_m)  (Eq. 3); one logistic model per modality."""
    def __init__(self, k_dims):
        super().__init__()
        self.lin = nn.ModuleList([nn.Linear(k, 1) for k in k_dims])

    def logits(self, iotas):
        return torch.cat([l(i) for l, i in zip(self.lin, iotas)], 1)           # (B, M)

    def forward(self, iotas, avail):
        return avail * torch.sigmoid(self.logits(iotas))


def integrity_loss(model, iotas, avail, r, kappa=1e-4):
    """Eq. (4): masked BCE against out-of-fold reliability targets r (B, M) + L2 on weights."""
    lg = model.logits(iotas)
    bce = F.binary_cross_entropy_with_logits(lg, r, reduction="none")
    l2 = sum((l.weight ** 2).sum() for l in model.lin)
    return (bce * avail).sum() / avail.sum().clamp_min(1) + kappa * l2


class GatedFusion(nn.Module):
    """alpha_m = softmax_m(q^T h_m / sqrt(d) + beta log g_m) over available modalities (Eq. 5); z = sum alpha_m h_m (Eq. 6)."""
    def __init__(self, d=128, beta=1.0, eps=1e-6):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d) / math.sqrt(d)); self.beta = beta; self.eps = eps; self.d = d

    def forward(self, H, g, avail):                                              # H (B, M, d)
        s = H @ self.q / math.sqrt(self.d) + self.beta * torch.log(g + self.eps)
        s = s.masked_fill(avail == 0, -1e9)
        alpha = torch.softmax(s, 1)
        return (alpha.unsqueeze(-1) * H).sum(1), alpha


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eta):
        ctx.eta = eta; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.eta * g, None


def grl(x, eta):
    return _GRL.apply(x, eta)


class FIMLoc(nn.Module):
    def __init__(self, encoders, k_dims, n_classes=2, n_families=0, n_packers=0, d=128, beta=1.0, proj=64):
        super().__init__()
        self.enc = nn.ModuleList(encoders); self.integrity = IntegrityModel(k_dims)
        self.fusion = GatedFusion(d, beta); self.det = nn.Linear(d, n_classes)
        self.fam = nn.Linear(d, n_families) if n_families else None
        self.adv = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_packers)) if n_packers else None
        self.proj = nn.Linear(d, proj)

    def forward(self, xs, iotas, avail, gate=True):
        H = torch.stack([f(x) for f, x in zip(self.enc, xs)], 1) * avail.unsqueeze(-1)
        g = self.integrity(iotas, avail) if gate else avail
        z, alpha = self.fusion(H, g, avail)   # gate=False: g = availability only (ungated attention, beta-ablation)
        return dict(H=H, g=g, alpha=alpha, z=z, logits=self.det(z), fam=self.fam(z) if self.fam is not None else None)


def cls_loss(out, y, fam=None, class_w=None, mu=1.0):
    """Eq. (7): weighted CE for detection + family CE on samples with a known family (fam = -1 unknown)."""
    l = F.cross_entropy(out["logits"], y, weight=class_w)
    if fam is not None and out["fam"] is not None and (fam >= 0).any():
        k = fam >= 0
        l = l + mu * F.cross_entropy(out["fam"][k], fam[k])
    return l


def infonce_weighted(u, v, nu, tau=0.1):
    """Eq. (8): integrity-weighted InfoNCE between two views (rows = samples)."""
    u, v = F.normalize(u, dim=1), F.normalize(v, dim=1)
    lp = torch.log_softmax(u @ v.T / tau, 1).diagonal()
    return -(nu * lp).sum() / nu.sum().clamp_min(1e-8)


def supcon_variant(z, fam, var, tau=0.1):
    """Eq. (9): positives = same family, different variant cluster; anchors without positives skipped."""
    z = F.normalize(z, dim=1); n = z.shape[0]
    sim = z @ z.T / tau; eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9); logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    pos = (fam[:, None] == fam[None, :]) & (var[:, None] != var[None, :]) & (fam[:, None] >= 0) & ~eye
    has = pos.any(1)
    if not has.any():
        return z.sum() * 0
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def adversary_loss(model, z, packer, eta):
    """Eq. (10): packer head on GRL(z); returns CE (the GRL flips its gradient for the encoder, Eq. 11)."""
    return F.cross_entropy(model.adv(grl(z, eta)), packer)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
