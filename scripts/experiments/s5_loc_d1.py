# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D1 evidence localization (N3), conformal evidence sets, faithfulness, randomisation check, integrity-score
analysis (P6), packer probe (P3), ledger replay/tamper/overhead and a case study.
Usage: python -I s5_loc_d1.py <code_dir> <cache_dir> <models_dir> <out_dir> <seeds>
Regions R(x) = 12 feature groups of M1/M2 + the capabilities present in M3. Ground truth (observed, tool-derived, fixed
at S4): behaviour-matched capa capabilities (M3) and, for packer-tagged files, the section and byte-entropy groups.
Calibration = validation weeks 44-51; test = weeks 52-63 (temporal: coverage measured, exchangeability not assumed);
'random' = the pooled validation+test ground-truth files split 50/50 at random (exchangeable: Eq. 14 applies)."""
import sys, os, json, time, copy, hashlib, pickle
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from fimloc import data_ember as de, model as M, s5lib as S, evidence as E, metrics as MT
from scipy.stats import spearmanr, binomtest, wilcoxon, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

CACHE, MOD, OUT = sys.argv[2:5]; SEEDS = [int(s) for s in sys.argv[5].split(",")]
os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(CACHE, "D1.npz"))
split, y, week = D["split"], D["y"].astype(int), D["week"]
tr = (split == 0) & (week < 44); va = (split == 0) & (week >= 44); te = split == 1
iota_all = D["iota"]; im, isd = iota_all[tr].mean(0), iota_all[tr].std(0) + 1e-6
m3mean = D["M3"][tr].mean(0).astype(np.float32)
M1i, M2i = np.array(de.M1_COLS), np.array(de.M2_COLS)
GROUPS1 = ["general", "header", "section", "imports", "exports", "datadirectories", "richheader", "authenticode", "pefilewarnings"]
GROUPS2 = ["histogram", "byteentropy", "strings"]
p1 = {v: i for i, v in enumerate(M1i)}; p2 = {v: i for i, v in enumerate(M2i)}
REG = [(0, g, np.array([p1[c] for c in de.OFFSETS[g]])) for g in GROUPS1] + [(1, g, np.array([p2[c] for c in de.OFFSETS[g]])) for g in GROUPS2]
NG = len(REG); V = len(D["vocab"]); vocab = D["vocab"]


ZMM = np.load(os.path.join(CACHE, "D1_Z_temporal.npy"), mmap_mode="r")   # standardised with the same training-week scaler
N1 = len(M1i)


def load_rows(idx):
    Z = np.asarray(ZMM[np.sort(idx)]) if not np.all(np.diff(idx) >= 0) else np.asarray(ZMM[idx])
    m3 = D["M3"][idx].astype(np.float32); io = ((D["iota"][idx] - im) / isd).astype(np.float32)
    av = np.c_[np.ones(len(idx)), np.ones(len(idx)), m3.sum(1) > 0].astype(np.float32)
    return [Z[:, :N1], Z[:, N1:]], [io[:, :9], io[:, 9:13], io[:, 13:16]], av, m3


def _lr(idx):
    a, b, av, m3 = load_rows(idx); return [a[0], a[1], m3], b, av


gt_rows = np.where(((split == 0) & (week >= 44) | (split == 1)) & (y == 1) & ((D["GT3"].sum(1) > 0) | (D["packer"] != "")))[0]
XS, IOS, AVS = _lr(gt_rows)
is_cal = split[gt_rows] == 0
GT = np.zeros((len(gt_rows), NG + V), bool)
GT[:, NG:] = D["GT3"][gt_rows] > 0
pk = D["packer"][gt_rows] != ""
GT[pk, [g for g, (m, n, _) in enumerate(REG) if n == "section"][0]] = True
GT[pk, [g for g, (m, n, _) in enumerate(REG) if n == "byteentropy"][0]] = True
PRES = np.zeros_like(GT); PRES[:, :NG] = True; PRES[:, NG:] = XS[2] > 0
BASE = [np.zeros(XS[0].shape[1], np.float32), np.zeros(XS[1].shape[1], np.float32), m3mean]   # training mean (standardised: 0)


def load_model(tag):
    ck = torch.load(os.path.join(MOD, f"model_{tag}.pt"), weights_only=False)
    mdl = S.FusionModel([M.MLPEncoder(x.shape[1], 128, 256) for x in XS], [9, 4, 3], n_classes=2, n_packers=7, d=128, fusion=ck["kind"])
    mdl.load_state_dict(ck["state"]); mdl.eval(); return mdl, ck


def fwd(mdl, xs, io, av, gate=True):
    return mdl([torch.as_tensor(x) for x in xs], [torch.as_tensor(i) for i in io], torch.as_tensor(av), gate=gate)


def relevance(mdl, idx, steps=32, gate=True):
    """Eq. (12): IG of the malicious logit margin over all modalities jointly (baseline = training mean), summed per
    region; returns (alpha-weighted, unweighted, grad x input, attention x input) region scores."""
    xs = [torch.as_tensor(x[idx]) for x in XS]; io = [torch.as_tensor(i[idx]) for i in IOS]; av = torch.as_tensor(AVS[idx])
    base = [torch.as_tensor(b).expand_as(x) for b, x in zip(BASE, xs)]
    def F_(zs):
        o = mdl(zs, io, av, gate=gate); return o["logits"][:, 1] - o["logits"][:, 0], o
    tot = [torch.zeros_like(x) for x in xs]
    for s in range(steps):
        t = (s + 0.5) / steps; zs = [(b + t * (x - b)).requires_grad_(True) for x, b in zip(xs, base)]
        g = torch.autograd.grad(F_(zs)[0].sum(), zs)
        for k in range(3): tot[k] += g[k]
    ig = [((x - b) * t_ / steps).detach().numpy() for x, b, t_ in zip(xs, base, tot)]
    zs = [x.clone().requires_grad_(True) for x in xs]; f, o = F_(zs); g = torch.autograd.grad(f.sum(), zs)
    gxi = [(gg * (x - b)).detach().numpy() for gg, x, b in zip(g, xs, base)]
    alpha = o["alpha"].detach().numpy(); dev = [np.abs((x - b).numpy()) for x, b in zip(xs, base)]
    def agg(A, w=None, mean=False):
        e = np.zeros((len(idx), NG + V))
        for r, (m, _, cols) in enumerate(REG):
            e[:, r] = np.abs(A[m][:, cols]).mean(1) if mean else np.abs(A[m][:, cols]).sum(1)
        e[:, NG:] = np.abs(A[2])
        if w is not None:
            for r, (m, _, _) in enumerate(REG): e[:, r] *= w[:, m]
            e[:, NG:] *= w[:, [2]]
        return e
    return agg(ig, alpha), agg(ig), agg(gxi), agg(dev, alpha, mean=True), alpha, o["g"].detach().numpy(), f.detach().numpy()


def mask_eval(mdl, idx, keep_masks, gate=True):
    """Model malicious probability when regions not in keep_masks (bool, n x R) are replaced by the baseline."""
    xs = [x[idx].copy() for x in XS]; out = []
    for km in keep_masks:   # km: (n, R)
        z = [x.copy() for x in xs]
        for r, (m, _, cols) in enumerate(REG):
            off = ~km[:, r]; z[m][np.ix_(off, cols)] = BASE[m][cols]
        off3 = ~km[:, NG:] & PRES[idx][:, NG:]; z[2] = np.where(off3, BASE[2], z[2])
        with torch.no_grad():
            o = fwd(mdl, z, [i[idx] for i in IOS], AVS[idx], gate)
        out.append(torch.softmax(o["logits"], 1)[:, 1].numpy())
    return np.stack(out, 1)


def faith(mdl, idx, scores, fracs=np.linspace(0, 1, 11)):
    pres = PRES[idx]; n = len(idx); order = np.argsort(-np.where(pres, scores, -np.inf), 1); npres = pres.sum(1)
    dels, inss = [], []
    for t in fracs:
        k = np.round(t * npres).astype(int); top = np.zeros_like(pres)
        for i in range(n): top[i, order[i, :k[i]]] = True
        dels.append(~top & pres); inss.append(top)
    d = mask_eval(mdl, idx, [m | ~PRES[idx] for m in dels]); s_ = mask_eval(mdl, idx, inss)
    return d, s_


def perm_shap(mdl, idx, n_perm=8, seed=0):
    rng = np.random.default_rng(seed); phi = np.zeros((len(idx), NG + V))
    for j, i in enumerate(idx):
        reg = np.where(PRES[i])[0]
        for _ in range(n_perm):
            o = rng.permutation(reg); km = np.zeros((len(o) + 1, NG + V), bool)
            for k in range(1, len(o) + 1): km[k] = km[k - 1]; km[k, o[k - 1]] = True
            v = mask_eval(mdl, np.repeat(i, len(km)), [km])[:, 0]
            phi[j, o] += np.diff(v)
    return phi / n_perm


def lime(mdl, idx, n=200, seed=0):
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(seed); W = np.zeros((len(idx), NG + V))
    for j, i in enumerate(idx):
        reg = np.where(PRES[i])[0]; Zb = rng.random((n, len(reg))) < 0.5; km = np.zeros((n, NG + V), bool); km[:, reg] = Zb
        v = mask_eval(mdl, np.repeat(i, n), [km])[:, 0]; w = np.exp(-((1 - Zb.mean(1)) ** 2) / 0.25)
        W[j, reg] = Ridge(alpha=1.0).fit(Zb.astype(float), v, sample_weight=w).coef_
    return W


def rank(e, pres, seed=0):
    rk = np.full(e.shape, -1.0)
    for i in range(len(e)):
        p = np.where(pres[i])[0]; rk[i, p] = E.rank_normalise(e[i, p][None, :], np.random.default_rng(seed * 100003 + i))[0]
    return rk


def conf_any(rk, gt, cal, tst, a):
    """Variant (not Eq. 13): nonconformity = relevance of the MOST relevant true region, so Gamma contains at least one
    true region with probability >= 1 - alpha (same split-conformal argument)."""
    import math as _m
    k_ = gt[cal].any(1); sc = np.where(gt[cal][k_], rk[cal][k_], -np.inf).max(1); n = len(sc); k = _m.floor((n + 1) * a)
    q = -np.inf if k == 0 else np.sort(sc)[k - 1]
    kt = gt[tst].any(1); G = rk[tst][kt] >= q; hit = (G & gt[tst][kt]).any(1)
    nt = int(kt.sum()); c = float(hit.mean())
    return {"alpha": a, "q_hat": float(q), "n_cal": n, "n_test": nt, "coverage_any": c, "mean_set_size": float(G.sum(1).mean()),
            "mean_present": float((rk[tst][kt] >= 0).sum(1).mean()), "binom_p_vs_nominal": float(binomtest(int(round(c * nt)), nt, 1 - a).pvalue)}


def conf(rk, gt, cal, tst, a):
    q, n = E.conformal_threshold(rk[cal], gt[cal], a); cov, size, nt = E.coverage(rk[tst], gt[tst], q)
    return {"alpha": a, "q_hat": float(q), "n_cal": int(n), "n_test": int(nt), "coverage": cov, "mean_set_size": size,
            "binom_p_vs_nominal": float(binomtest(int(round(cov * nt)), nt, 1 - a).pvalue)}


def locm(e, gt, pres):
    ee = np.where(pres, e, -np.inf); k_ = gt.any(1); out = {"n": int(k_.sum()), "pointing": MT.pointing_accuracy(ee[k_], gt[k_])}
    for k in (1, 3, 5):
        p, r = MT.precision_recall_at_k(ee[k_], gt[k_], k); out[f"P@{k}"] = p; out[f"R@{k}"] = r
    return out


def run_seed(s):
    t0 = time.time(); mdl, ck = load_model(f"fimloc_temporal_s{s}"); R = {"seed": s}
    n = len(gt_rows); idx = np.arange(n); EW, EP, GX, AT, AL, G, F_ = [], [], [], [], [], [], []
    for i in range(0, n, 512):
        a, b, c, d, al, g, f = relevance(mdl, idx[i:i + 512]); EW.append(a); EP.append(b); GX.append(c); AT.append(d); AL.append(al); G.append(g); F_.append(f)
    EW, EP, GX, AT, AL, G = map(np.concatenate, (EW, EP, GX, AT, AL, G))
    RND = np.random.default_rng(s).random(EW.shape)
    # TreeSHAP on the LightGBM baseline (other model), aggregated per region
    clf = pickle.load(open(os.path.join(MOD, f"model_lgbm_temporal_s{s}.pkl"), "rb"))
    import shap
    xin = np.concatenate([XS[0], XS[1], np.where(AVS[:, [2]] > 0, XS[2], np.nan)], 1)
    sv = shap.TreeExplainer(clf).shap_values(xin); sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3: sv = sv[:, :, 1]
    d1, d2 = XS[0].shape[1], XS[1].shape[1]; TS = np.zeros_like(EW)
    for r, (m, _, cols) in enumerate(REG): TS[:, r] = np.abs(sv[:, (0 if m == 0 else d1) + cols]).sum(1)
    TS[:, NG:] = np.abs(sv[:, d1 + d2:])
    maps = {"fimloc_ig": EW, "ig_unweighted": EP, "grad_x_input": GX, "attention_x_input": AT, "treeshap_lgbm": TS, "random": RND}
    cal = np.where(is_cal)[0]; tst = np.where(~is_cal)[0]
    R["n_gt"] = {"cal": int(len(cal)), "test": int(len(tst)), "m3_gt_share": float((GT[:, NG:].any(1)).mean()), "packer_gt_share": float(pk.mean())}
    R["localization"] = {k: locm(v[tst], GT[tst], PRES[tst]) for k, v in maps.items()}
    R["localization_m3_only"] = {k: locm(v[tst][:, NG:], GT[tst][:, NG:], PRES[tst][:, NG:]) for k, v in maps.items()}
    rks = {k: rank(v, PRES, s) for k, v in maps.items()}
    rs = np.random.default_rng(1000 + s); perm = rs.permutation(n); rc, rt = perm[: n // 2], perm[n // 2:]
    R["conformal"] = {}
    for a in (0.05, 0.1, 0.2):
        for k, rk in rks.items():
            R["conformal"][f"temporal|{k}@{a}"] = conf(rk, GT, cal, tst, a)
            R["conformal"][f"random|{k}@{a}"] = conf(rk, GT, rc, rt, a)
    # per-modality region sets: M3 capabilities only (rank within the capabilities) and M1/M2 groups only
    rk3 = {k: rank(v[:, NG:], PRES[:, NG:], s) for k, v in maps.items()}; g3 = GT[:, NG:]
    rkg = {k: rank(v[:, :NG], PRES[:, :NG], s) for k, v in maps.items()}; gg = GT[:, :NG]
    R["conformal_any"] = {}; R["conformal_m3"] = {}
    for a in (0.05, 0.1, 0.2):
        for k in maps:
            for sp, (c_, t_) in (("random", (rc, rt)), ("temporal", (cal, tst))):
                R["conformal_any"][f"{sp}|{k}@{a}"] = conf_any(rks[k], GT, c_, t_, a)
                c3 = c_[g3[c_].any(1)]; t3 = t_[g3[t_].any(1)]
                R["conformal_m3"][f"{sp}|{k}@{a}"] = conf(rk3[k], g3, c3, t3, a)
                R["conformal_m3"][f"{sp}|any|{k}@{a}"] = conf_any(rk3[k], g3, c3, t3, a)
    R["localization_groups_only"] = {k: locm(v[tst][:, :NG], gg[tst], PRES[tst][:, :NG]) for k, v in maps.items()}
    R["cal_size_sweep_any"] = {}
    for nc in (50, 100, 250, 500, 1000, 2000, len(rc)):
        for a in (0.05, 0.1, 0.2):
            sub = np.random.default_rng(7 + nc).choice(rc, min(nc, len(rc)), replace=False)
            R["cal_size_sweep_any"][f"{nc}@{a}"] = conf_any(rks["fimloc_ig"], GT, sub, rt, a)
    R["cal_size_sweep"] = {}
    for nc in (50, 100, 250, 500, 1000, 2000, len(rc)):
        for a in (0.05, 0.1, 0.2):
            sub = np.random.default_rng(7 + nc).choice(rc, min(nc, len(rc)), replace=False)
            R["cal_size_sweep"][f"{nc}@{a}"] = conf(rks["fimloc_ig"], GT, sub, rt, a)
    # faithfulness on 300 test files; region SHAP (permutation) and LIME on the same model for 150 of them
    fs = tst[np.random.default_rng(s).permutation(len(tst))[:300]]; sub = fs[:150]
    R["faithfulness"] = {}
    for k in ("fimloc_ig", "ig_unweighted", "grad_x_input", "attention_x_input", "treeshap_lgbm", "random"):
        d, i_ = faith(mdl, fs, maps[k][fs])
        R["faithfulness"][k] = {"auc_del": [MT.curve_auc(r) for r in d], "auc_ins": [MT.curve_auc(r) for r in i_],
                                "mean_del_curve": d.mean(0).tolist(), "mean_ins_curve": i_.mean(0).tolist()}
    PS = perm_shap(mdl, sub, 8, s); LI = lime(mdl, sub, 200, s)
    for k, mp in (("perm_shap", PS), ("lime", LI)):
        d, i_ = faith(mdl, sub, np.abs(mp))
        R["faithfulness"][k] = {"auc_del": [MT.curve_auc(r) for r in d], "auc_ins": [MT.curve_auc(r) for r in i_],
                                "mean_del_curve": d.mean(0).tolist(), "mean_ins_curve": i_.mean(0).tolist(), "n": len(sub)}
        R["localization"][k + "_subset"] = locm(np.abs(mp), GT[sub], PRES[sub])
    R["localization"]["fimloc_ig_subset"] = locm(EW[sub], GT[sub], PRES[sub])
    # conformal set size, FIMLoc vs TreeSHAP and region SHAP at equal coverage target (random split), P4
    # randomisation sanity check (all weights re-initialised)
    rnd = copy.deepcopy(mdl); torch.manual_seed(s + 99)
    for p in rnd.parameters(): torch.nn.init.normal_(p, 0, 0.05)
    er = relevance(rnd, fs)[0]
    rh = [spearmanr(EW[fs][i][PRES[fs][i]], er[i][PRES[fs][i]]).statistic for i in range(len(fs))]
    R["randomisation_check"] = {"median_spearman": float(np.nanmedian(rh)), "iqr": np.nanpercentile(rh, [25, 75]).tolist(), "n": len(fs)}
    R["runtime_s"] = round(time.time() - t0, 1)
    return R, mdl, EW, rks, cal, tst


def integrity_and_probe(s, mdl):
    """P6: integrity scores before/after SIMULATED visible tamper, packed vs not packed; tamper-only classifier.
    P3: logistic probe on frozen z predicting the packer tag (malicious test files), FIMLoc vs -L_obf."""
    out = {}
    te_i = np.where(te)[0]; rng = np.random.default_rng(s); sub = np.sort(rng.choice(te_i, 8000, replace=False))
    xs, io, av = _lr(sub); raw = D["iota"][sub].copy(); yy = y[sub]
    with torch.no_grad():
        g0 = fwd(mdl, xs, io, av)["g"].numpy()
    flags = np.zeros((len(sub), 3), bool); raw2 = raw.copy()
    for m in range(3): flags[:, m] = rng.random(len(sub)) < 0.3
    f = flags[:, 0]; raw2[f, 0] = 1; raw2[f, 2] = 1; raw2[f, 5] = np.log1p(np.expm1(raw2[f, 5]) + 5)
    f = flags[:, 1]; raw2[f, 9] = np.minimum(8, raw2[f, 9] + 1.5); raw2[f, 10] = np.minimum(8, raw2[f, 10] + 1); raw2[f, 11] = 1; raw2[f, 12] += 1
    io2 = ((raw2 - im) / isd).astype(np.float32); io2 = [io2[:, :9], io2[:, 9:13], io2[:, 13:16]]
    with torch.no_grad():
        g1 = fwd(mdl, xs, io2, av)["g"].numpy()
    for m in range(2):
        k = flags[:, m]; d = g1[k, m] - g0[k, m]
        out[f"g_M{m+1}_tamper"] = {"n": int(k.sum()), "mean_before": float(g0[k, m].mean()), "mean_after": float(g1[k, m].mean()),
                                   "median_change": float(np.median(d)), "wilcoxon_p": float(wilcoxon(g1[k, m], g0[k, m]).pvalue) if (d != 0).any() else 1.0}
    feats = flags.astype(float)
    pr_ = cross_val_predict(LogisticRegression(max_iter=2000), feats, yy, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(yy, pr_); bs = [roc_auc_score(yy[b], pr_[b]) for b in (rng.integers(0, len(yy), len(yy)) for _ in range(1000))]
    out["tamper_only_classifier"] = {"roc_auc": float(auc), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(), "n": int(len(yy)),
                                     "tamper_rate_benign": flags[yy == 0].mean(0).tolist(), "tamper_rate_malicious": flags[yy == 1].mean(0).tolist(),
                                     "label": "simulated"}
    mal = yy == 1; pkd = (D["packer"][sub] != "") & mal
    for m in range(3):
        a, b = g0[pkd & (av[:, m] > 0), m], g0[mal & ~pkd & (av[:, m] > 0), m]
        out[f"g_M{m+1}_packed_vs_not"] = {"packed_mean": float(a.mean()), "not_packed_mean": float(b.mean()), "n_packed": int(len(a)),
                                          "mannwhitney_p": float(mannwhitneyu(a, b).pvalue)}
    ca = f"fimloc_caug_temporal_s{s}"
    if os.path.exists(os.path.join(MOD, f"model_{ca}.pt")):
        mc, _ = load_model(ca)
        with torch.no_grad():
            c0 = fwd(mc, xs, io, av)["g"].numpy(); c1 = fwd(mc, xs, io2, av)["g"].numpy()
            out["caug_alpha_clean_mean"] = fwd(mc, xs, io, av)["alpha"].numpy().mean(0).tolist()
            out["caug_alpha_tampered_M1_mean"] = fwd(mc, xs, io2, av)["alpha"].numpy()[flags[:, 0]].mean(0).tolist()
        for m in range(2):
            k = flags[:, m]
            out[f"caug_g_M{m+1}_tamper"] = {"n": int(k.sum()), "mean_before": float(c0[k, m].mean()), "mean_after": float(c1[k, m].mean()),
                                            "wilcoxon_p": float(wilcoxon(c1[k, m], c0[k, m]).pvalue)}
    out["alpha_clean_mean"] = fwd(mdl, xs, io, av)["alpha"].detach().numpy().mean(0).tolist()
    with torch.no_grad():
        out["alpha_tampered_M1_mean"] = fwd(mdl, xs, io2, av)["alpha"].numpy()[flags[:, 0]].mean(0).tolist()
        out["alpha_packed_mean"] = fwd(mdl, xs, io, av)["alpha"].numpy()[pkd].mean(0).tolist()
    probes = {}
    for tag in (f"fimloc_temporal_s{s}", f"abl_noobf_temporal_s{s}", f"abl_non2_temporal_s{s}"):
        if not os.path.exists(os.path.join(MOD, f"model_{tag}.pt")):
            continue
        m_, _ = load_model(tag)
        with torch.no_grad():
            z = fwd(m_, xs, io, av)["z"].numpy()[mal]
        t = pkd[mal].astype(int); pp = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced"), z, t, cv=5)
        acc = float((pp == t).mean()); ba = float(balanced_accuracy_score(t, pp))
        probes[tag.split("_temporal")[0]] = {"accuracy": acc, "balanced_accuracy": ba, "majority_rate": float(max(t.mean(), 1 - t.mean())), "n": int(len(t))}
    out["packer_probe"] = probes
    return out


def ledger_study(s, mdl, EW, rks, cal, tst):
    import io as _io
    q, _ = E.conformal_threshold(rks["fimloc_ig"][cal], GT[cal], 0.1)
    names = [n for _, n, _ in REG] + [str(v) for v in vocab]
    buf = _io.BytesIO(); torch.save(mdl.state_dict(), buf); mh = hashlib.sha256(buf.getvalue()).hexdigest()
    path = os.path.join(OUT, f"ledger_d1_s{s}.jsonl"); L = E.Ledger(path, mh)
    with torch.no_grad():
        o = fwd(mdl, [x[tst] for x in XS], [i[tst] for i in IOS], AVS[tst])
    p = torch.softmax(o["logits"], 1)[:, 1].numpy(); t0 = time.perf_counter(); sizes = []
    for j, i in enumerate(tst):
        ent = {"sha256": str(D["sha"][gt_rows[i]]), "evidence_hash": {f"M{m+1}": hashlib.sha256(XS[m][i].tobytes()).hexdigest() for m in range(3)},
               "integrity": o["g"][j].numpy().round(6).tolist(), "alpha": o["alpha"][j].numpy().round(6).tolist(), "model_hash": mh,
               "verdict": {"p_malicious": round(float(p[j]), 6), "label": int(p[j] >= 0.5)},
               "evidence_set": [names[r] for r in np.where(rks["fimloc_ig"][i] >= q)[0]], "alpha_level": 0.1, "q_hat": float(q),
               "relevance_hash": hashlib.sha256(np.round(EW[i], 8).tobytes()).hexdigest()}
        sizes.append(len(E.Ledger.canon(ent))); L.append(ent)
    L.close(); dt = time.perf_counter() - t0
    ok, bad = E.Ledger.verify(path, L.genesis)
    lines = open(path).read().splitlines(); rng = np.random.default_rng(s); det = {}
    for kind in ("edit_verdict", "drop_evidence_region", "delete_entry", "swap_entries", "edit_integrity"):
        hits = 0
        for _ in range(200):
            ls = list(lines); k = int(rng.integers(0, len(ls) - 1)); rec = json.loads(ls[k])
            if kind == "edit_verdict": rec["entry"]["verdict"]["label"] ^= 1; ls[k] = json.dumps(rec)
            elif kind == "drop_evidence_region": rec["entry"]["evidence_set"] = rec["entry"]["evidence_set"][1:] or ["x"]; ls[k] = json.dumps(rec)
            elif kind == "edit_integrity": rec["entry"]["integrity"][0] = round(rec["entry"]["integrity"][0] + 0.01, 6); ls[k] = json.dumps(rec)
            elif kind == "delete_entry": del ls[k]
            else: ls[k], ls[k + 1] = ls[k + 1], ls[k]
            tp = path + ".tmp"; open(tp, "w").write("\n".join(ls) + "\n"); hits += not E.Ledger.verify(tp, L.genesis)[0]
        det[kind] = hits / 200
    os.remove(path + ".tmp")
    # re-derivation: reload the model and recompute verdict and evidence set for 100 entries
    m2, _ = load_model(f"fimloc_temporal_s{s}"); sel = tst[:100]
    e2 = np.concatenate([relevance(m2, sel[i:i + 50])[0] for i in range(0, len(sel), 50)]); rk2 = rank(e2, PRES[sel], s)
    with torch.no_grad():
        p2 = torch.softmax(fwd(m2, [x[sel] for x in XS], [i[sel] for i in IOS], AVS[sel])["logits"], 1)[:, 1].numpy()
    same_v = float(np.mean(np.abs(p2 - p[:100]) < 1e-5)); same_set = float(np.mean([(rk2[j] >= q).tolist() == (rks["fimloc_ig"][i] >= q).tolist() for j, i in enumerate(sel)]))
    return {"entries": len(tst), "verify_ok": bool(ok), "append_us_per_entry": dt / len(tst) * 1e6, "mean_entry_bytes": float(np.mean(sizes)),
            "file_bytes": os.path.getsize(path), "tamper_detection_rate": det, "rederive_verdict_match": same_v, "rederive_set_match": same_set}, path


def case_study(s, mdl, EW, rks, cal, tst):
    q, _ = E.conformal_threshold(rks["fimloc_ig"][cal], GT[cal], 0.1)
    cand = [i for i in tst if pk[i] and GT[i, NG:].any()] or list(tst)
    i = cand[0]; names = [n for _, n, _ in REG] + [str(v) for v in vocab]
    with torch.no_grad():
        o = fwd(mdl, [x[[i]] for x in XS], [v[[i]] for v in IOS], AVS[[i]])
    top = np.argsort(-np.where(PRES[i], EW[i], -np.inf))[:8]
    return {"sha256": str(D["sha"][gt_rows[i]]), "family": str(D["family"][gt_rows[i]]), "packer_tag": str(D["packer"][gt_rows[i]]),
            "behaviour": str(D["behav"][gt_rows[i]]), "p_malicious": float(torch.softmax(o["logits"], 1)[0, 1]),
            "integrity_g": o["g"][0].numpy().round(3).tolist(), "alpha": o["alpha"][0].numpy().round(3).tolist(),
            "top_regions": [{"region": names[r], "relevance_rank": float(rks["fimloc_ig"][i, r]), "ground_truth": bool(GT[i, r])} for r in top],
            "evidence_set_size": int((rks["fimloc_ig"][i] >= q).sum()), "present_regions": int(PRES[i].sum()),
            "ground_truth_covered": bool(((rks["fimloc_ig"][i] >= q) | ~GT[i]).all())}


if __name__ == "__main__":
    for s in SEEDS:
        p = os.path.join(OUT, f"res_loc_d1_s{s}.json")
        if os.path.exists(p):
            continue
        R, mdl, EW, rks, cal, tst = run_seed(s)
        R["integrity_probe"] = integrity_and_probe(s, mdl)
        R["ledger"], _ = ledger_study(s, mdl, EW, rks, cal, tst)
        if s == 0:
            R["case_study"] = case_study(s, mdl, EW, rks, cal, tst)
        json.dump(R, open(p, "w"), default=float)
        print(json.dumps({"seed": s, "loc": R["localization"]["fimloc_ig"], "conf": R["conformal"]["random|fimloc_ig@0.1"],
                          "faith": {k: float(np.mean(v["auc_del"])) for k, v in R["faithfulness"].items()}, "s": R["runtime_s"]}, default=float), flush=True)
