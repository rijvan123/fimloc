# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D3 WinMET (CAPEv2) family attribution and M4 call-window localization, and D4 MemMal-D2024 memory benchmark.
Usage: python -I s5_d34.py <code_dir> <cache_dir> <D4_npz> <out_dir> <d3|d4|loc3> <seeds comma list>
D3: random 70/15/15 split (reports carry no date); attribution over the 44 families with >= 70 training reports.
Localization regions = 16-call windows; ground truth = CAPEv2 signature call marks (observed). Conformal calibration on
the 15 % calibration split, test on the 15 % test split (exchangeable, so Eq. 14 applies).
D4: group split by sample hash (seeded), family attribution over 15 families on malware rows; M5 split into nine
Volatility views with per-view integrity indicators (all-zero flag, zero fraction); never joined to D1-D3."""
import sys, os, json, time, math, hashlib
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
from fimloc import model as M, s5lib as S, evidence as E, metrics as MT, protocols as pr
from sklearn.metrics import f1_score
from scipy.stats import spearmanr, binomtest

CACHE, D4P, OUT, WHAT = sys.argv[2:6]; SEEDS = [int(s) for s in sys.argv[6].split(",")]
os.makedirs(OUT, exist_ok=True)


# ============================================================ D3
def d3_data():
    D = np.load(os.path.join(CACHE, "D3.npz"))
    io = D["iota4"]; tr = D["split"] == 0
    im, isd = io[tr].mean(0), io[tr].std(0) + 1e-6
    return D, ((io - im) / isd).astype(np.float32)


def bag(tok, V):
    B = np.zeros((len(tok), V), np.float32)
    for i, t in enumerate(tok):
        t = t[t > 0]; np.add.at(B[i], t, 1)
    return np.log1p(B)


def d3_train(D, io, seed, method):
    fam = D["fam"]; split = D["split"]; tok = D["tokens"]; V = len(D["vocab"]); Kf = len(D["famname"])
    tr = np.where((split == 0) & (fam >= 0))[0]; va = np.where((split == 1) & (fam >= 0))[0]; te = np.where((split == 2) & (fam >= 0))[0]
    info = {}; t0 = time.time()
    if method in ("fimloc_m4", "seq_nogate"):
        torch.manual_seed(seed)
        mdl = S.FusionModel([S.WindowSeqEncoder(V, 32, 128, W=16)], [8], n_classes=Kf, d=128, fusion="gated" if method == "fimloc_m4" else "attn")
        av = np.ones((len(fam), 1), np.float32)
        S.fit_fusion(mdl, [tok[tr]], [io[tr]], av[tr], fam[tr], r=None, epochs=12, lam=(0, 0, 0, 0), dropout_rate=0, seed=seed)
        T = S.fit_temperature(S.predict_fusion(mdl, [tok[va]], [io[va]], av[va])["logits"], fam[va])
        P = S.softmax_np(S.predict_fusion(mdl, [tok[te]], [io[te]], av[te])["logits"], T)
        info.update(params=M.n_params(mdl), T=T)
    else:
        Btr, Bte = bag(tok[tr], V), bag(tok[te], V)
        if method == "lgbm_bag":
            import lightgbm as lgb
            clf = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8,
                                     bagging_freq=1, verbose=-1, random_state=seed, n_jobs=2).fit(np.c_[Btr, io[tr]], fam[tr])
            P = clf.predict_proba(np.c_[Bte, io[te]])
        else:
            torch.manual_seed(seed); mdl = S.InputMLP(V, Kf); S.fit_mlp(mdl, Btr, fam[tr], epochs=20, seed=seed)
            P = S.softmax_np(S.predict_mlp(mdl, Bte)); info["params"] = M.n_params(mdl)
        mdl = None
    info["train_s"] = round(time.time() - t0, 1)
    pred = P.argmax(1)
    R = {"macro_f1": float(f1_score(fam[te], pred, average="macro")), "acc": float((pred == fam[te]).mean()),
         "ece": float(MT.ece(P.max(1), (pred == fam[te]).astype(float))), "n_test": int(len(te)), "n_train": int(len(tr)), "families": Kf}
    return mdl, R, info


def window_ig(mdl, tok, io, cls=None, steps=32, base="zero"):
    """Eq. (12) on M4: IG over window embeddings (baseline = empty window), summed per window; single modality, alpha = 1."""
    enc = mdl.enc[0]; tok_t = torch.as_tensor(tok).long(); io_t = torch.as_tensor(io); av = torch.ones(len(tok), 1)
    with torch.no_grad():
        we, wm = enc.windows(tok_t)
    def f(w):
        h = enc.from_windows(w, wm); z = h  # one modality: alpha = 1
        lg = mdl.det(z); return torch.log_softmax(lg, 1)
    with torch.no_grad():
        c = f(we).argmax(1) if cls is None else torch.as_tensor(cls)
    fsel = lambda w: f(w).gather(1, c[:, None]).squeeze(1)
    attr = E.integrated_gradients(fsel, we.flatten(1), torch.zeros(we[0].numel()), steps=steps) if False else None
    we_ = we.detach(); total = torch.zeros_like(we_)
    for s in range(steps):
        t = (s + 0.5) / steps; x = (t * we_).requires_grad_(True)
        total += torch.autograd.grad(fsel(x).sum(), x)[0]
    ig = (we_ * total / steps).abs().sum(2).numpy()
    with torch.no_grad():
        f(we); att = enc.last_att.numpy()
    gxi = None
    x = we_.clone().requires_grad_(True); g = torch.autograd.grad(fsel(x).sum(), x)[0]; gxi = (g * we_).abs().sum(2).numpy()
    return ig, att, gxi, wm.numpy(), c.numpy(), we_, f


def perm_shap(fprob, we, wm, n_perm=8, seed=0, batch=256):
    """Region-level permutation Shapley values on the same model (baseline = empty window), n_perm permutations."""
    rng = np.random.default_rng(seed); B, R, _ = we.shape; phi = np.zeros((B, R))
    for i in range(B):
        idx = np.where(wm[i])[0]
        for _ in range(n_perm):
            order = rng.permutation(idx); X = we[i:i + 1].repeat(len(order) + 1, 1, 1).clone()
            X[:, :, :] = 0
            for j, r in enumerate(order):  # coalition j+1 holds the first j+1 regions of the permutation
                X[j + 1:, r] = we[i, r]
            with torch.no_grad():
                v = torch.cat([fprob(X[k:k + batch], i) for k in range(0, len(X), batch)]).numpy()
            phi[i, order] += np.diff(v)
    return phi / n_perm


def curves(fprob_all, we, wm, scores, fracs=np.linspace(0, 1, 11)):
    """Eq. (18): deletion (replace top-t windows by the empty window) and insertion (restore top-t onto an empty trace)."""
    B = we.shape[0]; dl, ins = np.zeros((B, len(fracs))), np.zeros((B, len(fracs)))
    for i in range(B):
        idx = np.where(wm[i])[0]; o = idx[np.argsort(-scores[i, idx])]
        Xd = we[i:i + 1].repeat(len(fracs), 1, 1).clone(); Xi = torch.zeros_like(Xd)
        for j, t in enumerate(fracs):
            k = int(round(t * len(o))); Xd[j, o[:k]] = 0; Xi[j, o[:k]] = we[i, o[:k]]
        with torch.no_grad():
            dl[i] = fprob_all(Xd, i).numpy(); ins[i] = fprob_all(Xi, i).numpy()
    return dl, ins


def conformal_eval(e, gt, mask, cal, te, alpha):
    """Rank-normalised scores within present regions; split-conformal threshold on cal, coverage and size on te."""
    rk = np.full(e.shape, -1.0)
    for i in range(len(e)):
        p = np.where(mask[i])[0]
        if len(p):
            rk[i, p] = E.rank_normalise(e[i, p][None, :], np.random.default_rng(i))[0]
    gtm = gt & mask
    q, n = E.conformal_threshold(rk[cal], gtm[cal], alpha)
    cov, size, nt = E.coverage(rk[te], gtm[te], q)
    k = nt; covered = int(round(cov * k))
    return {"alpha": alpha, "q_hat": float(q), "n_cal": n, "n_test": nt, "coverage": cov, "mean_set_size": size,
            "mean_present_regions": float(mask[te][gtm[te].any(1)].sum(1).mean()),
            "binom_p_vs_nominal": float(binomtest(covered, k, 1 - alpha).pvalue)}, rk


def loc_metrics(e, gt, mask):
    ee = np.where(mask, e, -np.inf); keep = (gt & mask).any(1); g = (gt & mask)[keep]; ee = ee[keep]
    out = {"n": int(keep.sum()), "pointing": MT.pointing_accuracy(ee, g)}
    for k in (1, 3, 5):
        p, r = MT.precision_recall_at_k(ee, g, k); out[f"P@{k}"] = p; out[f"R@{k}"] = r
    return out


def d3_loc(D, io, mdl, seed, n_faith=300, n_shap=120):
    split = D["split"]; gt_all = D["gtw"].astype(bool); tok = D["tokens"]
    cal = np.where((split == 1) & gt_all.any(1))[0]; te = np.where((split == 2) & gt_all.any(1))[0]
    idx = np.r_[cal, te]; res = {"regions": "16-call windows of the first 4,096 calls", "ground_truth": "CAPEv2 signature call marks (observed)"}
    IG, ATT, GXI, WM, C = [], [], [], [], []
    for i in range(0, len(idx), 256):
        ig, att, gxi, wm, c, _, _ = window_ig(mdl, tok[idx[i:i + 256]], io[idx[i:i + 256]])
        IG.append(ig); ATT.append(att); GXI.append(gxi); WM.append(wm); C.append(c)
    IG, ATT, GXI, WM = map(np.concatenate, (IG, ATT, GXI, WM)); gt = gt_all[idx]
    rng = np.random.default_rng(seed); RND = rng.random(IG.shape)
    nc = len(cal); ci, ti = np.arange(nc), np.arange(nc, len(idx))
    res["localization"] = {k: loc_metrics(v[ti], gt[ti], WM[ti]) for k, v in (("fimloc_ig", IG), ("attention", ATT), ("grad_x_input", GXI), ("random", RND))}
    res["gt_share_of_windows"] = float((gt[ti] & WM[ti]).sum(1).mean() / WM[ti].sum(1).mean())
    res["conformal"] = {}
    for a in (0.05, 0.1, 0.2):
        for name, sc in (("fimloc_ig", IG), ("attention", ATT), ("grad_x_input", GXI), ("random", RND)):
            res["conformal"][f"{name}@{a}"], _ = conformal_eval(sc, gt, WM, ci, ti, a)
    rs = np.random.default_rng(seed + 7); res["cal_size_sweep"] = {}
    for ncal in (50, 100, 250, 500, 1000, nc):
        sub = rs.choice(ci, min(ncal, nc), replace=False)
        res["cal_size_sweep"][str(ncal)] = conformal_eval(IG, gt, WM, sub, ti, 0.1)[0]
    # faithfulness + SHAP on a fixed subsample of the test split
    fs = ti[np.random.default_rng(0).permutation(len(ti))[:n_faith]]
    tokf = tok[idx[fs]]; enc = mdl.enc[0]
    with torch.no_grad():
        we, wm = enc.windows(torch.as_tensor(tokf).long())
    cls = np.concatenate(C)[fs]
    def fprob(X, i):
        m = torch.as_tensor(wm[i:i + 1].numpy().repeat(len(X), 0))
        return torch.softmax(mdl.det(enc.from_windows(X, m)), 1)[:, cls[i]]
    sh_idx = np.arange(min(n_shap, len(fs)))
    SH = perm_shap(fprob, we[sh_idx], wm.numpy()[sh_idx], n_perm=4, seed=seed)
    fa = {}
    for name, sc in (("fimloc_ig", IG[fs]), ("attention", ATT[fs]), ("grad_x_input", GXI[fs]), ("random", RND[fs])):
        dl, ins = curves(fprob, we, wm.numpy(), sc)
        fa[name] = {"auc_del": [float(MT.curve_auc(r)) for r in dl], "auc_ins": [float(MT.curve_auc(r)) for r in ins],
                    "mean_del_curve": dl.mean(0).tolist(), "mean_ins_curve": ins.mean(0).tolist()}
    dl, ins = curves(fprob, we[sh_idx], wm.numpy()[sh_idx], SH)
    fa["perm_shap"] = {"auc_del": [float(MT.curve_auc(r)) for r in dl], "auc_ins": [float(MT.curve_auc(r)) for r in ins],
                       "mean_del_curve": dl.mean(0).tolist(), "mean_ins_curve": ins.mean(0).tolist(), "n": int(len(sh_idx))}
    fa["fimloc_ig_on_shap_subset"] = {"auc_del": fa["fimloc_ig"]["auc_del"][:len(sh_idx)], "auc_ins": fa["fimloc_ig"]["auc_ins"][:len(sh_idx)]}
    res["faithfulness"] = fa
    SHf = np.full(IG.shape, -np.inf); SHf[fs[sh_idx]] = SH
    res["localization"]["perm_shap_subset"] = loc_metrics(SH, gt[fs[sh_idx]], WM[fs[sh_idx]])
    res["localization"]["fimloc_ig_shap_subset"] = loc_metrics(IG[fs[sh_idx]], gt[fs[sh_idx]], WM[fs[sh_idx]])
    # randomisation sanity check: re-initialise all weights, recompute IG, Spearman with the trained map
    import copy
    rnd = copy.deepcopy(mdl)
    torch.manual_seed(seed + 99)
    for p in rnd.parameters():
        torch.nn.init.normal_(p, 0, 0.1)
    ig_r = window_ig(rnd, tokf, io[idx[fs]])[0]
    rhos = [spearmanr(IG[fs][i][wm.numpy()[i]], ig_r[i][wm.numpy()[i]]).statistic for i in range(len(fs)) if wm.numpy()[i].sum() > 2]
    res["randomisation_check"] = {"median_spearman": float(np.nanmedian(rhos)), "iqr": np.nanpercentile(rhos, [25, 75]).tolist(), "n": len(rhos)}
    return res, IG, gt, WM, ci, ti


# ============================================================ D4
def d4_run(seed):
    D = np.load(D4P, allow_pickle=True); X = D["X"]; fam = D["family"]; lab = D["label"]; grp = D["group"].astype(str)
    feats = list(D["features"]); views = {}
    for i, f in enumerate(feats):
        views.setdefault(f.split(".")[0], []).append(i)
    names = list(views); mal = np.where((lab == 1) & (fam >= 0))[0]   # 2 rows with an unparsed family are excluded
    tr_, va_, te_ = pr.group_split(grp[mal], test_frac=0.2, val_frac=0.1, seed=seed)
    tr, va, te = mal[tr_], mal[va_], mal[te_]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = np.clip((X - mu) / sd, -10, 10).astype(np.float32)
    raw = np.stack([np.c_[(X[:, v] == 0).all(1), (X[:, v] == 0).mean(1)] for v in views.values()], 1).astype(np.float32)  # (n, 9, 2)
    im, isd = raw[tr].mean(0), raw[tr].std(0) + 1e-6; io = (raw - im) / isd
    Xs = [Z[:, v] for v in views.values()]; ios = [io[:, j] for j in range(len(names))]; av = np.ones((len(X), len(names)), np.float32)
    K = int(fam[mal].max()) + 1; y = fam
    from sklearn.model_selection import KFold
    import lightgbm as lgb
    r = np.zeros((len(tr), len(names)), np.float32)
    for m, x in enumerate(Xs):
        for a_, b_ in KFold(5, shuffle=True, random_state=seed).split(tr):
            c = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, verbose=-1, random_state=0, n_jobs=2).fit(x[tr[a_]], y[tr[a_]])
            pp = c.predict_proba(x[tr[b_]]); cl = list(c.classes_)
            r[b_, m] = [pp[j, cl.index(t)] >= 0.5 if t in cl else 0 for j, t in enumerate(y[tr[b_]])]
    out = {"split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)), "groups_overlap": len(set(grp[tr]) & set(grp[te]))},
           "views": names, "oof_reliability": r.mean(0).round(3).tolist()}
    def ev(P, idx):
        p = P.argmax(1); return {"macro_f1": float(f1_score(y[idx], p, average="macro")), "acc": float((p == y[idx]).mean())}
    def miss(fn, rate):
        a = av[te].copy(); rr = np.random.default_rng(seed + 5); xs = [x[te].copy() for x in Xs]
        for m in range(len(names)):
            f = rr.random(len(te)) < rate; a[f, m] = 0; xs[m][f] = 0
        a[a.sum(1) == 0, 0] = 1
        return fn(xs, [i_[te] for i_ in ios], a)
    for meth in ("fimloc", "attn", "early", "lgbm"):
        t0 = time.time()
        if meth in ("fimloc", "attn"):
            torch.manual_seed(seed)
            mdl = S.FusionModel([M.MLPEncoder(x.shape[1], 64, 64) for x in Xs], [2] * len(names), n_classes=K, d=64, fusion="gated" if meth == "fimloc" else "attn")
            S.fit_fusion(mdl, [x[tr] for x in Xs], [i_[tr] for i_ in ios], av[tr], y[tr], r=r, epochs=40, bs=256, lam=(0, 0, 0, 1.0) if meth == "fimloc" else (0, 0, 0, 0),
                         dropout_rate=0.1, seed=seed)
            T = S.fit_temperature(S.predict_fusion(mdl, [x[va] for x in Xs], [i_[va] for i_ in ios], av[va])["logits"], y[va])
            fn = lambda xs, io_, a: S.softmax_np(S.predict_fusion(mdl, xs, io_, a)["logits"], T)
            P = fn([x[te] for x in Xs], [i_[te] for i_ in ios], av[te])
            extra = {"params": M.n_params(mdl), "mean_alpha": S.predict_fusion(mdl, [x[te] for x in Xs], [i_[te] for i_ in ios], av[te])["alpha"].mean(0).round(3).tolist()}
        elif meth == "early":
            torch.manual_seed(seed); mdl = S.InputMLP(Z.shape[1], K, hidden=128); S.fit_mlp(mdl, Z[tr], y[tr], epochs=40, bs=256, seed=seed)
            fn = lambda xs, io_, a: S.softmax_np(S.predict_mlp(mdl, np.concatenate(xs, 1))); P = fn([x[te] for x in Xs], None, None); extra = {}
        else:
            clf = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, verbose=-1, random_state=seed, n_jobs=2).fit(X[tr], y[tr])
            def fn(xs, io_, a):
                xx = np.concatenate([np.where(a[:, [m]] > 0, xs[m] * sd[v] + mu[v], np.nan) for m, v in enumerate(views.values())], 1)
                return clf.predict_proba(xx)
            P = clf.predict_proba(X[te]); extra = {}
        out[meth] = {**ev(P, te), **extra, "train_s": round(time.time() - t0, 1),
                     "simulated_missing_views": {str(rate): ev(miss(fn, rate), te) for rate in (0.1, 0.3, 0.5)}}
    return out


if __name__ == "__main__":
    if WHAT == "d4":
        for s in SEEDS:
            p = os.path.join(OUT, f"res_d4_s{s}.json")
            if not os.path.exists(p):
                R = d4_run(s); json.dump(R, open(p, "w"), default=float); print(json.dumps({k: (v["macro_f1"] if isinstance(v, dict) and "macro_f1" in v else None) for k, v in R.items()}), flush=True)
    else:
        D, io = d3_data()
        for s in SEEDS:
            p = os.path.join(OUT, f"res_d3_s{s}.json")
            if os.path.exists(p):
                continue
            R = {"seed": s}
            for meth in ("fimloc_m4", "seq_nogate", "lgbm_bag", "mlp_bag"):
                mdl, r, info = d3_train(D, io, s, meth); R[meth] = {**r, **info}
                if meth == "fimloc_m4":
                    keep = mdl
                print(json.dumps({"seed": s, "m": meth, **r, **info}), flush=True)
            t0 = time.time(); loc, IG, gt, WM, ci, ti = d3_loc(D, io, keep, s); loc["runtime_s"] = round(time.time() - t0, 1); R["loc"] = loc
            torch.save(keep.state_dict(), os.path.join(OUT, f"model_d3_fimloc_s{s}.pt"))
            json.dump(R, open(p, "w"), default=float)
            print(json.dumps({"seed": s, "loc": loc["localization"]["fimloc_ig"], "conf": loc["conformal"]["fimloc_ig@0.1"]}, default=float), flush=True)
