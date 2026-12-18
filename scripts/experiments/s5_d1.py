# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D1 EMBER2024 detection experiments (M1 structure, M2 bytes/strings, M3 capa capabilities).
Usage: python -I s5_d1.py <code_dir> <cache_dir> <out_dir> <jobs.jsonl> [worker k of n]
Each job = {"method", "seed", "protocol" in temporal|variant|masked, "cfg": {...}, "tag"}; finished jobs are skipped
(checkpointing). Train = training weeks 0-43, validation = weeks 44-51 (thresholds, temperature, stacking, calibration),
test = release test weeks 52-63, challenge = EMBER2024 challenge set. Everything SIMULATED is labelled so."""
import sys, os, json, time, math
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from fimloc import data_ember as de, model as M, s5lib as S, protocols as pr

CACHE, OUT, JOBS = sys.argv[2:5]
K, N = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(CACHE, "D1.npz"))
split, y, week = D["split"], D["y"].astype(int), D["week"]
TOPP = ["upx", "vmprotect", "themida", "nsis", "enigmaprotector"]
packer = D["packer"]; pk_id = np.array([0 if p == "" else (1 + TOPP.index(p) if p in TOPP else len(TOPP) + 1) for p in packer])
M1i = np.array(de.M1_COLS); M2i = np.array(de.M2_COLS)
off = {g: np.array(de.OFFSETS[g]) for g, _ in de.GROUPS}
pos1 = {v: i for i, v in enumerate(M1i)}; pos2 = {v: i for i, v in enumerate(M2i)}
T1 = np.array([pos1[c] for g in ("general", "header", "authenticode", "richheader", "pefilewarnings") for c in off[g]])
T2 = np.arange(len(M2i))
I_RAW = D["iota"].copy()
fam_str = D["family"]; var = D["var"]


def masks(protocol):
    tr = (split == 0) & (week < 44); va = (split == 0) & (week >= 44)
    if protocol == "variant":
        tr &= ~D["vtest"]; va &= ~D["vtest"]
    return tr, va


def build(protocol):
    """Standardised M1/M2 (scaler fitted on this protocol's training rows only) cached once as float32 .npy and
    memory-mapped, so parallel workers share one copy."""
    tr, va = masks(protocol)
    zp = os.path.join(CACHE, f"D1_Z_{'variant' if protocol == 'variant' else 'temporal'}.npy"); mp = os.path.join(CACHE, "D1_M3.npy")
    if not os.path.exists(zp):
        Z = D["X"]; ti = np.where(tr)[0]; s1 = np.zeros(Z.shape[1]); s2 = np.zeros(Z.shape[1])
        for i in range(0, len(ti), 20000):
            c = Z[ti[i:i + 20000]].astype(np.float64); s1 += c.sum(0); s2 += (c ** 2).sum(0)
        mu = (s1 / len(ti)).astype(np.float32); sd = (np.sqrt(np.maximum(s2 / len(ti) - (s1 / len(ti)) ** 2, 0)) + 1e-6).astype(np.float32)
        out = np.lib.format.open_memmap(zp + ".tmp.npy", mode="w+", dtype=np.float32, shape=(len(Z), len(M1i) + len(M2i)))
        cols = np.r_[M1i, M2i]
        for i in range(0, len(Z), 20000):
            out[i:i + 20000] = np.clip((Z[i:i + 20000][:, cols] - mu[cols]) / sd[cols], -10, 10)
        out.flush(); del out, Z; os.replace(zp + ".tmp.npy", zp)
    if not os.path.exists(mp):
        np.save(mp + ".tmp.npy", D["M3"].astype(np.float32)); os.replace(mp + ".tmp.npy", mp)
    Zm = np.load(zp, mmap_mode="r"); m3 = np.load(mp, mmap_mode="r"); n1 = len(M1i)
    avail3 = (np.asarray(m3).sum(1) > 0).astype(np.float32)
    iota = I_RAW.copy()
    if protocol == "masked":   # capa packer capabilities masked from M3 (leakage control for P-obfuscation)
        m3 = np.array(m3); m3[:, D["packer_caps"]] = 0; c = m3.sum(1)
        iota[:, 13] = (c == 0); iota[:, 14] = np.log1p(c); iota[:, 15] = (c == 0) & (iota[:, 10] > 7.0)
    im, isd = iota[tr].mean(0), iota[tr].std(0) + 1e-6
    av = np.c_[np.ones(len(y)), np.ones(len(y)), avail3].astype(np.float32)
    return dict(tr=tr, va=va, Xs=[Zm[:, :n1], Zm[:, n1:], m3], iota=iota, im=im, isd=isd, av=av)


def iotas_of(B, raw, idx):
    s = ((raw[idx] - B["im"]) / B["isd"]).astype(np.float32)
    return [s[:, :9], s[:, 9:13], s[:, 13:16]]


def view(B, idx):
    return [np.ascontiguousarray(x[idx]) for x in B["Xs"]], iotas_of(B, B["iota"], idx), B["av"][idx].copy(), B["iota"][idx].copy()


def apply_tamper(xs, raw, av, m, f, rng, visible=True):
    """SIMULATED feature-space tamper of modality m on rows f (in place). 'visible' also writes the forensic trace that
    the edit leaves in the indicators (timestamp/Authenticode/pefile warnings; entropy; capability count)."""
    if m == 0:
        xs[0][np.ix_(f, T1)] += rng.normal(0, 3, (len(f), len(T1)))
        if visible:
            raw[f, 0] = 1; raw[f, 2] = 1; raw[f, 5] = np.log1p(np.expm1(raw[f, 5]) + 5)
    elif m == 1:
        xs[1][np.ix_(f, T2)] += rng.normal(0, 3, (len(f), len(T2)))
        if visible:
            raw[f, 9] = np.minimum(8, raw[f, 9] + 1.5); raw[f, 10] = np.minimum(8, raw[f, 10] + 1.0); raw[f, 11] = 1; raw[f, 12] += 1
    else:
        V = xs[2].shape[1]
        for i in f:
            on = np.where(xs[2][i] > 0)[0]
            if len(on):
                xs[2][i, rng.choice(on, len(on) // 2, replace=False)] = 0
            xs[2][i, rng.choice(V, 10, replace=False)] = 1
        av[f, 2] = 1
        if visible:
            c = xs[2][f].sum(1); raw[f, 13] = 0; raw[f, 14] = np.log1p(c); raw[f, 15] = 0


def perturb(B, idx, kind, m, rate, seed, visible=True):
    """SIMULATED perturbations applied to a random fraction of ALL samples (benign and malicious alike)."""
    xs, _, av, raw = view(B, idx); xs = [x.copy() for x in xs]; rng = np.random.default_rng(seed + 101 * m)
    flag = rng.random(len(idx)) < rate
    if kind == "missing":
        av[flag, m] = 0; xs[m][flag] = 0
    else:
        apply_tamper(xs, raw, av, m, np.where(flag)[0], rng, visible)
    s = ((raw - B["im"]) / B["isd"]).astype(np.float32)
    return xs, [s[:, :9], s[:, 9:13], s[:, 13:16]], av, flag


def augment(B, idx, seed, r, rate=0.15):
    """Corruption-augmented integrity calibration (labelled variant, SIMULATED): each modality of an independent 15 %
    of training files gets the visible simulated tamper (training-time noise seeds differ from the test seeds), and its
    reliability target is set to 0 (a tampered view is not trustworthy evidence)."""
    xs, _, av, raw = view(B, idx); xs = [x.copy() for x in xs]; r = r.copy(); rng = np.random.default_rng(10_000 + seed)
    for m in range(3):
        f = np.where(rng.random(len(idx)) < rate)[0]; apply_tamper(xs, raw, av, m, f, rng, True); r[f, m] = 0
    s = ((raw - B["im"]) / B["isd"]).astype(np.float32)
    return xs, [s[:, :9], s[:, 9:13], s[:, 13:16]], av, r


def oof(B, protocol):
    p = os.path.join(CACHE, f"D1_oof_{protocol}.npy")
    if os.path.exists(p):
        return np.load(p)
    import lightgbm as lgb
    from sklearn.model_selection import KFold
    tr = np.where(B["tr"])[0]; r = np.zeros((len(tr), 3), np.float32); yy = y[tr]
    for m in range(3):
        X = B["Xs"][m][tr]; a = B["av"][tr, m] > 0
        for a_, b_ in KFold(5, shuffle=True, random_state=0).split(X):
            k = a_[a[a_]]
            clf = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, verbose=-1, random_state=0, n_jobs=4).fit(X[k], yy[k])
            pp = clf.predict_proba(X[b_])[:, 1]
            r[b_, m] = ((pp >= 0.5) == (yy[b_] == 1)).astype(np.float32)
    r *= B["av"][tr]; np.save(p, r); return r


# ------------------------------------------------------------------ model wrappers: predict(xs, iotas, av) -> P(malicious)
def make_predictor(method, B, seed, cfg, protocol):
    tr = np.where(B["tr"])[0]; va = np.where(B["va"])[0]
    xs_tr, io_tr, av_tr, _ = view(B, tr); xs_va, io_va, av_va, _ = view(B, va)
    ep = cfg.get("epochs", 12); info = {}
    if method in ("fimloc", "attn", "moe", "evid", "concat", "fimloc_caug", "attn_caug") or method.startswith("abl_"):
        kind = {"attn": "attn", "moe": "moe", "evid": "evid", "concat": "concat", "attn_caug": "attn"}.get(method, "gated")
        lam = tuple(cfg.get("lam", (0.1, 0.1, 0.1, 1.0))) if (kind == "gated") else tuple(cfg.get("lam", (0, 0, 0, 0)))
        gate = cfg.get("gate", True); beta = cfg.get("beta", 1.0)
        torch.manual_seed(seed)
        mdl = S.FusionModel([M.MLPEncoder(x.shape[1], 128, 256) for x in xs_tr], [9, 4, 3], n_classes=2,
                            n_packers=len(TOPP) + 2, d=128, beta=beta, proj=64, fusion=kind)
        r = oof(B, protocol); fam = var_tr = None
        if method.endswith("_caug"):
            xs_tr, io_tr, av_tr, r = augment(B, tr, seed, r)
        if lam[1] > 0:
            fz = {f: i for i, f in enumerate(sorted(set(fam_str[tr][var[tr] >= 0])))}
            fam = np.array([fz.get(f, -1) if v >= 0 else -1 for f, v in zip(fam_str[tr], var[tr])]); var_tr = var[tr]
        t0 = time.time()
        log = S.fit_fusion(mdl, xs_tr, io_tr, av_tr, y[tr], r=r, fam=fam, var=var_tr, packer=pk_id[tr], pair=(0, 2), epochs=ep,
                           lam=lam, dropout_rate=cfg.get("dropout", 0.1), gate=gate, seed=seed, nu_rule=cfg.get("nu", "product"))
        info["train_s"] = round(time.time() - t0, 1); info["params"] = M.n_params(mdl); info["loss_last"] = log[-1]["loss"]
        o = S.predict_fusion(mdl, xs_va, io_va, av_va, gate=gate); T = S.fit_temperature(o["logits"], y[va]); info["T"] = T
        def pred(xs, io, av, full=False):
            o = S.predict_fusion(mdl, xs, io, av, gate=gate); p = S.softmax_np(o["logits"], T)[:, 1]
            return (p, o) if full else p
        if kind == "gated":
            info["integrity_w"] = [l.weight.detach().numpy().ravel().round(4).tolist() for l in mdl.integrity.lin]
            info["integrity_b"] = [float(l.bias) for l in mdl.integrity.lin]
        if cfg.get("save"):
            torch.save({"state": mdl.state_dict(), "cfg": cfg, "kind": kind, "T": T}, os.path.join(OUT, f"model_{cfg['save']}.pt"))
        return pred, info
    if method in ("early", "single_m1", "single_m2", "single_m3", "advtrain", "dann"):
        sel = {"single_m1": [0], "single_m2": [1], "single_m3": [2], "advtrain": [0, 1]}.get(method, [0, 1, 2])
        def inp(xs, av):
            return np.concatenate([xs[m] for m in sel] + ([av] if len(sel) == 3 else []), 1).astype(np.float32)
        torch.manual_seed(seed); Xtr = inp(xs_tr, av_tr)
        mdl = S.InputMLP(Xtr.shape[1], 2)
        if method == "dann":
            mdl.adv = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, len(TOPP) + 2))
        t0 = time.time()
        S.fit_mlp(mdl, Xtr, y[tr], epochs=ep, seed=seed, packer=pk_id[tr] if method == "dann" else None, eta=0.1 if method == "dann" else 0,
                  adv_eps=0.1 if method == "advtrain" else 0)
        info["train_s"] = round(time.time() - t0, 1); info["params"] = M.n_params(mdl)
        T = S.fit_temperature(S.predict_mlp(mdl, inp(xs_va, av_va)), y[va]); info["T"] = T
        return (lambda xs, io, av: S.softmax_np(S.predict_mlp(mdl, inp(xs, av)), T)[:, 1]), info
    if method in ("lgbm", "xgb"):
        import lightgbm as lgb, xgboost as xgb
        def inp(xs, av):
            parts = [x.copy() for x in xs]
            for m in range(3):
                parts[m][av[:, m] == 0] = np.nan
            return np.concatenate(parts, 1)
        t0 = time.time()
        if method == "lgbm":
            clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8,
                                     bagging_freq=1, verbose=-1, random_state=seed, n_jobs=2).fit(inp(xs_tr, av_tr), y[tr])
        else:
            clf = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                                    tree_method="hist", random_state=seed, n_jobs=2).fit(inp(xs_tr, av_tr), y[tr])
        info["train_s"] = round(time.time() - t0, 1)
        if cfg.get("save"):
            import pickle; pickle.dump(clf, open(os.path.join(OUT, f"model_{cfg['save']}.pkl"), "wb"))
        return (lambda xs, io, av: clf.predict_proba(inp(xs, av))[:, 1]), info
    if method in ("late", "stack"):
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        clfs = []
        t0 = time.time()
        for m in range(3):
            k = av_tr[:, m] > 0
            clfs.append(lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8,
                                           bagging_freq=1, verbose=-1, random_state=seed, n_jobs=2).fit(xs_tr[m][k], y[tr][k]))
        def P(xs, av):
            return np.stack([c.predict_proba(x)[:, 1] for c, x in zip(clfs, xs)], 1) * av
        info["train_s"] = round(time.time() - t0, 1)
        if method == "late":
            return (lambda xs, io, av: P(xs, av).sum(1) / np.clip(av.sum(1), 1, None)), info
        Pv = P(xs_va, av_va); meta = LogisticRegression(max_iter=1000).fit(np.c_[Pv, av_va], y[va])
        return (lambda xs, io, av: meta.predict_proba(np.c_[P(xs, av), av])[:, 1]), info
    raise ValueError(method)


def run(job):
    t0 = time.time(); method, seed, protocol, cfg = job["method"], job["seed"], job["protocol"], job.get("cfg", {})
    if protocol not in BUILT:
        BUILT.clear(); BUILT[protocol] = build(protocol)
    B = BUILT[protocol]
    pred, info = make_predictor(method, B, seed, cfg, protocol)
    va = np.where(B["va"])[0]; te = np.where(split == 1)[0]; ch = np.where(split == 2)[0]
    xs, io, av, _ = view(B, va); pva = pred(xs, io, av)
    tau1, tau01 = S.thr_at_fpr(pva, y[va], 0.01), S.thr_at_fpr(pva, y[va], 0.001)
    R = {"job": job, "info": info, "tau1": tau1, "tau01": tau01, "labels": "measured on observed data unless the key says simulated"}
    xs, io, av, _ = view(B, te); pte = pred(xs, io, av); yte = y[te]
    R["test"] = S.det_metrics(yte, pte, tau1, tau01)
    if protocol == "variant":
        vt = np.where(D["vtest"])[0]; xs, io, av, _ = view(B, vt); pv = pred(xs, io, av)
        R["variant_unseen_clusters"] = {"n": int(len(vt)), "recall_at_val_tau1": float((pv >= tau1).mean()),
                                        "recall_at_val_tau01": float((pv >= tau01).mean()), "recall_at_0.5": float((pv >= 0.5).mean())}
        np.savez_compressed(os.path.join(OUT, f"pred_{job['tag']}.npz"), p_test=pte.astype(np.float16), p_var=pv.astype(np.float16))
    else:
        R["base_rate"] = S.base_rate_metrics(yte, pte, tau1)
        xs, io, av, _ = view(B, ch); pch = pred(xs, io, av)
        yy = np.r_[np.zeros((yte == 0).sum()), np.ones(len(ch))].astype(int); pp = np.r_[pte[yte == 0], pch]
        R["challenge"] = S.det_metrics(yy, pp, tau1, tau01)
        mal = yte == 1; pk = D["packer"][te]; sens = (D["capa_packer"][te] | D["sec_hint"][te]).astype(bool)
        obf = {}
        for name, msk in (("tag_packed", mal & (pk != "")), ("tag_not_packed", mal & (pk == "")),
                          ("sens_packed", mal & sens), ("sens_not_packed", mal & ~sens)):
            obf[name] = {"n": int(msk.sum()), "recall_at_val_tau1": float((pte[msk] >= tau1).mean()), "recall_at_0.5": float((pte[msk] >= 0.5).mean())}
        for p_ in TOPP:
            msk = mal & (pk == p_); obf[f"packer_{p_}"] = {"n": int(msk.sum()), "recall_at_val_tau1": float((pte[msk] >= tau1).mean()) if msk.any() else None}
        R["obfuscation"] = obf
        wk = week[te]; R["temporal_weeks"] = {}
        for w in np.unique(wk):
            k = wk == w; R["temporal_weeks"][int(w)] = {"roc_auc": float(S.MT.roc_auc_score(yte[k], pte[k])), "recall_at_val_tau1": float((pte[k & mal] >= tau1).mean()),
                                                        "fpr_at_val_tau1": float((pte[k & ~mal] >= tau1).mean())}
        if protocol == "temporal" and not cfg.get("no_perturb"):
            R["simulated_missing"] = {}; R["simulated_tamper"] = {}
            for m in range(3):
                for rate in (0.1, 0.3, 0.5, 0.7, 1.0):
                    xs, io, av, _ = perturb(B, te, "missing", m, rate, seed)
                    R["simulated_missing"][f"M{m+1}@{rate}"] = S.det_metrics(yte, pred(xs, io, av), tau1, tau01)
                for rate in (0.1, 0.3, 0.5):
                    for vis in (True, False):
                        xs, io, av, fl = perturb(B, te, "tamper", m, rate, seed, visible=vis)
                        R["simulated_tamper"][f"M{m+1}@{rate}|{'visible' if vis else 'blind'}"] = S.det_metrics(yte, pred(xs, io, av), tau1, tau01)
        np.savez_compressed(os.path.join(OUT, f"pred_{job['tag']}.npz"), p_test=pte.astype(np.float16), p_chal=pch.astype(np.float16), p_val=pva.astype(np.float16))
    R["runtime_s"] = round(time.time() - t0, 1)
    json.dump(R, open(os.path.join(OUT, f"res_{job['tag']}.json"), "w"), default=float)
    print(json.dumps({"tag": job["tag"], "auc": round(R["test"].get("roc_auc", 0), 4), "f1": round(R["test"]["macro_f1"], 4),
                      "s": R["runtime_s"], **{k: v for k, v in info.items() if k in ("train_s", "params")}}), flush=True)


BUILT = {}
TREES = ("lgbm", "xgb", "late", "stack")
if __name__ == "__main__":
    # dynamic job claiming (O_EXCL claim files); tree models (high memory) only on worker 0
    jobs = [json.loads(l) for l in open(JOBS) if l.strip()]
    for j in jobs:
        if os.path.exists(os.path.join(OUT, f"res_{j['tag']}.json")):
            continue
        if j["method"] in TREES and K != 0:
            continue
        try:
            os.close(os.open(os.path.join(OUT, f"claim_{j['tag']}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        hv = S.job_gate(7.0 if j["method"] in TREES else 3.5, heavy=j["method"] in TREES)
        try:
            run(j)
        finally:
            if hv: hv.close()
