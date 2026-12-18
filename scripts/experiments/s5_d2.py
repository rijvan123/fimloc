# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D2 Quo Vadis: static + dynamic detection and type attribution (M1 structure, M2 bytes/strings from EMBER v2,
M4 Speakeasy API-call sequences). Usage: python -I s5_d2.py <code_dir> <cache_dir> <out_dir> <jobs.jsonl> [k n]
Temporal split = the release split (train January 2022 -> test April 2022); 10 % of training files (seeded) form the
validation set. One 8-way head (benign + 7 malware types); detection score = 1 - P(benign). SIMULATED perturbations
are labelled. Also runs P-transfer (static byte view EMBER2024 -> Quo Vadis) when method == 'transfer'."""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from fimloc import model as M, s5lib as S, metrics as MT
from sklearn.metrics import f1_score

CACHE, OUT, JOBS = sys.argv[2:5]
K, N = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(CACHE, "D2.npz"))
CATS = ["benign", "backdoor", "coinminer", "dropper", "keylogger", "ransomware", "rat", "trojan"]
cmap = {"clean": 0, "windows_syswow64": 0, "benign": 0}


def lab(c):
    return np.array([cmap.get(x, CATS.index(x) if x in CATS else -1) for x in c])


ytr_all, yte = lab(D["train_cat"]), lab(D["test_cat"])
assert (ytr_all >= 0).all() and (yte >= 0).all()
rng = np.random.default_rng(2026); n = len(ytr_all); va = np.zeros(n, bool); va[rng.permutation(n)[: n // 10]] = True
TR, VA = np.where(~va)[0], np.where(va)[0]
V4 = 1692   # max token id 1691 + 1 (D2_api_vocab.json holds 1,692 entries)
def _mm(name, key):   # memory-mapped copies of the large arrays (shared page cache, low per-process memory)
    f = os.path.join(CACHE, f"D2_{name}.npy")
    if not os.path.exists(f):
        np.save(f + ".tmp.npy", D[key]); os.replace(f + ".tmp.npy", f)
    return np.load(f, mmap_mode="r")


Xall = {s: _mm(f"X_{s}", f"{s}_X") for s in ("train", "test")}
TOK = {s: _mm(f"tok_{s}", f"{s}_tokens") for s in ("train", "test")}
_s1 = np.zeros(2381); _s2 = np.zeros(2381)
for _i in range(0, len(TR), 20000):
    _c = Xall["train"][TR[_i:_i + 20000]].astype(np.float64); _s1 += _c.sum(0); _s2 += (_c ** 2).sum(0)
mu = (_s1 / len(TR)).astype(np.float32); sd = (np.sqrt(np.maximum(_s2 / len(TR) - (_s1 / len(TR)) ** 2, 0)) + 1e-6).astype(np.float32)
IO = {s: np.c_[D[f"{s}_iota1"], D[f"{s}_iota2"], D[f"{s}_iota4"]].astype(np.float32) for s in ("train", "test")}
im, isd = IO["train"][TR].mean(0), IO["train"][TR].std(0) + 1e-6


def parts(s, idx, raw=None, tok=None, av=None):
    Z = np.clip((Xall[s][idx] - mu) / sd, -10, 10).astype(np.float32)
    tok = np.asarray(TOK[s][idx]) if tok is None else tok
    raw = IO[s][idx] if raw is None else raw
    io = ((raw - im) / isd).astype(np.float32)
    if av is None:
        av = np.c_[D[f"{s}_has_static"][idx], D[f"{s}_has_static"][idx], (tok > 0).any(1)].astype(np.float32)
    return [Z[:, 616:], Z[:, :616], tok.astype(np.int64)], [io[:, :8], io[:, 8:12], io[:, 12:17]], av


def bag(tok):
    """API-count vector of M4 for early fusion and trees (log1p counts)."""
    B = np.zeros((len(tok), V4), np.float32)
    for i, t in enumerate(tok):
        t = t[t > 0]; np.add.at(B[i], t, 1)
    return np.log1p(B)


def perturb(s, idx, kind, m, rate, seed, visible=True):
    xs, io, av = parts(s, idx); raw = IO[s][idx].copy(); tok = np.asarray(TOK[s][idx]).copy()
    r = np.random.default_rng(seed + 101 * m); flag = r.random(len(idx)) < rate; f = np.where(flag)[0]
    Z1, Z2 = xs[0].copy(), xs[1].copy()
    if kind == "missing":
        av[f, m] = 0
        if m == 0: Z1[f] = 0
        elif m == 1: Z2[f] = 0
        else: tok[f] = 0
    else:
        if m == 0:
            hdr = np.r_[0:10, 10:72]   # general + header block of the M1 slice (EMBER v2 offsets 616:688)
            Z1[np.ix_(f, hdr)] += r.normal(0, 3, (len(f), len(hdr)))
            if visible: raw[f, 0] = 1; raw[f, 1] = 1
        elif m == 1:
            Z2[f] += r.normal(0, 3, (len(f), Z2.shape[1]))
            if visible: raw[f, 8] = np.minimum(8, raw[f, 8] + 1.5); raw[f, 9] = np.minimum(1, raw[f, 9] + 0.5)
        else:   # truncated and noise-injected trace: keep the first 10 % of calls, replace 30 % of them at random
            for i in f:
                L = int((tok[i] > 0).sum()); k = max(1, L // 10); t = tok[i, :k].copy()
                j = r.random(k) < 0.3; t[j] = r.integers(2, V4, j.sum()); tok[i] = 0; tok[i, :k] = t
                if visible: raw[i, 12] = 1; raw[i, 14] = np.log1p(k)
    xs2, io2, _ = parts(s, idx, raw=raw, tok=tok, av=av)
    xs2[0], xs2[1] = Z1, Z2
    return xs2, io2, av


def augment(idx, seed, r, rate=0.15):
    """Corruption-augmented integrity calibration (labelled variant, SIMULATED): independent 15 % of training files per
    modality get the visible simulated tamper; their reliability target is set to 0."""
    xs, io, av = parts("train", idx); raw = IO["train"][idx].copy(); tok = np.asarray(TOK["train"][idx]).copy(); r = r.copy()
    g = np.random.default_rng(10_000 + seed); Z1, Z2 = xs[0].copy(), xs[1].copy()
    hdr = np.r_[0:10, 10:72]
    f = np.where(g.random(len(idx)) < rate)[0]; Z1[np.ix_(f, hdr)] += g.normal(0, 3, (len(f), len(hdr))); raw[f, 0] = 1; raw[f, 1] = 1; r[f, 0] = 0
    f = np.where(g.random(len(idx)) < rate)[0]; Z2[f] += g.normal(0, 3, (len(f), Z2.shape[1])); raw[f, 8] = np.minimum(8, raw[f, 8] + 1.5); raw[f, 9] = np.minimum(1, raw[f, 9] + 0.5); r[f, 1] = 0
    f = np.where(g.random(len(idx)) < rate)[0]
    for i in f:
        L = int((tok[i] > 0).sum()); k = max(1, L // 10); t = tok[i, :k].copy(); j = g.random(k) < 0.3; t[j] = g.integers(2, V4, j.sum())
        tok[i] = 0; tok[i, :k] = t; raw[i, 12] = 1; raw[i, 14] = np.log1p(k)
    r[f, 2] = 0
    xs2, io2, _ = parts("train", idx, raw=raw, tok=tok, av=av); xs2[0], xs2[1] = Z1, Z2
    return xs2, io2, av, r


def oof(Xs, y, av):
    p = os.path.join(CACHE, "D2_oof.npy")
    if os.path.exists(p):
        return np.load(p)
    import lightgbm as lgb
    from sklearn.model_selection import KFold
    r = np.zeros((len(y), 3), np.float32); ins = [Xs[0], Xs[1], bag(Xs[2])]
    for m in range(3):
        for a_, b_ in KFold(5, shuffle=True, random_state=0).split(ins[m]):
            k = a_[av[a_, m] > 0]
            clf = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, verbose=-1, random_state=0, n_jobs=2).fit(ins[m][k], y[k])
            pp = clf.predict_proba(ins[m][b_]); cls = list(clf.classes_)
            r[b_, m] = np.array([pp[j, cls.index(t)] >= 0.5 if t in cls else 0 for j, t in enumerate(y[b_])], np.float32)
    r *= av; np.save(p, r); return r


def make(method, seed, cfg):
    xs_tr, io_tr, av_tr = parts("train", TR); xs_va, io_va, av_va = parts("train", VA); y = ytr_all[TR]
    ep = cfg.get("epochs", 12); info = {}; cw = torch.as_tensor(len(y) / (8 * np.bincount(y, minlength=8).clip(1)), dtype=torch.float32)
    if method in ("fimloc", "attn", "moe", "evid", "concat", "single_m4", "fimloc_caug", "attn_caug") or method.startswith("abl_"):
        kind = {"attn": "attn", "moe": "moe", "evid": "evid", "concat": "concat", "attn_caug": "attn"}.get(method, "gated")
        lam = tuple(cfg.get("lam", (0.1, 0.0, 0.0, 1.0))) if kind == "gated" else (0, 0, 0, 0)
        gate = cfg.get("gate", True)
        torch.manual_seed(seed)
        if method == "single_m4":
            mdl = S.FusionModel([S.WindowSeqEncoder(V4, 32, 128, W=16)], [5], n_classes=8, d=128, fusion="attn")
            sel = [2]
        else:
            mdl = S.FusionModel([M.MLPEncoder(xs_tr[0].shape[1], 128, 256), M.MLPEncoder(xs_tr[1].shape[1], 128, 256),
                                 S.WindowSeqEncoder(V4, 32, 128, W=16)], [8, 4, 5], n_classes=8, d=128, beta=cfg.get("beta", 1.0), fusion=kind)
            sel = [0, 1, 2]
        r = oof(xs_tr, y, av_tr) if (kind == "gated" or method.endswith("_caug")) else None
        if method.endswith("_caug"):
            xs_tr, io_tr, av_tr, r = augment(TR, seed, r)
        P = lambda L: [L[i] for i in sel]
        t0 = time.time()
        log = S.fit_fusion(mdl, P(xs_tr), P(io_tr), av_tr[:, sel], y, r=r, pair=(0, 2), epochs=ep, lam=lam if len(sel) > 1 else (0, 0, 0, 0),
                           dropout_rate=cfg.get("dropout", 0.1) if len(sel) > 1 else 0, gate=gate, seed=seed, class_w=cw if kind != "evid" else None)
        info.update(train_s=round(time.time() - t0, 1), params=M.n_params(mdl), loss_last=log[-1]["loss"])
        T = S.fit_temperature(S.predict_fusion(mdl, P(xs_va), P(io_va), av_va[:, sel], gate=gate)["logits"], ytr_all[VA]); info["T"] = T
        if cfg.get("save"):
            torch.save({"state": mdl.state_dict(), "kind": kind, "T": T}, os.path.join(OUT, f"model_{cfg['save']}.pt"))
        def pred(xs, io, av):
            o = S.predict_fusion(mdl, P(xs), P(io), av[:, sel], gate=gate); return S.softmax_np(o["logits"], T), o
        return pred, info
    if method in ("early", "single_m1", "single_m2", "advtrain"):
        sel = {"single_m1": [0], "single_m2": [1], "advtrain": [0, 1]}.get(method, [0, 1, 2])
        def inp(xs, av):
            ps = [xs[0], xs[1], bag(xs[2])]
            return np.concatenate([ps[m] for m in sel] + ([av] if len(sel) == 3 else []), 1).astype(np.float32)
        torch.manual_seed(seed); Xtr = inp(xs_tr, av_tr); mdl = S.InputMLP(Xtr.shape[1], 8); t0 = time.time()
        S.fit_mlp(mdl, Xtr, y, epochs=ep, seed=seed, adv_eps=0.1 if method == "advtrain" else 0)
        info.update(train_s=round(time.time() - t0, 1), params=M.n_params(mdl))
        T = S.fit_temperature(S.predict_mlp(mdl, inp(xs_va, av_va)), ytr_all[VA])
        return (lambda xs, io, av: (S.softmax_np(S.predict_mlp(mdl, inp(xs, av)), T), None)), info
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    def inp_t(xs, av):
        ps = [xs[0].copy(), xs[1].copy(), bag(xs[2])]
        for m in range(3):
            ps[m][av[:, m] == 0] = np.nan
        return ps
    t0 = time.time()
    if method == "lgbm":
        clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
                                 verbose=-1, random_state=seed, n_jobs=2, class_weight="balanced").fit(np.concatenate(inp_t(xs_tr, av_tr), 1), y)
        info["train_s"] = round(time.time() - t0, 1)
        return (lambda xs, io, av: (clf.predict_proba(np.concatenate(inp_t(xs, av), 1)), None)), info
    clfs = []
    tr_in = inp_t(xs_tr, av_tr)
    for m in range(3):
        k = av_tr[:, m] > 0
        clfs.append(lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
                                       verbose=-1, random_state=seed, n_jobs=2, class_weight="balanced").fit(tr_in[m][k], y[k]))
    info["train_s"] = round(time.time() - t0, 1)
    def Pm(xs, av):
        ps = inp_t(xs, av); return np.stack([c.predict_proba(np.nan_to_num(x)) for c, x in zip(clfs, ps)], 1) * av[:, :, None]
    if method == "late":
        return (lambda xs, io, av: (Pm(xs, av).sum(1) / np.clip(av.sum(1), 1, None)[:, None], None)), info
    Pv = Pm(xs_va, av_va); meta = LogisticRegression(max_iter=2000).fit(np.c_[Pv.reshape(len(Pv), -1), av_va], ytr_all[VA])
    return (lambda xs, io, av: (meta.predict_proba(np.c_[Pm(xs, av).reshape(len(av), -1), av]), None)), info


def evaluate(P, y, tau1, tau01):
    pm = 1 - P[:, 0]; yb = (y > 0).astype(int)
    R = S.det_metrics(yb, pm, tau1, tau01)
    k = y > 0
    R["type_macro_f1"] = float(f1_score(y[k], P[k, 1:].argmax(1) + 1, average="macro"))
    R["type_acc"] = float((P[k, 1:].argmax(1) + 1 == y[k]).mean())
    return R


def transfer(seed):
    """P-transfer: train the static byte view (byte histogram + byte-entropy histogram, 512 dims shared by EMBER v2 and
    thrember v3) on EMBER2024 training weeks and test on Quo Vadis test files, against in-domain training."""
    import lightgbm as lgb
    E = np.load(os.path.join(CACHE, "D1.npz")); tr = (E["split"] == 0) & (E["week"] < 44)
    cols = np.r_[7:263, 263:519]   # thrember v3 histogram + byteentropy
    Xs = E["X"][tr][:, cols]; ys = E["y"][tr].astype(int)
    hs = D["test_has_static"] > 0; Xt = Xall["test"][hs][:, :512]; yt = (yte[hs] > 0).astype(int)
    Xi = Xall["train"][TR][D["train_has_static"][TR] > 0][:, :512]; yi = (ytr_all[TR][D["train_has_static"][TR] > 0] > 0).astype(int)
    out = {}
    for name, (A, b) in {"ember2024_to_quovadis": (Xs, ys), "quovadis_in_domain": (Xi, yi)}.items():
        clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
                                 verbose=-1, random_state=seed, n_jobs=2).fit(A, b)
        p = clf.predict_proba(Xt)[:, 1]
        out[name] = {"roc_auc": float(MT.roc_auc_score(yt, p)), "macro_f1": float(f1_score(yt, p >= 0.5, average="macro")),
                     "tpr_fpr1": float(MT.tpr_at_fpr(yt, p, 0.01)), "n_train": int(len(b)), "n_test": int(len(yt))}
    out["check_histogram_sums"] = {"d1": float(Xs[:100, :256].sum(1).mean()), "d2": float(Xt[:100, :256].sum(1).mean())}
    return out


def run(job):
    t0 = time.time(); method, seed, cfg = job["method"], job["seed"], job.get("cfg", {})
    if method == "transfer":
        R = {"job": job, "p_transfer": transfer(seed)}
    else:
        pred, info = make(method, seed, cfg)
        xs, io, av = parts("train", VA); Pva, _ = pred(xs, io, av); pva = 1 - Pva[:, 0]; yv = (ytr_all[VA] > 0).astype(int)
        tau1, tau01 = S.thr_at_fpr(pva, yv, 0.01), S.thr_at_fpr(pva, yv, 0.001)
        te = np.arange(len(yte)); xs, io, av = parts("test", te); Pte, o = pred(xs, io, av)
        R = {"job": job, "info": info, "tau1": tau1, "tau01": tau01, "test": evaluate(Pte, yte, tau1, tau01),
             "base_rate": S.base_rate_metrics((yte > 0).astype(int), 1 - Pte[:, 0], tau1)}
        if o is not None and "g" in o:
            R["mean_g"] = o["g"].mean(0).tolist(); R["mean_alpha"] = o["alpha"].mean(0).tolist()
        if not cfg.get("no_perturb"):
            R["simulated_missing"] = {}; R["simulated_tamper"] = {}
            for m in range(3):
                for rate in (0.1, 0.3, 0.5, 0.7, 1.0):
                    xs, io, av = perturb("test", te, "missing", m, rate, seed); R["simulated_missing"][f"M{[1,2,4][m]}@{rate}"] = evaluate(pred(xs, io, av)[0], yte, tau1, tau01)
                for rate in (0.1, 0.3, 0.5):
                    for vis in (True, False):
                        xs, io, av = perturb("test", te, "tamper", m, rate, seed, vis)
                        P_, o_ = pred(xs, io, av)
                        R["simulated_tamper"][f"M{[1,2,4][m]}@{rate}|{'visible' if vis else 'blind'}"] = evaluate(P_, yte, tau1, tau01)
        np.savez_compressed(os.path.join(OUT, f"pred_{job['tag']}.npz"), P_test=Pte.astype(np.float16))
    R["runtime_s"] = round(time.time() - t0, 1)
    json.dump(R, open(os.path.join(OUT, f"res_{job['tag']}.json"), "w"), default=float)
    print(json.dumps({"tag": job["tag"], "s": R["runtime_s"], **({"auc": round(R["test"]["roc_auc"], 4), "type_f1": round(R["test"]["type_macro_f1"], 4)} if "test" in R else R.get("p_transfer", {}))}, default=str), flush=True)


if __name__ == "__main__":
    jobs = [json.loads(l) for l in open(JOBS) if l.strip()]
    for i, j in enumerate(jobs):
        if i % N == K and not os.path.exists(os.path.join(OUT, f"res_{j['tag']}.json")):
            heavy = j["method"] in ("lgbm", "late", "stack", "transfer")
            hv = S.job_gate(7.0 if heavy else 3.5, heavy=heavy)
            try:
                run(j)
            finally:
                if hv: hv.close()
