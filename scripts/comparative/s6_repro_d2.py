# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S6 reproduction of two published detectors on our D2 (Quo Vadis) split and protocol.
Usage: python -I s6_repro_d2.py <s5_code_dir> <s5_cache_dir> <out_dir> <method> <seed>
  method = nebula   : Nebula TransformerEncoderChunks (authors' class and published config) on our Speakeasy API-call
                      token sequences (L = 512). The published model reads BPE tokens of filtered JSON reports; only API
                      names were kept in S4, so this is the API-sequence input variant (stated as an adaptation).
  method = quovadis : Quo Vadis meta-model with the two modules whose inputs exist here: (i) EMBER-feature GBDT
                      (LightGBM, as in the paper's static module) and (ii) emulation module (authors' Core1DConvNet,
                      top-600 API vocabulary, first 150 calls). Modules are fitted on the training part, the XGBoost
                      meta-model on module scores of the validation part (as in the paper). The file-path and MalConv
                      modules are omitted: file paths are not released and raw bytes are excluded by the no-live-malware rule.
Same split as S5: release train (Jan 2022, 446 duplicates removed) minus a seeded 10 % validation; release test (Apr 2022).
Outputs res_<method>_s<seed>.json and pred_<method>_s<seed>.npz. SIMULATED perturbations are labelled."""
import sys, os, json, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fimloc import s5lib as S
import extmodels as E

CACHE, OUT, METHOD, SEED = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
os.makedirs(OUT, exist_ok=True); torch.set_num_threads(2)
D = np.load(os.path.join(CACHE, "D2.npz"))
CATS = ["benign", "backdoor", "coinminer", "dropper", "keylogger", "ransomware", "rat", "trojan"]
cmap = {"clean": 0, "windows_syswow64": 0, "benign": 0}
lab = lambda c: np.array([cmap.get(x, CATS.index(x) if x in CATS else -1) for x in c])
ytr_all, yte_all = lab(D["train_cat"]), lab(D["test_cat"])
rng = np.random.default_rng(2026); n = len(ytr_all); va = np.zeros(n, bool); va[rng.permutation(n)[: n // 10]] = True   # identical to S5
TR, VA = np.where(~va)[0], np.where(va)[0]
ytr, yva, yte = (ytr_all[TR] > 0).astype(int), (ytr_all[VA] > 0).astype(int), (yte_all > 0).astype(int)
TOK = {s: np.load(os.path.join(CACHE, f"D2_tok_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
torch.manual_seed(SEED); np.random.seed(SEED)


def tamper_tok(tok, frac, seed, V):
    """SIMULATED M4 tamper (same scheme as S5): keep the first 10 % of calls, 30 % of them replaced by random calls."""
    g = np.random.default_rng(seed); tok = tok.copy(); idx = np.where(g.random(len(tok)) < frac)[0]
    for i in idx:
        L = int((tok[i] > 0).sum()); k = max(1, L // 10); t = tok[i, :k].copy(); j = g.random(k) < 0.3
        t[j] = g.integers(2, V, j.sum()); tok[i] = 0; tok[i, :k] = t
    return tok


def train_seq(model, Xtr, y, Xva, yv, epochs, bs, lr, tag):
    opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.BCEWithLogitsLoss(); best, state = -1, None; g = np.random.default_rng(SEED)
    for ep in range(epochs):
        model.train(); perm = g.permutation(len(Xtr)); t0 = time.time()
        for b in range(0, len(perm), bs):
            i = perm[b:b + bs]; xb = torch.as_tensor(np.asarray(Xtr[i]), dtype=torch.long); yb = torch.as_tensor(y[i], dtype=torch.float32)
            opt.zero_grad(); loss = lossf(model(xb).squeeze(-1), yb); loss.backward(); opt.step()
        pv = predict_seq(model, Xva); from sklearn.metrics import roc_auc_score; auc = roc_auc_score(yv, pv)
        print(json.dumps({"tag": tag, "epoch": ep, "val_auc": round(float(auc), 5), "s": round(time.time() - t0, 1)}), flush=True)
        if auc > best: best, state = auc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); return best


@torch.no_grad()
def predict_seq(model, X, bs=1024):
    model.eval(); out = []
    for b in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.as_tensor(np.asarray(X[b:b + bs]), dtype=torch.long)).squeeze(-1)).numpy())
    return np.concatenate(out)


def evaluate(p_va, p_te, extra):
    tau1, tau01 = S.thr_at_fpr(p_va, yva, 0.01), S.thr_at_fpr(p_va, yva, 0.001)
    R = {"tau1": tau1, "tau01": tau01, "test": S.det_metrics(yte, p_te, tau1, tau01), "base_rate": S.base_rate_metrics(yte, p_te, tau1)}
    for k, p in extra.items():
        R.setdefault("simulated", {})[k] = S.det_metrics(yte, p, tau1, tau01)
    return R


t0 = time.time(); info = {"method": METHOD, "seed": SEED, "n_train": int(len(TR)), "n_val": int(len(VA)), "n_test": int(len(yte)),
                         "labels": "measured on observed data unless under 'simulated'"}
Xtr_tok, Xva_tok, Xte_tok = np.asarray(TOK["train"][TR]), np.asarray(TOK["train"][VA]), np.asarray(TOK["test"])
if METHOD == "nebula":
    cfg = dict(vocab_size=1692, maxlen=512, chunk_size=64, dModel=64, nHeads=8, dHidden=256, nLayers=2, numClasses=1,
               classifier_head=[64], layerNorm=False, dropout=0.3, norm_first=True)          # published config (train_example_torch.py)
    m = E.TransformerEncoderChunks(**cfg); info.update(config=cfg, params=int(sum(p.numel() for p in m.parameters())), lr=3e-4, batch=96)
    EP = int(os.environ.get("S6_EPOCHS", 6)); info["epochs"] = EP
    info["best_val_auc"] = train_seq(m, Xtr_tok, ytr, Xva_tok, yva, EP, 96, 3e-4, f"nebula_s{SEED}")
    p_va, p_te = predict_seq(m, Xva_tok), predict_seq(m, Xte_tok)
    extra = {f"M4_tamper@{f}": predict_seq(m, tamper_tok(Xte_tok, f, 100 + SEED, 1692)) for f in (0.1, 0.3, 0.5)}
elif METHOD == "quovadis":
    import lightgbm as lgb, xgboost as xgb
    # (i) static module: GBDT on EMBER v2 features (train part)
    Xs = np.load(os.path.join(CACHE, "D2_X_train.npy"), mmap_mode="r"); Xst = np.load(os.path.join(CACHE, "D2_X_test.npy"), mmap_mode="r")
    gb = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                            random_state=SEED, n_jobs=2, verbose=-1).fit(np.asarray(Xs[TR]), ytr)
    s_va, s_te = gb.predict_proba(np.asarray(Xs[VA]))[:, 1], gb.predict_proba(np.asarray(Xst))[:, 1]
    # (ii) emulation module: Core1DConvNet over the top-600 API vocabulary, first 150 calls (paper defaults)
    cnt = np.bincount(Xtr_tok[Xtr_tok > 1].ravel(), minlength=1692); keep = [t for t in np.argsort(-cnt) if t > 1][:598]
    remap = np.ones(1692, np.int64); remap[0] = 0; remap[keep] = np.arange(2, 600)
    f150 = lambda T: remap[np.asarray(T)[:, :150]]
    em = E.Core1DConvNet(vocab_size=600); EP = int(os.environ.get("S6_EPOCHS", 6))
    info.update(emulation_params=int(sum(p.numel() for p in em.parameters())), emulation_epochs=EP, seq_len=150, top_api=600,
                omitted_modules=["filepath (paths not released)", "MalConv raw bytes (no-live-malware rule)"])
    info["emulation_best_val_auc"] = train_seq(em, f150(Xtr_tok), ytr, f150(Xva_tok), yva, EP, 256, 1e-3, f"qv_emul_s{SEED}")
    e_va, e_te = predict_seq(em, f150(Xva_tok)), predict_seq(em, f150(Xte_tok))
    # meta-model on validation module scores (paper: XGBoost meta-model on held-out module outputs)
    meta = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=SEED, n_jobs=2).fit(np.c_[s_va, e_va], yva)
    P = lambda s, e: meta.predict_proba(np.c_[s, e])[:, 1]
    # meta scores on validation for the threshold: 5-fold out-of-fold to avoid fitting and thresholding on the same scores
    from sklearn.model_selection import cross_val_predict
    p_va = cross_val_predict(xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=SEED, n_jobs=2),
                             np.c_[s_va, e_va], yva, cv=5, method="predict_proba")[:, 1]
    p_te = P(s_te, e_te)
    e_missing = predict_seq(em, np.zeros((1, 150), np.int64))[0]     # empty report -> emulation module score
    extra = {"M4_missing@1.0": P(s_te, np.full_like(e_te, e_missing))}
    extra.update({f"M4_tamper@{f}": P(s_te, predict_seq(em, f150(tamper_tok(Xte_tok, f, 100 + SEED, 1692)))) for f in (0.1, 0.3, 0.5)})
    info["module_auc_test"] = {"static_gbdt": float(S.MT.roc_auc_score(yte, s_te)) if hasattr(S, "MT") else None,
                               "emulation_cnn": float(S.MT.roc_auc_score(yte, e_te)) if hasattr(S, "MT") else None}
else:
    raise SystemExit("unknown method")
R = {"info": info, **evaluate(p_va, p_te, extra)}; R["runtime_s"] = round(time.time() - t0, 1)
json.dump(R, open(os.path.join(OUT, f"res_{METHOD}_s{SEED}.json"), "w"), indent=1)
np.savez_compressed(os.path.join(OUT, f"pred_{METHOD}_s{SEED}.npz"), p_test=p_te.astype(np.float16), p_val=p_va.astype(np.float16))
print(json.dumps({"done": METHOD, "seed": SEED, "auc": R["test"]["roc_auc"], "tpr_fpr01": R["test"]["tpr_fpr01"], "s": R["runtime_s"]}), flush=True)
