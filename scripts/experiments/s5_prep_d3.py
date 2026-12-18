# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D3 WinMET v3 cache: API-call token sequences (first 4,096 calls), call-window ground truth (W = 16),
refined integrity indicators and AVClass family labels. Usage: python -I s5_prep_d3.py <parsed_D3_dir> <out_npz>
Refinement of iota4.4 (S4 note: the single evasion flag fired on 96.5 % of reports): the regular expression matched
generic names ('sleep', 'delay', 'stealth_*', 'vm_'). It is replaced by four per-category signature counts with CAPEv2
category prefixes: antivm_*, antisandbox_*, antidebug_* (without the two generic runtime signatures
antidebug_setunhandledexceptionfilter and antidebug_guardpages) and antiav_*. CAPE packer_* signatures are an
obfuscation evaluation label only and never an input."""
import sys, os, glob, gzip, json, math, collections
import numpy as np

SRC, OUT = sys.argv[1:3]
L, W = 4096, 16
GENERIC = {"antidebug_setunhandledexceptionfilter", "antidebug_guardpages"}
CATS = ["antivm_", "antisandbox_", "antidebug_", "antiav_"]
recs = []
for f in sorted(glob.glob(os.path.join(SRC, "D3_m4.part*.jsonl.gz"))):
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        recs.append((r["sha256"], r["family"], r["seq"], r["gt_windows"], r["signatures"], r["iota4"], r["is_pe"], r["n_calls"]))
rng = np.random.default_rng(2026)
perm = rng.permutation(len(recs))
split = np.zeros(len(recs), np.int8)                                   # 0 train 70 %, 1 calibration/validation 15 %, 2 test 15 %
split[perm[int(0.70 * len(recs)):int(0.85 * len(recs))]] = 1; split[perm[int(0.85 * len(recs)):]] = 2
cnt = collections.Counter(a for (r, s) in zip(recs, split) if s == 0 for a in r[2])
vocab = ["<pad>", "<unk>"] + sorted(a for a, c in cnt.items() if c >= 20); vid = {a: i for i, a in enumerate(vocab)}
fam_cnt = collections.Counter(r[1] for r, s in zip(recs, split) if s == 0)
fams = sorted(f for f, c in fam_cnt.items() if c >= 70 and f not in ("(n/a)", "", None)); fid = {f: i for i, f in enumerate(fams)}
T = np.zeros((len(recs), L), np.int32); G = np.zeros((len(recs), L // W), np.uint8); I = []; Y = []; PK = []; old = []
for j, (sha, fam, seq, gtw, sigs, io, is_pe, nc) in enumerate(recs):
    t = [vid.get(a, 1) for a in seq[:L]]; T[j, :len(t)] = t
    for w in gtw:
        if w < L // W:
            G[j, w] = 1
    c = [sum(s.startswith(p) and s not in GENERIC for s in sigs) for p in CATS]
    I.append([io[0], io[1], io[2], io[3]] + [math.log1p(x) for x in c]); old.append(io[4])
    Y.append(fid.get(fam, -1)); PK.append(int(any(s.startswith("packer_") for s in sigs)))
I = np.array(I, np.float32); Y = np.array(Y)
fire = {p: round(float((I[:, 4 + k] > 0).mean()), 4) for k, p in enumerate(CATS)}
np.savez(OUT, tokens=T, gtw=G, iota4=I, fam=Y, split=split, packer_sig=np.array(PK, np.int8), sha=np.array([r[0] for r in recs]),
         famname=np.array(fams), vocab=np.array(vocab), n_tok=(T > 0).sum(1))
S = {"reports": len(recs), "vocab": len(vocab), "families_ge70_train": len(fams), "labelled": int((Y >= 0).sum()),
     "split_counts": np.bincount(split).tolist(), "old_iota44_fire_rate": round(float(np.mean(old)), 4),
     "refined_iota44_fire_rate_per_category": fire, "refined_any": round(float((I[:, 4:] > 0).any(1).mean()), 4),
     "cape_packer_signature_rate": round(float(np.mean(PK)), 4), "with_gt_window": int((G.sum(1) > 0).sum()),
     "split_note": "random 70/15/15 split (seed 2026); WinMET parsed reports carry no report date, so no temporal split"}
json.dump(S, open(OUT.replace(".npz", "_summary.json"), "w"), indent=1); print(json.dumps(S))
