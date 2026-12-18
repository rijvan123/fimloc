# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D1 EMBER2024 cache: unique-file thrember vectors (M1, M2), capa multi-hot (M3), indicators, labels, tags,
variant clusters, localization ground truth. Usage: python -I s5_prep_d1.py <code_dir> <side_dir> <parsed_D1_dir> <analysis_dir> <out_npz>
Reads parsed arrays and side tables only (no binaries). Packer tags are stored as evaluation labels, never as inputs."""
import sys, os, gzip, json
import numpy as np
sys.path.insert(0, sys.argv[1])
from fimloc import data_ember as de, gt_rules as gr

SIDE, PARSED, AN, OUT = sys.argv[2:6]
vocab = json.load(open(os.path.join(AN, "D1_m3_vocab.json"))); vid = {v: i for i, v in enumerate(vocab)}
SPLITS = [("Win32_train", 0), ("Win64_train", 0), ("Win32_test", 1), ("Win64_test", 1), ("Mixed_challenge", 2)]
X, M3, IO, rows = [], [], [], []
for s, code in SPLITS:
    side = np.load(os.path.join(SIDE, f"{s}_side.npz"))
    ms = [json.loads(l) for l in gzip.open(os.path.join(SIDE, f"{s}_meta.jsonl.gz"), "rt")]
    byfile = {}
    for i, m in enumerate(ms):
        byfile.setdefault(m["file"], []).append(i)
    order = []
    for f in sorted(byfile):
        d = np.load(os.path.join(PARSED, s, f + ".npz"))
        ids = byfile[f]; pos = {h: j for j, h in enumerate(d["sha256"])}   # parsed files were re-deduplicated after S4: map by SHA-256
        X.append(d["X"][[pos[ms[i]["sha256"]] for i in ids]].astype(np.float32)); order += ids
    IO.append(side["iota"][order])
    for i in order:
        m = ms[i]; v = np.zeros(len(vocab), np.uint8); gt3 = np.zeros(len(vocab), np.uint8)
        for c in m["caps"]:
            k = vid.get(f"{c[0]}::{c[1]}")
            if k is not None:
                v[k] = 1
        if m["y"] == 1:
            for c in gr.m3_truth(m["behavior"], m["caps"]):
                k = vid.get(f"{m['caps'][c][0]}::{m['caps'][c][1]}")
                if k is not None:
                    gt3[k] = 1
        M3.append(np.r_[v, gt3])
        names = " ".join((x[0] or "").lower() for x in m["sections"])
        rows.append(dict(split=code, sha=m["sha256"], y=m["y"], week=m["week_id"], fsd=m["fsd"], family=m["family"] or "",
                         packer=(m["packer"][0] if m["packer"] else ""), n_packer=len(m["packer"]),
                         capa_packer=int(any(c[0].startswith("anti-analysis/packer") for c in m["caps"])),
                         sec_hint=int(any(h in names for hs in gr.PACKER_SECTION_HINTS.values() for h in hs)),
                         behav="|".join(m["behavior"]), ftype=m["file_type"] or "", src=s))
X = np.concatenate(X); M3a = np.stack(M3); IO = np.concatenate(IO)
cl_tr = np.load(os.path.join(AN, "D1_train_variant_clusters.npy")); vm_tr = np.load(os.path.join(AN, "D1_train_pvariant_testmask.npy"))
n_tr = sum(r["split"] == 0 for r in rows)
assert len(cl_tr) == n_tr, (len(cl_tr), n_tr)
var = np.full(len(rows), -1); var[:n_tr] = cl_tr; vtest = np.zeros(len(rows), bool); vtest[:n_tr] = vm_tr
col = lambda k, dt=None: np.array([r[k] for r in rows], dtype=dt)
mask_caps = np.array([v.startswith("anti-analysis/packer") for v in vocab])
np.savez(OUT, X=X, M3=M3a[:, :len(vocab)], GT3=M3a[:, len(vocab):], iota=IO, split=col("split", np.int8), y=col("y", np.int8),
         week=col("week", np.int16), fsd=col("fsd", np.int64), family=col("family"), packer=col("packer"),
         capa_packer=col("capa_packer", np.int8), sec_hint=col("sec_hint", np.int8), behav=col("behav"), ftype=col("ftype"),
         sha=col("sha"), var=var, vtest=vtest, vocab=np.array(vocab), packer_caps=mask_caps)
print(json.dumps({"n": len(rows), "X": X.shape, "M3": int(M3a.shape[1] // 2), "per_split": np.bincount(col("split", np.int8)).tolist(),
                  "gt3_samples": int((M3a[:, len(vocab):].sum(1) > 0).sum()), "packer_vocab_caps": int(mask_caps.sum())}))
