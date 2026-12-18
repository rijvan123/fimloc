# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 / D2 Quo Vadis cache: EMBER v2 static vectors (M1 structure, M2 bytes/strings), Speakeasy API sequences (M4),
integrity indicators, labels. Usage: python -I s5_prep_d2.py <raw_kept_D2_ember_dir> <parsed_D2_dir> <out_npz>
The 446 SHA-256 values that appear in both released splits are removed from training (S4 finding).
M1/M2 indicators are computed from the EMBER v2 vector itself (Quo Vadis ships no raw PE records)."""
import sys, os, gzip, json, math
import numpy as np

EMB, D2, OUT = sys.argv[1:4]
# EMBER v2 layout (2,381): histogram 0:256, byteentropy 256:512, strings 512:616, general 616:626, header 626:688,
# section 688:943, imports 943:2223, exports 2223:2351, datadirectories 2351:2381
V2 = dict(histogram=(0, 256), byteentropy=(256, 512), strings=(512, 616), general=(616, 626), header=(626, 688),
          section=(688, 943), imports=(943, 2223), exports=(2223, 2351), datadirectories=(2351, 2381))
TS_MAX = 1651363200  # 2022-05-01, after the end of the Quo Vadis collection
TS_MIN = 788918400   # 1995-01-01


def feats(split):
    cache = {}
    def get(cls):
        if cls not in cache:
            cache[cls] = np.load(os.path.join(EMB, split, cls, "features.npy"), mmap_mode="r")
        return cache[cls]
    return get


def indicators(x):
    gen = x[616:626]; size = max(gen[0], 1); ts = x[626]
    be = x[256:512].reshape(16, 16).sum(1); be = be / max(be.sum(), 1e-9)          # mass per entropy bin (0..15 -> 0..8 bits)
    st = x[512:616]
    sec = x[688:693]
    m1 = [float(ts == 0 or ts < TS_MIN or ts > TS_MAX), float(gen[7] == 0), float(gen[2] == 0), float(gen[4] < 10),
          math.log1p(max(gen[4], 0)), float(sec[0] == 0), math.log1p(max(sec[1], 0) + max(sec[2], 0)), float(gen[8] > 0)]
    m2 = [float((be * (np.arange(16) + 0.5) / 2).sum()), float(be[-2:].sum()), -math.log1p(max(st[0], 0) / size * 1e3), float(st[99])]   # string entropy (v2 strings index 99)
    return np.array(m1, np.float32), np.array(m2, np.float32)


out = {}
metas = {s: [json.loads(l) for l in gzip.open(os.path.join(D2, f"D2_{s}_meta.jsonl.gz"), "rt")] for s in ("train", "test")}
dup = {m["sha256"] for m in metas["train"]} & {m["sha256"] for m in metas["test"]}
for s in ("train", "test"):
    d = np.load(os.path.join(D2, f"D2_{s}_m4.npz")); get = feats(s); ms = metas[s]
    keep = [i for i, m in enumerate(ms) if not (s == "train" and m["sha256"] in dup)]
    X = np.zeros((len(keep), 2381), np.float32); hs = np.zeros(len(keep), np.uint8); I1, I2 = [], []
    for j, i in enumerate(keep):
        m = ms[i]
        if m["has_static"]:
            X[j] = get(m["ember_class"])[m["ember_row"]]; hs[j] = 1
        a, b = indicators(X[j]); I1.append(a); I2.append(b)
    off = d["offsets"]; tok = d["tokens"]
    L = 512; T = np.zeros((len(keep), L), np.int32)
    for j, i in enumerate(keep):
        t = tok[off[i]:off[i + 1]][:L]; T[j, :len(t)] = t
    out[s] = dict(X=X, has_static=hs, iota1=np.array(I1), iota2=np.array(I2), iota4=d["iota4"][keep], tokens=T,
                  y=np.array([ms[i]["y"] for i in keep], np.int8), cat=np.array([ms[i]["category"] for i in keep]),
                  sha=np.array([ms[i]["sha256"] for i in keep]), has_m4=np.array([ms[i]["has_m4"] for i in keep], np.uint8))
np.savez(OUT, **{f"{s}_{k}": v for s, dd in out.items() for k, v in dd.items()}, dup_removed=len(dup))
print(json.dumps({"dup_removed": len(dup), **{s: {"n": len(dd["y"]), "mal": int(dd["y"].sum()), "static": int(dd["has_static"].sum()),
                                                   "m4": int(dd["has_m4"].sum())} for s, dd in out.items()}}))
