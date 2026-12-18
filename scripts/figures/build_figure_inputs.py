# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Build results/figure_inputs.npz, the only array input of make_results_figures.py besides the result JSONs.

It holds the D1 (EMBER2024) test labels and the seed-wise test scores of the five detectors drawn in the
base-rate precision-recall panel (Fig. 5d). Labels come from the S4 side tables; scores from the S5 prediction
files. No feature vectors and no file contents are stored.

Usage: python -I build_figure_inputs.py <side_dir D1> <S5 results/D1 dir> <out.npz>
"""
import sys, os, gzip, json, glob
import numpy as np

SIDE, PRED, OUT = sys.argv[1:4]


def test_labels():
    y = []
    for s in ("Win32_test", "Win64_test"):                       # same order as s5_prep_d1.py (split code 1)
        ms = [json.loads(l) for l in gzip.open(os.path.join(SIDE, f"{s}_meta.jsonl.gz"), "rt")]
        byfile = {}
        for i, m in enumerate(ms):
            byfile.setdefault(m["file"], []).append(i)
        for f in sorted(byfile):
            y += [ms[i]["y"] for i in byfile[f]]
    return np.array(y, np.int8)


y = test_labels()
arrs = {"y_test_d1": y}
for m in ("fimloc", "attn", "lgbm", "late", "early"):
    P = [np.load(f)["p_test"].astype(np.float32) for f in sorted(glob.glob(os.path.join(PRED, f"pred_temporal_{m}_s*.npz")))]
    assert P and all(len(p) == len(y) for p in P), (m, len(y), [len(p) for p in P])
    arrs[f"p_{m}"] = np.mean(P, 0).astype(np.float32)             # seed-averaged score, as in S5
    arrs[f"n_seeds_{m}"] = np.int8(len(P))
np.savez_compressed(OUT, **arrs)
print(json.dumps({"n_test": int(len(y)), "n_malicious": int(y.sum()), **{k: int(v) for k, v in arrs.items() if k.startswith("n_seeds")}}))
