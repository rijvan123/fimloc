# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Loaders for the M4 dynamic modality built at S4 (scripts/s4_d2_build.py, scripts/s4_d3_build.py).
D2 Quo Vadis: Speakeasy API-name sequences (vocabulary fitted on the training split) + EMBER v2 static rows.
D3 WinMET: CAPEv2 API-name sequences with call-level ground-truth windows from signature marks."""
import os, gzip, json, glob, collections
import numpy as np


def pad(seqs, L, pad_id=0):
    out = np.full((len(seqs), L), pad_id, np.int32)
    for i, s in enumerate(seqs):
        s = s[:L]; out[i, :len(s)] = s
    return out


def load_d2(side_dir, split, L=1024):
    z = np.load(os.path.join(side_dir, f"D2_{split}_m4.npz"))
    tok, off = z["tokens"], z["offsets"]
    seqs = [tok[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    meta = [json.loads(l) for l in gzip.open(os.path.join(side_dir, f"D2_{split}_meta.jsonl.gz"), "rt")]
    return pad(seqs, L), z["iota4"], meta


def load_d3(side_dir, L=4096, W=16, vocab=None, min_count=5):
    """Returns (tokens (n, L), iota4 (n, 5), gt (n, L // W) bool, meta, vocab). Fit vocab on training rows only:
    call once with vocab=None on the training subset's records, then pass the returned vocab for the rest."""
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(side_dir, "D3_m4.part*.jsonl.gz"))) for l in gzip.open(f, "rt")]
    if vocab is None:
        cnt = collections.Counter(a for r in recs for a in r["seq"])
        vocab = ["<pad>", "<unk>"] + sorted(a for a, c in cnt.items() if c >= min_count)
    idx = {a: i for i, a in enumerate(vocab)}
    tokens = pad([[idx.get(a, 1) for a in r["seq"]] for r in recs], L)
    gt = np.zeros((len(recs), L // W), bool)
    for i, r in enumerate(recs):
        gt[i, [w for w in r["gt_windows"] if w < L // W]] = True
    meta = [{k: r[k] for k in ("sha256", "family", "is_pe", "n_calls", "n_call_marks")} for r in recs]
    return tokens, np.array([r["iota4"] for r in recs], np.float32), gt, meta, vocab
