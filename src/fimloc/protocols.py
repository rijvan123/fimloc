# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Evaluation protocols and leakage controls: SHA-256 de-duplication, group-aware and temporal splits,
base-rate resampling, variant clusters (section-layout + import-set MinHash), and SIMULATED missing/tamper
perturbations (always labelled 'simulated'; applied equally to benign and malicious samples)."""
import hashlib
import numpy as np


def dedupe_by_hash(ids):
    """Indices of the first occurrence of each SHA-256 (within and across datasets before splitting)."""
    seen, keep = set(), []
    for i, h in enumerate(ids):
        if h not in seen:
            seen.add(h); keep.append(i)
    return np.array(keep)


def group_split(groups, test_frac=0.2, val_frac=0.1, seed=0):
    """Every group (e.g., all memory dumps of one sample, or one variant cluster) lies wholly on one side."""
    rng = np.random.default_rng(seed); ug = np.array(sorted(set(groups))); rng.shuffle(ug)
    n = len(ug); te = set(ug[: int(n * test_frac)]); va = set(ug[int(n * test_frac): int(n * (test_frac + val_frac))])
    g = np.asarray(groups)
    return (np.where(~np.isin(g, list(te | va)))[0], np.where(np.isin(g, list(va)))[0], np.where(np.isin(g, list(te)))[0])


def temporal_split(times, cut_train, cut_val=None):
    """Train on t < cut_val (or cut_train), validate on [cut_val, cut_train), test on t >= cut_train. No random splits across time."""
    t = np.asarray(times)
    if cut_val is None:
        return np.where(t < cut_train)[0], np.array([], int), np.where(t >= cut_train)[0]
    return np.where(t < cut_val)[0], np.where((t >= cut_val) & (t < cut_train))[0], np.where(t >= cut_train)[0]


def base_rate_subsample(y, pi, seed=0):
    """Keep all benign test samples and subsample malicious ones to base rate pi (P-base-rate)."""
    rng = np.random.default_rng(seed); y = np.asarray(y)
    ben = np.where(y == 0)[0]; mal = np.where(y == 1)[0]
    n_mal = int(round(pi / (1 - pi) * len(ben)))
    return np.sort(np.concatenate([ben, rng.choice(mal, min(n_mal, len(mal)), replace=False)]))


def minhash(tokens, n_perm=128, seed=1):
    """MinHash signature of a set of strings (import-set signature)."""
    if not tokens:
        return np.full(n_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    hv = np.array([int.from_bytes(hashlib.sha1(t.encode()).digest()[:8], "little") for t in tokens], dtype=np.uint64)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**61 - 1, n_perm, dtype=np.uint64); b = rng.integers(0, 2**61 - 1, n_perm, dtype=np.uint64)
    return ((a[:, None] * hv[None, :] + b[:, None]) % np.uint64(2**61 - 1)).min(1)


def variant_clusters(layout_keys, import_sigs, families, jaccard=0.8, min_clusters=3, min_samples=20):
    """S2 procedure: exact grouping on section-layout key, then single-linkage merge of groups whose
    import-set MinHash Jaccard estimate >= threshold; returns cluster id per sample (-1 = family not usable)."""
    fam = np.asarray(families); out = np.full(len(fam), -1); next_id = 0
    for f in np.unique(fam[fam >= 0]):
        idx = np.where(fam == f)[0]
        groups = {}
        for i in idx:
            groups.setdefault(layout_keys[i], []).append(i)
        keys = list(groups); parent = list(range(len(keys)))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        reps = np.stack([np.asarray(import_sigs[groups[k][0]]) for k in keys]) if keys else np.zeros((0, 1))
        for a0 in range(0, len(keys), 256):  # blocked pairwise MinHash agreement (same result as the double loop)
            blk = reps[a0:a0 + 256]
            sim = (blk[:, None, :] == reps[None, :, :]).mean(2)
            for i, j in zip(*np.where(sim >= jaccard)):
                a, b = a0 + i, j
                if b > a:
                    parent[find(a)] = find(b)
        roots = {find(a) for a in range(len(keys))}
        if len(roots) < min_clusters or len(idx) < min_samples:
            continue
        rid = {r: next_id + j for j, r in enumerate(sorted(roots))}; next_id += len(roots)
        for a, k in enumerate(keys):
            out[groups[k]] = rid[find(a)]
    return out


def simulate_missing(avail, m, rate, seed=0):
    """SIMULATED: drop modality m for a fraction 'rate' of samples (P-missing)."""
    rng = np.random.default_rng(seed); a = avail.copy()
    a[rng.random(len(a)) < rate, m] = 0
    return a


def simulate_tamper(X, cols, rate, scale=3.0, seed=0):
    """SIMULATED feature-space tampering of integrity-relevant columns, applied to a random fraction of ALL samples
    (benign and malicious alike), so the tamper flag carries no class information. Returns (X', flag)."""
    rng = np.random.default_rng(seed); X2 = X.copy(); flag = rng.random(len(X)) < rate
    sd = X[:, cols].std(0) + 1e-6
    X2[np.ix_(flag, cols)] += rng.normal(0, scale, (flag.sum(), len(cols))) * sd
    return X2, flag
