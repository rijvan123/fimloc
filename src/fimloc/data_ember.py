# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""D1 EMBER2024 (feature version 3, thrember 0.1.0) loader: modality column groups, forensic integrity indicators
from the raw JSON-lines records, variant signatures and localization regions.

Field names and group dimensions are taken from the thrember source (FutureComputing4AI/EMBER2024, commit
0ef753e, src/thrember/features.py and model.py). NOT YET RUN ON THE DATASET: huggingface.co is blocked from the
workspace (S0/S4 host probes). Finding at S4: feature version 3 has NO capa group; behaviour, file-property and
packer tags are ClarAVy tags derived from antivirus labels, so modality M3 (capa capabilities) is unavailable in D1."""
import json, math
import numpy as np

# (name, dim) in vector order; total 2,568 (verified with thrember.PEFeatureExtractor().dim)
GROUPS = [("general", 7), ("histogram", 256), ("byteentropy", 256), ("strings", 177), ("header", 74),
          ("section", 224), ("imports", 1282), ("exports", 129), ("datadirectories", 34), ("richheader", 33),
          ("authenticode", 8), ("pefilewarnings", 88)]
OFFSETS = {}
_o = 0
for _n, _d in GROUPS:
    OFFSETS[_n] = list(range(_o, _o + _d)); _o += _d
DIM = _o
M1_GROUPS = ["general", "header", "section", "imports", "exports", "datadirectories", "richheader", "authenticode", "pefilewarnings"]
M2_GROUPS = ["histogram", "byteentropy", "strings"]
M1_COLS = sum((OFFSETS[g] for g in M1_GROUPS), [])
M2_COLS = sum((OFFSETS[g] for g in M2_GROUPS), [])
LABEL_FIELDS = ["sha256", "tlsh", "first_submission_date", "last_analysis_date", "detection_ratio", "label",
                "file_type", "family", "family_confidence", "behavior", "file_property", "packer", "exploit", "group"]
EARLIEST_PLAUSIBLE = 788918400  # 1995-01-01 UTC


def indicators(raw):
    """Integrity indicator vectors (iota_M1, iota_M2) from one raw record (larger = lower expected reliability).
    The packer tag is NOT used here (it is the obfuscation evaluation label)."""
    hdr = raw.get("header") or {}; coff = hdr.get("coff") or {}
    ts = coff.get("timestamp", 0) or 0
    first = raw.get("first_submission_date") or 0
    au = raw.get("authenticode") or {}
    secs = (raw.get("section") or {}).get("sections", []) or []
    ov = (raw.get("section") or {}).get("overlay", {}) or {}
    imps = raw.get("imports") or {}
    n_funcs = sum(len(v) for v in imps.values())
    warns = raw.get("pefilewarnings") or []
    rich = raw.get("richheader") or []
    ents = [s.get("entropy", 0) for s in secs]
    exec_ents = [s.get("entropy", 0) for s in secs if "MEM_EXECUTE" in (s.get("props") or [])]
    gen = raw.get("general") or {}
    st = raw.get("strings") or {}
    size = max(gen.get("size", 1), 1)
    m1 = [
        float(ts == 0 or ts < EARLIEST_PLAUSIBLE or (first and ts > first)),   # iota1.1 implausible timestamp
        float(len(secs) == 0) + float(not hdr),                                 # iota1.2 structural anomaly proxy
        float(au.get("num_certs", 0) == 0),                                     # iota1.3 unsigned
        float(au.get("parse_error", 0) > 0) + float(au.get("self_signed", 0) > 0) + float(au.get("no_countersigner", 0) > 0 and au.get("num_certs", 0) > 0),
        float(len(rich) == 0),                                                  # iota1.4 Rich header absent
        math.log1p(len(warns)),                                                 # iota1.5 pefile warnings
        float(ov.get("size_ratio", 0) or 0),                                    # iota1.6 overlay ratio
        float(n_funcs < 10), math.log1p(n_funcs),                               # iota1.7 import sparsity
    ]
    m2 = [
        float(gen.get("entropy", 0) or 0),                                      # iota2.1 whole-file entropy
        float(max(ents) if ents else 0),                                        # iota2.2 max section entropy
        float(np.mean([e > 7.0 for e in exec_ents]) if exec_ents else 0.0),     # iota2.3 high-entropy exec share
        -math.log1p((st.get("numstrings", 0) or 0) / size * 1e3),               # iota2.4 low string density
    ]
    return np.array(m1, np.float32), np.array(m2, np.float32)


def layout_key(raw, size_bucket=True):
    """Variant signature (a): ordered section names, log2 size buckets and characteristic flags."""
    secs = (raw.get("section") or {}).get("sections", []) or []
    parts = []
    for s in secs:
        b = int(math.log2(s.get("size", 0) + 1)) if size_bucket else 0
        parts.append(f"{s.get('name','')}:{b}:{'|'.join(sorted(s.get('props') or []))}")
    return ";".join(parts)


def import_tokens(raw):
    """Variant signature (b): DLL!function tokens for MinHash."""
    imps = raw.get("imports") or {}
    return [f"{d.lower()}!{f}" for d, fs in imps.items() for f in fs]


def regions():
    """Localization regions of M1 and M2: one region per feature group (S2 record, Sect. 5)."""
    return {g: OFFSETS[g] for g, _ in GROUPS}


def iter_raw(path):
    """Stream raw JSON-lines records (one file at a time; never loads a whole split)."""
    with open(path) as f:
        for line in f:
            yield json.loads(line)
