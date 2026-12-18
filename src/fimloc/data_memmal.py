# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""D4 MemMal-D2024 parser (memory modality M5; separate benchmark, never joined to D1-D3 by sample).
Cleans the 'Year ' column name and month typos, parses Type-Family-hash-dumpIndex from 'Category',
drops exact duplicate rows, and groups memory dumps by sample hash so splits never separate dumps of one sample."""
import re
import numpy as np, pandas as pd

MONTHS = {"jan": 1, "january": 1, "february": 2, "march": 3, "marh": 3, "april": 4, "arpil": 4, "may": 5, "msy": 5,
          "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "novembe": 11,
          "nomver": 11, "novembber": 11, "december": 12, "dember": 12, "devember": 12, "dececmber": 12}
CAT_RE = re.compile(r"^(?P<type>[A-Za-z]+)-(?P<family>[A-Za-z0-9]+)-(?P<hash>[0-9a-fA-F]{32,64})-(?P<dump>\d+)\.raw$")
PLUGINS = ["pslist", "dlllist", "handles", "ldrmodules", "malfind", "psxview", "modules", "svcscan", "callbacks"]


def load(benign_csv, malware_csv):
    b = pd.read_csv(benign_csv); m = pd.read_csv(malware_csv)
    log = {"rows_benign_raw": len(b), "rows_malware_raw": len(m)}
    df = pd.concat([b, m], ignore_index=True).rename(columns={"Year ": "Year"})
    df["month_clean"] = df["Month"].astype(str).str.strip().str.lower().map(MONTHS)
    unknown = df.loc[df["Month"].notna() & df["month_clean"].isna(), "Month"].unique().tolist()
    log["month_values_unmapped"] = unknown
    parsed = df["Category"].str.extract(CAT_RE)
    df = pd.concat([df, parsed], axis=1)
    mal = df["Class"].eq("Malware")
    log["malware_unparsed_category"] = int((mal & df["hash"].isna()).sum())
    df["label"] = mal.astype(int)
    n0 = len(df); df = df.drop_duplicates().reset_index(drop=True)
    log["exact_duplicates_dropped"] = n0 - len(df)
    feats = [c for c in df.columns if "." in c and c.split(".")[0] in PLUGINS]
    const = [c for c in feats if df[c].nunique() <= 1]
    log["constant_features_dropped"] = const
    feats = [c for c in feats if c not in const]
    # sample id: malware -> hash (all memory dumps of one sample share a group); rows whose Category does not parse
    # keep the Category string; benign rows carry no sample id in the release, so each row is its own group
    df["group"] = df["hash"].fillna(df["Category"].astype(str))
    df.loc[df["label"].eq(0), "group"] = "benign_row_" + df.index[df["label"].eq(0)].astype(str)
    log["malware_unparsed_examples"] = df.loc[df["label"].eq(1) & df["hash"].isna(), "Category"].tolist()
    log["rows_final"] = len(df); log["n_features"] = len(feats)
    log["malware_samples_unique_hash"] = int(df.loc[df["label"].eq(1), "hash"].nunique())
    log["families"] = df.loc[df["label"].eq(1), "family"].value_counts().to_dict()
    log["types"] = df.loc[df["label"].eq(1), "type"].value_counts().to_dict()
    log["years_malware"] = df.loc[df["label"].eq(1), "Year"].value_counts().sort_index().to_dict()
    log["benign_has_year"] = bool(df.loc[df["label"].eq(0), "Year"].notna().any())
    g = df.groupby(feats, dropna=False)["label"].nunique()
    log["feature_vectors_with_conflicting_labels"] = int((g > 1).sum())
    return df, feats, log


def plugin_views(feats):
    """Volatility plugin groups used as sub-views of M5 for the integrity-gate transfer study."""
    return {p: [c for c in feats if c.startswith(p + ".")] for p in PLUGINS if any(c.startswith(p + ".") for c in feats)}
