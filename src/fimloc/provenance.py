# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Data Provenance Log: one CSV row per acquired file (URL, version/commit, licence, size, hashes, access date)."""
import csv, datetime, hashlib, os

FIELDS = ["dataset", "file", "source_url", "route", "version_or_commit", "licence", "bytes", "sha256", "md5",
          "published_checksum", "checksum_match", "access_utc", "status", "note"]


def file_hashes(path, chunk=1 << 20):
    s, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            s.update(b); m.update(b)
    return s.hexdigest(), m.hexdigest()


def log_row(csv_path, **kw):
    row = {k: kw.get(k, "") for k in FIELDS}
    if not row["access_utc"]:
        row["access_utc"] = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(row)
    return row
