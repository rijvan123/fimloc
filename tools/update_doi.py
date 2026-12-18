#!/usr/bin/env python3
# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Replace the Zenodo DOI token in every text file of the repository (and, optionally, in extra files such as
the manuscript source) with the DOI given, then run check_metadata.py --final.

Usage: python -I tools/update_doi.py 10.5281/zenodo.1234567 [extra files ...]
"""
import sys, re, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOKEN = "10.5281/zenodo.XXXXXXX"
if len(sys.argv) < 2 or not re.fullmatch(r"10\.5281/zenodo\.\d{5,10}", sys.argv[1]):
    sys.exit("give the DOI as 10.5281/zenodo.<record number>")
doi = sys.argv[1]
TEXT_EXT = {".py", ".sh", ".md", ".cff", ".bib", ".json", ".toml", ".txt", ".tex"}
files = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in TEXT_EXT and "derived_data" not in p.parts
         and ".git" not in p.parts and p.name not in ("check_metadata.py", "update_doi.py")]
files += [pathlib.Path(f) for f in sys.argv[2:]]
changed = []
for p in files:
    t = p.read_text(encoding="utf-8")
    if TOKEN in t:
        p.write_text(t.replace(TOKEN, doi), encoding="utf-8"); changed.append(str(p))
print("updated:", *changed, sep="\n  ")
sys.exit(subprocess.call([sys.executable, "-I", str(ROOT / "tools" / "check_metadata.py"), "--final"]))
