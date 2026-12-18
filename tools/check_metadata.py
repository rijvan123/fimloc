#!/usr/bin/env python3
# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Check that the author metadata, title, journal, version and licence are present and consistent in every
metadata file and code header, and that no placeholder is left. The Zenodo DOI token XXXXXXX is the only
placeholder allowed, and only until tools/update_doi.py has run (use --final to forbid it too).

Usage: python -I tools/check_metadata.py [--final]      exit status 0 = pass, 1 = fail
"""
import sys, re, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
TITLE = ("Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence Localization "
         "of Obfuscated and Polymorphic Malware")
NAME, MAIL, GH = "Rijvan Beg", "rijvan.beg@gmail.com", "https://github.com/rijvan123/fimloc"
AFF = "Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India"
JOURNAL = "International Journal of Machine Learning and Cybernetics"
VERSION = "1.0.0"
DOI_TOKEN = "XXXXXXX"
PLACEHOLDERS = re.compile(r"\b(TODO|FIXME|TBD|lorem ipsum|your[_ ]name|example\.com|0000-0000-0000-0000)\b|<(author|email|doi|name)>", re.I)
TEXT_EXT = {".py", ".sh", ".md", ".cff", ".bib", ".json", ".toml", ".txt", ".cfg", ".yml", ".yaml"}
SKIP_DIRS = {"derived_data", "results", ".git", "__pycache__", ".pytest_cache"}
final = "--final" in sys.argv
errors = []


def need(path, *items):
    t = (ROOT / path).read_text(encoding="utf-8")
    for it in items:
        if it not in t:
            errors.append(f"{path}: missing {it!r}")
    return t


need("README.md", TITLE, NAME, MAIL, AFF, JOURNAL, GH, "MIT")
need("LICENSE", "MIT License", "Copyright (c) 2026 Rijvan Beg")
need("CITATION.cff", TITLE, "family-names: Beg", "given-names: Rijvan", MAIL, AFF, GH, f"version: {VERSION}", "license: MIT", JOURNAL)
need("CITATION.bib", TITLE, "Beg, Rijvan", JOURNAL, f"v{VERSION}")
need("pyproject.toml", TITLE, NAME, MAIL, f'version = "{VERSION}"', 'name = "fimloc"', GH)
need("docs/index.md", TITLE, NAME, MAIL, AFF, JOURNAL)
z = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
if TITLE not in z.get("title", ""): errors.append(".zenodo.json: title")
if z.get("creators", [{}])[0].get("name") != "Beg, Rijvan": errors.append(".zenodo.json: creator")
if z.get("creators", [{}])[0].get("affiliation") != AFF: errors.append(".zenodo.json: affiliation")
if z.get("license") != "MIT" or z.get("version") != f"v{VERSION}": errors.append(".zenodo.json: licence/version")
init = (ROOT / "src/fimloc/__init__.py").read_text(encoding="utf-8")
if f'__version__ = "{VERSION}"' not in init: errors.append("src/fimloc/__init__.py: __version__")

for p in sorted(ROOT.rglob("*")):
    if not p.is_file() or p.suffix not in TEXT_EXT or SKIP_DIRS & set(p.relative_to(ROOT).parts):
        continue
    rel = p.relative_to(ROOT).as_posix(); t = p.read_text(encoding="utf-8", errors="replace")
    if rel != "tools/check_metadata.py" and PLACEHOLDERS.search(t):
        errors.append(f"{rel}: placeholder {PLACEHOLDERS.search(t).group(0)!r}")
    if DOI_TOKEN in t and rel not in ("tools/check_metadata.py", "tools/update_doi.py") and final:
        errors.append(f"{rel}: Zenodo DOI token still present")
    if p.suffix in (".py", ".sh") and rel not in ("tools/check_metadata.py", "tools/update_doi.py"):
        head = "\n".join(t.splitlines()[:6])
        for it in ("FIMLoc", "Author: Rijvan Beg", MAIL, "Licence: MIT"):
            if it not in head:
                errors.append(f"{rel}: header lacks {it!r}")

token_files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and p.suffix in TEXT_EXT
               and not SKIP_DIRS & set(p.relative_to(ROOT).parts) and DOI_TOKEN in p.read_text(encoding="utf-8", errors="replace")
               and p.name not in ("check_metadata.py", "update_doi.py")]
print(json.dumps({"status": "FAIL" if errors else "PASS", "mode": "final" if final else "pre-DOI",
                  "doi_token_files": token_files, "errors": errors}, indent=1))
sys.exit(1 if errors else 0)
