# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Author metadata and placeholder check run as a test (tools/check_metadata.py)."""
import subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_metadata_consistent():
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "check_metadata.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_ledger_detects_edit(tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    from fimloc import evidence as E
    L = E.Ledger(str(tmp_path / "l.jsonl"), "m")
    for i in range(5):
        L.append({"sha256": f"{i:064x}", "verdict": {"label": i % 2}})
    L.close()
    assert E.Ledger.verify(str(tmp_path / "l.jsonl"), L.genesis) == (True, -1)
    lines = (tmp_path / "l.jsonl").read_text().splitlines(); lines[2] = lines[2].replace('"label": 0', '"label": 1')
    (tmp_path / "l.jsonl").write_text("\n".join(lines) + "\n")
    assert E.Ledger.verify(str(tmp_path / "l.jsonl"), L.genesis)[0] is False
