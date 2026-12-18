# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Localization ground-truth rules for D1 (frozen at S4, before any model is trained).
M3: a capa capability is a true evidence region of a malicious sample if its namespace starts with one of the
prefixes mapped from the sample's EMBER2024 behaviour tags (ClarAVy). The map was written from the capa
namespace taxonomy and the tag meanings only; it is a stated operational choice, reported as such.
M1/M2: a ClarAVy packer tag maps to the section-table group (M1, plus sections whose names match the packer)
and to the byte-entropy group (M2). Obfuscation evaluation label = packer tag present (never an input)."""
BEH2NS = {
    "backdoor": ["communication/", "host-interaction/process/create", "host-interaction/service"],
    "remoteshell": ["communication/", "host-interaction/process/create"],
    "ircbot": ["communication/"], "proxy": ["communication/"], "ddos": ["communication/"], "flooder": ["communication/"],
    "downloader": ["communication/http", "communication/", "host-interaction/file-system/write", "load-code/"],
    "dropper": ["host-interaction/file-system/write", "executable/resource", "load-code/", "host-interaction/process/create"],
    "injector": ["host-interaction/process/inject", "load-code/"],
    "selfmod": ["load-code/", "anti-analysis/obfuscation"],
    "spyware": ["collection/", "communication/"], "keylogger": ["collection/keylog"],
    "stealer": ["collection/", "host-interaction/file-system/read"], "passwordstealer": ["collection/"],
    "banker": ["collection/", "communication/http"], "gamethief": ["collection/"],
    "ransom": ["impact/", "data-manipulation/encryption", "host-interaction/file-system"],
    "wiper": ["impact/", "host-interaction/file-system/delete"], "killfiles": ["host-interaction/file-system/delete"],
    "delfiles": ["host-interaction/file-system/delete"],
    "worm": ["host-interaction/file-system", "communication/", "persistence/"],
    "virus": ["host-interaction/file-system", "executable/pe"], "infector": ["host-interaction/file-system", "executable/pe"],
    "autorun": ["persistence/", "host-interaction/file-system"], "regrun": ["persistence/registry"],
    "servstart": ["host-interaction/service", "persistence/service"], "rootkit": ["host-interaction/driver"],
    "coinminer": ["host-interaction/hardware", "data-manipulation/hashing"],
    "clicker": ["communication/http"], "adware": ["communication/http"], "startpage": ["host-interaction/registry"],
    "bho": ["host-interaction/registry", "persistence/"], "antiav": ["anti-analysis/", "host-interaction/process/terminate"],
}
PACKER_SECTION_HINTS = {"upx": ["upx"], "vmprotect": [".vmp"], "themida": [".themida", ".winlice"], "aspack": [".aspack", ".adata"],
                        "petite": [".petite"], "nspack": [".nsp", "nsp"], "mpress": [".mpress"], "pecompact": ["pec"],
                        "upack": [".upack"], "enigma": [".enigma"], "nsis": [".ndata"], "molebox": [".molebox"]}


def m3_truth(behaviour, caps):
    """Indices of capabilities (in the sample's caps list) that are true evidence regions."""
    pref = [p for b in behaviour for p in BEH2NS.get(b, [])]
    return [i for i, c in enumerate(caps) if any(c[0].startswith(p) for p in pref)]


def m1_section_truth(packers, sections):
    """Indices of sections whose names match a packer tag (section-level M1 ground truth)."""
    hints = [h for p in packers for h in PACKER_SECTION_HINTS.get(p, [])]
    return [i for i, s in enumerate(sections) if any(h in (s[0] or "").lower() for h in hints)]
