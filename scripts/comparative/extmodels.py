# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Load the published model classes from the authors' repositories without their package __init__ side effects.
Nebula (MIT): nebula/models/attention.py -> TransformerEncoderChunks.
Quo Vadis emulation module (as packaged in the Nebula repo, MIT): nebula/models/quovadis -> Core1DConvNet."""
import importlib.util, sys, types, os
EXT = os.environ.get("FIMLOC_EXT", "ext/nebula/nebula/models")


def _load(name, path, pkg=None):
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[os.path.dirname(path)] if pkg else None)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


att = _load("neb_attention", os.path.join(EXT, "attention.py"))
TransformerEncoderChunks = att.TransformerEncoderChunks
qv = _load("neb_quovadis", os.path.join(EXT, "quovadis", "__init__.py"), pkg=True)
Core1DConvNet = qv.Core1DConvNet
