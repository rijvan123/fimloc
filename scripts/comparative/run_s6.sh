#!/bin/sh
# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
# two workers, each runs its job list in order; skips finished results (resume with the same command)
cd "${FIMLOC_WORK:-work}"
w() { for j in "$@"; do m=${j%_*}; s=${j##*_}; [ -f results/res_${m}_s${s}.json ] && continue
  if [ $m = nebula ]; then E=3; else E=6; fi
  S6_EPOCHS=$E python -I scripts/s6_repro_d2.py "$FIMLOC_SRC" "$FIMLOC_CACHE" results $m $s >> logs/${m}_s${s}.log 2>&1; done; }
w quovadis_0 nebula_0 nebula_2 nebula_4 &
w quovadis_1 quovadis_2 quovadis_3 quovadis_4 nebula_1 nebula_3 &
wait
