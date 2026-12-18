# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Build Table 6 (comparison with published detectors) and Fig. S6 chart.
Usage: python -I s6_table6.py <s6_results> <s5_results_D2> <out_dir>
Reproduced rows (measured, our D2 split, mean ± s.d. over 5 seeds) are kept apart from reported rows (numbers printed
in the cited papers on their own data/protocols; verified in S6_candidates_verified.csv)."""
import sys, os, json, glob, math
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R6, R5, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)


def load(pat):
    out = {}
    for fn in glob.glob(pat):
        r = json.load(open(fn)); out[(r.get("job") or r["info"])["seed"]] = r
    return out


rows_rep = {"Quo Vadis meta-model [2] (static GBDT + emulation CNN; reproduced)": load(os.path.join(R6, "res_quovadis_s*.json")),
            "Nebula [3] (authors' transformer, API-sequence input; reproduced)": load(os.path.join(R6, "res_nebula_s*.json")),
            "LightGBM on EMBER v2 features (strongest S5 baseline)": load(os.path.join(R5, "res_d2_lgbm_s*.json")),
            "FIMLoc (this work)": load(os.path.join(R5, "res_d2_fimloc_s*.json")),
            "FIMLoc + caug (this work, variant)": load(os.path.join(R5, "res_d2_fimloc_caug_s*.json")),
            "API-sequence view only: window-CNN M4 encoder (S5 single-modality baseline)": load(os.path.join(R5, "res_d2_single_m4_s*.json"))}


def ms(v):
    v = np.array([x for x in v if x is not None and not math.isnan(x)], float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (float("nan"), 0)


f = lambda m, s, d=4: "—" if math.isnan(m) else f"{m:.{d}f} ± {s:.{d}f}"


def tamper_auc(r):
    if "simulated" in r: return r["simulated"].get("M4_tamper@0.5", {}).get("roc_auc")
    return r.get("simulated_tamper", {}).get("M4@0.5|visible", {}).get("roc_auc")


def missing_auc(r):
    if "simulated" in r: return r["simulated"].get("M4_missing@1.0", {}).get("roc_auc")
    return r.get("simulated_missing", {}).get("M4@1.0", {}).get("roc_auc")


ref = rows_rep["FIMLoc (this work)"]; hdr = ["Method", "Data / protocol", "Label", "Seeds", "ROC-AUC", "TPR @ FPR 1%", "TPR @ FPR 0.1%", "Macro-F1",
                                             "ΔAUC, M4 tamper 0.5 (sim.)", "P vs FIMLoc, AUC (Holm)"]
rows, ps, summ = [], [], {}
for name, R in rows_rep.items():
    if not R: continue
    sd = sorted(R); g = lambda k: [R[s]["test"][k] for s in sd]
    dt = [R[s]["test"]["roc_auc"] - (tamper_auc(R[s]) if tamper_auc(R[s]) is not None else float("nan")) for s in sd]
    common = sorted(set(sd) & set(ref)); p = float("nan")
    if name != "FIMLoc (this work)" and len(common) > 1:
        p = float(stats.ttest_rel([R[s]["test"]["roc_auc"] for s in common], [ref[s]["test"]["roc_auc"] for s in common]).pvalue)
    ps.append(p)
    rows.append([name, "D2 Quo Vadis, release split (Jan→Apr 2022), 17,402 test files", "measured", len(sd), f(*ms(g("roc_auc"))), f(*ms(g("tpr_fpr1"))),
                 f(*ms(g("tpr_fpr01"))), f(*ms(g("macro_f1"))), f(*ms(dt)), p])
    summ[name] = {k: ms(g(k)) for k in ("roc_auc", "tpr_fpr1", "tpr_fpr01", "macro_f1")}; summ[name]["d_tamper"] = ms(dt)
QV = rows_rep["Quo Vadis meta-model [2] (static GBDT + emulation CNN; reproduced)"]
if QV:
    ea = [QV[k]["info"]["module_auc_test"]["emulation_cnn"] for k in sorted(QV)]
    rows.append(["API-sequence view only: Quo Vadis emulation module [2] (reproduced)", "D2, same split", "measured", len(ea), f(*ms(ea)), "—", "—", "—", "—", float("nan")]); ps.append(float("nan"))
valid = [i for i, p in enumerate(ps) if not math.isnan(p)]
adj = np.ones(len(ps)) * float("nan")
if valid:
    o = sorted(valid, key=lambda i: ps[i]); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(o) - k) * ps[i])); adj[i] = run
for r, p, a in zip(rows, ps, adj):
    r[-1] = "—" if math.isnan(p) else f"{p:.3g} ({a:.3g})"
# reported rows: exact values printed in the cited papers (see S6_candidates_verified.csv for table/section)
rep = [["Nebula [3], as reported (whitespace tokenizer)", "Speakeasy reports of the Quo Vadis samples; authors' test set (Table 7)", "reported", "—", "0.9664", "—", "0.5703", "F1 0.9058", "—", "—"],
       ["Quo Vadis [2], as reported (4 modules incl. file path, MalConv)", "Quo Vadis test set (Sec. 5.1)", "reported", "—", "—", "—", "0.8628 (detection rate)", "—", "—", "—"],
       ["EMBER2024 LightGBM [1], as reported", "EMBER2024 test set (Sec. 4.1); our D1 LightGBM: 0.9960", "reported", "—", "0.9949", "0.9448", "—", "—", "—", "—"],
       ]
rep_esm = [["Mamba gated static fusion, Chen et al. [22], as reported", "authors' 42k Hybrid-RAW set (abstract; Tables 7–8)", "reported", "—", "0.978", "0.811", "0.602", "F1 0.961", "—", "—"],
           ["Incomplete-evidence detector, Karbab [41] (preprint), as reported", "author's Win32 sets (Table 7)", "reported", "—", "0.999", "0.990", "—", "F1 0.990", "—", "—"],
           ["MeMalDet, Maniriho et al. [6], as reported", "MemMal-D2024, binary, train 2017–2019 / test 2020 (Tables 8, 10)", "reported", "—", "—", "—", "—", "accuracy 98.82% (TestsetA3); weighted F1 0.9872 (TestsetA1)", "—", "—"],
           ["EmberGBDT in EXE-Bench, Ponte et al. [14], as reported", "EMBER 2017 training; temporal bins of the Quo Vadis Speakeasy set (Table I)", "reported", "—", "—", "—", "—", "temporal score T 0.78; performance score P 0.99 (composite, not AUC)", "—", "—"]]
allrows = rows + rep
import csv
with open(os.path.join(OUT, "Table6_comparison.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(allrows)
md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + \
     ["| **Reported in the cited papers (different data or protocol; not directly comparable)** |" + " |" * (len(hdr) - 1)] + \
     ["| " + " | ".join(str(c) for c in r) + " |" for r in rep]
notes = ["Upper block MEASURED here on the same D2 split, features and thresholds as S5 (thresholds fixed on validation benign files); mean ± s.d. over seeds 0–4; P = exact two-sided paired t-test over seeds against FIMLoc ROC-AUC, Holm over the rows; ΔAUC column is SIMULATED corruption of the API-call sequence.",
         "Reproductions use the authors' published model classes and configurations (Nebula MIT, Quo Vadis GPL-3.0). Adaptations: Nebula reads our API-call tokens (L = 512) instead of BPE tokens of full JSON reports (raw reports not kept after S4) and is trained for 3 epochs on CPU; Quo Vadis uses its static and emulation modules only (file paths are not released; MalConv needs raw bytes, excluded by the no-live-malware rule).",
         "Lower block REPORTED: values as printed in the cited papers on their own datasets and protocols; they are context, not a ranking. Nebula's and Quo Vadis's test sets differ from our de-duplicated D2 test set; EMBER2024's paper also gives 0.9969 in its Table 5 (all files) — the Sec. 4.1 value is cited.",
         "Reference numbers [n] follow the S1 shortlist; all are cited in Sect. 2."]
open(os.path.join(OUT, "Table6_comparison.md"), "w").write("\n".join(md) + "\n\n" + "\n".join("Note: " + n for n in notes) + "\n")
with open(os.path.join(OUT, "TableS8_reported_extended.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(rep_esm)
open(os.path.join(OUT, "TableS8_reported_extended.md"), "w").write("\n".join(["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(r) + " |" for r in rep_esm]) + "\n\nNote: REPORTED values as printed in the cited papers, on their own data; context only. Full verification log: S6_candidates_verified.csv.\n")
json.dump(summ, open(os.path.join(OUT, "Table6_summary.json"), "w"), indent=1, default=float)
# chart: reproduced rows, AUC and TPR at 0.1% FPR
names = [n for n in summ if not n.startswith("API-sequence")]; short = ["Quo Vadis [2]", "Nebula [3]", "LightGBM", "FIMLoc", "FIMLoc+caug"][:len(names)]
short = [{"Quo Vadis": "Quo Vadis [2]", "Nebula [": "Nebula [3]", "LightGBM": "LightGBM", "FIMLoc (": "FIMLoc", "FIMLoc +": "FIMLoc + caug"}[next(k for k in ("Quo Vadis", "Nebula [", "LightGBM", "FIMLoc (", "FIMLoc +") if n.startswith(k))] for n in names]
MM = 1 / 25.4; fig, ax = plt.subplots(1, 3, figsize=(174 * MM, 55 * MM), layout="constrained")
for a, (k, t) in zip(ax, (("roc_auc", "(a) ROC-AUC"), ("tpr_fpr01", "(b) TPR at FPR 0.1%"), ("d_tamper", "(c) ΔAUC, M4 tamper 0.5 (sim.)"))):
    m = [summ[n][k][0] for n in names]; e = [summ[n][k][1] for n in names]
    a.bar(range(len(names)), m, yerr=e, capsize=2, color=["#7f7f7f", "#9e9e9e", "#2e8b57", "#1b4f9c", "#7fa7d9"][:len(names)], edgecolor="k", lw=0.3)
    a.set_xticks(range(len(names)), short, rotation=40, ha="right", fontsize=6); a.set_title(t, fontsize=7)
    if k == "roc_auc": a.set_ylim(min(m) - 0.01, 1.0)
for ext in ("pdf", "svg"): fig.savefig(os.path.join(OUT, f"Fig6b_reproduced_D2.{ext}"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig6b_reproduced_D2.png"), dpi=600, bbox_inches="tight")
print("ok", {n: round(summ[n]["roc_auc"][0], 4) for n in names})
