# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 analysis: Tables 2-5 (+ ESM tables), Figs. 5-8, statistics for predictions P1-P6.
Usage: python -I s5_analysis.py <code_dir> <results_dir> <cache_dir> <out_dir>
Every number is read from a result file of this stage. Labels: measured (observed data), simulated (SIMULATED
perturbations), reported (none here: published results enter at S6). Statistics: mean +- s.d. over seeds; exact
two-sided P from the paired t-test over seeds (df = n_seeds - 1), Holm-corrected within each family of comparisons;
Cohen's d_z; 95 % CIs by bootstrap over test files (1,000 resamples) of the seed-averaged scores; Wilcoxon signed-rank
over seed x condition pairs where a prediction pools conditions (P1)."""
import sys, os, json, glob, collections, math
import numpy as np
sys.path.insert(0, sys.argv[1])
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, CACHE, OUT = sys.argv[2:5]
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True); os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.1})
MM = 1 / 25.4
NAMES = {"fimloc": "FIMLoc", "fimloc_caug": "FIMLoc + corruption-aug. calib.", "attn": "Attention (no integrity)", "attn_caug": "Attention + corruption aug.",
         "moe": "Mixture-of-experts weighting", "evid": "Evidential (DS) fusion", "concat": "Intermediate concat.", "early": "Early fusion (input concat.)",
         "single_m1": "Single M1 (MLP)", "single_m2": "Single M2 (MLP)", "single_m3": "Single M3 (MLP)", "single_m4": "Single M4 (window CNN)",
         "advtrain": "Adv.-trained static (FGSM)", "dann": "Domain-adv. (packer GRL)", "lgbm": "LightGBM (all)", "xgb": "XGBoost (all)",
         "late": "Late fusion (avg.)", "stack": "Stacking", "abl_nogate": "− integrity gate (β = 0)", "abl_nocon": "− L_con", "abl_novar": "− L_var",
         "abl_noobf": "− L_obf", "abl_non2": "− all N2 losses", "abl_nodrop": "− modality dropout", "abl_noint": "− L_int (untrained gate)",
         "abl_numin": "ν = min(g_s, g_d)"}
TIER = {"lgbm": "R0", "xgb": "R0", "single_m1": "R0", "single_m2": "R0", "single_m3": "R0", "single_m4": "R0", "early": "R1", "late": "R1", "stack": "R1",
        "attn": "R1", "moe": "R1", "evid": "R1", "concat": "R1", "advtrain": "R2", "dann": "R2", "fimloc": "P", "fimloc_caug": "P (variant)", "attn_caug": "R1 (aug.)"}
STY = {"fimloc": dict(c="#1b4f9c", ls="-", m="o"), "fimloc_caug": dict(c="#1b4f9c", ls="--", m="s"), "attn": dict(c="#c0392b", ls="-", m="^"),
       "attn_caug": dict(c="#c0392b", ls="--", m="v"), "late": dict(c="#7f7f7f", ls=":", m="D"), "lgbm": dict(c="#2e8b57", ls="-.", m="x"),
       "moe": dict(c="#8e44ad", ls="-", m="P"), "evid": dict(c="#d68910", ls="--", m="*"), "early": dict(c="#555555", ls="-", m="+"), "stack": dict(c="#16a085", ls=":", m="1")}


def load(pattern):
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RES, pattern)):
        r = json.load(open(f)); j = r["job"]; key = (j.get("protocol", "d2"), j["method"]) if "protocol" in j else ("d2", j["method"])
        if j["tag"].startswith("sweep_"):
            key = ("sweep", j["tag"].split("_s")[0].replace("sweep_", ""))
        out[key][j["seed"]] = r
    return out


def ms(vals, nd=4):
    v = np.array([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else (float("nan"), float("nan"), 0)


def fmt(m, s, nd=4):
    return "—" if math.isnan(m) else f"{m:.{nd}f} ± {s:.{nd}f}"


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); adj[i] = run
    return adj


def paired(a, b):
    """Exact two-sided paired t-test over seeds and Cohen's d_z (a - b)."""
    seeds = sorted(set(a) & set(b)); x = np.array([a[s] for s in seeds]); y = np.array([b[s] for s in seeds]); d = x - y
    if len(d) < 2 or np.allclose(d, d[0]):
        return float("nan"), float("nan"), len(d), float(d.mean()) if len(d) else float("nan")
    t = stats.ttest_rel(x, y); return float(t.pvalue), float(d.mean() / d.std(ddof=1)), len(d), float(d.mean())


def boot_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try: v.append(fn(y[i], p[i]))
        except ValueError: pass
    return np.percentile(v, [2.5, 97.5]).tolist()


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, "figures", f"{name}.{ext}"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "figures", f"{name}.png"), dpi=600, bbox_inches="tight"); plt.close(fig)


def write_table(name, header, rows, notes):
    import csv
    with open(os.path.join(OUT, "tables", f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(os.path.join(OUT, "tables", f"{name}.md"), "w").write("\n".join(md) + "\n\n" + "\n".join(f"Note: {n}" for n in notes) + "\n")


D1 = load("D1/res_*.json"); D2 = load("D2/res_*.json")
C = np.load(os.path.join(CACHE, "D1.npz")); yte1 = C["y"][C["split"] == 1].astype(int)
SUMMARY = {"labels": "measured unless marked simulated"}


def preds(dirn, tag_fmt, seeds, key="p_test"):
    P = []
    for s in seeds:
        f = os.path.join(RES, dirn, f"pred_{tag_fmt.format(s=s)}.npz")
        if os.path.exists(f):
            P.append(np.load(f)[key].astype(np.float32))
    return np.mean(P, 0) if P else None


# ======================================================== Table 3: main results
def table3():
    rows = []; S = {}
    def block(ds, proto, R, methods, ytrue, pfmt, dirn, key="p_test", d2=False):
        ref = "fimloc"; base = [m for m in methods if m not in ("fimloc", "fimloc_caug") and (proto, m) in R]
        def metric(m, k):
            return {s: r["test"][k] for s, r in R[(proto, m)].items()}
        best = max(base, key=lambda m: ms(metric(m, "roc_auc").values())[0]) if base else None
        comps = []
        for m in methods:
            if (proto, m) not in R: continue
            rr = R[(proto, m)]; seeds = sorted(rr)
            row = {"dataset": ds, "protocol": proto, "tier": TIER.get(m, ""), "method": NAMES.get(m, m), "n_seeds": len(seeds)}
            for k in ("roc_auc", "macro_f1", "tpr_fpr1", "mcc", "ece"):
                row[k] = ms([rr[s]["test"][k] for s in seeds])
            if d2:
                row["type_macro_f1"] = ms([rr[s]["test"]["type_macro_f1"] for s in seeds])
            else:
                row["challenge_recall"] = ms([rr[s]["challenge"]["recall_at_val_tau1"] for s in seeds])
                row["packed_recall"] = ms([rr[s]["obfuscation"]["tag_packed"]["recall_at_val_tau1"] for s in seeds])
            row["auprc_1pct"] = ms([rr[s]["base_rate"]["0.01"]["auprc"] for s in seeds])
            pe = preds(dirn, pfmt.format(m=m, s="{s}"), seeds, key)
            if pe is not None:
                yb = ytrue; pp = pe if pe.ndim == 1 else 1 - pe[:, 0]
                row["auc_ci"] = boot_ci(yb, pp, roc_auc_score); row["f1_ci"] = boot_ci(yb, pp, lambda a, b: f1_score(a, b >= 0.5, average="macro"))
            S[(ds, proto, m)] = row
            if best and m in ("fimloc", "fimloc_caug"):
                for k in ("roc_auc", "macro_f1", "tpr_fpr1"):
                    p, dz, n, dd = paired(metric(m, k), metric(best, k)); comps.append(((m, k), p, dz, dd))
        adj = holm([c[1] if not math.isnan(c[1]) else 1 for c in comps])
        for (c, a) in zip(comps, adj):
            S[(ds, proto, c[0][0])][f"vs_best_{c[0][1]}"] = {"best": NAMES.get(best, best), "diff": c[3], "p": c[1], "p_holm": float(a), "dz": c[2]}
        return best
    m1 = ["lgbm", "xgb", "single_m1", "single_m2", "single_m3", "early", "late", "stack", "attn", "moe", "evid", "concat", "advtrain", "dann", "attn_caug", "fimloc", "fimloc_caug"]
    b1 = block("D1 EMBER2024", "temporal", D1, m1, yte1, "temporal_{m}_s{s}", "D1")
    m2 = ["lgbm", "single_m1", "single_m2", "single_m4", "early", "late", "stack", "attn", "moe", "evid", "concat", "advtrain", "attn_caug", "fimloc", "fimloc_caug"]
    D2r = {("d2", k[1]): v for k, v in D2.items()}
    y2 = None
    if os.path.exists(os.path.join(CACHE, "D2.npz")):
        cat = np.load(os.path.join(CACHE, "D2.npz"))["test_cat"]; y2 = np.array([0 if c in ("clean", "windows_syswow64") else 1 for c in cat])
    b2 = block("D2 Quo Vadis", "d2", D2r, m2, y2, "d2_{m}_s{s}", "D2", key="P_test", d2=True)
    hdr = ["Dataset", "Tier", "Method", "Seeds", "ROC-AUC", "95% CI, seed-ensemble AUC", "Macro-F1", "TPR@FPR1%", "MCC", "ECE", "AUPRC π=1%", "Challenge/Type", "Packed recall", "P vs best baseline (Holm)"]
    for (ds, proto, m), r in S.items():
        ext = r.get("type_macro_f1", r.get("challenge_recall")); pk = r.get("packed_recall", (float("nan"), 0, 0))
        pv = r.get("vs_best_roc_auc")
        rows.append([ds, r["tier"], r["method"], r["n_seeds"], fmt(*r["roc_auc"][:2]), (f"[{r['auc_ci'][0]:.4f}, {r['auc_ci'][1]:.4f}]" if "auc_ci" in r else "—"),
                     fmt(*r["macro_f1"][:2]), fmt(*r["tpr_fpr1"][:2]), fmt(*r["mcc"][:2]), fmt(*r["ece"][:2]), fmt(*r["auprc_1pct"][:2]),
                     fmt(*ext[:2]), fmt(*pk[:2]) if not math.isnan(pk[0]) else "—",
                     (f"Δ={pv['diff']:+.4f}, P={pv['p']:.3g} ({pv['p_holm']:.3g}), d_z={pv['dz']:.2f} vs {pv['best']}" if pv else "")])
    write_table("Table3_main_results", hdr, rows, [
        "Measured. Mean ± s.d. over seeds; 95% CI of ROC-AUC by bootstrap over test files (1,000 resamples) of the seed-averaged (ensemble) score; this ensemble AUC is higher than the mean single-seed AUC, so the CI need not contain the mean in the ROC-AUC column.",
        "D1: train weeks 0–43, validation 44–51, test 52–63 (P-temporal). Challenge = recall on the EMBER2024 challenge set at the validation threshold for FPR 1%. Packed recall = recall on packer-tagged malicious test files at the same threshold.",
        "D2: release split (January → April 2022); Challenge/Type column = malware-type macro-F1 (7 types).",
        "P: exact two-sided paired t-test over seeds (df = seeds − 1), Holm-corrected over the three metrics × FIMLoc variants within a dataset; best baseline = highest mean ROC-AUC among non-FIMLoc rows.",
        "No published results here; reproduced and reported comparisons are added at S6 (Table 6)."])
    SUMMARY["table3"] = {f"{k[0]}|{k[2]}": v for k, v in S.items()}
    return S


# ======================================================== Table 4: ablation
def table4(S3):
    hdr = ["Claim", "Variant", "Seeds", "ROC-AUC", "Macro-F1", "ΔF1 M1 tamper 0.5 (sim.)", "ΔF1 M1 missing 1.0 (sim.)", "Challenge recall", "Packed recall",
           "Unseen-variant recall", "P (ΔF1 tamper) vs FIMLoc"]
    rows = []; ref_t = {s: r["test"]["macro_f1"] - r["simulated_tamper"]["M1@0.5|visible"]["macro_f1"] for s, r in D1.get(("temporal", "fimloc"), {}).items()}
    out = {}
    for claim, m in [("—", "fimloc"), ("N1", "abl_nogate"), ("N1", "abl_noint"), ("N1", "abl_nodrop"), ("N1", "fimloc_caug"), ("N2", "abl_nocon"), ("N2", "abl_novar"),
                     ("N2", "abl_noobf"), ("N2", "abl_non2"), ("N2", "abl_numin")]:
        R = D1.get(("temporal", m)); V = D1.get(("variant", m))
        if not R: continue
        sd = sorted(R)
        dt = {s: R[s]["test"]["macro_f1"] - R[s]["simulated_tamper"]["M1@0.5|visible"]["macro_f1"] for s in sd if "simulated_tamper" in R[s]}
        dm = {s: R[s]["test"]["macro_f1"] - R[s]["simulated_missing"]["M1@1.0"]["macro_f1"] for s in sd if "simulated_missing" in R[s]}
        vr = ms([V[s]["variant_unseen_clusters"]["recall_at_val_tau1"] for s in V]) if V else (float("nan"), 0, 0)
        p = paired(dt, ref_t)[0] if m != "fimloc" else float("nan")
        rows.append([claim, NAMES[m], len(sd), fmt(*ms([R[s]["test"]["roc_auc"] for s in sd])[:2]), fmt(*ms([R[s]["test"]["macro_f1"] for s in sd])[:2]),
                     fmt(*ms(dt.values())[:2]), fmt(*ms(dm.values())[:2]), fmt(*ms([R[s]["challenge"]["recall_at_val_tau1"] for s in sd])[:2]),
                     fmt(*ms([R[s]["obfuscation"]["tag_packed"]["recall_at_val_tau1"] for s in sd])[:2]), fmt(*vr[:2]) if not math.isnan(vr[0]) else "—",
                     "—" if math.isnan(p) else f"{p:.3g}"])
        out[m] = rows[-1]
    loc = load_loc()
    if loc:
        def L(k, sub="localization"):
            return ms([r[sub][k]["pointing"] for r in loc.values()]), ms([r[sub][k]["P@3"] for r in loc.values()])
        for name, k in (("FIMLoc relevance (Eq. 12, integrity-weighted IG)", "fimloc_ig"), ("− integrity weighting (plain IG)", "ig_unweighted"),
                        ("attention × input", "attention_x_input"), ("TreeSHAP (LightGBM)", "treeshap_lgbm"), ("random", "random")):
            (pa, p3) = L(k)
            cov = ms([r["conformal_any"][f"random|{k}@0.1"]["coverage_any"] for r in loc.values()]); sz = ms([r["conformal_any"][f"random|{k}@0.1"]["mean_set_size"] for r in loc.values()])
            ct = ms([r["conformal_any"][f"temporal|{k}@0.1"]["coverage_any"] for r in loc.values()])
            m3p = ms([r["localization_m3_only"][k]["pointing"] for r in loc.values()]) if all(k in r["localization_m3_only"] for r in loc.values()) else (float("nan"), 0, 0)
            fd = ms([np.mean(r["faithfulness"][k]["auc_del"]) for r in loc.values()]); fi = ms([np.mean(r["faithfulness"][k]["auc_ins"]) for r in loc.values()])
            rows.append(["N3", name, len(loc), "pointing " + fmt(*pa[:2], 3), "P@3 " + fmt(*p3[:2], 3), "any-coverage@0.9 random " + fmt(*cov[:2], 3) + "; temporal " + fmt(*ct[:2], 3),
                         "set size " + fmt(*sz[:2], 2) + " of " + f"{np.mean([r['conformal_any'][f'random|{k}@0.1']['mean_present'] for r in loc.values()]):.1f}",
                         "AUC_del " + fmt(*fd[:2], 3), "AUC_ins " + fmt(*fi[:2], 3), "M3-only pointing " + (fmt(*m3p[:2], 3) if not math.isnan(m3p[0]) else "—"), ""])
        lg = [r["ledger"] for r in loc.values()]
        rows.append(["N3", "Ledger (Eq. 15)", len(lg), f"verify ok {sum(l['verify_ok'] for l in lg)}/{len(lg)}",
                     f"append {np.mean([l['append_us_per_entry'] for l in lg]):.1f} µs/entry", f"{np.mean([l['mean_entry_bytes'] for l in lg]):.0f} B/entry",
                     "tamper detected " + ", ".join(f"{k} {np.mean([l['tamper_detection_rate'][k] for l in lg]):.3f}" for k in lg[0]["tamper_detection_rate"]),
                     f"re-derivation verdict {np.mean([l['rederive_verdict_match'] for l in lg]):.3f}", f"set {np.mean([l['rederive_set_match'] for l in lg]):.3f}", "", ""])
    write_table("Table4_ablation", hdr, rows, [
        "D1 EMBER2024, P-temporal (and P-variant for unseen-variant recall). Mean ± s.d. over seeds. Δ columns are SIMULATED corruption (Eq. 16, clean minus perturbed macro-F1).",
        "P = exact two-sided paired t-test over seeds of the tamper ΔF1 against FIMLoc (not Holm-adjusted in this table; Holm in the P1–P6 summary).",
        "N3 rows: localization on D1 ground-truth files of the test weeks (behaviour-matched capa capabilities; packer-tag groups); faithfulness on 300 test files per seed.",
        "Conformal: 'any-coverage' = share of test files whose evidence set contains at least one true region (score = 1 − max normalised rank over true regions), at α = 0.1, calibrated on held-out calibration files. This deviates from S3 Eq. 13–14 ('all true regions covered'), which gives q̂ = 0 and the trivial full set on D1 (reported in ESM Table S5).",
        "Random = exchangeable random calibration/test split of ground-truth files; temporal = calibration from validation weeks, test from test weeks (exchangeability broken by drift)."])


def load_loc():
    out = {}
    for f in glob.glob(os.path.join(RES, "LOC", "res_loc_d1_s*.json")):
        r = json.load(open(f)); out[r["seed"]] = r
    return out


# ======================================================== Table 5: sensitivity
def table5():
    hdr = ["Parameter", "Value", "Seeds", "ROC-AUC", "Macro-F1", "Challenge recall", "ΔF1 M1 tamper 0.5 (sim.)"]
    rows = []; grid = collections.defaultdict(list)
    base = D1.get(("temporal", "fimloc"), {})
    for (k, name), R in D1.items():
        if k != "sweep": continue
        par, val = name.rsplit("_", 1); grid[par].append((float(val), R))
    for par in ("l1", "l2", "l3", "l4", "beta", "drop"):
        dflt = {"l1": 0.1, "l2": 0.1, "l3": 0.1, "l4": 1.0, "beta": 1.0, "drop": 0.1}[par]
        items = sorted(grid.get(par, []) + ([(dflt, base)] if base else []), key=lambda x: x[0])
        for v, R in items:
            sd = sorted(R); dt = [R[s]["test"]["macro_f1"] - R[s]["simulated_tamper"]["M1@0.5|visible"]["macro_f1"] for s in sd if "simulated_tamper" in R[s]]
            rows.append([{"l1": "λ1 (L_con)", "l2": "λ2 (L_var)", "l3": "λ3 (L_obf)", "l4": "λ4 (L_int)", "beta": "β (gate temperature)", "drop": "modality dropout"}[par],
                         f"{v:g}" + (" (default)" if v == dflt else ""), len(sd), fmt(*ms([R[s]["test"]["roc_auc"] for s in sd])[:2]),
                         fmt(*ms([R[s]["test"]["macro_f1"] for s in sd])[:2]), fmt(*ms([R[s]["challenge"]["recall_at_val_tau1"] for s in sd])[:2]),
                         fmt(*ms(dt)[:2]) if dt else "—"])
    write_table("Table5_sensitivity", hdr, rows, ["D1 EMBER2024, P-temporal; mean ± s.d. over the seeds listed. Tamper column SIMULATED (β and dropout sweeps only).",
                                                    "α and calibration-set size are in Fig. 8c and ESM Table S5."])
    return grid


# ======================================================== Table 2: datasets
def table2():
    d3 = json.load(open(os.path.join(CACHE, "D3_summary.json")))
    cnt = lambda a: int(a.sum())
    sp = C["split"]; y = C["y"]
    d2 = np.load(os.path.join(CACHE, "D2.npz"))
    rows = [
        ["D1 EMBER2024 (Joyce et al., KDD 2025)", "HF joyce8/EMBER2024 @ 3d23efe; thrember feature v3", "Apache-2.0",
         f"{len(y):,} unique PE files (train {cnt(sp==0):,}, test {cnt(sp==1):,}, challenge {cnt(sp==2):,})", f"{cnt(y==0):,} / {cnt(y==1):,}",
         "2,124 ClarAVy families (229 with ≥3 variant clusters)", "M1, M2, M3 (capa, 519 capabilities)", f"{(C['packer'][y==1]!='').mean()*100:.1f}% of malicious (packer tag)",
         "weeks 0–43 / 44–51 / 52–63; challenge; P-variant cluster split", "capa matches (behaviour-matched), packer-tag groups"],
        ["D2 Quo Vadis (Trizna, AISec 2022)", "HF dtrizna/quovadis-ember @ a1e41df, quovadis-speakeasy @ fc2e98f", "Apache-2.0",
         f"{len(d2['train_y'])+len(d2['test_y']):,} (train {len(d2['train_y']):,} after removing 446 train–test duplicates, test {len(d2['test_y']):,})",
         f"{int((d2['train_y']==0).sum()+(d2['test_y']==0).sum()):,} / {int(d2['train_y'].sum()+d2['test_y'].sum()):,}", "7 malware types",
         "M1, M2 (EMBER v2), M4 (Speakeasy API calls)", "n/a (no packer tags)", "January 2022 → April 2022 (release split)", "none"],
        ["D3 WinMET v3 (Raducu et al., Data in Brief 2025)", "Zenodo record 16414116", "GPL-3.0-or-later", f"{d3['reports']:,} CAPEv2 reports", f"0 / {d3['reports']:,}",
         f"{d3['families_ge70_train']} AVClass families with ≥70 training reports ({d3['labelled']:,} reports)", "M4 (CAPEv2 API calls, 4,096)",
         f"{d3['cape_packer_signature_rate']*100:.2f}% CAPE packer signature", "random 70/15/15 (no report dates)", f"CAPEv2 signature call marks ({d3['with_gt_window']:,} reports)"],
        ["D4 MemMal-D2024 (Maniriho et al., C&S 2024)", "raw.githubusercontent.com/mpasco/MemMal-D2024", "Apache-2.0", "57,634 memory-dump rows (2,844 malware samples)",
         "29,298 / 28,870 rows (before dedup.)", "15 families", "M5 (9 Volatility views, 52 features)", "n/a", "group split by sample (70/10/20)", "none"]]
    write_table("Table2_datasets", ["Dataset", "Version", "Licence", "Samples", "Benign / malicious", "Families or types", "Modalities", "Obfuscated share",
                                     "Splits", "Localization ground truth"], rows,
                ["Counts measured in this workspace after SHA-256 de-duplication. D5 Avast-CTU CAPEv2 (MIT) used for label cross-checks only."])


# ======================================================== Figure 5: robustness
def fig5(loc):
    fig, ax = plt.subplots(layout="constrained", nrows=1, ncols=3, figsize=(174 * MM, 56 * MM))
    meths = [m for m in ("fimloc", "fimloc_caug", "attn", "attn_caug", "moe", "evid", "late", "lgbm") if ("temporal", m) in D1]
    rates = [0.1, 0.3, 0.5, 0.7, 1.0]
    for m in meths:
        R = D1[("temporal", m)]; st = STY.get(m, dict(c="k", ls="-", m="o"))
        if "simulated_missing" not in next(iter(R.values())): continue
        y_ = [np.mean([np.mean([R[s]["simulated_missing"][f"M{k}@{r}"]["macro_f1"] for k in (1, 2, 3)]) for s in R]) for r in rates]
        e_ = [np.std([np.mean([R[s]["simulated_missing"][f"M{k}@{r}"]["macro_f1"] for k in (1, 2, 3)]) for s in R], ddof=1) if len(R) > 1 else 0 for r in rates]
        ax[0].errorbar(rates, y_, yerr=e_, color=st["c"], ls=st["ls"], marker=st["m"], ms=3, capsize=1.5, label=NAMES[m])
        t_ = [np.mean([np.mean([R[s]["simulated_tamper"][f"M{k}@{r}|visible"]["macro_f1"] for k in (1, 2, 3)]) for s in R]) for r in (0.1, 0.3, 0.5)]
        ax[1].plot([0.1, 0.3, 0.5], t_, color=st["c"], ls=st["ls"], marker=st["m"], ms=3)
    ax[0].set_xlabel("Files with one modality removed"); ax[0].set_ylabel("Macro-F1, mean over M1–M3"); ax[0].set_title("(a) Missing modality (sim.)")
    ax[1].set_xlabel("Files with one modality tampered"); ax[1].set_title("(a′) Tampered modality (sim.)")
    ax[0].legend(frameon=False, fontsize=5.5, loc="lower left")
    if loc:
        r0 = loc[min(loc)]["integrity_probe"]; lab = ["M1", "M2", "M3"]; x = np.arange(3); w = 0.25
        a = [r0["alpha_clean_mean"], r0["alpha_packed_mean"], r0["alpha_tampered_M1_mean"]]
        for k, (v, h) in enumerate(zip(a, ["", "///", "xxx"])):
            ax[2].bar(x + (k - 1) * w, v, w, color=["#1b4f9c", "#7fa7d9", "#c9d9ef"][k], hatch=h, edgecolor="k", lw=0.4, label=["clean", "packed (tag)", "M1 tampered (sim.)"][k])
        ax[2].set_xticks(x, lab); ax[2].set_ylabel("Mean fusion weight α_m"); ax[2].set_title("(b) FIMLoc fusion weights"); ax[2].legend(frameon=False, fontsize=6)
    save(fig, "Fig5_robustness")
    # (c) base-rate PR curves at pi = 1 %
    fig, ax = plt.subplots(layout="constrained", figsize=(84 * MM, 60 * MM)); rng = np.random.default_rng(0)
    ben = np.where(yte1 == 0)[0]; mal = np.where(yte1 == 1)[0]; idx = np.r_[ben, rng.choice(mal, int(round(0.01 / 0.99 * len(ben))), replace=False)]
    for m in ("fimloc", "attn", "lgbm", "late", "early"):
        p = preds("D1", f"temporal_{m}_s{{s}}", range(5))
        if p is None: continue
        pr, rc, _ = precision_recall_curve(yte1[idx], p[idx]); st = STY.get(m, dict(c="k", ls="-"))
        ax.plot(rc, pr, color=st["c"], ls=st["ls"], label=NAMES[m])
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("(c) D1 test at malicious base rate π = 1 %"); ax.legend(frameon=False, fontsize=6)
    save(fig, "Fig5c_base_rate_pr")


# ======================================================== Figure 6: obfuscation and polymorphism
def fig6():
    fig, ax = plt.subplots(layout="constrained", nrows=1, ncols=3, figsize=(174 * MM, 58 * MM))
    meths = [m for m in ("fimloc", "attn", "single_m1", "single_m2", "early", "lgbm", "dann") if ("temporal", m) in D1]
    groups = ["tag_packed", "tag_not_packed", "sens_packed", "sens_not_packed"]; x = np.arange(len(groups)); w = 0.8 / max(len(meths), 1)
    hatches = ["", "///", "\\\\\\", "xxx", "...", "---", "+++"]
    for k, m in enumerate(meths):
        R = D1[("temporal", m)]; v = [np.mean([R[s]["obfuscation"][g]["recall_at_val_tau1"] for s in R]) for g in groups]
        e = [np.std([R[s]["obfuscation"][g]["recall_at_val_tau1"] for s in R], ddof=1) if len(R) > 1 else 0 for g in groups]
        ax[0].bar(x + (k - len(meths) / 2 + 0.5) * w, v, w, yerr=e, color=STY.get(m, {}).get("c", "#999999"), hatch=hatches[k % 7], edgecolor="k", lw=0.3, capsize=1, label=NAMES[m])
    ax[0].set_xticks(x, ["packed\n(tag)", "not packed\n(tag)", "packed\n(capa/section)", "not packed\n(capa/section)"]); ax[0].set_ylim(0.5, 1.0)
    ax[0].set_ylabel("Recall at validation FPR 1 %"); ax[0].set_title("(a) obfuscated vs non-obfuscated (D1 test)"); ax[0].legend(frameon=False, fontsize=5, ncol=2, loc="lower left")
    vm = [m for m in ("fimloc", "abl_nocon", "abl_novar", "abl_noobf", "abl_non2", "attn", "early", "lgbm") if ("variant", m) in D1]
    v = [ms([D1[("variant", m)][s]["variant_unseen_clusters"]["recall_at_val_tau1"] for s in D1[("variant", m)]]) for m in vm]
    ch = [ms([D1[("temporal", m)][s]["challenge"]["recall_at_val_tau1"] for s in D1[("temporal", m)]]) if ("temporal", m) in D1 else (np.nan, 0, 0) for m in vm]
    x = np.arange(len(vm))
    ax[1].bar(x - 0.2, [a[0] for a in v], 0.4, yerr=[a[1] for a in v], color="#1b4f9c", edgecolor="k", lw=0.3, capsize=1, label="unseen variant clusters")
    ax[1].bar(x + 0.2, [a[0] for a in ch], 0.4, yerr=[a[1] for a in ch], color="#c9d9ef", hatch="///", edgecolor="k", lw=0.3, capsize=1, label="challenge set")
    ax[1].set_xticks(x, [NAMES[m].replace(" (no integrity)", "").replace("LightGBM (all)", "LightGBM").replace("Early fusion (input concat.)", "Early fusion") for m in vm], rotation=45, ha="right")
    ax[1].set_ylabel("Recall at validation FPR 1 %"); ax[1].set_title("(b) polymorphic variants and evasive files"); ax[1].legend(frameon=False, fontsize=6)
    for m in ("fimloc", "attn", "lgbm", "late"):
        if ("temporal", m) not in D1: continue
        R = D1[("temporal", m)]; wk = sorted(next(iter(R.values()))["temporal_weeks"], key=int)
        v = [np.mean([R[s]["temporal_weeks"][w]["recall_at_val_tau1"] for s in R]) for w in wk]; st = STY.get(m, {})
        ax[2].plot([int(w) for w in wk], v, color=st.get("c", "k"), ls=st.get("ls", "-"), marker=st.get("m", "o"), ms=2.5, label=NAMES[m])
    ax[2].set_xlabel("Test week (EMBER2024 week index)"); ax[2].set_ylabel("Recall at validation FPR 1 %"); ax[2].set_title("(c) temporal decay"); ax[2].legend(frameon=False, fontsize=6)
    save(fig, "Fig6_obfuscation_polymorphism")


# ======================================================== Figure 7: localization
def load_d3():
    return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(os.path.join(RES, "D34", "res_d3_s*.json"))}


def fig7(loc, d3):
    fig, ax = plt.subplots(layout="constrained", nrows=2, ncols=2, figsize=(174 * MM, 120 * MM)); ax = ax.ravel()
    keys = [("fimloc_ig", "FIMLoc"), ("ig_unweighted", "IG (no α)"), ("attention_x_input", "attention×input"), ("grad_x_input", "grad×input"), ("treeshap_lgbm", "TreeSHAP"), ("random", "random")]
    if loc:
        vals = [[np.mean([r["localization"][k][met] for r in loc.values()]) for k, _ in keys] for met in ("pointing", "P@3", "R@5")]
        x = np.arange(len(keys))
        for j, (v, h, lab) in enumerate(zip(vals, ["", "///", "..."], ["pointing", "P@3", "R@5"])):
            ax[0].bar(x + (j - 1) * 0.27, v, 0.27, color=["#1b4f9c", "#7fa7d9", "#c9d9ef"][j], hatch=h, edgecolor="k", lw=0.3, label=lab)
        ax[0].set_xticks(x, [n for _, n in keys], rotation=50, ha="right"); ax[0].set_title("(a) D1 localization"); ax[0].legend(frameon=False, fontsize=6, loc="upper left")
        al = [0.05, 0.1, 0.2]
        for split, mk, ls in (("random", "o", "-"), ("temporal", "s", "--")):
            cov = [np.mean([r["conformal_any"][f"{split}|fimloc_ig@{a}"]["coverage_any"] for r in loc.values()]) for a in al]
            ax[1].plot([1 - a for a in al], cov, marker=mk, ls=ls, color="#1b4f9c", ms=3, label=f"D1 {split}")
        if d3:
            cov = [np.mean([r["loc"]["conformal"][f"fimloc_ig@{a}"]["coverage"] for r in d3.values()]) for a in al]
            ax[1].plot([1 - a for a in al], cov, marker="^", ls=":", color="#c0392b", ms=3, label="D3 random (calls)")
        ax[1].plot([0.78, 0.97], [0.78, 0.97], color="k", lw=0.6, ls="-", alpha=0.5)
        ax[1].set_xlabel("Nominal coverage 1 − α"); ax[1].set_ylabel("Empirical coverage"); ax[1].set_title("(b) conformal coverage"); ax[1].legend(frameon=False, fontsize=5.5)
        t = np.linspace(0, 1, 11)
        for k, n in keys[:5] + [("perm_shap", "region SHAP"), ("lime", "LIME")]:
            if all(k in r["faithfulness"] for r in loc.values()):
                d = np.mean([r["faithfulness"][k]["mean_del_curve"] for r in loc.values()], 0)
                ax[2].plot(t, d, label=n, lw=1.0 if k != "fimloc_ig" else 1.6)
        ax[2].set_xlabel("Fraction of regions deleted, top first"); ax[2].set_ylabel("P(malicious)"); ax[2].set_title("(c) deletion curves, D1"); ax[2].legend(frameon=False, fontsize=5)
        lg = [r["ledger"] for r in loc.values()]; kinds = list(lg[0]["tamper_detection_rate"])
        ax[3].bar(range(len(kinds)), [np.mean([l["tamper_detection_rate"][k] for l in lg]) for k in kinds], color="#1b4f9c", edgecolor="k", lw=0.3)
        ax[3].set_xticks(range(len(kinds)), [k.replace("_", " ") for k in kinds], rotation=50, ha="right"); ax[3].set_ylim(0, 1.05)
        ax[3].set_ylabel("Detection rate"); ax[3].set_title(f"(d) ledger tamper detection ({np.mean([l['append_us_per_entry'] for l in lg])/1000:.0f} ms, {np.mean([l['mean_entry_bytes'] for l in lg]):.0f} B per entry)")
    save(fig, "Fig7_localization")


# ======================================================== Figure 8: sensitivity
def fig8(grid, loc):
    fig, ax = plt.subplots(layout="constrained", nrows=1, ncols=3, figsize=(174 * MM, 54 * MM))
    base = D1.get(("temporal", "fimloc"), {})
    dflt = {"l1": 0.1, "l2": 0.1, "l3": 0.1, "l4": 1.0, "beta": 1.0, "drop": 0.1}
    for par, lab, st in (("l1", "λ1 L_con", "-"), ("l2", "λ2 L_var", "--"), ("l3", "λ3 L_obf", "-."), ("l4", "λ4 L_int", ":")):
        it = sorted(grid.get(par, []) + ([(dflt[par], base)] if base else []), key=lambda x: x[0])
        if not it: continue
        xs = [max(v, 0.01) for v, _ in it]; ys = [np.mean([R[s]["test"]["macro_f1"] for s in R]) for _, R in it]
        es = [np.std([R[s]["test"]["macro_f1"] for s in R], ddof=1) if len(R) > 1 else 0 for _, R in it]
        ax[0].errorbar(xs, ys, yerr=es, ls=st, marker="o", ms=3, capsize=1.5, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xlabel("Loss weight (0 plotted at 0.01)"); ax[0].set_ylabel("Macro-F1 (D1 test)"); ax[0].set_title("(a) loss weights"); ax[0].legend(frameon=False, fontsize=6)
    for par, lab, st in (("beta", "β (gate temperature)", "-"), ("drop", "modality dropout", "--")):
        it = sorted(grid.get(par, []) + ([(dflt[par], base)] if base else []), key=lambda x: x[0])
        if par == "beta" and ("temporal", "abl_nogate") in D1: it = [(0.0, D1[("temporal", "abl_nogate")])] + it
        if par == "drop" and ("temporal", "abl_nodrop") in D1: it = [(0.0, D1[("temporal", "abl_nodrop")])] + it
        xs = [v for v, _ in it]
        ys = [np.mean([R[s]["simulated_tamper"]["M1@0.5|visible"]["macro_f1"] for s in R if "simulated_tamper" in R[s]]) for _, R in it]
        y0 = [np.mean([R[s]["test"]["macro_f1"] for s in R]) for _, R in it]
        ax[1].plot(xs, y0, ls=st, marker="o", ms=3, color="#1b4f9c", label=f"{lab}: clean")
        ax[1].plot(xs, ys, ls=st, marker="s", ms=3, color="#c0392b", label=f"{lab}: M1 tampered 0.5 (sim.)")
    ax[1].set_xlabel("Value"); ax[1].set_ylabel("Macro-F1 (D1 test)"); ax[1].set_title("(b) gate temperature and modality dropout"); ax[1].legend(frameon=False, fontsize=5)
    if loc:
        ncs = sorted({int(k.split("@")[0]) for k in next(iter(loc.values()))["cal_size_sweep_any"]})
        for a, st in ((0.05, "-"), (0.1, "--"), (0.2, ":")):
            cov = [np.mean([r["cal_size_sweep_any"][f"{n}@{a}"]["coverage_any"] for r in loc.values()]) for n in ncs]
            ax[2].plot(ncs, cov, ls=st, marker="o", ms=3, color="#1b4f9c", label=f"coverage, α={a}")
            ax[2].axhline(1 - a, color="#999999", lw=0.5, ls=st)
        ax[2].set_xscale("log"); ax[2].set_xlabel("Calibration-set size n"); ax[2].set_ylabel("Empirical coverage (random split)"); ax[2].set_title("(c) α and calibration size"); ax[2].legend(frameon=False, fontsize=6)
    save(fig, "Fig8_sensitivity")


# ======================================================== ESM tables
def esm_tables(loc, d3):
    # S1: D1 per-packer and sensitivity-label obfuscation recall
    rows = []
    for m in ("fimloc", "fimloc_caug", "attn", "lgbm", "dann", "abl_noobf"):
        R = D1.get(("temporal", m))
        if not R: continue
        keys = [k for k in next(iter(R.values()))["obfuscation"]]
        for k in keys:
            v = ms([R[s]["obfuscation"][k]["recall_at_val_tau1"] for s in R if k in R[s]["obfuscation"]])
            n = next(iter(R.values()))["obfuscation"][k]["n"]
            rows.append([NAMES.get(m, m), k, n, len(R), fmt(*v[:2])])
    M = D1.get(("masked", "fimloc"))
    for m in ("fimloc", "attn", "lgbm"):
        R = D1.get(("masked", m))
        if not R: continue
        for k in ("tag_packed", "tag_not_packed", "sens_packed", "sens_not_packed"):
            v = ms([R[s]["obfuscation"][k]["recall_at_val_tau1"] for s in R if k in R[s].get("obfuscation", {})])
            rows.append([NAMES.get(m, m) + " (capa packer caps masked)", k, "", len(R), fmt(*v[:2])])
    write_table("TableS1_obfuscation", ["Method", "Group", "n test", "Seeds", "Recall at val. FPR 1%"], rows,
                ["D1 EMBER2024 test weeks 52–63, malicious files. tag = EMBER2024 packer tag; sens = sensitivity label (tag OR capa packer capability OR packer section name OR overall entropy > 7.2).",
                 "Masked rows: the 9 capa packer capabilities are zeroed in M3 at train and test time. Mean ± s.d. over seeds; measured."])
    # S2: D2 transfer
    T = D2.get(("d2", "transfer"), {})
    if T:
        rows = []
        for k in ("ember2024_to_quovadis", "quovadis_in_domain"):
            rows.append([k, len(T)] + [fmt(*ms([T[s]["p_transfer"][k][m] for s in T])[:2]) for m in ("roc_auc", "macro_f1", "tpr_fpr1")] + [T[min(T)]["p_transfer"][k]["n_train"], T[min(T)]["p_transfer"][k]["n_test"]])
        write_table("TableS2_transfer", ["Setting", "Seeds", "ROC-AUC", "Macro-F1", "TPR@FPR1%", "n train", "n test"], rows,
                    ["P-transfer: LightGBM on the 512 byte-histogram/byte-entropy dims shared by EMBER v2 (Quo Vadis) and thrember v3 (EMBER2024); measured."])
    # S3: D3 behaviour (M4)
    if d3:
        rows = []
        for m, n in (("fimloc_m4", "FIMLoc sequence encoder (M4)"), ("seq_nogate", "Sequence encoder, no gate"), ("lgbm_bag", "LightGBM bag-of-calls"), ("mlp_bag", "MLP bag-of-calls")):
            rows.append([n, len(d3)] + [fmt(*ms([r[m][k] for r in d3.values()])[:2]) for k in ("macro_f1", "acc", "ece")] + [d3[min(d3)][m]["n_test"], d3[min(d3)][m]["families"]])
        L = lambda k, met: fmt(*ms([r["loc"]["localization"][k][met] for r in d3.values()])[:2], 3)
        for k in ("fimloc_ig", "attention", "grad_x_input", "random"):
            rows.append([f"localization: {k}", len(d3), "pointing " + L(k, "pointing"), "P@3 " + L(k, "P@3"), "R@5 " + L(k, "R@5"),
                         "coverage@0.9 " + fmt(*ms([r["loc"]["conformal"][f"{k}@0.1"]["coverage"] for r in d3.values()])[:2], 3),
                         "set " + fmt(*ms([r["loc"]["conformal"][f"{k}@0.1"]["mean_set_size"] for r in d3.values()])[:2], 1)])
        rows.append(["randomisation check (median Spearman)", len(d3), fmt(*ms([r["loc"]["randomisation_check"]["median_spearman"] for r in d3.values()])[:2], 3), "", "", "", ""])
        write_table("TableS3_D3_behaviour", ["Method / measure", "Seeds", "Macro-F1", "Accuracy", "ECE", "n test", "Families"], rows,
                    ["D3 WinMET CAPEv2 reports (recorded traces, never executed here); random 70/15/15 split; family classification over families with ≥ 70 training reports.",
                     "Localization ground truth = CAPEv2 signature call marks (observed), regions = 16-call windows; conformal on the random split; measured.",
                     "With M4 as the only modality the integrity gate is a softmax over one input (α = 1), so FIMLoc and the no-gate encoder are the same function; identical rows are expected.",
                     "D3 conformal uses the S3 'all true regions' score, which is trivial here (q̂ ≈ 0, set = all ~187 windows); the 'any region' score was added for D1 only and is carried to S6 for D3."])
    # S4: D4 memory
    D4 = {json.load(open(f))["seed"] if "seed" in json.load(open(f)) else i: json.load(open(f)) for i, f in enumerate(sorted(glob.glob(os.path.join(RES, "D34", "res_d4_s*.json"))))}
    if D4:
        rows = []
        for m, n in (("fimloc", "FIMLoc (9 Volatility views)"), ("attn", "Attention (no integrity)"), ("early", "Early fusion MLP"), ("lgbm", "LightGBM (concat.)")):
            r0 = [fmt(*ms([r[m]["macro_f1"] for r in D4.values()])[:2]), fmt(*ms([r[m]["acc"] for r in D4.values()])[:2])]
            mv = [fmt(*ms([r[m]["simulated_missing_views"][k]["macro_f1"] for r in D4.values()])[:2]) for k in ("0.1", "0.3", "0.5")]
            rows.append([n, len(D4)] + r0 + mv)
        write_table("TableS4_D4_memory", ["Method", "Seeds", "Macro-F1", "Accuracy", "Macro-F1, 10% views missing (sim.)", "30% (sim.)", "50% (sim.)"], rows,
                    ["D4 MemMal-D2024 Volatility features (memory snapshots never handled here), family task, group split by sample; rows with unknown family excluded. Missing-view columns are SIMULATED."])
    # S5: conformal definitions and integrity probe
    if loc:
        rows = []
        for sp in ("random", "temporal"):
            for a in (0.05, 0.1, 0.2):
                k = f"{sp}|fimloc_ig@{a}"
                rows.append([sp, a, "all regions (S3 Eq. 13–14)", fmt(*ms([r["conformal"][k]["coverage"] for r in loc.values()])[:2], 3), fmt(*ms([r["conformal"][k]["q_hat"] for r in loc.values()])[:2], 3), fmt(*ms([r["conformal"][k]["mean_set_size"] for r in loc.values()])[:2], 1)])
                rows.append([sp, a, "at least one region", fmt(*ms([r["conformal_any"][k]["coverage_any"] for r in loc.values()])[:2], 3), fmt(*ms([r["conformal_any"][k]["q_hat"] for r in loc.values()])[:2], 3), fmt(*ms([r["conformal_any"][k]["mean_set_size"] for r in loc.values()])[:2], 1)])
        write_table("TableS5_conformal", ["Split", "α", "Score", "Empirical coverage", "q̂", "Mean set size"], rows,
                    ["D1 FIMLoc relevance (Eq. 12); ~32 candidate regions per file (12 feature groups + capa capabilities present). Measured."])
        rows = []
        for k in ("g_M1_tamper", "g_M2_tamper", "caug_g_M1_tamper", "caug_g_M2_tamper"):
            if all(k in r["integrity_probe"] for r in loc.values()):
                rows.append([k, fmt(*ms([r["integrity_probe"][k]["mean_before"] for r in loc.values()])[:2], 3), fmt(*ms([r["integrity_probe"][k]["mean_after"] for r in loc.values()])[:2], 3),
                             fmt(*ms([r["integrity_probe"][k].get("median_change", r["integrity_probe"][k]["mean_after"] - r["integrity_probe"][k]["mean_before"]) for r in loc.values()])[:2], 3), "simulated tamper"])
        tc = ms([r["integrity_probe"]["tamper_only_classifier"]["roc_auc"] for r in loc.values()])
        rows.append(["tamper-flags-only verdict classifier ROC-AUC", fmt(*tc[:2], 3), "", "", "simulated (chance = 0.5)"])
        write_table("TableS6_integrity_probe", ["Quantity", "Before", "After", "Median change (caug rows: mean change)", "Label"], rows,
                    ["Integrity g_m (Eq. 4) on D1 test files before/after visible simulated tamper of the modality; caug = corruption-augmented integrity calibration (deviation, see record)."])


# ======================================================== P1–P6 summary
def p_summary(loc, d3):
    rows = []; F = D1.get(("temporal", "fimloc"), {}); A = D1.get(("temporal", "attn"), {}); L = D1.get(("temporal", "lgbm"), {})
    def comp(name, a, b, metric, pred_dir, lab="measured"):
        p, dz, n, d = paired({s: metric(a[s]) for s in a}, {s: metric(b[s]) for s in b})
        rows.append([name, n, f"{d:+.4f}", "—" if math.isnan(dz) else f"{dz:.2f}", p, lab, pred_dir])
    tam = lambda r: r["test"]["macro_f1"] - r["simulated_tamper"]["M1@0.5|visible"]["macro_f1"]
    if F and A: comp("P1 FIMLoc vs attention: tamper ΔF1 (M1 0.5, visible)", F, A, tam, "predicted < 0", "simulated")
    C = D1.get(("temporal", "fimloc_caug"), {})
    if C and A: comp("P1' FIMLoc+caug vs attention: tamper ΔF1", C, A, tam, "predicted < 0", "simulated")
    AC = D1.get(("temporal", "attn_caug"), {})
    if C and AC:
        comp("P1'' FIMLoc+caug vs attention+caug: tamper ΔF1 (visible)", C, AC, tam, "predicted < 0", "simulated")
        comp("P1'' FIMLoc+caug vs attention+caug: tamper ΔF1 (blind)", C, AC, lambda r: r["test"]["macro_f1"] - r["simulated_tamper"]["M1@0.5|blind"]["macro_f1"], "predicted ≤ 0", "simulated")
    if F and L: comp("P2 FIMLoc vs LightGBM: ROC-AUC (clean)", F, L, lambda r: r["test"]["roc_auc"], "predicted ≥ 0")
    if F and A: comp("P2 FIMLoc vs attention: challenge recall", F, A, lambda r: r["challenge"]["recall_at_val_tau1"], "predicted > 0")
    NO = D1.get(("temporal", "abl_noobf"), {})
    if F and NO: comp("P3 FIMLoc vs − L_obf: packed recall (tag)", F, NO, lambda r: r["obfuscation"]["tag_packed"]["recall_at_val_tau1"], "predicted > 0")
    FV, AV = D1.get(("variant", "fimloc"), {}), D1.get(("variant", "attn"), {})
    if FV and AV: comp("P4 FIMLoc vs attention: unseen-variant recall", FV, AV, lambda r: r["variant_unseen_clusters"]["recall_at_val_tau1"], "predicted > 0")
    ps = [r[4] for r in rows]; adj = holm([1.0 if math.isnan(x) else x for x in ps])
    rows = [r[:4] + [("—" if math.isnan(r[4]) else f"{r[4]:.3g}"), f"{a:.3g}"] + r[5:] for r, a in zip(rows, adj)]
    if loc:
        pt = ms([r["localization"]["fimloc_ig"]["pointing"] for r in loc.values()]); rd = ms([r["localization"]["random"]["pointing"] for r in loc.values()])
        rows.append(["P5 D1 pointing: FIMLoc IG vs random", len(loc), f"{pt[0]-rd[0]:+.4f}", "", "", "", "measured", "predicted > 0"])
        cv = ms([r["conformal_any"]["random|fimloc_ig@0.1"]["coverage_any"] for r in loc.values()])
        rows.append(["P5 D1 any-region coverage at 0.9 (random split)", len(loc), f"{cv[0]:.4f}", "", "", "", "measured", "predicted ≈ 0.90"])
        tc = ms([r["integrity_probe"]["tamper_only_classifier"]["roc_auc"] for r in loc.values()])
        rows.append(["P6 tamper flags alone predict verdict (ROC-AUC)", len(loc), f"{tc[0]:.4f}", "", "", "", "simulated", "predicted ≈ 0.5"])
        lg = [r["ledger"] for r in loc.values()]
        rows.append(["P6 ledger tamper detection (all 5 edit kinds)", len(lg), f"{np.mean([np.mean(list(l['tamper_detection_rate'].values())) for l in lg]):.4f}", "", "", "", "measured", "predicted = 1.0"])
    if d3:
        rows.append(["P5 D3 pointing: FIMLoc IG vs random", len(d3), f"{np.mean([r['loc']['localization']['fimloc_ig']['pointing'] - r['loc']['localization']['random']['pointing'] for r in d3.values()]):+.4f}", "", "", "", "measured", "predicted > 0"])
    write_table("TableS7_P1_P6", ["Prediction", "Seeds", "Mean difference", "d_z", "P (paired t, two-sided)", "P Holm", "Label", "Direction predicted at S2/S3"], rows,
                ["Exact two-sided paired t-tests over seeds; Holm over the paired tests in this table; α = 0.05. A prediction that fails is reported as failed."])
    SUMMARY["p1_p6"] = rows


if __name__ == "__main__":
    S3 = table3(); table2(); grid = table5(); loc = load_loc(); d3 = load_d3(); table4(S3)
    fig5(loc); fig6(); fig7(loc, d3); fig8(grid, loc); esm_tables(loc, d3); p_summary(loc, d3)
    json.dump(SUMMARY, open(os.path.join(OUT, "S5_summary_table3.json"), "w"), indent=1, default=float)
    print("ok", len(D1), len(D2), len(loc), len(d3))
