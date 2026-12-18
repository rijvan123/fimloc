# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Results figures of the article: Figs. 5-7 (main text) and Figs. S1-S2 (Electronic Supplementary Material).

Every plotted value is read from a result file in results/ (seed-wise JSONs written by the experiment scripts
and results/figure_inputs.npz). Nothing is typed in by hand. Values from simulated perturbations are labelled
"(sim.)" on the axes. Means over seeds; error bars are one standard deviation over seeds (ddof = 1).

Usage: python -I make_results_figures.py <results_dir> <out_dir>
Writes NAME.pdf, NAME.svg and a 600-dpi NAME.png for each figure and a JSON file with the plotted values.
"""
import sys, os, json, glob, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve

RES, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.1,
                     "hatch.linewidth": 0.6})
MM = 1 / 25.4
VALUES = {}
STY = {"fimloc": dict(c="#1b4f9c", ls="-", m="o"), "fimloc_caug": dict(c="#1b4f9c", ls="--", m="s"),
       "attn": dict(c="#b03a2e", ls="-", m="^"), "attn_caug": dict(c="#b03a2e", ls="--", m="v"),
       "moe": dict(c="#8e44ad", ls="-", m="P"), "evid": dict(c="#c27c0e", ls="--", m="*"),
       "late": dict(c="#6e6e6e", ls=":", m="D"), "lgbm": dict(c="#2e7d4f", ls="-.", m="x"),
       "early": dict(c="#3c3c3c", ls="-", m="+")}
NAME = {"fimloc": "FIMLoc", "fimloc_caug": "FIMLoc + caug", "attn": "Attention", "attn_caug": "Attention + caug",
        "moe": "Mixture of experts", "evid": "Evidential (DS)", "late": "Late fusion", "lgbm": "LightGBM",
        "early": "Early fusion", "single_m1": "Single M1", "single_m2": "Single M2", "dann": "Domain-adv. (GRL)",
        "abl_nocon": "− L_con", "abl_novar": "− L_var", "abl_noobf": "− L_obf", "abl_non2": "− all N2 losses"}
BAR_C = {"fimloc": "#1b4f9c", "attn": "#b03a2e", "single_m1": "#5b84a8", "single_m2": "#a6a6a6", "early": "#3c3c3c",
         "lgbm": "#2e7d4f", "dann": "#17a589"}


def jload(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        r = json.load(open(f))
        seed = (r.get("job") or r.get("info") or r).get("seed", r.get("seed"))
        out[seed] = r
    return out


def runs(proto, m):
    return jload(f"S5/D1/res_{proto}_{m}_s*.json")


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", metadata={"Creator": None} if ext == "svg" else {"Creator": None, "Producer": None})
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 5 robustness (D1)
def fig5():
    fig, ax = plt.subplots(2, 2, figsize=(174 * MM, 100 * MM), layout="constrained"); ax = ax.ravel()
    meths = ("fimloc", "fimloc_caug", "attn", "attn_caug", "moe", "evid", "late", "lgbm")
    V = VALUES.setdefault("Fig5", {})
    for m in meths:
        R = runs("temporal", m); st = STY[m]
        if not R:
            continue
        rates = [0.1, 0.3, 0.5, 0.7, 1.0]
        per = [[np.mean([R[s]["simulated_missing"][f"M{k}@{r}"]["macro_f1"] for k in (1, 2, 3)]) for s in R] for r in rates]
        y = [mean_sd(p) for p in per]
        ax[0].errorbar(rates, [a for a, _ in y], yerr=[b for _, b in y], color=st["c"], ls=st["ls"], marker=st["m"], ms=3.5, capsize=1.5)
        tr = [0.1, 0.3, 0.5]
        t = [mean_sd([np.mean([R[s]["simulated_tamper"][f"M{k}@{r}|visible"]["macro_f1"] for k in (1, 2, 3)]) for s in R]) for r in tr]
        ax[1].errorbar(tr, [a for a, _ in t], yerr=[b for _, b in t], color=st["c"], ls=st["ls"], marker=st["m"], ms=3.5, capsize=1.5)
        V[m] = {"missing": dict(zip(map(str, rates), y)), "tamper": dict(zip(map(str, tr), t)), "n_seeds": len(R)}
    ax[0].set_xlabel("Files with one modality removed (sim.)"); ax[0].set_ylabel("Macro-F1")
    ax[1].set_xlabel("Files with one modality tampered (sim.)"); ax[1].set_ylabel("Macro-F1"); ax[1].set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    # (c) fusion weights, mean over localization seeds
    L = jload("S5/LOC/res_loc_d1_s*.json")
    keys = [("alpha_clean_mean", "clean", "", "#1b4f9c"), ("alpha_packed_mean", "packed (tag)", "///", "#7fa7d9"),
            ("alpha_tampered_M1_mean", "M1 tamp. (sim.)", "xx", "#dce6f2")]
    x = np.arange(3); w = 0.26
    for j, (k, lab, h, c) in enumerate(keys):
        a = np.mean([L[s]["integrity_probe"][k] for s in L], 0)
        ax[2].bar(x + (j - 1) * w, a, w, color=c, hatch=h, edgecolor="k", lw=0.5, label=lab)
        V.setdefault("alpha", {})[lab] = a.tolist()
    ax[2].set_xticks(x, ["M1", "M2", "M3"]); ax[2].set_xlabel("Modality"); ax[2].set_ylabel("Fusion weight α"); ax[2].set_ylim(0, 0.6)
    ax[2].legend(frameon=False, ncol=3, loc="upper left", handlelength=1.6, columnspacing=1.0)
    # (d) precision-recall at malicious base rate 1 %
    Z = np.load(os.path.join(RES, "figure_inputs.npz")); y = Z["y_test_d1"].astype(int)
    ben = np.where(y == 0)[0]; mal = np.where(y == 1)[0]
    rng = np.random.default_rng(0)
    idx = np.r_[ben, rng.choice(mal, int(round(0.01 / 0.99 * len(ben))), replace=False)]
    for m in ("fimloc", "attn", "lgbm", "late", "early"):
        pr, rc, _ = precision_recall_curve(y[idx], Z[f"p_{m}"][idx]); st = STY[m]
        ax[3].plot(rc, pr, color=st["c"], ls=st["ls"], lw=1.0)
    ax[3].set_xlabel("Recall (base rate π = 1 %)"); ax[3].set_ylabel("Precision"); ax[3].set_xlim(0, 1); ax[3].set_ylim(0, 1.02)
    ax[3].legend([Line2D([], [], **{"color": STY["early"]["c"], "ls": "-"})], ["Early fusion"], frameon=False, loc="lower left")
    V["base_rate_sample"] = {"n_benign": int(len(ben)), "n_malicious": int(len(idx) - len(ben))}
    for a, s in zip(ax, "abcd"):
        letter(a, s)
    handles = [Line2D([], [], color=STY[m]["c"], ls=STY[m]["ls"], marker=STY[m]["m"], ms=4) for m in meths]
    order = [0, 1, 2, 3, 4, 5, 6, 7]
    fig.legend([handles[i] for i in order], [NAME[meths[i]] for i in order], loc="outside lower center", ncol=4, frameon=False)
    save(fig, "Fig5_robustness")


# --------------------------------------------------------------------------- Fig. 6 obfuscation, variants, time
def fig6():
    fig = plt.figure(figsize=(174 * MM, 100 * MM), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.55])
    a0 = fig.add_subplot(gs[0, :2]); aL = fig.add_subplot(gs[0, 2]); aL.axis("off"); a1 = fig.add_subplot(gs[1, 0]); a2 = fig.add_subplot(gs[1, 1])
    V = VALUES.setdefault("Fig6", {})
    meths = ("fimloc", "attn", "single_m1", "single_m2", "early", "lgbm", "dann")
    hatches = ["", "///", "\\\\\\", "xx", "..", "--", "++"]
    groups = ["tag_packed", "tag_not_packed", "sens_packed", "sens_not_packed"]
    x = np.arange(4); w = 0.8 / len(meths)
    for k, m in enumerate(meths):
        R = runs("temporal", m)
        v = [mean_sd([R[s]["obfuscation"][g]["recall_at_val_tau1"] for s in R]) for g in groups]
        a0.bar(x + (k - len(meths) / 2 + 0.5) * w, [a for a, _ in v], w, yerr=[b for _, b in v], color=BAR_C[m], hatch=hatches[k],
               edgecolor="k", lw=0.4, capsize=1.2, error_kw={"lw": 0.7}, label=NAME[m])
        V.setdefault("obfuscation", {})[m] = dict(zip(groups, v))
    a0.set_xticks(x, ["packed\n(packer tag)", "not packed\n(packer tag)", "packed\n(capa/section)", "not packed\n(capa/section)"])
    a0.set_ylabel("Recall at 1 % val. FPR"); a0.set_ylim(0, 1.05)
    aL.legend(*a0.get_legend_handles_labels(), frameon=False, loc="center left")
    vm = ("fimloc", "abl_nocon", "abl_novar", "abl_noobf", "abl_non2", "attn", "lgbm")
    v = [mean_sd([r["variant_unseen_clusters"]["recall_at_val_tau1"] for r in jload(f"S5/D1/res_variant_{m}_s*.json").values()]) for m in vm]
    ch = []
    for m in vm:
        R = runs("temporal", m)
        ch.append(mean_sd([R[s]["challenge"]["recall_at_val_tau1"] for s in R]))
    x = np.arange(len(vm))
    a1.bar(x - 0.2, [a for a, _ in v], 0.4, yerr=[b for _, b in v], color="#1b4f9c", edgecolor="k", lw=0.4, capsize=1.2, error_kw={"lw": 0.7}, label="unseen variants")
    a1.bar(x + 0.2, [a for a, _ in ch], 0.4, yerr=[b for _, b in ch], color="#dce6f2", hatch="///", edgecolor="k", lw=0.4, capsize=1.2, error_kw={"lw": 0.7}, label="challenge set")
    a1.set_xticks(x, [NAME[m] for m in vm], rotation=50, ha="right"); a1.set_ylabel("Recall at 1 % val. FPR"); a1.set_ylim(0, 1.25)
    a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); a1.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.6, columnspacing=1.0)
    V["variant_unseen"] = dict(zip(vm, v)); V["challenge"] = dict(zip(vm, ch))
    for m in ("fimloc", "attn", "lgbm", "late"):
        R = runs("temporal", m); st = STY[m]
        wk = sorted(next(iter(R.values()))["temporal_weeks"], key=int)
        y = [np.mean([R[s]["temporal_weeks"][w_]["recall_at_val_tau1"] for s in R]) for w_ in wk]
        a2.plot([int(w_) for w_ in wk], y, color=st["c"], ls=st["ls"], marker=st["m"], ms=3)
        V.setdefault("weeks", {})[m] = dict(zip(wk, y))
    a2.set_xlabel("Test week (EMBER2024)"); a2.set_ylabel("Recall at 1 % val. FPR"); a2.set_ylim(0.74, 0.96)
    a2.legend([Line2D([], [], color=STY[m]["c"], ls=STY[m]["ls"], marker=STY[m]["m"], ms=3) for m in ("fimloc", "attn", "lgbm", "late")],
              [NAME[m] for m in ("fimloc", "attn", "lgbm", "late")], frameon=False, ncol=2, loc="lower left", columnspacing=1.0)
    for a, s in ((a0, "a"), (a1, "b"), (a2, "c")):
        letter(a, s, x=-0.08 if a is a0 else -0.2)
    save(fig, "Fig6_obfuscation_polymorphism")


# --------------------------------------------------------------------------- Fig. 7 localization and ledger
def fig7():
    L = jload("S5/LOC/res_loc_d1_s*.json"); D3 = jload("S5/D34/res_d3_s*.json")
    V = VALUES.setdefault("Fig7", {"n_seeds_D1": len(L), "n_seeds_D3": len(D3)})
    fig, ax = plt.subplots(2, 2, figsize=(174 * MM, 100 * MM), layout="constrained"); ax = ax.ravel()
    keys = [("fimloc_ig", "FIMLoc IG"), ("ig_unweighted", "IG (no α)"), ("attention_x_input", "attention × input"),
            ("grad_x_input", "gradient × input"), ("treeshap_lgbm", "TreeSHAP"), ("random", "random")]
    x = np.arange(len(keys))
    for j, (met, h, c) in enumerate((("pointing", "", "#1b4f9c"), ("P@3", "///", "#7fa7d9"), ("R@5", "..", "#dce6f2"))):
        v = [np.mean([L[s]["localization"][k][met] for s in L]) for k, _ in keys]
        ax[0].bar(x + (j - 1) * 0.27, v, 0.27, color=c, hatch=h, edgecolor="k", lw=0.4, label=met)
        V.setdefault("localization", {})[met] = dict(zip([k for k, _ in keys], v))
    ax[0].set_xticks(x, [n for _, n in keys], rotation=40, ha="right"); ax[0].set_ylabel("Score"); ax[0].set_ylim(0, 0.5)
    ax[0].legend(frameon=False, ncol=3, loc="upper left", handlelength=1.6)
    al = [0.2, 0.1, 0.05]; nom = [1 - a for a in al]
    for split, mk, ls in (("random", "o", "-"), ("temporal", "s", "--")):
        cov = [np.mean([L[s]["conformal_any"][f"{split}|fimloc_ig@{a}"]["coverage_any"] for s in L]) for a in al]
        ax[1].plot(nom, cov, color="#1b4f9c", marker=mk, ls=ls, ms=4, label=f"D1, {split}")
        V.setdefault("coverage", {})[f"D1_{split}"] = dict(zip(map(str, nom), cov))
    cov = [np.mean([D3[s]["loc"]["conformal"][f"fimloc_ig@{a}"]["coverage"] for s in D3]) for a in al]
    ax[1].plot(nom, cov, color="#c27c0e", marker="^", ls=":", ms=4, label="D3, call windows")
    V["coverage"]["D3_strict"] = dict(zip(map(str, nom), cov))
    ax[1].plot([0.79, 0.96], [0.79, 0.96], color="#6e6e6e", lw=0.9, label="nominal")
    ax[1].set_xlabel("Nominal coverage 1 − α"); ax[1].set_ylabel("Coverage"); ax[1].set_ylim(0, 1.03); ax[1].set_xticks(nom)
    ax[1].legend(frameon=False, ncol=2, loc="lower left")
    t = np.linspace(0, 1, 11)
    fk = [("fimloc_ig", "FIMLoc IG", "#1b4f9c", "-", 1.8), ("ig_unweighted", "IG (no α)", "#7fa7d9", "--", 1.0),
          ("attention_x_input", "attn. × input", "#b03a2e", "-", 1.0), ("grad_x_input", "grad. × input", "#8e44ad", "-", 1.0),
          ("treeshap_lgbm", "TreeSHAP", "#2e7d4f", ":", 1.2), ("perm_shap", "region SHAP", "#c27c0e", "--", 1.0)]
    for k, n, c, ls, lw in fk:                                   # LIME omitted (not cited in the article)
        d = np.mean([L[s]["faithfulness"][k]["mean_del_curve"] for s in L], 0)
        ax[2].plot(t, d, color=c, ls=ls, lw=lw, label=n)
        V.setdefault("deletion", {})[k] = d.tolist()
    ax[2].set_xlabel("Fraction of regions deleted"); ax[2].set_ylabel("P(malicious)"); ax[2].set_ylim(0, 1.02)
    ax[2].legend(frameon=False, ncol=3, loc="lower left", columnspacing=0.6, handlelength=1.4, fontsize=6.5)
    lg = [L[s]["ledger"] for s in L]; kinds = list(lg[0]["tamper_detection_rate"])
    r = [np.mean([l_["tamper_detection_rate"][k] for l_ in lg]) for k in kinds]
    ax[3].bar(range(len(kinds)), r, 0.6, color="#1b4f9c", edgecolor="k", lw=0.4)
    ax[3].set_xticks(range(len(kinds)), [k.replace("_", " ") for k in kinds], rotation=30, ha="right")
    ax[3].set_ylabel("Detection rate"); ax[3].set_ylim(0, 1.05)
    V["ledger"] = dict(zip(kinds, r))
    for a, s in zip(ax, "abcd"):
        letter(a, s)
    save(fig, "Fig7_localization")


# --------------------------------------------------------------------------- Fig. S1 sensitivity (ESM)
def figS1():
    base = runs("temporal", "fimloc"); V = VALUES.setdefault("FigS1", {})
    dflt = {"l1": 0.1, "l3": 0.1, "l4": 1.0, "beta": 1.0, "drop": 0.1}

    def grid(par):
        out = []
        for f in glob.glob(os.path.join(RES, f"S5/D1/res_sweep_{par}_*_s*.json")):
            v = float(os.path.basename(f).split("_")[3]); out.append((v, {0: json.load(open(f))}))
        out.append((dflt[par], base))
        return sorted(out, key=lambda z: z[0])

    def f1(R, key=None):
        if key is None:
            return mean_sd([R[s]["test"]["macro_f1"] for s in R])
        return mean_sd([R[s]["simulated_tamper"][key]["macro_f1"] for s in R])

    fig, ax = plt.subplots(2, 2, figsize=(174 * MM, 115 * MM), layout="constrained"); ax = ax.ravel()
    sym = lambda v: v if v > 0 else 0.01                          # symlog-like placement of 0
    for par, lab, c, ls, mk in (("l1", "λ1 (consistency)", "#1b4f9c", "-", "o"), ("l3", "λ3 (packer adversary)", "#b03a2e", "-.", "s"),
                                ("l4", "λ4 (integrity)", "#2e7d4f", ":", "^")):
        it = grid(par); y = [f1(R) for _, R in it]
        ax[0].errorbar([v for v, _ in it], [a for a, _ in y], yerr=[b for _, b in y], color=c, ls=ls, marker=mk, ms=4, capsize=1.5, label=lab)
        V[par] = {str(v): yy for (v, _), yy in zip(it, y)}
    ax[0].set_xscale("symlog", linthresh=0.03); ax[0].set_xticks([0, 0.1, 1], ["0", "0.1", "1"])
    ax[0].set_xlabel("Loss weight"); ax[0].set_ylabel("Macro-F1"); ax[0].set_ylim(0.8, 0.975); ax[0].legend(frameon=False, loc="lower left")
    for a, par, ab, lab in ((ax[1], "beta", "abl_nogate", "Gate temperature β"), (ax[2], "drop", "abl_nodrop", "Modality-dropout rate")):
        it = [(0.0, runs("temporal", ab))] + grid(par)
        xs = [v for v, _ in it]
        y0 = [f1(R)[0] for _, R in it]; yt = [f1(R, "M1@0.5|visible")[0] for _, R in it]
        a.plot(xs, y0, color="#1b4f9c", marker="o", ms=4, label="clean test files")
        a.plot(xs, yt, color="#b03a2e", ls="--", marker="s", mfc="white", ms=4, label="M1 tampered on half (sim.)")
        a.set_xlabel(lab); a.set_ylabel("Macro-F1"); a.set_ylim(0.8, 0.975); a.legend(frameon=False, loc="lower right" if par == "beta" else "lower center")
        V[par] = {"x": xs, "clean": y0, "tampered_sim": yt}
    L = jload("S5/LOC/res_loc_d1_s*.json")
    ncs = sorted({int(k.split("@")[0]) for k in next(iter(L.values()))["cal_size_sweep_any"]})
    for a_, ls in ((0.05, "-"), (0.1, "--"), (0.2, ":")):
        cov = [np.mean([L[s]["cal_size_sweep_any"][f"{n}@{a_}"]["coverage_any"] for s in L]) for n in ncs]
        ax[3].plot(ncs, cov, color="#1b4f9c", ls=ls, marker="o", ms=4, label=f"α = {a_}")
        ax[3].axhline(1 - a_, color="#9a9a9a", lw=0.8, ls=ls)
        V.setdefault("cal_size", {})[str(a_)] = dict(zip(map(str, ncs), cov))
    ax[3].set_xscale("log"); ax[3].set_xlabel("Calibration-set size (files)"); ax[3].set_ylabel("Empirical coverage"); ax[3].set_ylim(0.6, 1.0)
    ax[3].legend(frameon=False, loc="lower right")
    for a, s in zip(ax, "abcd"):
        letter(a, s)
    save(fig, "ESM_FigS1_sensitivity_full")


# --------------------------------------------------------------------------- Fig. S2 reproduced detectors on D2 (ESM)
def figS2():
    rows = [("Quo Vadis [5]", jload("S6/res_quovadis_s*.json"), "M4_tamper@0.5", "#6e6e6e", ""),
            ("Nebula [6]", jload("S6/res_nebula_s*.json"), "M4_tamper@0.5", "#a6a6a6", ".."),
            ("LightGBM", jload("S5/D2/res_d2_lgbm_s*.json"), "M4@0.5|visible", "#2e7d4f", ""),
            ("FIMLoc", jload("S5/D2/res_d2_fimloc_s*.json"), "M4@0.5|visible", "#1b4f9c", ""),
            ("FIMLoc + caug", jload("S5/D2/res_d2_fimloc_caug_s*.json"), "M4@0.5|visible", "#7fa7d9", "///")]
    V = VALUES.setdefault("FigS2", {})
    fig, ax = plt.subplots(1, 3, figsize=(174 * MM, 62 * MM), layout="constrained")
    x = np.arange(len(rows))
    for i, (n, R, tk, c, h) in enumerate(rows):
        auc = mean_sd([R[s]["test"]["roc_auc"] for s in R]); tpr = mean_sd([R[s]["test"]["tpr_fpr01"] for s in R])
        sim = lambda r: r.get("simulated", r.get("simulated_tamper", {}))
        loss = mean_sd([R[s]["test"]["roc_auc"] - sim(R[s])[tk]["roc_auc"] for s in R])
        ax[0].errorbar(i, auc[0], yerr=auc[1], fmt="o", color=c, mec="k", mew=0.5, ms=5, capsize=2, ecolor="#9a9a9a")
        ax[1].bar(i, tpr[0], 0.65, yerr=tpr[1], color=c, hatch=h, edgecolor="k", lw=0.4, capsize=2)
        ax[2].bar(i, loss[0], 0.65, yerr=loss[1], color=c, hatch=h, edgecolor="k", lw=0.4, capsize=2)
        V[n] = {"roc_auc": auc, "tpr_at_0.1pct_fpr": tpr, "auc_loss_api_tamper_0.5_sim": loss, "n_seeds": len(R)}
    for a in ax:
        a.set_xticks(x, [r[0] for r in rows], rotation=40, ha="right")
    ax[0].set_ylabel("ROC-AUC"); ax[1].set_ylabel("TPR at 0.1 % FPR"); ax[1].set_ylim(0, 1)
    ax[2].set_ylabel("AUC loss, API view tamp. (sim.)")
    for a, s in zip(ax, "abc"):
        letter(a, s, x=-0.34)
    save(fig, "ESM_FigS2_reproduced_D2")


if __name__ == "__main__":
    fig5(); fig6(); fig7(); figS1(); figS2()
    with open(os.path.join(OUT, "figure_values.json"), "w") as f:
        json.dump(VALUES, f, indent=1)
    print("written:", sorted(os.listdir(OUT)))
