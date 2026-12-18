# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S2: draws Figs. 1-4 of the FIMLoc manuscript from code (Matplotlib).
Final size 174 mm wide; one sans-serif font (FreeSans, a Helvetica-metric font) at 8-10 pt;
Okabe-Ito colours plus line style/hatching; lower-case bold panel letters; no titles inside images.
High integrity = solid outline; low integrity = dashed outline with hatching (same in every figure).
Writes PDF, SVG and 600 dpi PNG. Usage: python s2_figures.py <output_dir>"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

FONT_DIR = "/usr/share/fonts/truetype/freefont/"
for f in ("FreeSans.ttf", "FreeSansBold.ttf", "FreeSansOblique.ttf", "FreeSansBoldOblique.ttf"):
    if os.path.exists(FONT_DIR + f):
        fm.fontManager.addfont(FONT_DIR + f)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
BOLD = 600  # FreeSans Bold is registered at weight 600
plt.rcParams.update({"font.family": "FreeSans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "lines.linewidth": 0.8, "hatch.linewidth": 0.5,
                     "mathtext.fontset": "custom", "mathtext.rm": "FreeSans", "mathtext.it": "FreeSans:oblique",
                     "mathtext.bf": "FreeSans:bold", "mathtext.default": "it"})
MM = 1 / 25.4
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
          verm="#D55E00", purple="#CC79A7", black="#000000", grey="#999999")
W = 174  # mm
FS = 8   # minimum font size at final size
HI = dict(ls="-")
LO = dict(ls="--", hatch="////")


def canvas(h):
    fig = plt.figure(figsize=(W * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec="black", ls="-", hatch=None, fs=FS, bold=False, r=1.2,
        tc="black", lw=0.8, textbg=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                ls=ls, hatch=hatch, lw=lw))
    kw = dict(bbox=dict(fc="white", ec="none", pad=0.6)) if textbg else {}
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight=BOLD if bold else "normal", linespacing=1.2, **kw)


def arrow(ax, x1, y1, x2, y2, ls="-", color="black", lw=0.8):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=7, shrinkA=0, shrinkB=0))


def label(ax, x, y, t, color="black", ha="center", va="center", fs=FS):
    ax.text(x, y, t, ha=ha, va=va, fontsize=fs, color=color, bbox=dict(fc="white", ec="none", pad=0.3))


def panel(ax, x, y, letter):
    ax.text(x, y, letter, fontsize=10, fontweight=BOLD, ha="left", va="top")


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1
def fig1():
    H = 100
    fig, ax = canvas(H)
    panel(ax, 1, H - 1, "a")
    box(ax, 4, 64, 28, 26, "Packed,\npolymorphic\nsample\n(new variant of\na known family)", fc="#F2F2F2")
    box(ax, 42, 78, 40, 12, "Static view (M1–M2)\nflat imports, high entropy", ec=OI["verm"], textbg=True, **LO)
    box(ax, 42, 64, 40, 11, "Dynamic view (M4)\nbehaviour still visible", ec=OI["blue"], **HI)
    arrow(ax, 32, 84, 42, 84, ls="--"); arrow(ax, 32, 69.5, 42, 69.5)
    box(ax, 98, 68, 28, 18, "Equal-trust\nfusion (mean or\nconcatenation)")
    arrow(ax, 82, 84, 98, 80, ls="--", color=OI["verm"]); label(ax, 90, 86.5, "weight 0.5", OI["verm"])
    arrow(ax, 82, 69.5, 98, 74, color=OI["blue"]); label(ax, 90, 66.5, "weight 0.5", OI["blue"])
    box(ax, 134, 68, 36, 18, "Verdict: benign (missed)\nno evidence shown\nnot reproducible", ec=OI["verm"])
    arrow(ax, 126, 77, 134, 77)
    panel(ax, 1, 58, "b")
    box(ax, 4, 22, 22, 28, "Sample\nrecord\n(features,\nreports)", fc="#F2F2F2")
    box(ax, 32, 41, 30, 10, "M1–M2 static", ec=OI["verm"], textbg=True, **LO)
    box(ax, 32, 29, 30, 10, "M3 capabilities", ec=OI["verm"], textbg=True, **LO)
    box(ax, 32, 17, 30, 10, "M4 dynamic", ec=OI["blue"], **HI)
    for y in (46, 34, 22):
        arrow(ax, 26, 36, 32, y)
        arrow(ax, 62, y, 68, y)
    box(ax, 68, 17, 26, 34, "Forensic\nintegrity\nscores\n\n$g_1$ low\n$g_3$ low\n$g_4$ high", ec=OI["green"])
    box(ax, 100, 26, 24, 16, "Integrity-\ngated\nfusion", ec=OI["green"], lw=1.2)
    arrow(ax, 94, 34, 100, 34)
    box(ax, 130, 41, 40, 11, "Calibrated verdict:\nmalicious + family", ec=OI["blue"])
    box(ax, 130, 26, 40, 12, "Evidence regions per modality,\nconformal set, coverage ≥ 1 − α", ec=OI["blue"])
    box(ax, 130, 6, 40, 13, "Hash-chained ledger\nand forensic report")
    arrow(ax, 124, 38, 130, 46.5); arrow(ax, 124, 32, 130, 32)
    arrow(ax, 150, 26, 150, 19)
    h = [Line2D([0], [0], color="black", ls="-", lw=0.8), Line2D([0], [0], color="black", ls="--", lw=0.8)]
    ax.legend(h, ["high-integrity view", "low-integrity view"], loc="lower left", bbox_to_anchor=(3 / W, 1 / H),
              frameon=False, fontsize=FS, ncol=2, handlelength=2.5)
    save(fig, "Fig1_equal_trust_vs_integrity_aware")


# ---------------------------------------------------------------- Fig. 2
COLS = [("Modality", ["Static", "Dynamic", "Memory", "Several"]),
        ("Fusion", ["Early", "Late", "Attention or gated", "Reliability-aware"]),
        ("Robustness", ["Obfuscation", "Variants", "Drift", "Missing views"]),
        ("Explanation", ["Post hoc", "Localized vs GT", "Coverage guarantee"]),
        ("Forensic", ["Record or ledger"])]
# Reference numbers follow the S1 shortlist order (renumbered in order of first citation at S9).
# Only properties stated in the S1 notes are marked.
ROWS = [
    ("[2] Quo Vadis", {"Several", "Late", "Drift"}),
    ("[3] Nebula", {"Dynamic", "Attention or gated"}),
    ("[6] MeMalDet", {"Memory", "Drift"}),
    ("[7] MRm-DLDet", {"Memory"}),
    ("[9] Aghakhani et al.", {"Static", "Obfuscation"}),
    ("[14] Ling et al.", {"Static", "Variants"}),
    ("[16] TIF", {"Static", "Drift"}),
    ("[19] Gibert et al.", {"Several", "Early"}),
    ("[22] Chen et al.", {"Static", "Attention or gated"}),
    ("[24] Cui et al.*", {"Several", "Reliability-aware", "Missing views"}),
    ("[25] Han et al.*", {"Several", "Reliability-aware"}),
    ("[26] Reza et al.*", {"Several", "Missing views"}),
    ("[27] Zhang et al.*", {"Several", "Reliability-aware"}),
    ("[29] Fan et al.", {"Static", "Post hoc"}),
    ("[33] MsDroid", {"Static", "Localized vs GT"}),
    ("[35] TRANSCENDENT", {"Drift"}),
    ("[36] Löfström et al.*", {"Post hoc"}),
    ("[38] Akinbi et al.", {"Record or ledger"}),
    ("[39] Khalid et al.", {"Memory", "Post hoc"}),
    ("[40] Galloro et al.", {"Dynamic", "Obfuscation"}),
    ("[41] Karbab", {"Several", "Late", "Missing views"}),
    ("[42] Sackitey et al.", {"Several", "Attention or gated", "Obfuscation"}),
    ("FIMLoc (this work)", {"Several", "Reliability-aware", "Obfuscation", "Variants", "Drift", "Missing views",
                            "Localized vs GT", "Coverage guarantee", "Record or ledger"}),
]


def fig2():
    n = len(ROWS); rh = 4.3; head = 36; H = head + n * rh + 7
    fig, ax = canvas(H)
    x0 = 34; ncol = sum(len(c) for _, c in COLS) + 1  # forensic column gets double width
    cw = (W - x0 - 1) / ncol
    colors = [OI["sky"], OI["orange"], OI["green"], OI["purple"], OI["grey"]]
    x = x0; centres = {}
    for gi, (g, cs) in enumerate(COLS):
        widths = [cw * 2 if g == "Forensic" else cw for _ in cs]
        gw = sum(widths)
        ax.add_patch(Rectangle((x, H - 6), gw, 5.5, fc=colors[gi], ec="white", lw=0.8, alpha=0.6))
        ax.text(x + gw / 2, H - 3.25, g, ha="center", va="center", fontsize=FS, fontweight=BOLD)
        for c, w in zip(cs, widths):
            ax.text(x + w / 2, H - 7.5, c, ha="center", va="top", fontsize=FS, rotation=90)
            centres[c] = (x, w, colors[gi]); x += w
    y = H - head
    for i, (lab, cells) in enumerate(ROWS):
        yy = y - i * rh
        fim = lab.startswith("FIMLoc")
        ax.text(1.5, yy - rh / 2, lab, ha="left", va="center", fontsize=FS, fontweight=BOLD if fim else "normal")
        for c, (cx, w, col) in centres.items():
            on = c in cells
            ax.add_patch(Rectangle((cx + 0.4, yy - rh + 0.6), w - 0.8, rh - 1.2, fc=col if on else "white",
                                   ec="#BBBBBB", lw=0.4))
            if on:
                ax.text(cx + w / 2, yy - rh / 2, "★" if fim else "■", ha="center", va="center", fontsize=FS)
        if fim:
            ax.add_patch(Rectangle((0.8, yy - rh + 0.2), W - 1.6, rh - 0.4, fc="none", ec=OI["verm"], lw=1.4))
    x = x0
    for g, cs in COLS:
        ax.plot([x, x], [y - n * rh, H - 6], color="black", lw=0.5)
        x += cw * (2 if g == "Forensic" else 1) * len(cs)
    ax.text(1.5, 1.5, "* non-malware method; GT, ground truth; only properties stated in the reviewed papers are marked",
            fontsize=FS, va="bottom")
    save(fig, "Fig2_taxonomy_research_gap")


# ---------------------------------------------------------------- Fig. 3
def fig3():
    H = 118
    fig, ax = canvas(H)
    panel(ax, 1, H - 1, "a")
    box(ax, 4, 96, 94, 19, "A1 obfuscating or polymorphic malware author\n"
        "T1027 (.002 Software Packing, .013, .014 Polymorphic Code, .015,\n"
        ".016); T1036 Masquerading (.001); T1070.006 Timestomp;\n"
        "T1553.002 Code Signing; T1497; T1622; T1140", ec=OI["verm"], ls="--")
    box(ax, 102, 96, 33, 19, "A2 evidence\ntamperer after\nacquisition", ec=OI["verm"], ls="--")
    box(ax, 139, 96, 31, 19, "A3 party\ndisputing the\nevidence", ec=OI["verm"], ls="--")
    xs = [4, 47, 90, 133]; names = ["Acquisition\n(file record)", "Evidence store\n(hashed records)",
                                    "FIMLoc model", "Forensic report"]
    for x, nme in zip(xs, names):
        box(ax, x, 72, 37, 13, nme, fc="#F2F2F2")
    for i, tb in enumerate(["TB1", "TB2", "TB3"]):
        xm = xs[i] + 37 + 3
        ax.plot([xm, xm], [68, 89], color=OI["verm"], ls=(0, (4, 2)), lw=1.0)
        ax.text(xm, 91, tb, ha="center", va="center", fontsize=FS, color=OI["verm"], fontweight=BOLD)
        arrow(ax, xs[i] + 37, 78.5, xs[i + 1], 78.5)
    arrow(ax, 22, 96, 22, 85, ls="--", color=OI["verm"])
    arrow(ax, 118, 96, 72, 85, ls="--", color=OI["verm"])
    arrow(ax, 154, 96, 152, 85, ls="--", color=OI["verm"])
    panel(ax, 1, 64, "b")
    layers = [("L1", "Evidence intake and hashing (SHA-256 of every modality record; first ledger entry)", "#F2F2F2"),
              ("L2", "Modality encoders: static structure, byte/string statistics, capa capabilities, dynamic API behaviour", "white"),
              ("L3", "Forensic integrity model: indicator vectors → integrity scores (calibrated on training data)", "white"),
              ("L4", "Integrity-gated fusion and invariant training (weighted alignment, variant loss, packer adversary)", "white"),
              ("L5", "Detection, attribution and localization heads with conformal evidence sets of stated coverage", "white"),
              ("L6", "Hash-chained ledger and forensic report (model version, integrity scores, verdict, evidence set)", "#F2F2F2")]
    lc = [OI["grey"], OI["sky"], OI["green"], OI["orange"], OI["blue"], OI["black"]]
    for i, (l, t, fc) in enumerate(layers):
        y = 53 - i * 10
        box(ax, 4, y, 13, 8, l, fc=lc[i], tc="white" if l in ("L5", "L6") else "black", bold=True)
        box(ax, 20, y, 150, 8, t, fc=fc, ec=lc[i])
        if i < 5:
            arrow(ax, 10.5, y, 10.5, y - 2)
    save(fig, "Fig3_threat_model_architecture")


# ---------------------------------------------------------------- Fig. 4
def fig4():
    H = 118
    fig, ax = canvas(H)
    panel(ax, 1, H - 1, "a")
    ys = [101, 90, 79]; labs = ["$x^{(1)}, x^{(2)}$ static", "$x^{(3)}$ capabilities", "$x^{(4)}$ dynamic"]
    for y, lb in zip(ys, labs):
        box(ax, 4, y, 27, 9, lb)
        box(ax, 39, y, 15, 9, "$f_m$  (2)")
        arrow(ax, 31, y + 4.5, 39, y + 4.5)
        arrow(ax, 54, y + 4.5, 64, y + 4.5); label(ax, 59, y + 7.2, "$h_m$")
    box(ax, 4, 66, 27, 9, "indicators $\\iota_m$", ec=OI["green"])
    box(ax, 39, 66, 15, 9, "(3)  $g_m$", ec=OI["green"])
    arrow(ax, 31, 70.5, 39, 70.5)
    arrow(ax, 54, 70.5, 64, 76, color=OI["green"])
    ax.text(4, 61, "$L_{int}$ (4): integrity calibration\non out-of-fold reliability", fontsize=FS, va="center",
            color=OI["green"])
    box(ax, 64, 70, 26, 41, "Integrity-\ngated\nattention\n$\\alpha_m$ (5)\n\n$z=\\Sigma_m\\,\\alpha_m h_m$\n(6)",
        ec=OI["green"], lw=1.2)
    heads = [(101, "Detection, family\nheads: $\\hat{y}, \\hat{c}$"), (89, "Packer head\non GRL($z$)"),
             (77, "Relevance $e_m(r)$\n→ $\\Gamma(x)$ (12)")]
    for y, t in heads:
        box(ax, 100, y, 30, 10, t)
        arrow(ax, 90, 90.5, 100, y + 5)
    for y, t in [(101, "$L_{cls}$ (7)"), (89, "$L_{obf}$ (10),\nreversed"), (77, "$\\hat{q}$ (13),\ncoverage (14)")]:
        arrow(ax, 130, y + 5, 136, y + 5)
        ax.text(137.5, y + 5, t, va="center", fontsize=FS)
    box(ax, 64, 56, 76, 10, "$L_{con}$ (8): integrity-weighted InfoNCE, static ↔ dynamic\n"
        "$L_{var}$ (9): same family, other variant cluster", ec=OI["orange"])
    arrow(ax, 77, 70, 77, 66, color=OI["orange"])
    ax.text(143, 61, "$L=L_{cls}+\\lambda_1 L_{con}$\n$+\\lambda_2 L_{var}+\\lambda_3 L_{obf}$\n$+\\lambda_4 L_{int}$  (11)",
            fontsize=FS, va="center")
    panel(ax, 1, 48, "b")
    steps = ["New\nsample\nrecord", "Hash and\nledger\n(15)", "Extract\nmodal-\nities", "Integrity\ncheck\n$g_m$", "Gated\nfusion\n(5)–(6)",
             "Verdict\n$\\hat{y}, \\hat{c}$", "Localize\n$e_m(r)$\n(12)", "Conformal\nset $\\Gamma(x)$\n(13)", "Report", "Ledger\nentry\n(15)"]
    n = len(steps); bw = 15.4; gap = (W - 4 - n * bw) / (n - 1); y = 22
    for i, s in enumerate(steps):
        x = 2 + i * (bw + gap)
        ec = OI["green"] if i in (3, 4) else OI["blue"] if i in (5, 6, 7) else "black"
        box(ax, x, y, bw, 17, s, ec=ec, fc="#F2F2F2" if i in (1, 9) else "white")
        if i < n - 1:
            arrow(ax, x + bw, y + 8.5, x + bw + gap, y + 8.5)
    x_l = 2 + 1 * (bw + gap) + bw / 2; x_r = 2 + 9 * (bw + gap) + bw / 2
    ax.plot([x_r, x_r], [y, 14], color="black", lw=0.8, ls=":")
    ax.plot([x_l, x_r], [14, 14], color="black", lw=0.8, ls=":")
    arrow(ax, x_l, 14, x_l, y, ls=":")
    label(ax, (x_l + x_r) / 2, 14, "hash chain: $h_i = H(e_i \\,\\|\\, h_{i-1})$")
    ax.text(2, 4, "Benign verdicts skip localization unless requested; every step reads only hashed records.",
            fontsize=FS, va="center")
    save(fig, "Fig4_internal_working_process_flow")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("written to", OUT)
