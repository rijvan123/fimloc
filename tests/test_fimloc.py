# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""Unit tests of the FIMLoc harness on SYNTHETIC tensors (no dataset values)."""
import numpy as np, torch, pytest
from fimloc import model as M, evidence as E, metrics as Mt, protocols as P, data_ember as DE


def _model(k=(3, 2), dims=(10, 6), fam=0, pk=0):
    return M.FIMLoc([M.MLPEncoder(d, 16, 32) for d in dims], list(k), n_families=fam, n_packers=pk, d=16, proj=8)


def test_shapes_and_alpha_sum():
    m = _model(); B = 7
    out = m([torch.randn(B, 10), torch.randn(B, 6)], [torch.randn(B, 3), torch.randn(B, 2)], torch.ones(B, 2))
    assert out["z"].shape == (B, 16) and out["logits"].shape == (B, 2)
    assert torch.allclose(out["alpha"].sum(1), torch.ones(B), atol=1e-6)


def test_missing_modality_gets_zero_weight():
    m = _model(); a = torch.tensor([[1., 0.], [0., 1.]])
    out = m([torch.randn(2, 10), torch.randn(2, 6)], [torch.randn(2, 3), torch.randn(2, 2)], a)
    assert out["alpha"][0, 1] < 1e-6 and out["alpha"][1, 0] < 1e-6


def test_low_integrity_lowers_weight():
    f = M.GatedFusion(d=4, beta=1.0); H = torch.randn(1, 2, 4); a = torch.ones(1, 2)
    hi = f(H, torch.tensor([[0.9, 0.9]]), a)[1][0, 0]; lo = f(H, torch.tensor([[0.1, 0.9]]), a)[1][0, 0]
    assert lo < hi


def test_grl_flips_gradient():
    x = torch.ones(3, requires_grad=True); M.grl(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, -0.5 * torch.ones(3))


def test_infonce_unit_weights_matches_standard():
    u, v = torch.randn(5, 4), torch.randn(5, 4)
    a = M.infonce_weighted(u, v, torch.ones(5))
    lp = torch.log_softmax(torch.nn.functional.normalize(u, dim=1) @ torch.nn.functional.normalize(v, dim=1).T / 0.1, 1)
    assert torch.isclose(a, -lp.diagonal().mean())


def test_supcon_no_positive_is_zero():
    z = torch.randn(4, 3); assert M.supcon_variant(z, torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 2, 3])) == 0


def test_conformal_coverage_synthetic():
    rng = np.random.default_rng(0); n, R = 2000, 12
    e = rng.uniform(size=(n, R)); gt = np.zeros((n, R), bool); gt[np.arange(n), rng.integers(0, R, n)] = True
    e[gt] += 0.3; e = E.rank_normalise(e, rng)
    q, _ = E.conformal_threshold(e[:1000], gt[:1000], 0.1)
    cov, size, _ = E.coverage(e[1000:], gt[1000:], q)
    assert cov >= 0.87 and size <= R


def test_ledger_detects_tamper(tmp_path):
    L = E.Ledger(str(tmp_path / "l.jsonl"), "abc")
    for i in range(5):
        L.append({"i": i, "v": i % 2})
    L.close()  # entries are buffered until close
    assert E.Ledger.verify(L.path, L.genesis) == (True, -1)
    lines = open(L.path).read().splitlines(); lines[2] = lines[2].replace('"v": 0', '"v": 1')
    open(L.path, "w").write("\n".join(lines) + "\n")
    assert E.Ledger.verify(L.path, L.genesis) == (False, 2)


def test_base_rate_precision():
    assert abs(Mt.base_rate_precision(0.95, 0.01, 0.01) - 0.0095 / 0.0194) < 1e-12


def test_group_split_disjoint():
    g = np.repeat(np.arange(50), 4); tr, va, te = P.group_split(g, seed=1)
    assert not (set(g[tr]) & set(g[te])) and not (set(g[tr]) & set(g[va]))


def test_tamper_flag_independent_of_class():
    rng = np.random.default_rng(0); X = rng.normal(size=(4000, 5)); y = rng.integers(0, 2, 4000)
    _, flag = P.simulate_tamper(X, [0, 1], 0.3, seed=2)
    assert abs(flag[y == 1].mean() - flag[y == 0].mean()) < 0.04


def test_ember_layout():
    assert DE.DIM == 2568 and len(DE.M1_COLS) + len(DE.M2_COLS) == 2568


def test_ember_indicators_on_synthetic_record():
    raw = {"header": {"coff": {"timestamp": 0}}, "first_submission_date": 1700000000, "authenticode": {"num_certs": 0},
           "section": {"sections": [{"name": ".text", "size": 4096, "entropy": 7.6, "props": ["MEM_EXECUTE"]}],
                       "overlay": {"size_ratio": 0.2}}, "imports": {"kernel32.dll": ["LoadLibraryA", "GetProcAddress"]},
           "pefilewarnings": ["x"], "richheader": [], "general": {"size": 10000, "entropy": 7.2}, "strings": {"numstrings": 3}}
    m1, m2 = DE.indicators(raw)
    assert m1[0] == 1 and m1[2] == 1 and m1[4] == 1 and m1[7] == 1 and m2[2] == 1.0


def test_variant_clusters_respect_families():
    fam = np.array([0] * 30 + [1] * 30)
    keys = [f"k{i % 5}" for i in range(60)]
    sigs = [P.minhash([f"dll!f{i % 5}"]) for i in range(60)]
    v = P.variant_clusters(keys, sigs, fam, min_clusters=3, min_samples=20)
    assert set(v[:30]).isdisjoint(set(v[30:])) and (v >= 0).all()


def test_dynamic_pad_and_gt_rules():
    from fimloc import data_dynamic as dd, gt_rules as gr
    p = dd.pad([[3, 4, 5], [7]], 2)
    assert p.tolist() == [[3, 4], [7, 0]]
    caps = [["communication/http/client", "send HTTP request", 1], ["host-interaction/gui", "find window", 0]]
    assert gr.m3_truth(["downloader"], caps) == [0]
    assert gr.m3_truth([], caps) == []
    assert gr.m1_section_truth(["upx"], [["UPX0", 0, []], [".text", 6.1, []]]) == [0]
