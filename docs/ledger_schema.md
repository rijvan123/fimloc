# Evidence-ledger schema (Eq. 15)

The ledger is an append-only JSON-lines file written by `fimloc.evidence.Ledger`. Each line is
`{"entry": {...}, "h": "<hex>"}` with

h_0 = SHA-256("FIMLoc-genesis|" + model_hash),  h_i = SHA-256(canonical(entry_i) + h_{i-1}),

where `canonical` is JSON with sorted keys and no spaces. `Ledger.verify(path, genesis)` replays the chain and
returns the index of the first entry that does not match.

Fields of `entry` as written by `scripts/experiments/s5_loc_d1.py` (function `ledger_study`):

| Field | Type | Meaning |
|---|---|---|
| `sha256` | hex string | SHA-256 of the analysed file (identity only; no content is stored) |
| `evidence_hash` | object | SHA-256 of each modality's input vector (`M1`, `M2`, `M3`) |
| `integrity` | list of float | integrity score g_m of each modality (Eq. 4), 6 decimals |
| `alpha` | list of float | fusion weight α_m of each modality (Eq. 6), 6 decimals |
| `model_hash` | hex string | SHA-256 of the serialized model weights |
| `verdict` | object | `p_malicious` (6 decimals) and `label` (1 = malicious at threshold 0.5) |
| `evidence_set` | list of string | names of the regions in the split-conformal evidence set (Eqs. 13-14) |
| `alpha_level` | float | miscoverage level of the evidence set (0.1) |
| `q_hat` | float | conformal threshold calibrated on the calibration split |
| `relevance_hash` | hex string | SHA-256 of the region relevance vector (Eq. 12), 8 decimals |

The tamper study edits a verdict, drops an evidence region, edits an integrity score, deletes an entry or
swaps two entries, 200 times each per seed; every edit was detected (Fig. 7d).
