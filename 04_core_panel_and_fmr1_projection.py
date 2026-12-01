# ============================================================================
# Core intersecting GPCR panel  ->  Allen human PCA  ->  Aditi FMR1 projection
#
# Cell G calls tables[ct] directly, so `tables` (notebook 2) and
# X_h / V_full / names_h_upper (notebook 3) must coexist. The .npz bridge
# carries only the GPCR LFC matrix for Cells B-E; it is NOT a full kernel
# separation, and the earlier per-cell kernel labels claimed one that does
# not exist. Run everything in the notebook-3 kernel with the FMR1 tables
# loaded, or Cell G breaks on a cold rerun.
#
# Track: FMR1 exploratory
#
#
#   B-E  strict intersection: one gene set shared by all scoped cell types, so
#        V_core is orthonormal over exactly the genes being projected. No
#        missing-gene problem, no column-norm distortion, arrows directly
#        comparable across cell types. Cost: the Aditi coverage determines
#        which genes define the Allen basis, and the panel is small.
#
#   G    per-cell-type mask: the basis is fit once on the full panel and each
#        cell type projects with whatever it measured. Far more genes, basis
#        not hostage to Aditi's coverage. Cost: the restricted columns are
#        neither equal-norm nor orthogonal, so the projection needs the
#        least-squares treatment in `direction_and_null`, and the arrows are
#        computed on different gene sets.
#
# 
# ============================================================================
# CELL 0 - imports and helpers
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import setup_env
from setup_env import savefig
from datasets import allen


def require(*names):
    """Stop early if a variable this cell needs isn't in the kernel."""
    missing = [n for n in names if n not in globals()]
    if missing:
        raise NameError(f"missing from the kernel: {', '.join(missing)}. "
                        "Run the notebook-2/3 setup cells first.")


def _safe_median(s):
    """Median, or NaN if there's nothing to take the median of."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.median()) if len(s) else float("nan")


def _principal_angles(A, B):
    """Angles (degrees) between two planes. 0 = same plane, 90 = perpendicular."""
    Qa = np.linalg.qr(A)[0]
    Qb = np.linalg.qr(B)[0]
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


# Old gene names -> current names (e.g. BAI1 -> ADGRB1). Aditi's tables use
# the current names, so without this we miss the adhesion GPCRs.
ALIASES = {str(k).upper(): str(v).upper()
           for k, v in allen.MOUSE_TO_HUMAN_GENE_ALIASES.items()}


# %% ==========================================================================
# CELL A1 - how complete are the PB_ and LN_ fold-change columns?
# =============================================================================
require("tables")

_cov = []
for _ct, _df in tables.items():
    _row = {"celltype": _ct, "rows": len(_df)}
    for _c in ("PB_log2FoldChange", "LN_avg_log2FC"):
        _row[_c.split("_")[0] + "_nonnull"] = (int(_df[_c].notna().sum())
                                               if _c in _df.columns else -1)
    _cov.append(_row)
_cov = pd.DataFrame(_cov).set_index("celltype")
_cov["PB_pct"] = (100 * _cov["PB_nonnull"] / _cov["rows"]).round(1)
_cov["LN_pct"] = (100 * _cov["LN_nonnull"] / _cov["rows"]).round(1)
print(_cov.to_string(), "\n(-1 = column absent from that table)\n")

# LN_pct.1/.2 (detection rates) show whether missing PB_ values are the
# low-expressed genes. PB_baseMean can't, because it's missing on the same rows.
print("PB_ vs LN_ agreement, and what PB_ missingness tracks:")
for _ct in ["Inh VIP", "Inh SST PV", "Inh CGE"]:
    _d = tables[_ct]
    if not {"PB_log2FoldChange", "LN_avg_log2FC"} <= set(_d.columns):
        print(f"  {_ct:14s} column missing, skipped")
        continue

    _nan_pb = _d["PB_log2FoldChange"].isna()
    _m = _d["PB_log2FoldChange"].notna() & _d["LN_avg_log2FC"].notna()
    _r = (_d.loc[_m, "PB_log2FoldChange"].corr(_d.loc[_m, "LN_avg_log2FC"])
          if _m.sum() > 2 else float("nan"))
    _sa = (100 * (np.sign(_d.loc[_m, "PB_log2FoldChange"])
                  == np.sign(_d.loc[_m, "LN_avg_log2FC"])).mean()
           if _m.any() else float("nan"))
    print(f"  {_ct:14s} rows={len(_d):6d}  PB NaN={int(_nan_pb.sum()):6d} "
          f"({100 * _nan_pb.mean():4.1f}%)  both n={int(_m.sum()):6d}  "
          f"r={_r:+.3f}  sign agree={_sa:.1f}%")

    if _nan_pb.any():
        for _pc in ("LN_pct.1", "LN_pct.2"):
            if _pc in _d.columns:
                print(f"    {_pc}  median where PB is NaN: "
                      f"{_safe_median(_d.loc[_nan_pb, _pc]):.3f}   "
                      f"present: {_safe_median(_d.loc[~_nan_pb, _pc]):.3f}")
        if "PB_baseMean" in _d.columns:
            _bm = _d.loc[_nan_pb, "PB_baseMean"].notna().sum()
            print(f"    PB_baseMean available on {_bm} of "
                  f"{int(_nan_pb.sum())} PB-NaN rows")



# %% ==========================================================================
# CELL A2 - GPCR fold-change matrix (cell type x gene), saved to disk
# =============================================================================
require("tables", "genes_df")

LFC_COL      = "PB_log2FoldChange"
PATIENT_COLS = ["PP1_avg_log2FC", "PP2_avg_log2FC", "PP3_avg_log2FC"]

# GPCR list, converted to current human gene names
gpcr_mouse = sorted({str(s) for s in
                     genes_df.loc[genes_df["is_gpcr_receptor"].fillna(False).astype(bool),
                                  "matched_gene"].dropna()})
gpcr_panel = sorted({ALIASES.get(s.upper(), s.upper()) for s in gpcr_mouse})

n_aliased = sum(1 for s in gpcr_mouse if s.upper() in ALIASES)
print(f"GPCR panel: {len(gpcr_panel)} human symbols from {len(gpcr_mouse)} mouse "
      f"({n_aliased} renamed)")

# All DE tables stacked into one
long = pd.concat([df.assign(celltype=ct) for ct, df in tables.items()],
                 ignore_index=True)
long["gene_u"] = long["gene"].astype(str).str.upper()

gp = long[long["gene_u"].isin(set(gpcr_panel))].copy()
_naive_hits = long.loc[long["gene_u"].isin({s.upper() for s in gpcr_mouse}),
                       "gene_u"].nunique()
print(f"{gp['gene_u'].nunique()} of {len(gpcr_panel)} GPCRs appear in >=1 DE table "
      f"(without renaming: {_naive_hits})")

# One row per cell type. Missing genes stay NaN (not measured != no change)
dup = int(gp.duplicated(["celltype", "gene_u"]).sum())
assert dup == 0, f"{dup} duplicate (celltype, gene) rows; resolve before pivoting"

lfc  = gp.pivot(index="celltype", columns="gene_u", values=LFC_COL)
cts  = list(lfc.index)
gset = np.asarray(lfc.columns, dtype=str)
L    = lfc.to_numpy(dtype=float)                                # (cell type, gene)

Lp = np.stack([gp.pivot(index="celltype", columns="gene_u", values=c)
                 .reindex(index=cts, columns=gset).to_numpy(dtype=float)
               for c in PATIENT_COLS])                          # (patient, cell type, gene)

assert L.shape == Lp.shape[1:], "per-patient stack is not aligned to L"
assert list(lfc.columns) == list(gset), "gene order drifted in the pivot"

print(f"\n{L.shape[0]} cell types x {L.shape[1]} GPCR genes "
      f"({100 * np.isnan(L).mean():.1f}% absent)\n")
print(pd.Series((~np.isnan(L)).sum(1), index=cts, name="GPCRs measured").to_string())

# Are GPCRs measured less often than genes overall? 
_all_syms = {str(s).upper() for s in genes_df["matched_gene"].dropna()}
_panel = set(gpcr_panel)
print(f"\nGPCR capture rate vs overall, against the {len(_all_syms)}-gene annotation:")
for _ct in cts:
    _ct_genes = set(tables[_ct]["gene"].astype(str).str.upper())
    _gp_rate = 100 * len(_ct_genes & _panel) / len(_panel)
    _all_rate = 100 * len(_ct_genes & _all_syms) / len(_all_syms)
    print(f"  {_ct:22s} GPCR {_gp_rate:5.1f}%   all genes {_all_rate:5.1f}%   "
          f"depletion {_all_rate / max(_gp_rate, 1e-9):.1f}x")

np.savez(setup_env.ELLENA_ROOT / "aditi_gpcr_lfc.npz",
         L=L, Lp=Lp, genes=gset, celltypes=np.asarray(cts, dtype=str),
         lfc_col=LFC_COL, patient_cols=np.asarray(PATIENT_COLS, dtype=str))
print("\nsaved:", setup_env.ELLENA_ROOT / "aditi_gpcr_lfc.npz")


# %% ==========================================================================
# CELL B - "core" panel: GPCRs expressed in mouse, expressed in Allen human,
# and measured in every Aditi cell type in SCOPE. Kept in mouse gene order.
# =============================================================================
require("gnames", "X_corr", "m2h", "gnames_mouse", "V_mouse", "usable")

# Clear old results so a rerun can't pick them up by accident
for _v in ("core", "core_mouse_idx", "core_human_idx", "core_aditi_idx",
           "V_core", "X_core", "coords_c", "sub_of_c", "labs_c", "ns_c"):
    globals().pop(_v, None)

SCOPE = ["Inh CGE", "Inh VIP", "Inh SST PV"]      # None = all cell types

bridge  = np.load(setup_env.ELLENA_ROOT / "aditi_gpcr_lfc.npz", allow_pickle=True)
L_all   = bridge["L"]
Lp_all  = bridge["Lp"]
a_genes = bridge["genes"].astype(str)
a_cts   = bridge["celltypes"].astype(str)

scope_rows = (np.arange(len(a_cts)) if SCOPE is None
              else np.array([list(a_cts).index(c) for c in SCOPE]))
L, Lp = L_all[scope_rows], Lp_all[:, scope_rows]
a_cts_scope = a_cts[scope_rows]

aditi_complete = set(a_genes[~np.isnan(L).any(0)])
print(f"scope: {list(a_cts_scope)}")
print(f"Aditi: {len(aditi_complete)} GPCRs measured in all {L.shape[0]} scoped types "
      f"(in all {len(a_cts)}: {(~np.isnan(L_all).any(0)).sum()})")

hcol = {g: j for j, g in enumerate(gnames.tolist())}
assert X_corr.shape[1] == len(hcol), "X_corr / gnames width mismatch"
assert len(m2h) == len(gnames_mouse) == V_mouse.shape[0], "m2h not paired to V_mouse"

core_mouse_idx = np.array([i for i, h in enumerate(m2h)
                           if h is not None and h in hcol and h in aditi_complete])
assert core_mouse_idx.dtype.kind in ("i", "u"), "core_mouse_idx is not an index array"

core           = [m2h[i] for i in core_mouse_idx]
core_human_idx = [hcol[h] for h in core]
_apos          = {g: j for j, g in enumerate(a_genes)}
core_aditi_idx = [_apos[h] for h in core]

assert [gnames[j] for j in core_human_idx] == core,  "human columns != core order"
assert [a_genes[j] for j in core_aditi_idx] == core, "Aditi columns != core order"
assert len(set(core)) == len(core), "duplicate gene in core panel"

# The panel depends on LFC_COL, so changing it changes the axes too.
# Don't compare results across estimators.
CORE_LFC_COL = str(bridge["lfc_col"])
print(f"\ncore panel built from {CORE_LFC_COL}")
print(f"core intersecting panel: {len(core)} GPCRs")
print(f"  vs {V_mouse.shape[0]} mouse-expressed / {len(hcol)} human-expressed / "
      f"{len(aditi_complete)} Aditi-complete")
print(f"  dropped from the {int(usable.sum())}-gene main pipeline: "
      f"{int(usable.sum()) - len(core)}")
print("  e.g.", ", ".join(core[:12]))


# %% ==========================================================================
# CELL C - PCA on Allen human using only the core panel, plus sanity checks
# =============================================================================
require("identity_axes", "ttype", "subclass")

X_core = X_corr[:, core_human_idx]
labs_c, coords_c, V_core, ns_c = identity_axes(X_core, ttype, k=3)
sub_of_c = np.array([subclass[ttype == t][0] for t in labs_c])

# flip each axis so a reference subclass is on the positive side
# If that subclass sits too close to 0, the direction isn't reliable
PIN_MARGIN = 2.0
PIN_UNSTABLE = set()
_rng_pin = np.random.default_rng(7)
for k, ref in ((0, "VIP"), (1, "SST"), (2, "PVALB")):
    assert (sub_of_c == ref).any(), f"reference subclass {ref} absent"
    _v = coords_c[sub_of_c == ref, k]
    _boot = np.array([_rng_pin.choice(_v, len(_v), replace=True).mean()
                      for _ in range(2000)])
    _stat, _se = float(_v.mean()), float(_boot.std())
    _t = abs(_stat) / max(_se, 1e-12)
    print(f"  pin axis {k + 1} on {ref}: mean {_stat:+.3f}  bootstrap SE {_se:.3f}"
          f"  |t| {_t:.2f}")
    if _t < PIN_MARGIN:
        PIN_UNSTABLE.add(k + 1)
        print(f"    WARNING: axis {k + 1} direction not reliable (|t| {_t:.2f} < "
              f"{PIN_MARGIN}); don't report which way it points.")
    if _stat < 0:
        coords_c[:, k] *= -1
        V_core[:, k] *= -1
if PIN_UNSTABLE:
    print(f"  unstable axis signs: {sorted(PIN_UNSTABLE)}")

# known receptor pairs should load with the same (or opposite) sign
_core_pos = {g: i for i, g in enumerate(core)}
for _k, _grp, _rel in ((0, ("NPY1R", "NPY5R", "CNR1"), "same"),
                       (1, ("SSTR1", "SSTR2"), "opposite")):
    _have = [g_ for g_ in _grp if g_ in _core_pos]
    if len(_have) < 2:
        print(f"  marker check axis {_k + 1}: only {_have} in core; can't check")
        continue
    _sg = {g_: int(np.sign(V_core[_core_pos[g_], _k])) for g_ in _have}
    _ok = (len(set(_sg.values())) == 1) if _rel == "same" else (len(set(_sg.values())) > 1)
    print(f"  marker check axis {_k + 1} ({_rel}-sign expected): {_sg}"
          + ("" if _ok else "  <-- VIOLATED"))

print(f"{len(labs_c)} clusters on {len(core)} core GPCRs\n")


# loadings for a few known genes
def _load(sym, k):
    return V_core[_core_pos[sym], k] if sym in _core_pos else np.nan


print("spot-checks (NaN = not in core panel):")
print(f"  axis 1  NPY1R {_load('NPY1R', 0):+.3f}  NPY5R {_load('NPY5R', 0):+.3f}  "
      f"CNR1 {_load('CNR1', 0):+.3f}   <- expect same sign")
print(f"  axis 2  SSTR1 {_load('SSTR1', 1):+.3f}  SSTR2 {_load('SSTR2', 1):+.3f}"
      f"                <- expect opposite sign")

# How well each axis separates subclasses (eta^2). VIP has many more clusters
# than the others, also show it with equal clusters per subclass
rng = np.random.default_rng(0)
subs = [s for s in allen.HUMAN_INH_SUBCLASSES if (sub_of_c == s).any()]
n_min = min((sub_of_c == s).sum() for s in subs)


def _eta2(v, lab):
    gm = v.mean()
    ssb = sum(((v[lab == s].mean() - gm) ** 2) * (lab == s).sum() for s in set(lab))
    return ssb / ((v - gm) ** 2).sum()


def _matched_draw():
    return np.concatenate([rng.choice(np.where(sub_of_c == s)[0], n_min, replace=False)
                           for s in subs])


for k in range(3):
    v = coords_c[:, k]
    matched = []
    for _ in range(200):
        idx = _matched_draw()
        matched.append(_eta2(v[idx], sub_of_c[idx]))
    print(f"axis {k + 1}: eta^2 = {_eta2(v, sub_of_c):.2f}   "
          f"count-matched (n={n_min}/subclass) = {np.mean(matched):.2f} "
          f"[{np.percentile(matched, 2.5):.2f}, {np.percentile(matched, 97.5):.2f}]")


# loo test
def _loo_acc(co, lab):
    hit = 0
    for i in range(len(lab)):
        m = np.ones(len(lab), bool)
        m[i] = False
        cents = {s: co[m & (lab == s)].mean(0) for s in set(lab[m])}
        pred = min(cents, key=lambda s: np.linalg.norm(co[i] - cents[s]))
        hit += (pred == lab[i])
    return hit / len(lab)


acc  = _loo_acc(coords_c, sub_of_c)
null = np.array([_loo_acc(coords_c, rng.permutation(sub_of_c)) for _ in range(500)])
print(f"\nLOO nearest-centroid subclass accuracy = {acc:.3f}   "
      f"null {null.mean():.3f} [{np.percentile(null, 97.5):.3f}]   "
      f"p = {(null >= acc).mean() + 1 / len(null):.4f}")

# Is the human core plane the same as the mouse plane on these genes?

V_mouse_core = V_mouse[core_mouse_idx]
ang = _principal_angles(V_core[:, :2], V_mouse_core[:, :2])
print(f"\nprincipal angles, human core-fit vs mouse-fit (core genes): "
      f"{ang[0]:.1f} deg / {ang[1]:.1f} deg")
_rp = np.random.default_rng(1)
_nullang = np.array([_principal_angles(_rp.normal(size=(len(core), 2)),
                                       _rp.normal(size=(len(core), 2)))
                     for _ in range(500)])
print(f"  random 2-planes in {len(core)}D: "
      f"{np.median(_nullang[:, 0]):.1f} / {np.median(_nullang[:, 1]):.1f} deg "
      f"(5th pct of the first angle: {np.percentile(_nullang[:, 0], 5):.1f})")

for k in range(2):
    r = np.corrcoef(V_core[:, k], V_mouse_core[:, k])[0, 1]
    print(f"  axis {k + 1} loading r (human core vs mouse core) = {r:+.3f}")


# %% ==========================================================================
# CELL D - project the FMR1-KD fold changes onto the core axes
# (fold changes are a direction, so we use cosines)
# =============================================================================
D = L[:, core_aditi_idx]
assert not np.isnan(D).any(), "core panel should have no missing LFCs by construction"
assert D.shape[1] == V_core.shape[0] == len(core)

Dn = D / np.linalg.norm(D, axis=1, keepdims=True)

# If an axis's loadings don't sum to ~0, a shift in ALL fold changes would
# show up on it
_colsum = V_core.sum(0) / np.sqrt(len(core))
print(f"loading column sums / sqrt(n): {np.round(_colsum, 3)}")
if np.abs(_colsum).max() > 0.3:
    print("  LARGE: a global LFC shift projects onto this axis.")

cos_axis = Dn @ V_core                                     # (cell type, axis)

# Cosine toward each subclass. The center is the plain average of subclasses
# (not of nuclei, which would lean toward VIP). Same as notebook 05.
_sub_prof = {s: X_core[subclass == s].mean(0)
             for s in allen.HUMAN_INH_SUBCLASSES if (subclass == s).any()}
_ref_unw = np.mean(np.stack(list(_sub_prof.values())), axis=0)
cent = {s: prof_s - _ref_unw for s, prof_s in _sub_prof.items()}
cos_sub = {s: Dn @ (c / np.linalg.norm(c)) for s, c in cent.items()}

# p-values: shuffle gene labels
N_PERM = 10_000
rng = np.random.default_rng(0)
perm = np.stack([rng.permutation(D.shape[1]) for _ in range(N_PERM)])

p_axis = np.zeros_like(cos_axis)
for c in range(D.shape[0]):
    null_c = Dn[c][perm] @ V_core                          # (N_PERM, axis)
    for k in range(cos_axis.shape[1]):
        p_axis[c, k] = (np.abs(null_c[:, k]) >= abs(cos_axis[c, k])).mean() + 1 / N_PERM

# Loo
Dp = Lp[:, :, core_aditi_idx]                              # (patient, cell type, gene)
n_pat = Dp.shape[0]
_nan_pp = np.isnan(Dp).any(axis=2)                         # (patient, cell type)
if _nan_pp.any():
    print("per-patient LFCs missing on core genes (LOPO unavailable) for:")
    for _c, _ct in enumerate(a_cts_scope):
        if _nan_pp[:, _c].any():
            print(f"  {_ct}: patients {np.where(_nan_pp[:, _c])[0] + 1}")
_lopo_ok = ~_nan_pp.any(axis=0)                            # cell types with all patients

lopo = np.full((n_pat, D.shape[0], cos_axis.shape[1]), np.nan)
for _drop in range(n_pat):
    _keep = [i for i in range(n_pat) if i != _drop]
    _Dl = Dp[_keep][:, _lopo_ok].mean(axis=0)
    _n = np.linalg.norm(_Dl, axis=1, keepdims=True)
    _Dl = np.divide(_Dl, _n, out=np.zeros_like(_Dl), where=_n > 0)
    lopo[_drop, _lopo_ok] = _Dl @ V_core

# A flip means one drop gives a negative cosine and another a positive one
lopo_range = lopo.max(axis=0) - lopo.min(axis=0)
lopo_flips = (lopo.min(axis=0) < 0) & (lopo.max(axis=0) > 0)

n_tests = cos_axis.size
print("cosine of the FMR1-KD direction with each core identity axis")
print(f"(Bonferroni over {n_tests} axis tests: alpha = {0.05 / n_tests:.4f})\n")
res = pd.DataFrame([
    dict(celltype=ct, axis=f"PC{k + 1}", null_type="gene-perm",
         cos=cos_axis[c, k], p=p_axis[c, k],
         lopo_range=lopo_range[c, k],
         lopo_sign_flips=bool(lopo_flips[c, k]),
         bonferroni=p_axis[c, k] < 0.05 / n_tests)
    for c, ct in enumerate(a_cts_scope) for k in range(cos_axis.shape[1])
])
print(res.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

print("\ncosine toward each subclass centroid:")
print(pd.DataFrame(cos_sub, index=a_cts_scope)
        .to_string(float_format=lambda v: f"{v:+.4f}"))


# %% ==========================================================================
# CELL E - figure: Allen clusters on the core axes, with FMR1-KD arrows
# =============================================================================
require("ADITI_TO_ALLEN", "LOW_CONF", "allen_anchor", "HUMAN_COLOR")

DRAW_CTS = [c for c in a_cts_scope if c not in LOW_CONF]
if set(a_cts_scope) & LOW_CONF:
    print(f"NOT DRAWN (no validated Allen anchor): "
          f"{sorted(set(a_cts_scope) & LOW_CONF)}")

anchor = {ct: allen_anchor(ct, coords_c, sub_of_c) for ct in DRAW_CTS}
SPAN = np.abs(coords_c[:, :3]).max()

# Dashed circle: how long an arrow a random direction would give (95th pct)
_rngn = np.random.default_rng(0)
_rand = _rngn.normal(size=(20_000, len(core)))
_rand /= np.linalg.norm(_rand, axis=1, keepdims=True)
null_frac = float(np.quantile(np.linalg.norm(_rand @ V_core[:, :2], axis=1), 0.95))
print(f"null 95th pct for a random direction in {len(core)}D: {null_frac:.3f} "
      f"(RMS would be {np.sqrt(2 / len(core)):.3f})")


def _pc_label(n):
    return f"core GPCR PC{n}" + (" [sign unstable]" if n in PIN_UNSTABLE else "")


fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4))
for ax, (i, j) in zip(axes, [(0, 1), (1, 2)]):
    for s in allen.HUMAN_INH_SUBCLASSES:
        m = sub_of_c == s
        if not m.any():
            continue
        ax.scatter(coords_c[m, i], coords_c[m, j], s=np.sqrt(ns_c[m]) * 5,
                   color=HUMAN_COLOR[s], alpha=0.85,
                   edgecolor="white", linewidth=0.4, label=s)
    for c, ct in enumerate(a_cts_scope):
        if ct not in DRAW_CTS:
            continue
        o = anchor[ct][[i, j]]
        v = cos_axis[c, [i, j]]
        frac = np.linalg.norm(v)                    # how much of the arrow is in this plane
        tip = o + v * SPAN
        ax.add_patch(plt.Circle(o, null_frac * SPAN, fill=False, ls="--",
                                lw=0.7, color="#999999", zorder=1))
        ax.annotate("", xy=tip, xytext=o,
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333333"))
        ax.annotate(f"{ct} ({frac:.2f})", xy=tip, fontsize=6.5, color="#333333")
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.axvline(0, color="k", lw=0.5, alpha=0.3)
    ax.set_xlabel(_pc_label(i + 1))
    ax.set_ylabel(_pc_label(j + 1))
    ax.set_aspect("equal")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

axes[0].legend(frameon=False, fontsize=7, title="Allen subclass", title_fontsize=7)
axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color="#999999",
                               markersize=np.sqrt(np.sqrt(n) * 5), label=f"{n} nuclei")
                        for n in (50, 200, 800)],
               frameon=False, fontsize=6.5, loc="lower right",
               title="cluster size", title_fontsize=6.5, labelspacing=1.1)

_title = [
    f"Allen human inhibitory clusters on the {len(core)}-gene core GPCR panel, "
    f"with FMR1-KD directions",
    f"dashed circle = random-direction null, 95th pct ({null_frac:.3f}); "
    f"not comparable to Cell G's circle",
]
if null_frac > 0.35:
    _title.append(f"UNDERPOWERED at n={len(core)} genes: an arrow inside the "
                  f"circle does NOT mean no effect")
if PIN_UNSTABLE:
    _title.append(f"[UNSTABLE SIGN: "
                  f"{', '.join(f'PC{n}' for n in sorted(PIN_UNSTABLE))} "
                  f"may flip on a rerun]")
fig.suptitle("\n".join(_title), fontsize=8.5)
fig.tight_layout()
savefig(fig, "core_panel_with_fmr1_arrows")


# %% ==========================================================================
# CELL F - compare the core-panel axes to the 1789-gene axes
# =============================================================================
require("V_full", "names_h_upper", "names_h", "keep", "elig_gpcr",
        "X_h", "ttype_h", "labs_full", "coords_full")

_nh = np.asarray(names_h_upper, dtype=str)
_nh_set = set(_nh)

# Are adhesion GPCRs in the 1789-gene panel under either name?
print(f"names_h_upper: {len(_nh)} genes")
print("  old symbol / modern symbol present?")
for _old, _new in [("BAI1", "ADGRB1"), ("LPHN2", "ADGRL2"),
                   ("GPR56", "ADGRG1"), ("CD97", "ADGRE5")]:
    print(f"    {_old:7s} {_old in _nh_set!s:5s}   {_new:8s} {_new in _nh_set!s:5s}")
print("  -> all False means X_h needs rebuilding with the renamed genes.")

# Are the genes missing from elig_gpcr exactly the renamed ones?
_alias_vals = set(ALIASES.values())
_raw136 = [m2h[i] for i in keep]
_n_none = sum(h is None for h in _raw136)
assert _n_none == 0, (f"{_n_none} of the {len(_raw136)} kept genes map to None; "
                      f"`keep` is not the mask it is assumed to be")
_in136 = [h.upper() for h in _raw136]
assert len(set(_in136)) == len(_in136), "duplicate symbols in the 136 panel"
_aliased_in136 = sorted(h for h in _in136 if h in _alias_vals)

_elig_names = sorted({s.upper() for s in
                      np.asarray(names_h)[elig_gpcr[:, 1]].astype(str)})
_hit = len(set(_elig_names) & set(_in136)) / len(_elig_names)
assert _hit > 0.8, (f"only {_hit:.0%} of names_h[elig_gpcr[:,1]] land in the 136 "
                    f"panel; column 1 may not be the human index")
_dropped = sorted(set(_in136) - set(_elig_names))

print(f"\nmain panel: {len(_in136)}   elig_gpcr: {len(_elig_names)}   "
      f"dropped: {len(_dropped)}")
print(f"  dropped genes: {', '.join(_dropped)}")
print(f"  renamed genes in the panel: {len(_aliased_in136)}")
if set(_dropped) == set(_aliased_in136):
    print("  SET MATCH: the dropped genes are exactly the renamed ones "
          "(one gene family missing, not a random subset).")
else:
    print("  NOT a set match. Renamed only:",
          sorted(set(_aliased_in136) - set(_dropped)))
    print("  Dropped for other reasons:", sorted(set(_dropped) - set(_aliased_in136)))

# Angle between the two planes, on the genes they share
_pos = {g: i for i, g in enumerate(_nh)}
_rev = {v: k for k, v in ALIASES.items()}             


def _row_for(g):
    for cand in (g, _rev.get(g)):
        if cand is not None and cand in _pos:
            return _pos[cand]
    return None


rows_full, core_shared = [], []
for g in core:
    r = _row_for(g)
    if r is not None:
        rows_full.append(r)
        core_shared.append(g)
lost = [g for g in core if _row_for(g) is None]

assert len(set(rows_full)) == len(rows_full), "two core genes hit the same row"
core_idx_shared = [core.index(g) for g in core_shared]

print(f"\n{len(core_shared)}/{len(core)} core genes found in the {len(_nh)}-gene space")
if lost:
    _which = "ALL" if all(g in _alias_vals for g in lost) else "some"
    print(f"  {len(lost)} absent; {_which} are renamed adhesion GPCRs:")
    print("   ", ", ".join(lost))
if len(core_shared) < 10:
    print("  WARNING: too few shared genes for the angles to mean much.")

ang_full = _principal_angles(V_full[rows_full, :2], V_core[core_idx_shared, :2])
print(f"principal angles, full-transcriptome vs core-GPCR plane: "
      f"{ang_full[0]:.1f} deg / {ang_full[1]:.1f} deg")
print("  0 deg = same plane, 90 deg = completely different planes")

print("\nin-plane coherence of the FMR1-KD direction:")
for c, ct in enumerate(a_cts_scope):
    core_frac = np.linalg.norm(cos_axis[c, :2])
    print(f"  {ct:14s} core-GPCR plane {core_frac:.3f}   "
          f"null95 {null_frac:.3f} [random-direction]   "
          f"min p over PC1-2 {min(p_axis[c, :2]):.4f} [gene-perm, a DIFFERENT null]")

# Check the cluster means and single nuclei use the same center (Cell G needs this)
_chk = np.stack([X_h[ttype_h == t_].mean(0) for t_ in labs_full]) - X_h.mean(0)
assert np.allclose(_chk @ np.asarray(V_full)[:, :2],
                   np.asarray(coords_full)[:, :2], atol=1e-8), \
    "identity_axes does not centre on X_h.mean(0)"

# Is PC1/PC2 mostly just "how many genes a cell detects"?
if globals().get("s_c_h") is not None:
    coords_full_cells = (X_h - X_h.mean(0)) @ np.asarray(V_full)[:, :2]
    assert len(s_c_h) == coords_full_cells.shape[0]
    for k in range(2):
        r = np.corrcoef(coords_full_cells[:, k], s_c_h)[0, 1]
        flag = "  <-- PC IS LARGELY BREADTH" if abs(r) > 0.5 else ""
        print(f"\nfull-transcriptome PC{k + 1} vs breadth latent: r = {r:+.3f}{flag}")
else:
    print("\ns_c_h unavailable: breadth check SKIPPED. Run the preflight first.")


# %% ==========================================================================
# CELL G - figure: FMR1-KD arrows on the 1789-gene human identity axes
# (each cell type uses all the genes it measured)
# =============================================================================
require("tables", "X_h", "V_full", "coords_full", "names_h_upper", "sub_of_full",
        "ns_full", "subclass_h", "ttype_h", "identity_axes",
        "ADITI_TO_ALLEN", "LOW_CONF", "allen_anchor", "HUMAN_COLOR")

FC_COL_FULL = LFC_COL               # same column as Cell A2
N_PERM_FULL = 2_000
INH_TYPES   = ["Inh VIP", "Inh SST PV", "Inh CGE"]

_nh = np.asarray(names_h_upper, dtype=str)
assert len(set(_nh)) == len(_nh), "duplicate symbols in names_h_upper"
assert X_h.shape[1] == V_full.shape[0] == len(_nh), "X_h / V_full / names width mismatch"
assert V_full.shape[1] >= 2, "V_full needs >= 2 columns"

# Local copies, so we don't change notebook 3's variables
V2 = np.asarray(V_full)[:, :2]
coords2 = np.asarray(coords_full)[:, :2]


def direction_and_null(df, basis, fc_col=FC_COL_FULL, n_perm=N_PERM_FULL,
                       seed=0, need_null=True):
    """Where one cell type's FMR1-KD fold changes point in a 2-axis plane.

    Uses only the genes this cell type measured. Returns:
      cs      cosine with each axis (report this)
      beta_u  arrow direction (plot this)
      coh     how much of the fold-change vector lies in the plane (0-1)
      p       p-value vs random planes
    """
    dd = df.set_index(df["gene"].astype(str).str.upper())
    assert dd.index.is_unique, "duplicate gene symbols in DE table"

    s = dd[fc_col].reindex(_nh)
    keep_g = s.notna().to_numpy()
    fc = s.to_numpy(dtype=float)[keep_g]
    v = basis[keep_g]
    assert v.shape[0] == fc.shape[0]
    nrm = np.linalg.norm(fc)

    cs = (fc @ v) / (nrm * np.linalg.norm(v, axis=0) + 1e-12)
    beta = np.linalg.lstsq(v, fc, rcond=None)[0]
    beta_u = beta / (np.linalg.norm(beta) + 1e-12)
    Q = np.linalg.qr(v)[0]
    coh = float(np.linalg.norm(Q.T @ fc) / nrm)

    if not need_null:
        return dict(cs=cs, beta_u=beta_u, coh=coh, p=np.nan,
                    n=int(keep_g.sum()), null_q95=np.nan)

    # Null: same fold changes, random planes
    rng_ = np.random.default_rng(seed)
    m = v.shape[0]
    fcz = fc / nrm
    null_coh = np.empty(n_perm)
    for b in range(n_perm):
        Qr = np.linalg.qr(rng_.normal(size=(m, 2)))[0]
        null_coh[b] = np.linalg.norm(Qr.T @ fcz)
    p = float((null_coh >= coh).mean() + 1 / n_perm)
    return dict(cs=cs, beta_u=beta_u, coh=coh, p=p, n=int(keep_g.sum()),
                null_q95=float(np.quantile(null_coh, 0.95)))


# Skip cell types without a validated anchor
INH_TYPES = [c for c in INH_TYPES if c not in LOW_CONF]
if not INH_TYPES:
    raise RuntimeError("no cell type has a validated anchor; nothing to draw")
anchor_full = {ct: allen_anchor(ct, coords2, sub_of_full) for ct in INH_TYPES}

res_full = {ct: direction_and_null(tables[ct], V2) for ct in INH_TYPES}

# Control: is the identity plane special, or would any plane built from the
# top 10 PCs score as high? (High-variance genes could explain both.)
SUBSPACE_K = 10
N_ROT = 2_000

_labs_many, _, V_many, _ns_many = identity_axes(X_h, ttype_h, k=SUBSPACE_K)
_n_clu = len(_labs_many)
print(f"\nspecificity control: {_n_clu} clusters; using span(PC1..PC{SUBSPACE_K})")
assert V_many.shape[1] >= SUBSPACE_K, \
    f"identity_axes returned {V_many.shape[1]} PCs, need {SUBSPACE_K}"

# Check this new fit gives the same plane as V_full
_ang2 = _principal_angles(V_many[:, :2], V2)
_agree = bool(np.max(_ang2) < 1.0)
print(f"fresh fit vs V_full, principal angles: {_ang2[0]:.2f} / {_ang2[1]:.2f} deg "
      f"-> same plane: {_agree}")
if not _agree:
    print("  -> different planes: the control below is NOT comparable to the "
          "main results.")


def rotation_test(df, n_rot=N_ROT, seed=3):
    """Identity plane vs random planes inside the top-K PCs."""
    dd = df.set_index(df["gene"].astype(str).str.upper())
    s = dd[FC_COL_FULL].reindex(_nh)
    keep_g = s.notna().to_numpy()
    fc = s.to_numpy(dtype=float)[keep_g]
    fcz = fc / np.linalg.norm(fc)
    Qs = np.linalg.qr(V_many[keep_g])[0]                   # all top-K PCs
    Qi = np.linalg.qr(V_many[keep_g][:, :2])[0]            # identity plane
    coh_i = float(np.linalg.norm(Qi.T @ fcz))
    g = np.random.default_rng(seed)
    null = np.empty(n_rot)
    for b in range(n_rot):
        R2 = np.linalg.qr(g.normal(size=(SUBSPACE_K, 2)))[0]
        null[b] = np.linalg.norm((Qs @ R2).T @ fcz)
    return coh_i, float((null >= coh_i).mean() + 1 / n_rot), float(np.median(null))


# Also show coherence with PC3-4, PC5-6, ... for comparison
_max_pc = min(SUBSPACE_K, _n_clu // 2)
PAIRS = [(2 * j, 2 * j + 1) for j in range(_max_pc // 2)]

_rows = []
for ct in INH_TYPES:
    _ci, _p, _med = rotation_test(tables[ct])
    _row = {"celltype": ct, "identity_coh": _ci, "median_rotation": _med,
            "p_rotation": _p, "null_type": "variance-matched rotation"}
    for (a_, b_) in PAIRS[1:]:
        _row[f"PC{a_ + 1}-{b_ + 1}"] = direction_and_null(
            tables[ct], V_many[:, [a_, b_]], need_null=False)["coh"]
    _rows.append(_row)
print(pd.DataFrame(_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"  p_rotation: share of {N_ROT} random planes in PC1..PC{SUBSPACE_K} that "
      f"beat the identity plane. Bonferroni alpha = "
      f"{0.05 / max(len(INH_TYPES), 1):.4f}")
print("  Caveat: a cleaner control would match genes by expression level.")

print(f"\nFMR1-KD direction in the {len(_nh)}-gene human identity plane "
      f"({FC_COL_FULL}, {N_PERM_FULL} random planes)\n")
print(pd.DataFrame(
    [{"celltype": ct, "n_genes": r["n"], "null_type": "random-plane",
      "cos_PC1": r["cs"][0], "cos_PC2": r["cs"][1],
      "coherence": r["coh"], "null_q95": r["null_q95"], "p_random_plane": r["p"],
      "anchored_at": "+".join(ADITI_TO_ALLEN[ct])}
     for ct, r in res_full.items()]
).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

# --- figure ---
SPAN_F = np.abs(coords2).max()
arrow_colors = {"Inh VIP": "black", "Inh SST PV": "dimgray", "Inh CGE": "firebrick"}

fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))

# Left: a random sample of individual nuclei
_rng_plot = np.random.default_rng(0)
sel = _rng_plot.choice(X_h.shape[0], size=min(3000, X_h.shape[0]), replace=False)
cell_coords = (X_h[sel] - X_h.mean(0)) @ V2
sub_sel = subclass_h[sel]
shuf = _rng_plot.permutation(len(sel))
axes[0].scatter(cell_coords[shuf, 0], cell_coords[shuf, 1], s=6,
                c=np.array([HUMAN_COLOR[s] for s in sub_sel])[shuf],
                alpha=0.35, linewidth=0)
counts = pd.Series(sub_sel).value_counts()
axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=HUMAN_COLOR[s],
                               label=f"{s} (n={counts.get(s, 0)})")
                        for s in allen.HUMAN_INH_SUBCLASSES if counts.get(s, 0)],
               frameon=False, fontsize=7)
axes[0].set_title(f"Individual nuclei (n={len(sel)}, unstratified)", fontsize=9)

# Right: cluster means plus FMR1-KD arrows
for s in allen.HUMAN_INH_SUBCLASSES:
    m = sub_of_full == s
    if not m.any():
        continue
    axes[1].scatter(coords_full[m, 0], coords_full[m, 1],
                    s=np.sqrt(ns_full[m]) * 5, color=HUMAN_COLOR[s],
                    alpha=0.85, edgecolor="white", linewidth=0.4, label=s)

for ct in INH_TYPES:
    r = res_full[ct]
    o = anchor_full[ct]
    step = r["beta_u"] * r["coh"] * SPAN_F          # longer arrow = more coherent
    axes[1].add_patch(plt.Circle(o, r["null_q95"] * SPAN_F, fill=False, ls="--",
                                 lw=0.7, color="#999999", zorder=1))
    axes[1].annotate("", xy=o + step, xytext=o,
                     arrowprops=dict(arrowstyle="-|>", lw=2, color=arrow_colors[ct]))
    axes[1].text(*(o + step * 1.08),
                 f"{ct}\nn={r['n']}, coh={r['coh']:.3f}, p={r['p']:.3f}",
                 color=arrow_colors[ct], fontsize=6.5, fontweight="bold")

axes[1].set_title("Cluster means + FMR1-KD direction\n"
                  "anchored at cell type's centroid; direction = least-squares "
                  "PC coords; length = coherence; dashed = null 95th pct", fontsize=9)
leg1 = axes[1].legend(frameon=False, fontsize=7, loc="upper left")
axes[1].add_artist(leg1)
axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color="#999999",
                               markersize=np.sqrt(np.sqrt(n) * 5), label=f"{n} nuclei")
                        for n in (50, 200, 800)],
               frameon=False, fontsize=6.5, loc="lower right",
               title="cluster size", title_fontsize=6.5, labelspacing=1.1)

for ax in axes:
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.axvline(0, color="k", lw=0.5, alpha=0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("human identity PC1 (full transcriptome, human-fit)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("human identity PC2 (full transcriptome, human-fit)")

fig.suptitle(f"Human interneurons on human-fit full-transcriptome identity axes "
             f"({len(_nh)} genes, no cross-species transfer)\n"
             f"PC signs are arbitrary; adhesion GPCRs absent from this panel",
             fontsize=10.5)
fig.tight_layout()
# "_v2" so the original figure isn't overwritten
savefig(fig, "human_cells_full_axes_with_fmr1_direction_v2")