# =============================================================================
# s3 -- does FMR1 knockdown move expression along the human identity axes?
#
# Exploratory track. Run s2 first: it decides which cell types have a validated
# Allen anchor, and an arrow drawn from an unvalidated anchor is not readable.
#
# The number that matters is p_rotation. Everything else is description.
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FC_COL      = "PB_log2FoldChange"
SUBSPACE_K  = 10          # span(PC1..PC10) for the specificity null
N_ROT       = 2_000

# Anchors are MEASURED in s2, not assumed. Inh CGE is excluded: LAMP5 and PAX6
# were both at chance and its apparent VIP match came from a centring artefact.
# None, not a plausible default -- an arrow must not be drawable by accident.
ANCHOR = {"Inh VIP": ["VIP"], "Inh SST PV": ["SST", "PVALB"], "Inh CGE": None}
TYPES = [ct for ct, a in ANCHOR.items() if a is not None]
print(f"drawing: {TYPES}\nexcluded (no validated anchor): "
      f"{[c for c, a in ANCHOR.items() if a is None]}")

HG = np.asarray(names_h_upper, dtype=str)
assert X_h.shape[1] == len(HG)

# --- basis: one fit, used for both the identity plane and the controls -------
# identity_axes takes the CELL matrix, so its centre is X_h.mean(0).
labs, coords, Vm, ns = identity_axes(X_h, ttype_h, k=SUBSPACE_K)
assert Vm.shape[1] >= SUBSPACE_K
sub_of = np.array([subclass_h[ttype_h == t][0] for t in labs])
for k, r in ((0, "VIP"), (1, "SST")):
    if coords[sub_of == r, k].mean() < 0:
        coords[:, k] *= -1; Vm[:, k] *= -1
V2 = Vm[:, :2]


def project(ct, seed=3):
    """Direction, coherence, and a variance-matched specificity p."""
    d = tables[ct].set_index(tables[ct]["gene"].astype(str).str.upper())
    assert d.index.is_unique, f"{ct}: duplicate gene symbols"
    s = d[FC_COL].reindex(HG)                     # aligned by label
    keep = s.notna().to_numpy()
    fc = s.to_numpy(float)[keep]
    fcz = fc / np.linalg.norm(fc)

    # Restricting an orthonormal basis to a gene subset leaves the columns with
    # unequal norms and no longer orthogonal, so `fc @ v` is not a pair of
    # cosines. Least squares for the plotted direction, QR for the coherence.
    v = V2[keep]
    beta = np.linalg.lstsq(v, fc, rcond=None)[0]
    Qi = np.linalg.qr(v)[0]
    coh = float(np.linalg.norm(Qi.T @ fcz))

    # NULL: random 2-planes inside span(PC1..PC_K), which shares the
    # high-variance structure that is the confound. Not gene-label permutation
    # -- that destroys the covariance the fold-change actually has.
    Qs = np.linalg.qr(Vm[keep])[0]
    g = np.random.default_rng(seed)
    nul = np.array([np.linalg.norm((Qs @ np.linalg.qr(g.normal(size=(SUBSPACE_K, 2)))[0]).T
                                   @ fcz) for _ in range(N_ROT)])
    return dict(n=int(keep.sum()), coh=coh,
                p_rotation=float((nul >= coh).mean() + 1 / N_ROT),
                median_null=float(np.median(nul)),
                dir=beta / (np.linalg.norm(beta) + 1e-12))


res = {ct: project(ct) for ct in TYPES}
print(f"\nFMR1-KD direction vs the identity plane ({FC_COL}, {N_ROT} random "
      f"planes in span(PC1..PC{SUBSPACE_K}))")
print(pd.DataFrame([{k: v for k, v in dict(celltype=ct, **r).items() if k != "dir"}
                    for ct, r in res.items()]
                   ).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"Bonferroni over {len(TYPES)} types: alpha = {0.05/len(TYPES):.4f}")
print("If p_rotation is not small, the coherence is variance structure, not "
      "identity: PC1-2 loadings sit on high-expression genes and |log2FC| is "
      "expression-dependent too.")

# --- figure -------------------------------------------------------------------
c2 = coords[:, :2]
SPAN = np.abs(c2).max()
colour = {"Inh VIP": "black", "Inh SST PV": "firebrick"}

fig, ax = plt.subplots(figsize=(7.4, 6.2))
for s in allen.HUMAN_INH_SUBCLASSES:
    m = sub_of == s
    if m.any():
        ax.scatter(c2[m, 0], c2[m, 1], s=np.sqrt(ns[m]) * 5, color=HUMAN_COLOR[s],
                   alpha=.8, edgecolor="white", linewidth=.4, label=s)
for ct in TYPES:
    r = res[ct]
    o = np.stack([c2[sub_of == s].mean(0) for s in ANCHOR[ct]]).mean(0)
    # Anchored at the cell type's own position: an arrow from the origin reads
    # as "moves toward X" when the movement starts somewhere else. Length is
    # coherence; the dashed circle is the null's median.
    ax.add_patch(plt.Circle(o, r["median_null"] * SPAN, fill=False, ls="--",
                            lw=.7, color="#999999", zorder=1))
    tip = o + r["dir"] * r["coh"] * SPAN
    ax.annotate("", xy=tip, xytext=o,
                arrowprops=dict(arrowstyle="-|>", lw=2, color=colour[ct]))
    ax.annotate(f"{ct}\nn={r['n']}, coh={r['coh']:.3f}, p={r['p_rotation']:.3f}",
                tip, fontsize=6.5, color=colour[ct], fontweight="bold")
ax.axhline(0, color="k", lw=.5, alpha=.3); ax.axvline(0, color="k", lw=.5, alpha=.3)
ax.set_aspect("equal")
ax.set_xlabel("human identity PC1  ->  VIP"); ax.set_ylabel("human identity PC2  ->  SST")
ax.set_title(f"FMR1-KD direction on human-fit identity axes ({len(HG)} genes)\n"
             "anchored at each type's centroid; length = coherence; "
             "dashed = median random plane", fontsize=9)
ax.legend(frameon=False, fontsize=7)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
savefig(fig, "fmr1_direction_on_identity_axes")
