# =============================================================================
# s2 -- do Aditi's cell-type labels correspond to Allen subclasses?
#
# NOT an FMR1 result: PB_baseMean pools shScr and shFMR1. This validates the
# anchor map that s3's arrows depend on. Pooling adds knockdown variance to what
# should be a pure identity profile, so it biases toward WEAKER correspondence:
# a match is conservative, a non-match is ambiguous between "wrong label" and
# "knockdown washed the signal out".
#
# One kernel: needs `tables` (notebook 2) and X_h / names_h_upper (notebook 3).
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INH  = ["Inh VIP", "Inh SST PV", "Inh CGE"]
SUBS = list(allen.HUMAN_INH_SUBCLASSES)
CTS  = list(tables)
COVERAGE, N_PERM = 0.90, 5_000

assert X_h.shape[0] == len(subclass_h) == len(ttype_h)
assert X_h.shape[1] == len(names_h_upper)

# --- gene set: Allen panel INTERSECT all three inhibitory Aditi types --------
# Defined by the inhibitory types only. Allen's data here is inhibitory, and
# letting the excitatory tables in would cap the panel at the smallest of them.
prof = {}
for ct in CTS:
    g = tables[ct]["gene"].astype(str).str.upper()
    assert g.is_unique, f"{ct}: duplicate gene symbols"
    prof[ct] = tables[ct].assign(g=g).set_index("g")["PB_baseMean"]

HG = np.asarray(names_h_upper, dtype=str)
common = sorted(set(HG) & set.intersection(*[set(prof[c].dropna().index) for c in INH]))
cols = [{g: i for i, g in enumerate(HG)}[g] for g in common]
assert [HG[c] for c in cols] == common, "gene order mismatch"
X_i = X_h[:, cols]
print(f"{len(common)} genes shared by the 3 inhibitory types and the Allen panel")

A = np.log2(np.stack([prof[ct].reindex(common).to_numpy(float) for ct in CTS]) + 1)
n_have = (~np.isnan(A)).sum(1)
print(pd.Series(n_have, index=CTS, name=f"genes / {len(common)}").to_string())

# Units check. baseMean is size-factor-normalised counts, X_i is log2(CPM+1).
ref_rows = [i for i in range(len(CTS)) if n_have[i] >= COVERAGE * len(common)]
assert len(ref_rows) >= 8, f"only {len(ref_rows)} well-covered types"
# nanmean, and compare only where both are finite -- a plain mean over rows
# with any NaN gene makes _xa NaN and silently reports pearson = nan, which
# then fails the curvature test by accident rather than by passing it.
_xa, _xb = np.nanmean(A[ref_rows], axis=0), X_i.mean(0)
_ok = np.isfinite(_xa) & np.isfinite(_xb)
_p = np.corrcoef(_xa[_ok], _xb[_ok])[0, 1]
_s = pd.Series(_xa[_ok]).corr(pd.Series(_xb[_ok]), method="spearman")
print(f"\nunits ({_ok.sum()} genes): pearson {_p:+.3f}  spearman {_s:+.3f}  "
      f"gap {_s-_p:+.3f}"
      f"  ({'curved -- correlations may be distorted' if _s-_p > 0.10 else 'no curvature'})")

# --- Allen PCA, verified by classification not by eta^2 ----------------------
labs, _, V, ns = identity_axes(X_i, ttype_h, k=2)
sub_of = np.array([subclass_h[ttype_h == t][0] for t in labs])

# One reference throughout: the UNWEIGHTED mean of subclass profiles. The
# nucleus-weighted grand mean is tilted toward VIP (25 clusters vs 4-10).
allen_sub = np.stack([X_i[subclass_h == s].mean(0) for s in SUBS])
REF = allen_sub.mean(0)
allen_off = allen_sub - REF
clu_off = np.stack([X_i[ttype_h == t].mean(0) for t in labs]) - REF

for k, r in ((0, "VIP"), (1, "SST")):            # pin on CENTRED coords
    assert (sub_of == r).any()
    if (clu_off @ V[:, k])[sub_of == r].mean() < 0:
        V[:, k] *= -1
coords = clu_off @ V


def loo(co, lab):
    out = []
    for i in range(len(lab)):
        m = np.ones(len(lab), bool); m[i] = False
        cent = {s: co[m & (lab == s)].mean(0) for s in set(lab[m])}
        out.append(min(cent, key=lambda s: np.linalg.norm(co[i] - cent[s])))
    return np.array(out)


rng = np.random.default_rng(0)
acc = float((loo(coords, sub_of) == sub_of).mean())
null = np.array([(lambda pl: (loo(coords, pl) == pl).mean())(rng.permutation(sub_of))
                 for _ in range(300)])
print(f"\nAllen LOO subclass accuracy {acc:.3f}   null {null.mean():.3f}   "
      f"p = {(null >= acc).mean() + 1/len(null):.4f}")
print(pd.crosstab(pd.Series(sub_of, name="true"),
                  pd.Series(loo(coords, sub_of), name="pred")).to_string())

# --- Aditi profiles vs Allen subclasses --------------------------------------
# Centred on the well-covered types, NOT the 3 inhibitory ones: centring three
# rows on their own mean makes the third a deterministic function of the other
# two, which manufactures an Inh CGE result.
A_off = A - np.nanmean(A[ref_rows], axis=0)


def z(x, axis=-1):
    x = x - x.mean(axis, keepdims=True)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


R = np.full((len(CTS), len(SUBS)), np.nan)
thr = np.full(len(CTS), np.nan)
for i in range(len(CTS)):
    m = ~np.isnan(A_off[i])
    if m.sum() < 150:                    # below this an r is too unstable
        continue
    vz, Bz = z(A_off[i][m]), z(allen_off[:, m], axis=1)
    R[i] = Bz @ vz
    g = np.random.default_rng(1000 + i)
    nd = np.abs(Bz @ vz[np.argsort(g.random((N_PERM, int(m.sum()))), axis=1)].T).max(0)
    thr[i] = np.quantile(nd, 1 - 0.05 / len(CTS))       # Bonferroni over rows

R = pd.DataFrame(R, index=CTS, columns=SUBS)
out = R.copy()
out["n"] = n_have
out["best"] = [R.loc[c].idxmax() if R.loc[c].notna().any() else "n/a" for c in CTS]
out["best_r"], out["thr"] = R.max(axis=1), thr
out["verdict_perm"] = ["n/a" if not R.loc[c].notna().any()
                       else ("MATCH" if out.loc[c, "best_r"] > out.loc[c, "thr"]
                             else "below")
                       for c in CTS]

# --- EMPIRICAL NULL from the negative controls -------------------------------
# The permutation null is too permissive: shuffling gene labels destroys the
# gene-gene covariance the profiles really have, so the effective number of
# independent genes is far below len(common) and the true null is wider. The
# symptom is visible in this table -- several excitatory types clear `thr`,
# and Allen's reference here is inhibitory-only, so every one of those is
# spurious by construction.
#
# The design already contains a properly calibrated null: the excitatory types
# ARE draws from "a cell type with no true counterpart", with the real
# covariance structure intact. Use their best_r as the reference.
exc_rows = [i for i, c in enumerate(CTS)
            if not c.startswith("Inh") and np.isfinite(out["best_r"].iloc[i])]
emp_thr = float(out["best_r"].iloc[exc_rows].max())
out["verdict_emp"] = ["n/a" if not R.loc[c].notna().any()
                      else ("MATCH" if out.loc[c, "best_r"] > emp_thr else "below")
                      for c in CTS]

print("\ncorrelation of centred profiles, Aditi cell type vs Allen subclass:")
print(out.round(3).to_string())
_n_bad = int((out["verdict_perm"].iloc[exc_rows] == "MATCH").sum())
print(f"\nverdict_perm: gene-label permutation null. MIS-CALIBRATED -- {_n_bad} of "
      f"{len(exc_rows)} excitatory negative controls clear it, and Allen's "
      f"reference here is inhibitory-only, so every one of those is spurious. "
      f"Do not use this column.")
print(f"verdict_emp:  vs the negative controls themselves (max excitatory "
      f"best_r = {emp_thr:.3f}, n={len(exc_rows)}). Calibrated, because those "
      f"rows are real draws from 'a cell type with no counterpart' with the "
      f"gene-gene covariance intact. Coarse: smallest achievable p is "
      f"~1/{len(exc_rows)+1}.")
print("\nallen_off is centred across the 5 subclasses, so rows sum to ~0 and "
      "every type has SOME positive best match -- read verdict_emp, not best_r.")

# --- plot: well-covered types only, no zero-filling ---------------------------
plot_rows = [i for i in range(len(CTS)) if n_have[i] >= COVERAGE * len(common)]
scale = (np.linalg.norm(clu_off, axis=1).mean()
         / np.linalg.norm(A_off[plot_rows], axis=1).mean())
ad = (A_off[plot_rows] @ V) * scale

fig, ax = plt.subplots(figsize=(7.4, 6.2))
for s in SUBS:
    m = sub_of == s
    if m.any():
        ax.scatter(coords[m, 0], coords[m, 1], s=np.sqrt(ns[m]) * 5,
                   color=HUMAN_COLOR[s], alpha=0.75, edgecolor="white",
                   linewidth=0.4, label=f"Allen {s}")
for j, i in enumerate(plot_rows):
    inh = CTS[i] in INH
    ax.scatter(*ad[j], marker="*" if inh else "x", s=260 if inh else 70,
               c="black", linewidth=1.6, zorder=5)
    ax.annotate(CTS[i], ad[j], fontsize=6.5 if inh else 5.5,
                fontweight="bold" if inh else "normal",
                xytext=(4, 4), textcoords="offset points")
ax.axhline(0, color="k", lw=.5, alpha=.3); ax.axvline(0, color="k", lw=.5, alpha=.3)
ax.set_aspect("equal")
ax.set_xlabel("Allen identity PC1  ->  VIP"); ax.set_ylabel("Allen identity PC2  ->  SST")
ax.set_title(f"Aditi labels vs Allen subclasses ({len(common)} genes)\n"
             "radius is a fitted scale and carries no information -- read the angle",
             fontsize=9)
ax.legend(frameon=False, fontsize=7)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
savefig(fig, "aditi_annotation_vs_allen_subclass")
