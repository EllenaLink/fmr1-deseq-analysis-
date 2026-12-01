# =============================================================================
# run this FIRST, before 04 or 05.
#
# two human expression matrices with near-identical names coexist in this
# kernel and are super confusing come back here as referance:
#
#   X_h     / subclass_h / ttype_h / names_h_upper   (notebook 3, 1789 genes)
#   X_corr  / subclass   / ttype   / gnames          (main pipeline, GPCR panel)
#

import numpy as np

# --- existence -----------------------------------------------------------------
_hard = ["X_h", "subclass_h", "ttype_h", "names_h_upper",
         "X_corr", "subclass", "ttype", "gnames",
         "V_mouse", "gnames_mouse", "m2h", "keep", "usable",
         "names_h", "elig_gpcr", "identity_axes",
         "tables", "genes_df", "allen", "setup_env", "HUMAN_COLOR", "savefig"]
_soft = ["names_m", "map_one_gene", "SUBC_COLOR", "s_c", "breadth_panel",
         "gene_latent", "V_full", "coords_full", "sub_of_full", "ns_full"]
_missing = [v for v in _hard if v not in globals()]
assert not _missing, f"not in this kernel: {_missing}"
_absent_soft = [v for v in _soft if v not in globals()]
if _absent_soft:
    print(f"soft-missing (reported, not blocking): {_absent_soft}")

# --- the two namespaces are internally consistent and NOT interchangeable ------
assert X_h.shape[0] == len(subclass_h) == len(ttype_h), "notebook-3 rows disagree"
assert X_h.shape[1] == len(names_h_upper), "X_h / names_h_upper width"
assert X_corr.shape[0] == len(subclass) == len(ttype), "main-pipeline rows disagree"
assert X_corr.shape[1] == len(gnames), "X_corr / gnames width"
print(f"notebook-3 space : {X_h.shape[0]} nuclei x {X_h.shape[1]} genes")
print(f"main-pipeline    : {X_corr.shape[0]} nuclei x {X_corr.shape[1]} genes")
if X_h.shape[0] != X_corr.shape[0]:
    print("  -> DIFFERENT nuclei counts. Never index one with the other's masks.")
else:
    same = bool((np.asarray(subclass_h) == np.asarray(subclass)).all())
    print(f"  -> same row count; subclass labels identical: {same}")
    assert same, ("same row count but different labels -- the two matrices are "
                  "not the same nuclei in the same order")
    print("     NECESSARY, NOT SUFFICIENT: equal label vectors are preserved by "
          "any permutation within a subclass block.")
    print("     ROW ORDER IS UNVERIFIED. Equal labels do not establish it.")

assert len(m2h) == len(gnames_mouse) == V_mouse.shape[0], "m2h not paired to V_mouse"
assert np.asarray(keep).dtype.kind in "iu", "keep is not an integer index array"
assert np.asarray(elig_gpcr).ndim == 2 and elig_gpcr.shape[1] == 2, "elig_gpcr shape"

s_c_h = None
if "s_c" in globals():
    assert len(s_c) == X_corr.shape[0], \
        f"s_c has {len(s_c)} entries, X_corr has {X_corr.shape[0]} rows"
    print(f"breadth latent s_c: main-pipeline space ({len(s_c)}). Use s_c_h for "
          f"anything indexed by ttype_h / subclass_h.")
if {"gene_latent", "breadth_panel"} <= set(globals()):
    _bp = [i for i, g in enumerate(np.asarray(names_h_upper, dtype=str))
           if g in {s.upper() for s in breadth_panel}]
    if len(_bp) >= 100:
        #   s_c = gene_latent.breadth_latent(X_all[:, bp_idx], groups=subclass)
        s_c_h = gene_latent.breadth_latent(X_h[:, _bp], groups=subclass_h)
        assert len(s_c_h) == X_h.shape[0]
        print(f"s_c_h: RE-DERIVED on the {len(_bp)} breadth-panel genes present "
              f"in X_h ({len(s_c_h)} nuclei). This is NOT s_c remapped -- it is "
              f"a different latent on a different gene set that happens to have "
              f"the right length.")
        if "s_c" in globals() and len(s_c) == len(s_c_h):
            print(f"  corr(s_c, s_c_h) = {np.corrcoef(s_c, s_c_h)[0, 1]:+.3f} "
                  f"(only meaningful if the two matrices share row order, which "
                  f"is unverified above)")
        # how much of PC1's squared loading mass sits on the very genes s_c_h was built from?
        if "V_full" in globals():
            _w = np.asarray(V_full)[:, 0] ** 2
            _frac = float(_w[_bp].sum() / _w.sum())
            print(f"  CIRCULARITY: {_frac:.1%} of PC1's squared loading mass "
                  f"sits on the {len(_bp)} breadth-panel genes s_c_h is built "
                  f"from ({len(_bp)/len(names_h_upper):.1%} of genes). "
                  + ("Enriched -- some PC1/breadth correlation is structural."
                     if _frac > 1.5 * len(_bp) / len(names_h_upper)
                     else "Not enriched -- circularity is minor."))
        else:
            print("  V_full absent -- cannot quantify the PC1/breadth-panel "
                  "overlap; the circularity stays an unmeasured caveat.")
    else:
        print(f"only {len(_bp)} breadth-panel genes in X_h -- s_c_h not built; "
              f"breadth checks must be skipped, not run with s_c.")
else:
    print("gene_latent/breadth_panel absent -- s_c_h not built; breadth checks "
          "will be skipped, not silently passed.")

# --- shared anchors ------------------------------------------------------------

# anchoring inh cge here
ADITI_TO_ALLEN = {
    "Inh VIP":    ["VIP"],
    "Inh SST PV": ["SST", "PVALB"],     # SST-dominant; consider SST alone
    "Inh CGE":    None,                 # no validated anchor -- see 05
}
LOW_CONF = {ct for ct, v in ADITI_TO_ALLEN.items() if v is None}


def allen_anchor(ct, coords, sub_of):
    """Centroid for an Aditi cell type. Raises rather than guessing."""
    subs = ADITI_TO_ALLEN.get(ct)
    if subs is None:
        raise ValueError(f"{ct!r} has no validated Allen anchor (see 05). "
                         f"Exclude it; do not place it.")
    return np.stack([coords[sub_of == s].mean(0) for s in subs]).mean(0)


print(f"\nanchors defined; no anchor for: {sorted(LOW_CONF)}")

# =============================================================================
# HUMAN-HUMAN SYMBOL DRIFT 

_allen_syms = {s.upper() for s in np.asarray(names_h_upper, dtype=str)}
_aditi_syms = set()
for _ct, _df in tables.items():
    _aditi_syms |= set(_df["gene"].astype(str).str.upper())

_only_allen = _allen_syms - _aditi_syms
_only_aditi = _aditi_syms - _allen_syms
print(f"\nsymbol overlap: {len(_allen_syms & _aditi_syms)} shared, "
      f"{len(_only_allen)} Allen-only, {len(_only_aditi)} Aditi-only")

# Is there a synonym column locally? analysis.genes pulls from UniProt/MyGene/
# NCBI, so genes_df may already carry one -- use it if so rather than assuming
_syn_cols = [c for c in genes_df.columns
             if any(k in c.lower() for k in ("synonym", "alias", "prev"))]
if _syn_cols:
    print(f"  candidate synonym columns in genes_df: {_syn_cols}")
    print("  -> map both sides through these and re-report the unmapped count.")
else:
    print("  no synonym/alias column found in genes_df. This gap stays OPEN: "
          "the Allen-only count above is an UPPER BOUND on genuinely absent "
          "genes, since an unknown share are the same gene under a different "
          "symbol. Do not treat Allen-only genes as biologically absent.")


