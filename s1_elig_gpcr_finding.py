# =============================================================================
# s1 -- the 136 -> 120 drop in elig_gpcr. Main pipeline, not FMR1.
#
# Blocking TODO: "inspect the 16 genes silently dropped for systematic subclass
# bias". Answer: they are not a random 16. elig_gpcr is built with a case-fold
# rule, and the genes that fail it are exactly the ones HGNC renamed -- the
# adhesion GPCR family, plus CMKLR1 and LTB4R.
#
# Run in the notebook-3 kernel.
# =============================================================================
import numpy as np

ALIASES = {str(k).upper(): str(v).upper()
           for k, v in allen.MOUSE_TO_HUMAN_GENE_ALIASES.items()}

in136 = [m2h[i] for i in keep]
assert all(h is not None for h in in136), "keep should exclude unmapped genes"
in136 = [h.upper() for h in in136]
assert len(set(in136)) == len(in136), "duplicate symbols in the 136 panel"

elig = {s.upper() for s in np.asarray(names_h)[elig_gpcr[:, 1]].astype(str)}
assert len(elig & set(in136)) / len(elig) > 0.8, \
    "names_h[elig_gpcr[:,1]] barely intersects the 136 panel -- wrong column?"

dropped = sorted(set(in136) - elig)
aliased = sorted(h for h in in136 if h in set(ALIASES.values()))

print(f"136 panel: {len(in136)}   elig_gpcr: {len(elig)}   dropped: {len(dropped)}")
print(f"dropped: {', '.join(dropped)}")
print(f"alias-recovered symbols in the 136: {len(aliased)}")
print("SET MATCH -- the drop is a gene-FAMILY bias, not a random subset."
      if set(dropped) == set(aliased) else
      f"NOT a set match.\n  alias-only: {sorted(set(aliased) - set(dropped))}"
      f"\n  dropped for other reasons: {sorted(set(dropped) - set(aliased))}")
print("\nConsequence: any statement about adhesion GPCRs from the independent-fit "
      "analysis is a statement about genes that were never in it.")
