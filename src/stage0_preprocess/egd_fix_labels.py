"""
Patch labels.csv — grade convention fix + 1p19q missingness diagnostic.
No image reprocessing needed: `grade_who` is already stored raw.

Adds two columns instead of overwriting the original `grade_bin`, so you
choose explicitly which convention to use downstream:

  grade_bin_clinical  — WHO I+II = LGG, III+IV = HGG  (general convention;
                         what the original script computed as `grade_bin`)
  grade_bin_brats     — WHO II+III = LGG, IV (GBM) = HGG  (BraTS/TCGA
                         convention — matches the frozen backbone's implicit
                         LGG/HGG semantics and van der Voort's own EGD grade
                         framing)

Given EGD's manually-segmented cohort has zero WHO-I cases, the two columns
differ only in where WHO-III patients land. Recommendation: use
grade_bin_brats for anything compared against the BraTS-trained backbone.
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("EGD_PRE", "EGD_MMTSeg_Preprocessed")
path = os.path.join(DATA_DIR, "labels.csv")
df = pd.read_csv(path)


def grade_bin_clinical(g):
    if g in (1, 2):
        return 1   # LGG
    if g in (3, 4):
        return 0   # HGG
    return -1


def grade_bin_brats(g):
    """BraTS/TCGA convention: LGG = WHO II-III, HGG = WHO IV (GBM) only.
    WHO-I is excluded here — BraTS never contained it either."""
    if g == 1:
        return -1
    if g in (2, 3):
        return 1   # LGG
    if g == 4:
        return 0   # HGG (GBM)
    return -1


df["grade_bin_clinical"] = df["grade_who"].apply(grade_bin_clinical)
df["grade_bin_brats"] = df["grade_who"].apply(grade_bin_brats)
df.to_csv(path, index=False)


def report(col, label):
    v = df[col].values
    lab = v[v >= 0]
    counts = np.bincount(lab.astype(int), minlength=2) if len(lab) else [0, 0]
    print(f"  {label:<34} n={len(lab):>4}   HGG(0)={counts[0]:>4}   "
          f"LGG(1)={counts[1]:>4}")


print("Raw WHO grade distribution (grade_who column, zero-filled):")
for g in (1, 2, 3, 4):
    n = int((df["grade_who"] == g).sum())
    print(f"  WHO grade {g:<3} n={n}")
print(f"  unknown/missing  n={int((df['grade_who'] < 0).sum())}")
print()
report("grade_bin_clinical", "grade_bin_clinical (I+II vs III+IV)")
report("grade_bin_brats", "grade_bin_brats    (II+III vs IV)")

print(f"\nUpdated {path} — both conventions saved as separate columns.")
print("Recommended: grade_bin_brats, for consistency with the BraTS-trained")
print("backbone. In mmtseg_multitask_heads.py, set:")
print('    TASKS["grade"]["col"] = "grade_bin_brats"')

# ── 1p/19q missingness vs. IDH status ───────────────────────────────────────
# 1p/19q codeletion is diagnostically meaningful only for IDH-mutant tumours
# (it separates IDH-mutant astrocytoma from oligodendroglioma), so its
# missingness should track IDH status rather than be random. This quantifies
# that on your actual cohort instead of assuming it.
print("\n1p/19q testing rate conditioned on IDH status:")
sub = df[df["idh"] >= 0]
for idh_val, name in [(0, "IDH wildtype"), (1, "IDH mutant")]:
    grp = sub[sub["idh"] == idh_val]
    tested = int((grp["codel_1p19q"] >= 0).sum())
    pct = 100 * tested / max(len(grp), 1)
    print(f"  {name:<14} n={len(grp):>4}   1p19q tested: {tested:>4} "
          f"({pct:.1f}%)")
print("\nIf the tested-% is much higher for IDH-mutant than IDH-wildtype,")
print("that confirms testing-indication-driven missingness (MNAR). In the")
print("paper, describe the 1p/19q task as scoped to tested cases (typically")
print("IDH-mutant candidates) rather than as an unexplained missing-data gap.")

# ── Scanner-vs-class confound check (relevant for every task) ──────────────
print("\nScanner manufacturer x grade_bin_brats (watch for a vendor that")
print("dominates one class — that's a shortcut-learning risk for the head):")
ct = pd.crosstab(df["manufacturer"], df["grade_bin_brats"])
print(ct)
