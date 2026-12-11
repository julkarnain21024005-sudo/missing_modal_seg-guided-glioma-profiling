"""
make_heldout_split.py - carves the held-out set (lock_ids.json) of the pooled EGD + UTSW cohort,
before any classification experiment, exactly as the reported run did.

The two code blocks marked VERBATIM are copied from run_pooled_locked_full.py (section 1, "COHORT
ASSEMBLY + ... + LOCK"; the same in every version of that script), the script that carved the
held-out set of the paper; only the UTSW paths now come from the environment and the age column,
which the lock never used, is not read. Defaults are that run's: --lock-per-site 60 (30 per grade
class and site) + --codel-pos-cap 20 (up to 10 more codeleted patients per site) = 70 per site, 140.

Labels decide only the stratification (grade class, codeletion), never which features or models
are used; no image, feature or statistic is read. An existing lock file is reused, never re-carved
(frozen), unless it references patients outside the cohort.

    python make_heldout_split.py            # paths from the environment (configs/paths.env)
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

import ab_config as C
from ab_common import build_split, load_labels, make_strata
from mmtseg_multitask_heads import usable_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--lock-per-site", type=int, default=60)
ap.add_argument("--codel-pos-cap", type=int, default=20)
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
args = ap.parse_args()
UTSW_DIR = args.utsw_dir
LOCK_JSON = args.lock_json
os.makedirs(os.path.dirname(os.path.abspath(LOCK_JSON)), exist_ok=True)
lock_recarved = False

# ── VERBATIM (run_pooled_locked_full.py, cohort assembly; UTSW split path from --utsw-split) ────
egd_split = build_split()
ids_e = egd_split["cls_ids"]
lab_e = (load_labels()[lambda d: d.patient_id.isin(ids_e)]
         .set_index("patient_id").loc[ids_e])
with open(args.utsw_split) as f:
    ids_u = json.load(f)["cls_ids"]
lab_u = (pd.read_csv(os.path.join(UTSW_DIR, "labels.csv"),
                     dtype={"patient_id": str})
         .set_index("patient_id").loc[ids_u])
tasks = usable_tasks(lab_e.reset_index())
ids = ids_e + ids_u
site = np.array([0] * len(ids_e) + [1] * len(ids_u))
y = {t: pd.concat([lab_e[c["col"]], lab_u[c["col"]]])
      .values.astype(int) for t, c in tasks.items()}

print(f"pooled: {len(ids)} patients (EGD {len(ids_e)} + UTSW {len(ids_u)})")

# ── VERBATIM (run_pooled_locked_full.py, "# lock") ──────────────────────────────────────────────
# lock
lock_ids = None
if os.path.exists(LOCK_JSON):
    with open(LOCK_JSON) as f:
        lock_ids = set(json.load(f))
    stale = lock_ids - set(ids)
    if stale:
        print(f"  [warn] existing lock references {len(stale)} patients "
              f"dropped for missing stats -> backing up, re-carving")
        print("         this is a NEW test set — disclose it; pass your "
              "original --lock-per-site/--codel-pos-cap to keep its size")
        os.replace(LOCK_JSON, LOCK_JSON + ".pre_restriction.bak")
        lock_ids, lock_recarved = None, True
if lock_ids is None:
    rng = np.random.default_rng(C.SEED)
    strata = make_strata(pd.concat([lab_e.reset_index(drop=True),
                                    lab_u.reset_index(drop=True)]), tasks)
    strata = strata + site * 10
    lock = []
    for s in range(2):
        idx_s = np.where(site == s)[0]
        for g in (0, 1):
            gidx = idx_s[(y["grade"][idx_s] == g)]
            k = min(len(gidx), args.lock_per_site // 2)
            if k:
                lock.extend(rng.choice(gidx, k, replace=False).tolist())
        cpos = np.where((site == s) & (y["codel"] == 1))[0]
        take = min(len(cpos), args.codel_pos_cap // 2)
        already = set(lock)
        cpos = [i for i in cpos if i not in already]
        if take and len(cpos):
            lock.extend(rng.choice(cpos, take, replace=False).tolist())
    lock_ids = set(ids[i] for i in lock)
    with open(LOCK_JSON, "w") as f:
        json.dump(sorted(lock_ids), f)
    print(f"lock carved: {len(lock_ids)} patients (seeded, frozen)")
lock_mask = np.array([p in lock_ids for p in ids])
# ── end of the verbatim part ────────────────────────────────────────────────────────────────────

dev = ~lock_mask
print(f"held-out {int(lock_mask.sum())} (EGD {int((lock_mask & (site == 0)).sum())}, "
      f"UTSW {int((lock_mask & (site == 1)).sum())}); development {int(dev.sum())} "
      f"(EGD {int((dev & (site == 0)).sum())}, UTSW {int((dev & (site == 1)).sum())})")
for t in ("idh", "codel", "grade"):
    if t in y:
        for nm, m in (("held-out", lock_mask), ("development", dev)):
            v = y[t][m]
            print(f"   {t:<6} {nm:<12} labelled {int((v >= 0).sum()):>4}   positive {int((v == 1).sum()):>4}")
print(f"lock sha1 {hashlib.sha1(json.dumps(sorted(lock_ids)).encode()).hexdigest()[:12]}  -> {LOCK_JSON}")
print("paper (Table 1): held-out 140 = 70 + 70; IDH 140 (76), 1p/19q 94 (39), grade 138 (78); "
      "development 411 = 214 + 197")

# release check: the patient lists of the reported runs (splits/, from the Variant B run's stacker_inputs.npz)
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "splits")
for nm, mine in (("heldout_ids.json", sorted(lock_ids)),
                 ("development_ids.json", sorted(p for p, m in zip(ids, lock_mask) if not m))):
    fp = os.path.join(REF, nm)
    if os.path.exists(fp):
        ref = json.load(open(fp))
        same = mine == ref
        print(f"{'MATCH   ' if same else 'MISMATCH'} {nm}: this run {len(mine)} patients, reported {len(ref)}"
              + ("" if same else f"; only here {len(set(mine) - set(ref))}, only reported {len(set(ref) - set(mine))}"))
        if not same:
            print("   the cohort differs from the reported one (preprocessing kept other patients, labels, or the "
                  "adaptation pool). To evaluate on the reported patients regardless, copy splits/heldout_ids.json "
                  "to $LOCK_JSON before stage 3 and state it.")
