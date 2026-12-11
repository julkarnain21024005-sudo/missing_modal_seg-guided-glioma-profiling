"""
build_inputs.py - stage 2 inputs for any cohort: patient split, frozen-backbone feature cache and the
per-subset statistics of the predicted tumor, with the scripts that produced the paper.

    python build_inputs.py --dataset egd|utsw|ucsf|all [--dry-run]

  utsw  run_utsw.py                                   UTSW split (267 = 357 - 90) + caches/f000_r0
        handcrafted_15_utsw.py                        31 statistics (WT, ET, WT minus ET) x 15 subsets
  egd   run_ablation.py --stage run --fractions 0 0   EGD split (284 = 374 - 90; 5 folds) + caches/f000_r0
        egd_region_stats.py                           the same 31 statistics x 15 subsets (region_stats() of
                                                      the UTSW / UCSF-PDGM extractor); first recomputes 3 UTSW
                                                      patients and stops unless they match utsw_stats_15.csv
  ucsf  ucsf_build_cache.py --skip-verify             cache of every UCSF-PDGM patient (ids.json = order)
        handcrafted_15_ucsf.py --skip-verify          the same 31 statistics
  all   utsw, egd, ucsf in this order, then check_stats_blinding.py on the three statistics files and a check
        that the three files hold the same statistics in the same order

Every statistic is measured inside the mask that the frozen backbone predicts from the subset's own
sequences; statistics of a sequence absent from the subset are missing (NaN). Nothing is fitted here.
Labels enter only the EGD/UTSW split (stratification, adaptation pool).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from stage_runner import need, run  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", required=True, choices=["egd", "utsw", "ucsf", "all"])
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
D = "stage2_inputs"
(ckpt,) = need("BACKBONE_CKPT")
if not a.dry_run and not os.path.isfile(ckpt):
    sys.exit(f"STOP: backbone {ckpt} not found")
todo = ["utsw", "egd", "ucsf"] if a.dataset == "all" else [a.dataset]
for ds in todo:
    if ds == "utsw":
        need("UTSW_PRE", "UTSW_WORK", "UTSW_STATS")
        run(D, ["run_utsw.py"], a.dry_run)
        run(D, ["handcrafted_15_utsw.py"], a.dry_run)
    elif ds == "egd":
        egd_pre, _, egd_stats = need("EGD_PRE", "EGD_WORK", "EGD_STATS")
        utsw_pre, utsw_stats = need("UTSW_PRE", "UTSW_STATS")
        verify = ["--utsw-dir", utsw_pre, "--utsw-stats", utsw_stats]
        if not a.dry_run and not os.path.isfile(utsw_stats):
            print(f"  [note] {utsw_stats} not there yet: the UTSW reproduction check of egd_region_stats.py is "
                  f"skipped (run --dataset utsw first to have it)")
            verify = ["--verify-utsw", "0"]
        run(D, ["run_ablation.py", "--stage", "run", "--fractions", "0", "0"], a.dry_run)
        run(D, ["egd_region_stats.py", "--ckpt", ckpt, "--egd-dir", egd_pre, "--out", egd_stats] + verify,
            a.dry_run)
    elif ds == "ucsf":
        need("UCSF_PRE", "UCSF_WORK", "UCSF_STATS")
        run(D, ["ucsf_build_cache.py", "--skip-verify"], a.dry_run)
        run(D, ["handcrafted_15_ucsf.py", "--skip-verify"], a.dry_run)
if a.dataset == "all":
    files = need("EGD_STATS", "UTSW_STATS", "UCSF_STATS")
    run(D, ["check_stats_blinding.py"] + files, a.dry_run)
    if not a.dry_run:
        import pandas as pd
        cols = {f: [c for c in pd.read_csv(f, nrows=3).columns if c not in ("pid", "combo")] for f in files}
        if len({tuple(c) for c in cols.values()}) != 1:
            sys.exit("STOP: the three statistics files do not hold the same columns in the same order:\n"
                     + "\n".join(f"  {k}: {v}" for k, v in cols.items()))
        print(f"  EGD, UTSW and UCSF-PDGM: the same {len(cols[files[0]])} statistics, in the same order")
print("\nstage 2 inputs done:", ", ".join(todo))
