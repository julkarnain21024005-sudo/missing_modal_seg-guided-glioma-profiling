"""
preprocess.py - stage 0 for any cohort: raw images -> the arrays the backbone reads.

    python preprocess.py --dataset brats2018|egd|utsw|upenn|ucsf|all [--dry-run]

Each dataset runs the evaluated scripts in order (paths from configs/paths.env):
  brats2018  brats2018_preprocess.py      full 240x240x155 volumes, z-score in the brain, 199/29/57 split
  egd        egd_preprocess.py            1 mm, brain box + 5, z-score after the crop, 128^3, labels.csv
             egd_fix_labels.py            grade_bin_brats (WHO 2-3 = 1, WHO 4 = 0)
  utsw       utsw_preprocess.py --build   v3: full-volume build (segmentation evaluation) + kept subjects
             utsw_preprocess.py --diagnose  diagnose_cases.csv: why a reference tumor lies outside the brain;
                                          'misregistered' cases (BT0812, BT0848) are left out of Table 5
             utsw_labels.py               labels of the kept subjects (reconstructed, see its header)
             utsw_to_egd_format.py        v3: the EGD steps on the raw FeTS files -> 128^3 (classification)
  upenn      upenn_preprocess.py          UPenn-GBM, segmentation evaluation only
  ucsf       ucsf_pdgm_preprocess.py --build   v1.2: UCSF brain mask, then the EGD steps; LPS axes
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from stage_runner import need, run  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", required=True, choices=["brats2018", "egd", "utsw", "upenn", "ucsf", "all"])
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
D = "stage0_preprocess"
todo = ["brats2018", "egd", "utsw", "upenn", "ucsf"] if a.dataset == "all" else [a.dataset]

for ds in todo:
    if ds == "brats2018":
        need("BRATS2018_RAW", "BRATS_PRE")
        run(D, ["brats2018_preprocess.py"], a.dry_run)
    elif ds == "egd":
        need("EGD_RAW", "EGD_BRAIN_MASK", "EGD_PRE")
        run(D, ["egd_preprocess.py"], a.dry_run)
        run(D, ["egd_fix_labels.py"], a.dry_run)
    elif ds == "utsw":
        need("UTSW_RAW", "UTSW_META_TSV", "UTSW_FULL", "UTSW_LABELS", "UTSW_PRE")
        run(D, ["utsw_preprocess.py", "--build"], a.dry_run)
        run(D, ["utsw_preprocess.py", "--diagnose"], a.dry_run)
        run(D, ["utsw_labels.py"], a.dry_run)
        run(D, ["utsw_to_egd_format.py"], a.dry_run)
    elif ds == "upenn":
        need("UPENN_IMAGES", "UPENN_SEGM", "UPENN_CLINICAL", "UPENN_PRE")
        run(D, ["upenn_preprocess.py"], a.dry_run)
    elif ds == "ucsf":
        need("UCSF_SRC", "UCSF_META", "UCSF_PRE")
        run(D, ["ucsf_pdgm_preprocess.py", "--build", "--workers", os.environ.get("N_WORKERS", "4")], a.dry_run)
print("\nstage 0 done:", ", ".join(todo))
