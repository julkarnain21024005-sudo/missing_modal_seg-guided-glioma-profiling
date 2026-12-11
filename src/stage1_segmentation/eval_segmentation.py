"""
eval_segmentation.py - stage 1 evaluation of the frozen backbone for any cohort, all 15 subsets.

    python eval_segmentation.py --dataset brats2018|egd|upenn|utsw|all [--dry-run]

  brats2018  eval_brats2018.py           val + test, 128^3 sliding window, 50% overlap (Table 5, BraTS 2018)
  egd        eval_egd_external.py        zero-shot, whole tumor (MODE = "external"): a reference of fewer than
                                         10 voxels counts as absent, a patient without one is left out (373)
  upenn      eval_upenn_external.py      zero-shot, UPenn-GBM (160)
  utsw       mmtseg_external_seg.py      zero-shot, UTSW full-volume build (TC = {1,3,4}, ET = {4}), without the
                                         two misregistered reference masks (355)
             utsw_rescore.py             Table 5 rows: WT over all 355; TC and ET over the 264 enhancing tumors
                                         (reference ET >= 10 voxels); reference regions of 1-9 voxels = absent

Training the backbone is not part of this script: python train_mmtseg.py (1,000 epochs; resumes
from $STAGE1_OUT/latest.pt). The 100-epoch segmentation ablation: mmtseg_ablation.py --data-dir $BRATS_PRE.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from stage_runner import need, run  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", required=True, choices=["brats2018", "egd", "upenn", "utsw", "all"])
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
D = "stage1_segmentation"
ckpt, out = need("BACKBONE_CKPT", "SEG_EVAL_OUT")
if not a.dry_run and not os.path.isfile(ckpt):
    sys.exit(f"STOP: backbone {ckpt} not found (train it first: python train_mmtseg.py)")
todo = ["brats2018", "egd", "upenn", "utsw"] if a.dataset == "all" else [a.dataset]
for ds in todo:
    if ds == "brats2018":
        need("BRATS_PRE")
        run(D, ["eval_brats2018.py", "--splits", "val,test"], a.dry_run)
    elif ds == "egd":
        need("EGD_PRE")
        run(D, ["eval_egd_external.py"], a.dry_run)
    elif ds == "upenn":
        need("UPENN_PRE")
        run(D, ["eval_upenn_external.py"], a.dry_run)
    elif ds == "utsw":
        (full,) = need("UTSW_FULL")
        run(D, ["mmtseg_external_seg.py", "--cohort", "UTSW", "--data-dir", full, "--ckpt", ckpt,
                "--exclude-misregistered", "--out", os.path.join(out, "seg_external_utsw")], a.dry_run)
        run(D, ["utsw_rescore.py", "--run", os.path.join(out, "seg_external_utsw"), "--data-dir", full], a.dry_run)
print("\nstage 1 evaluation done:", ", ".join(todo))
