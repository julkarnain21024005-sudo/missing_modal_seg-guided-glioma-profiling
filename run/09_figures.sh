#!/usr/bin/env bash
# Figures of the paper (Figs. 1-3 are drawn schematics, not generated):
#   Fig. 4   seg_figures.py         ground truth vs predicted masks at the 15 subsets (backbone; GPU or slow CPU)
#   Fig. 5   train_val_curves.py    training and validation curves (CV runs of 06_heads.sh)
#   Fig. 6   stacked_figures.py     ROC curves, held-out and UCSF-PDGM
#   Fig. 7   stacked_figures.py     AUC with 95% CI per subset
#   Fig. 8   paper_figures.py       Shapley values, confidence vs AUC, calibration slopes
#   Fig. 9   paper_figures.py       confusion matrices of selected subsets
#   Fig. 10  stacked_figures.py     share of the log-odds per input group
#   Fig. 11  gradcam_figure.py      Grad-CAM of one held-out patient (BT0190: fifth in the ranking that the
#                                   script prints; GPU or slow CPU)
#   Fig. 12  ablation_figures.py    change in AUC per subset for each ablation
source "$(dirname "$0")/_common.sh"
mkdir -p "$FIG_OUT"
need_file "$FIGDATA/stacker_lock.npz" "figure data (run/07_analysis.sh)"
step stage5_figures seg_figures.py --out "$FIG_OUT/segmentation" --fmt pdf
step stage5_figures train_val_curves.py --runs "$HEADS_OUT" --stacker-inputs "$PAPER_DATA/stacker_inputs.npz" \
     --arm "$FULL" --seeds "$SEEDS" --xmax 60 --out "$FIG_OUT/curves" --formats pdf,png
step stage5_figures stacked_figures.py --figdata "$FIGDATA" --out "$FIG_OUT/roc" --cohorts lock,external \
     --size-scale 0.77 --font-scale 1.05 --formats pdf,png --only roc_main,roc_lock_external
step stage5_figures stacked_figures.py --figdata "$FIGDATA" --out "$FIG_OUT/stacked" --cohorts lock,external \
     --formats pdf,png
step stage5_figures paper_figures.py --data "$PAPER_DATA" --arm "$FULL" --out "$FIG_OUT/paper" --formats pdf,png
step stage5_figures gradcam_figure.py --heads "$HEADS_OUT/lock/${FULL}__es__es+hc/plain_es" --seeds "$SEEDS" \
     --figdata "$FIGDATA" \
     --cache-egd "$EGD_WORK/caches/f000_r0" --cache-utsw "$UTSW_WORK/caches/f000_r0" \
     --egd-dir "$EGD_PRE" --utsw-dir "$UTSW_PRE" --backbone "$BACKBONE_CKPT" \
     --subsets 1000,1001,1011,1111 --pid BT0190 --out "$FIG_OUT/gradcam" --formats pdf,png
step stage5_figures ablation_figures.py --abl "$FINAL_OUT/ablation_lock" --out "$FIG_OUT/abl_delta.pdf"
