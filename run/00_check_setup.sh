#!/usr/bin/env bash
# Checks the environment before anything runs: paths, raw folders, Python packages, GPU, compilation.
source "$(dirname "$0")/_common.sh"
echo "raw data (configs/paths.env):"
for v in BRATS2018_RAW EGD_RAW EGD_BRAIN_MASK UTSW_RAW UTSW_META_TSV UPENN_IMAGES UPENN_SEGM UPENN_CLINICAL UCSF_SRC UCSF_META; do
  if [[ -e "${!v}" ]]; then echo "  ok      $v=${!v}"; else echo "  MISSING $v=${!v}"; fi
done
if [[ -f "$BACKBONE_CKPT" ]]; then echo "  found   BACKBONE_CKPT=$BACKBONE_CKPT (run/02 can be skipped)"; fi
"$PY" - <<'PY'
import importlib, torch
for m in ("numpy", "pandas", "scipy", "sklearn", "nibabel", "matplotlib", "tqdm", "mamba_ssm",
          "radiomics", "SimpleITK", "imblearn", "openpyxl", "torchvision"):
    try:
        importlib.import_module(m); print(f"  ok      {m}")
    except Exception as e:
        note = " (the code falls back to a slower pure-PyTorch Mamba)" if m == "mamba_ssm" else ""
        print(f"  MISSING {m}: {e.__class__.__name__}{note}")
print(f"  torch {torch.__version__}, CUDA {'yes: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO (stages 1-3, the baselines and the Grad-CAM/segmentation figures need a GPU)'}")
PY
for d in core stage0_preprocess stage1_segmentation stage2_inputs stage3_heads stage4_analysis stage5_figures baselines; do
  "$PY" -m py_compile "$SRC/$d"/*.py && echo "  ok      src/$d compiles"
done
