"""
utsw_labels.py - UTSW-Glioma labels in the encoding of the EGD labels.csv, for the subjects kept by
utsw_preprocess.py (v3). Its output is copied to UTSW_MMTSeg_Preprocessed/labels.csv by
utsw_to_egd_format.py.

RECONSTRUCTED FOR THE RELEASE. The file that wrote the UTSW labels.csv of the reported runs was not
among the collected notebooks. load_utsw_labels() and the three maps below are copied verbatim from
utsw_radiomics_labels.py (project session of 2026-09-07), the label loader written for this cohort;
only main() is new. Check the printed counts against the paper before going on (classification
cohort of 267 patients: IDH 267 labelled, 1p/19q 145, grade 267; Table 1).

Encodings (as EGD):  idh 1 = mutant, 0 = wildtype; codel_1p19q 1 = codeleted, 0 = intact;
grade_bin_brats 1 = WHO grade 2-3, 0 = grade 4; -1 = unknown.

    python utsw_labels.py            # paths from the environment (configs/paths.env)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

# ── verbatim from utsw_radiomics_labels.py ─────────────────────────────────────────────────────
IDH_MAP = {"wild type": 0, "mutated": 1}
CODEL_MAP = {"non co-deleted": 0, "co-deleted": 1}
MGMT_MAP = {"unmethylated": 0, "methylated": 1}


def _map_col(series, mapping):
    s = series.astype(str).str.strip().str.lower()
    out = s.map(mapping)
    return out.fillna(-1).astype(int)


def load_utsw_labels(tsv_path, manual_only_ids=None):
    """Returns a DataFrame with patient_id plus idh / codel_1p19q / mgmt /
    grade_bin_brats / grade_bin_clinical columns, using the SAME -1-for-
    unknown convention as load_labels() elsewhere in this project.

    manual_only_ids: optional list/set to restrict to subjects that were
    actually usable for segmentation (Manually Refined Segmentation ==
    Yes AND present on disk) -- pass the 'kept' list from
    utsw_preprocess.py's build() so the classification and segmentation
    cohorts line up exactly.
    """
    df = pd.read_csv(tsv_path, sep="\t", dtype=str)
    df["patient_id"] = df["Subject ID"].astype(str).str.strip()

    df["idh"] = _map_col(df["IDH"], IDH_MAP)
    df["codel_1p19q"] = _map_col(df["1p19Q CODEL"], CODEL_MAP)
    df["mgmt"] = _map_col(df["MGMT"], MGMT_MAP)

    grade_num = pd.to_numeric(df["Tumor Grade"], errors="coerce")
    # BraTS convention: LGG = grade II-III, HGG = grade IV
    df["grade_bin_brats"] = np.where(grade_num == 4, 0,
                             np.where(grade_num.isin([2, 3]), 1, -1))
    # Clinical convention: LGG = grade II, HGG = grade III-IV
    df["grade_bin_clinical"] = np.where(grade_num.isin([3, 4]), 0,
                                np.where(grade_num == 2, 1, -1))

    if manual_only_ids is not None:
        df = df[df["patient_id"].isin(set(manual_only_ids))].reset_index(drop=True)

    return df[["patient_id", "idh", "codel_1p19q", "mgmt",
              "grade_bin_brats", "grade_bin_clinical", "Tumor Grade",
              "Tumor Type"]]
# ── end of the verbatim part ───────────────────────────────────────────────────────────────────


def main():
    tsv = os.environ.get("UTSW_META_TSV", "UTSW-Glioma/UTSW_Glioma_Metadata-2-1.tsv")
    full = os.environ.get("UTSW_FULL", "UTSW_Preprocessed_v3")
    out = os.environ.get("UTSW_LABELS", "utsw_labels.csv")
    lists = os.path.join(full, "split_lists.json")
    if not os.path.isfile(tsv) or not os.path.isfile(lists):
        sys.exit(f"STOP: need the metadata TSV ({tsv}) and {lists} (run utsw_preprocess.py --build first)")
    kept = json.load(open(lists))["test"]
    lab = load_utsw_labels(tsv, manual_only_ids=kept)
    missing = sorted(set(kept) - set(lab.patient_id))
    if missing:
        sys.exit(f"STOP: {len(missing)} kept subjects have no metadata row, e.g. {missing[:5]}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    lab.to_csv(out, index=False)
    print(f"  {len(lab)} kept subjects -> {out}")
    for col in ("idh", "codel_1p19q", "grade_bin_brats"):
        v = lab[col].values
        print(f"    {col:<16} labelled {int((v >= 0).sum()):>4}   positive {int((v == 1).sum()):>4}")
    print("  (the paper's classification cohort is these subjects minus the 90-patient adaptation pool "
          "that run_utsw.py carves out: 267 patients, IDH 267 / 1p/19q 145 / grade 267 labelled)")


if __name__ == "__main__":
    main()
