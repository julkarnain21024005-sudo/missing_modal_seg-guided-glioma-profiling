"""
═══════════════════════════════════════════════════════════════════════════════
RISEN — radiomics input for the pooled EGD + UTSW cohort
═══════════════════════════════════════════════════════════════════════════════
Liang et al., Eur Radiol 2026 (RISEN; code "RISCN.py", xinzhen-lab): 109 PyRadiomics
features per sequence (19 first-order, 15 shape, 75 texture) from the whole-tumour VOI,
on 1 mm, z-score-normalised images. This script produces exactly that input for our
cohort — the same patients, labels and lock as run_pooled_locked_full.py / GMMAS.

Faithfulness
  • Feature set and column order = the authors' released feature files
    (test_files/*/T1WI.csv): PyRadiomics defaults (107) + firstorder StandardDeviation +
    shape SphericalDisproportion (default-on in PyRadiomics 2.2.0, the version in the
    paper; deprecated-off in 3.x, so they are enabled by name here).
  • Settings = PyRadiomics defaults as in the authors' files: binWidth 25, no resampling
    (images are 1 mm), no PyRadiomics normalisation, 3D, distance 1. With z-scored
    images this leaves 1-2 grey levels inside the tumour, i.e. near-degenerate texture
    features — the authors' released files show the same (first-order Entropy ≈ 0,
    Uniformity ≈ 1). We reproduce it rather than "fix" it (--bin-width changes it).
  • VOI = the manual whole-tumour mask of each case (seg > 0 in the 128³ build), as the
    paper's manually drawn whole-tumour VOI. Shape features depend on the VOI only and
    are therefore identical for the four sequences (as in the authors' files).
  • Images = the same 1 mm, brain-z-scored 128³ volumes our model uses (x channels
    FLAIR, T1ce, T1, T2). Arrays are passed to SimpleITK as (z, y, x) with z = axial.
Known differences (state them in the paper)
  • PyRadiomics 3.x (2.2.0 does not install on current Python); default features
    unchanged between the two for these settings, except deprecations handled above.
  • The authors' released values are positive (whole-image z-score); ours are z-scored
    over the brain. Both are "z-score normalisation"; texture is degenerate in both.

Install (Kaggle, internet on):  pip install SimpleITK git+https://github.com/AIM-Harvard/pyradiomics.git
    (the PyPI 3.1.0 source package does not compile; the GitHub build does)

    python risen_features.py                         # Kaggle defaults (same paths as GMMAS)
    python risen_features.py --out ./risen_features --workers 4
    python risen_features.py --cohort-csv my_cohort.csv   # pid,path,site,lock,idh,codel,grade
    python risen_features.py --selftest

Outputs (--out)
  features_T1WI.csv, features_CE-T1WI.csv, features_T2WI.csv, features_T2-FLAIR.csv
      pid + 109 features, authors' order (input of risen_reimpl.py)
  cohort.csv          pid, site, lock, idh, codel, grade (−1 = no label)
  extraction_qc.csv   VOI voxels, grey levels / Uniformity / Entropy per sequence, seconds
  run_meta.json       PyRadiomics version and settings
  extraction_settings.json   binWidth / offset / channels of this folder. A folder holds one
                      setting: resuming it with another --offset or --bin-width stops, so the
                      sensitivity run needs its own --out:
                      python risen_features.py --offset 2.3 --out /kaggle/working/risen_features_offset2.3
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--egd-dir", default=None, help="EGD 128^3 build; default ab_config.DATA_DIR")
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
ap.add_argument("--cohort-csv", default=None,
                help="bypass the project loaders: csv with pid,path,site,lock,idh,codel,grade")
ap.add_argument("--out", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "risen_features"))
ap.add_argument("--channels", default="FLAIR,T1ce,T1,T2", help="channel order of x in the npz")
ap.add_argument("--bin-width", type=float, default=25.0, help="PyRadiomics default (authors)")
ap.add_argument("--offset", type=float, default=0.0,
                help="sensitivity: constant added to the z-scored image before extraction. The "
                     "authors' released values are positive (whole-volume z-score ≈ 0.8·z_brain "
                     "+ 2.3); --offset 2.3 reproduces their single-grey-level texture regime")
ap.add_argument("--min-voxels", type=int, default=10)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
if args.selftest:
    args.out = "./risen_features_selftest/out"
    args.cohort_csv = "./risen_features_selftest/cohort_in.csv"
    args.workers = 1

SEQS = ["T1WI", "CE-T1WI", "T2WI", "T2-FLAIR"]                 # authors' order
OUR = {"FLAIR": "T2-FLAIR", "T1ce": "CE-T1WI", "T1": "T1WI", "T2": "T2WI"}
TASKS = ("idh", "codel", "grade")
FEATURES = [
    'firstorder_10Percentile', 'firstorder_90Percentile', 'firstorder_Energy', 'firstorder_Entropy',
    'firstorder_InterquartileRange', 'firstorder_Kurtosis', 'firstorder_Maximum',
    'firstorder_MeanAbsoluteDeviation', 'firstorder_Mean', 'firstorder_Median', 'firstorder_Minimum',
    'firstorder_Range', 'firstorder_RobustMeanAbsoluteDeviation', 'firstorder_RootMeanSquared',
    'firstorder_Skewness', 'firstorder_TotalEnergy', 'firstorder_Uniformity', 'firstorder_Variance',
    'firstorder_StandardDeviation', 'shape_Elongation', 'shape_Flatness', 'shape_LeastAxisLength',
    'shape_MajorAxisLength', 'shape_Maximum2DDiameterColumn', 'shape_Maximum2DDiameterRow',
    'shape_Maximum2DDiameterSlice', 'shape_Maximum3DDiameter', 'shape_MeshVolume',
    'shape_MinorAxisLength', 'shape_Sphericity', 'shape_SurfaceArea', 'shape_SurfaceVolumeRatio',
    'shape_VoxelVolume', 'shape_SphericalDisproportion', 'glcm_Autocorrelation',
    'glcm_ClusterProminence', 'glcm_ClusterShade', 'glcm_ClusterTendency', 'glcm_Contrast',
    'glcm_Correlation', 'glcm_DifferenceAverage', 'glcm_DifferenceEntropy', 'glcm_DifferenceVariance',
    'glcm_Id', 'glcm_Idm', 'glcm_Idmn', 'glcm_Idn', 'glcm_Imc1', 'glcm_Imc2', 'glcm_InverseVariance',
    'glcm_JointAverage', 'glcm_JointEnergy', 'glcm_JointEntropy', 'glcm_MCC',
    'glcm_MaximumProbability', 'glcm_SumAverage', 'glcm_SumEntropy', 'glcm_SumSquares',
    'glrlm_GrayLevelNonUniformity', 'glrlm_GrayLevelNonUniformityNormalized',
    'glrlm_GrayLevelVariance', 'glrlm_HighGrayLevelRunEmphasis', 'glrlm_LongRunEmphasis',
    'glrlm_LongRunHighGrayLevelEmphasis', 'glrlm_LongRunLowGrayLevelEmphasis',
    'glrlm_LowGrayLevelRunEmphasis', 'glrlm_RunEntropy', 'glrlm_RunLengthNonUniformity',
    'glrlm_RunLengthNonUniformityNormalized', 'glrlm_RunPercentage', 'glrlm_RunVariance',
    'glrlm_ShortRunEmphasis', 'glrlm_ShortRunHighGrayLevelEmphasis',
    'glrlm_ShortRunLowGrayLevelEmphasis', 'glszm_GrayLevelNonUniformity',
    'glszm_GrayLevelNonUniformityNormalized', 'glszm_GrayLevelVariance',
    'glszm_HighGrayLevelZoneEmphasis', 'glszm_LargeAreaEmphasis',
    'glszm_LargeAreaHighGrayLevelEmphasis', 'glszm_LargeAreaLowGrayLevelEmphasis',
    'glszm_LowGrayLevelZoneEmphasis', 'glszm_SizeZoneNonUniformity',
    'glszm_SizeZoneNonUniformityNormalized', 'glszm_SmallAreaEmphasis',
    'glszm_SmallAreaHighGrayLevelEmphasis', 'glszm_SmallAreaLowGrayLevelEmphasis',
    'glszm_ZoneEntropy', 'glszm_ZonePercentage', 'glszm_ZoneVariance', 'gldm_DependenceEntropy',
    'gldm_DependenceNonUniformity', 'gldm_DependenceNonUniformityNormalized',
    'gldm_DependenceVariance', 'gldm_GrayLevelNonUniformity', 'gldm_GrayLevelVariance',
    'gldm_HighGrayLevelEmphasis', 'gldm_LargeDependenceEmphasis',
    'gldm_LargeDependenceHighGrayLevelEmphasis', 'gldm_LargeDependenceLowGrayLevelEmphasis',
    'gldm_LowGrayLevelEmphasis', 'gldm_SmallDependenceEmphasis',
    'gldm_SmallDependenceHighGrayLevelEmphasis', 'gldm_SmallDependenceLowGrayLevelEmphasis',
    'ngtdm_Busyness', 'ngtdm_Coarseness', 'ngtdm_Complexity', 'ngtdm_Contrast', 'ngtdm_Strength']
assert len(FEATURES) == 109 and len(set(FEATURES)) == 109
QC_COLS = (["pid", "voi_vox", "sec", "error"] +
           [f"{k}_{s}" for s in SEQS for k in ("levels", "uniformity", "entropy", "mean")])
# reference values of the authors' released training files (median over patients)
AUTHORS_REF = {"firstorder_Entropy": 0.0, "firstorder_Uniformity": 1.0}


# ═════════════════════════════════════════════════════════════════════════════
# cohort
# ═════════════════════════════════════════════════════════════════════════════
def case_path(d, pid):
    for p in (os.path.join(d, "cases", f"{pid}.npz"), os.path.join(d, f"{pid}.npz")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no npz for {pid} under {d}")


def load_cohort():
    """Same patients, labels and lock as run_pooled_locked_full.py / gmmas_reimpl.py."""
    if args.cohort_csv:
        c = pd.read_csv(args.cohort_csv, dtype={"pid": str})
        for t in TASKS:
            c[t] = pd.to_numeric(c.get(t, -1), errors="coerce").fillna(-1).astype(int)
        return c
    sys.path.insert(0, os.getcwd())
    try:
        import ab_config as C
        from ab_common import build_split, load_labels
        from mmtseg_multitask_heads import usable_tasks
    except ImportError as e:
        raise SystemExit(f"  STOP: {e}. Run next to ab_config.py / ab_common.py / "
                         f"mmtseg_multitask_heads.py (as run_pooled_locked_full.py), or pass "
                         f"--cohort-csv.")
    ids_e = build_split()["cls_ids"]
    lab_e = (load_labels()[lambda d: d.patient_id.isin(ids_e)].set_index("patient_id").loc[ids_e])
    with open(args.utsw_split) as f:
        ids_u = json.load(f)["cls_ids"]
    lab_u = (pd.read_csv(os.path.join(args.utsw_dir, "labels.csv"), dtype={"patient_id": str})
             .set_index("patient_id").loc[ids_u])
    tasks = usable_tasks(lab_e.reset_index())
    egd_dir = args.egd_dir or C.DATA_DIR
    with open(args.lock_json) as f:
        lock_ids = set(json.load(f))
    rows = []
    for site, ids, lab, d in (("EGD", ids_e, lab_e, egd_dir), ("UTSW", ids_u, lab_u, args.utsw_dir)):
        for pid in ids:
            r = {"pid": pid, "path": case_path(d, pid), "site": site, "lock": int(pid in lock_ids)}
            for t in TASKS:
                col = tasks[t]["col"] if t in tasks else None
                v = lab.loc[pid, col] if col and col in lab.columns else np.nan
                r[t] = int(v) if pd.notna(v) else -1
            rows.append(r)
    c = pd.DataFrame(rows)
    if not c.lock.any():
        raise SystemExit(f"  STOP: no lock patient found — wrong --lock-json ({args.lock_json})?")
    return c


# ═════════════════════════════════════════════════════════════════════════════
# extraction
# ═════════════════════════════════════════════════════════════════════════════
_EX = {}


def extractors():
    if _EX:
        return _EX["shape"], _EX["int"]
    from radiomics import featureextractor, getFeatureClasses
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    fc = getFeatureClasses()
    names = lambda c, extra=(): [n for n, dep in fc[c].getFeatureNames().items() if not dep] + list(extra)
    settings = {"binWidth": args.bin_width, "normalize": False, "resampledPixelSpacing": None,
                "force2D": False, "label": 1, "distances": [1], "additionalInfo": False}
    ex_s = featureextractor.RadiomicsFeatureExtractor(**settings)
    ex_s.disableAllFeatures()
    ex_s.enableFeaturesByName(shape=names("shape", ["SphericalDisproportion"]))
    ex_i = featureextractor.RadiomicsFeatureExtractor(**settings)
    ex_i.disableAllFeatures()
    ex_i.enableFeaturesByName(firstorder=names("firstorder", ["StandardDeviation"]),
                              **{c: names(c) for c in ("glcm", "glrlm", "glszm", "gldm", "ngtdm")})
    _EX.update(shape=ex_s, int=ex_i)
    return ex_s, ex_i


def to_sitk(a):
    import SimpleITK as sitk
    im = sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)))   # (z, y, x)
    im.SetSpacing((1.0, 1.0, 1.0))
    return im


def grey_levels(v, bw):
    lo = v.min() - (v.min() % bw)
    return int(len(np.unique(np.floor((v - lo) / bw))))


def extract_patient(rec):
    pid, path = rec
    t0 = time.time()
    chans = [c.strip() for c in args.channels.split(",")]
    try:
        with np.load(path) as z:
            x = z["x"].astype(np.float32) + np.float32(args.offset)
            m = (z["seg"] > 0).astype(np.uint8)
        qc = {"pid": pid, "voi_vox": int(m.sum())}
        if m.sum() < args.min_voxels:
            qc["error"] = f"VOI < {args.min_voxels} voxels"
            return pid, None, qc
        ex_s, ex_i = extractors()
        M = to_sitk(m)
        shp = {k[len("original_"):]: float(v) for k, v in ex_s.execute(to_sitk(x[0]), M).items()
               if k.startswith("original_")}
        feats = {}
        for ci, cname in enumerate(chans):
            seq = OUR[cname]
            r = {k[len("original_"):]: float(v) for k, v in ex_i.execute(to_sitk(x[ci]), M).items()
                 if k.startswith("original_")}
            r.update(shp)
            missing = [f for f in FEATURES if f not in r]
            if missing:
                raise RuntimeError(f"{seq}: features not produced {missing[:5]}")
            feats[seq] = [r[f] for f in FEATURES]
            v = x[ci][m > 0]
            qc[f"levels_{seq}"] = grey_levels(v, args.bin_width)
            qc[f"uniformity_{seq}"] = r["firstorder_Uniformity"]
            qc[f"entropy_{seq}"] = r["firstorder_Entropy"]
            qc[f"mean_{seq}"] = r["firstorder_Mean"]
        qc["sec"] = round(time.time() - t0, 2)
        return pid, feats, qc
    except Exception as e:                       # one bad case never stops the run
        return pid, None, {"pid": pid, "error": f"{type(e).__name__}: {e}"}


# ═════════════════════════════════════════════════════════════════════════════
# self-test
# ═════════════════════════════════════════════════════════════════════════════
def make_selftest():
    root = os.path.dirname(args.cohort_csv)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "cases"), exist_ok=True)
    rng = np.random.default_rng(0)
    V = 48
    zz, yy, xx = np.mgrid[:V, :V, :V]
    brain = ((zz - 24) / 21) ** 2 + ((yy - 24) / 20) ** 2 + ((xx - 24) / 19) ** 2 < 1
    rows = []
    for i in range(8):
        c = rng.integers(18, 30, 3)
        r = 5 + i % 3
        tum = ((zz - c[0]) / r) ** 2 + ((yy - c[1]) / (r + 1)) ** 2 + ((xx - c[2]) / (r - 1)) ** 2 < 1
        x = rng.normal(0, 1, (4, V, V, V)).astype(np.float32)
        x[0][tum] += 2.0
        x[1][tum] += 1.0 * (i % 2)
        x *= brain
        if i == 7:
            tum[:] = False                       # empty VOI → reported, not fatal
        np.savez_compressed(os.path.join(root, "cases", f"S{i:03d}.npz"), x=x, seg=tum.astype(np.uint8))
        rows.append({"pid": f"S{i:03d}", "path": os.path.join(root, "cases", f"S{i:03d}.npz"),
                     "site": "EGD" if i % 2 else "UTSW", "lock": int(i >= 6),
                     "idh": i % 2, "codel": -1, "grade": int(i > 3)})
    pd.DataFrame(rows).to_csv(args.cohort_csv, index=False)


# ═════════════════════════════════════════════════════════════════════════════
# main
# ═════════════════════════════════════════════════════════════════════════════
def guard_settings(done, version):
    """A folder holds ONE feature definition. Resuming it with another --offset, --bin-width or
    --channels would skip every patient already done and label the old features as new."""
    cur = {"binWidth": args.bin_width, "offset": args.offset, "channels": args.channels}
    old = None
    for name in ("extraction_settings.json", "run_meta.json"):     # run_meta.json: older version
        p = os.path.join(args.out, name)
        if os.path.exists(p):
            with open(p) as f:
                old = json.load(f)
            break
    if done and old is None:
        print(f"  [note] {len(done)} patients already extracted without a settings record — "
              f"assumed binWidth {args.bin_width:g}, offset {args.offset:+g}")
    elif done:
        diff = {k: v for k, v in cur.items() if k in old and old[k] != v}
        if diff:
            raise SystemExit(
                f"  STOP: {args.out} holds {len(done)} patients extracted with "
                + "; ".join(f"{k} {old[k]}" for k in diff) + " — this run asks for "
                + "; ".join(f"{k} {v}" for k, v in diff.items()) + ". Give it its own --out, e.g. "
                f"{args.out.rstrip('/')}_" + "_".join(f"{k}{v:g}" if isinstance(v, float) else k
                                                     for k, v in diff.items()))
        if old.get("pyradiomics") not in (None, version):
            print(f"  [warn] PyRadiomics {version} now, {old['pyradiomics']} for the "
                  f"{len(done)} patients already extracted")
    with open(os.path.join(args.out, "extraction_settings.json"), "w") as f:
        json.dump({**cur, "pyradiomics": version}, f, indent=1)


def main():
    if args.selftest:
        make_selftest()
    try:
        import radiomics
        import SimpleITK  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"  STOP: {e}\n  pip install SimpleITK "
                         f"git+https://github.com/AIM-Harvard/pyradiomics.git")
    os.makedirs(args.out, exist_ok=True)
    raw_p = os.path.join(args.out, "features_long.csv")
    qc_p = os.path.join(args.out, "extraction_qc.csv")
    done = set(pd.read_csv(qc_p, usecols=["pid"], dtype=str).pid) if os.path.exists(qc_p) else set()
    guard_settings(done, radiomics.__version__)
    coh = load_cohort()
    if args.limit:
        coh = coh.head(args.limit)
    coh[["pid", "site", "lock"] + list(TASKS)].to_csv(os.path.join(args.out, "cohort.csv"), index=False)
    todo = [(r.pid, r.path) for r in coh.itertuples() if r.pid not in done]
    print("=" * 96)
    print(f"  RISEN features — {len(coh)} patients ({(coh.site == 'EGD').sum()} EGD, "
          f"{(coh.site == 'UTSW').sum()} UTSW; lock {int(coh.lock.sum())}), {len(done)} done, "
          f"{len(todo)} to go; PyRadiomics {radiomics.__version__}, binWidth {args.bin_width}, "
          f"intensity offset {args.offset:+g}")
    print("=" * 96)
    t0 = time.time()

    def write(pid, feats, qc):
        if feats is not None:
            rows = [{"pid": pid, "seq": s, **dict(zip(FEATURES, v))} for s, v in feats.items()]
            pd.DataFrame(rows).to_csv(raw_p, mode="a", header=not os.path.exists(raw_p), index=False)
        pd.DataFrame([qc]).reindex(columns=QC_COLS).to_csv(          # fixed column order
            qc_p, mode="a", header=not os.path.exists(qc_p), index=False)

    if args.workers > 1 and todo:
        with ProcessPoolExecutor(args.workers) as ex:
            for i, res in enumerate(ex.map(extract_patient, todo, chunksize=2)):
                write(*res)
                if (i + 1) % 25 == 0:
                    el = time.time() - t0
                    print(f"    [{i + 1}/{len(todo)}] {el / 60:.1f} min, ETA "
                          f"{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    else:
        for i, rec in enumerate(todo):
            write(*extract_patient(rec))
            if (i + 1) % 25 == 0:
                print(f"    [{i + 1}/{len(todo)}] {(time.time() - t0) / 60:.1f} min", flush=True)

    qc = pd.read_csv(qc_p, dtype={"pid": str}).drop_duplicates("pid", keep="last")
    long = pd.read_csv(raw_p, dtype={"pid": str}).drop_duplicates(["pid", "seq"], keep="last")
    ok = sorted(set(long.pid))
    bad = qc[qc.error.notna()]
    for s in SEQS:
        w = long[long.seq == s].set_index("pid").reindex(ok)[FEATURES]
        w.reset_index().to_csv(os.path.join(args.out, f"features_{s}.csv"), index=False)
    print(f"\n  features for {len(ok)} patients → {args.out}/features_<SEQ>.csv (109 columns, "
          f"authors' order)")
    if len(bad):
        print(f"  [warn] {len(bad)} patient(s) without features: " + "; ".join(
            f"{r.pid} ({r.error})" for r in bad.head(10).itertuples()))
        lk = set(coh.pid[coh.lock == 1]) & set(bad.pid)
        if lk:
            print(f"  [warn] {len(lk)} of them are LOCK patients — RISEN cannot score them; "
                  f"risen_reimpl.py reports n per task")
    print("\n  Texture regime (median over patients; authors' released files: Entropy "
          f"{AUTHORS_REF['firstorder_Entropy']}, Uniformity {AUTHORS_REF['firstorder_Uniformity']}):")
    for s in SEQS:
        if f"levels_{s}" in qc:
            print(f"    {s:<9} grey levels in VOI: median {qc[f'levels_{s}'].median():.0f} "
                  f"(1 level in {100 * (qc[f'levels_{s}'] == 1).mean():.0f}% of patients)   "
                  f"Entropy {qc[f'entropy_{s}'].median():.3f}   Uniformity "
                  f"{qc[f'uniformity_{s}'].median():.3f}   mean intensity {qc[f'mean_{s}'].median():+.2f}")
    if "voi_vox" in qc:
        print(f"    VOI voxels: median {qc.voi_vox.median():.0f} (1 mm³ each)")
    meta = {"pyradiomics": radiomics.__version__, "binWidth": args.bin_width, "offset": args.offset,
            "settings": "PyRadiomics defaults, no resampling/normalisation, 3D, distance 1",
            "extra_features": ["firstorder_StandardDeviation", "shape_SphericalDisproportion"],
            "voi": "manual whole tumour (seg > 0) of the 128^3 build", "channels": args.channels,
            "n_patients": len(ok), "n_failed": int(len(bad)),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(os.path.join(args.out, "run_meta.json"), "w"), indent=1)
    if args.selftest:
        f1 = pd.read_csv(os.path.join(args.out, "features_T1WI.csv"))
        assert list(f1.columns[1:]) == FEATURES
        assert np.allclose(f1.firstorder_StandardDeviation, np.sqrt(f1.firstorder_Variance))
        assert np.allclose(f1.shape_SphericalDisproportion, 1 / f1.shape_Sphericity)
        f2 = pd.read_csv(os.path.join(args.out, "features_T2-FLAIR.csv"))
        assert np.allclose(f1.filter(like="shape_"), f2.filter(like="shape_"))
        assert "S007" in set(bad.pid) and len(ok) == 7
        saved = args.offset
        args.offset = 2.3                                      # resume with another offset stops
        try:
            guard_settings(set(qc.pid), radiomics.__version__)
            raise AssertionError("settings guard did not stop")
        except SystemExit as e:
            assert "_offset2.3" in str(e), str(e)
        args.offset = saved
        guard_settings(set(qc.pid), radiomics.__version__)     # same settings: resumes
        print("  [selftest] 109 features in the authors' order; StandardDeviation = sqrt(Variance); "
              "SphericalDisproportion = 1/Sphericity; shape identical across sequences; empty "
              "VOI reported; a resume with another --offset stops — OK")


if __name__ == "__main__":
    main()
