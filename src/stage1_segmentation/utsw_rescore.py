"""
═══════════════════════════════════════════════════════════════════════════════
UTSW-Glioma — RESCORING of the MMTSeg external segmentation  (CPU, no model)
═══════════════════════════════════════════════════════════════════════════════
Turns the raw external evaluation into the pre-specified reporting.

  A  python utsw_rescore.py --run ./seg_external_utsw
       Seconds. From per_patient_metrics.csv of ANY earlier run (that run's TC
       protocol). Applies R1-R4, ET detection, ET-volume sensitivity.
  B  python utsw_rescore.py --run ./seg_external_utsw_v4 --full
       From pred/<pid>.npz (mmtseg_external_seg.py v4) and label_audit/gt_cache
       (utsw_label_audit.py): every TC protocol (P0/P1/P2), reference (manual;
       FeTS automated mask), and prediction rule (raw; utsw). ~30-60 min, resumable.
  C  python utsw_rescore.py --compare A.csv B.csv [--ids test_ids.txt]
  Internal reference under the SAME rules (BraTS 2018 test, mode A):
     python utsw_rescore.py --run <mmtseg_eval_v3 folder> --data-dir <BraTS build> \
         --name BraTS18_test          # uses its split column (test) and metadata.csv grades
       Paired patient-bootstrap differences between two scored runs or rules,
       e.g. zero-shot vs fine-tuned, raw vs utsw. Spec: path[:key=val,...].

Pre-specified, ground-truth-only reporting rules (fixed before re-scoring)
  R1  Patients whose manual mask is misregistered (utsw_preprocess.py --diagnose
      verdict) are excluded: BT0812, BT0848.
  R2  A reference region with 1..9 voxels (< 0.01 mL) is treated as ABSENT,
      region by region (the patient stays in for the other regions). In UTSW
      the non-empty TC sizes are 1-9 voxels (11 patients) then 57; ET 1 and 3
      then 22 — the threshold sits in an empty gap. A model output on such a
      case counts as a false positive (failure), never as a 10^5 mm bAHD.
  R3  Strata from the reference only: enhancing = ET present (≥ 10 voxels);
      WHO grade; label set.
  R4  Distances: median HD95 and median bAHD (Eq. 16) are primary; the Eq. 16
      mean is given over defined cases next to the failure rate (Eq. 16
      divides by |G|, so its mean is unbounded).
Prediction rules
  raw    model output (primary; identical to the BraTS 2018 evaluation)
  utsw   UTSW protocol translation of the core, from the published definition
         "NCR = hypo-intense areas completely encircled by the ET regions":
         TC := ET ∪ (TC ∩ axial-hole-filled ET). WT and ET unchanged. No
         parameter, nothing fitted.
  etT    SENSITIVITY only: predicted ET dropped when < T voxels. The BraTS
         validation split selected T = 0, so no threshold is primary.
Protocols (reference TC; WT = any label, ET = {4} in all; see utsw_label_audit.py)
  P0 {1,3,4} (training protocol: non-enhancing core in TC)   P1 {1,4}
  P2 {1,4} ∪ label-3 voxels inside the axial ET rim          FeTS = automated mask

Outputs  <run>/rescored/   (mode C: ./rescore_compare/)
  scores.csv            long table: run, rule, reference, protocol, pid, combo, region, metrics
  patients.csv          per patient: enhancing, grade, label set, R1/R2 flags
  summary.csv           every selection × stratum × region (Mean-15 + CIs, medians, fails)
  summary_per_combo.csv per subset, primary strata
  et_detection.csv      patient-level ET detection (sensitivity / specificity) per subset
  paper_table.csv       the rows to report
  rescore_meta.json     rules, thresholds, exclusions, versions
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import glob
import itertools
import json
import os
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=None,
                help="output folder of mmtseg_external_seg.py (per_patient_metrics.csv, "
                     "csv_meta.json, patient_info.csv; pred/ for --full)")
ap.add_argument("--full", action="store_true", help="mode B: re-score from <run>/pred")
ap.add_argument("--name", default=None, help="run name in the tables (default: folder name)")
ap.add_argument("--data-dir", default=os.environ.get("UTSW_FULL", "UTSW_Preprocessed_v3"))
ap.add_argument("--audit-dir", default=None, help="default <data-dir>/label_audit")
ap.add_argument("--protocols", default="P0,P1,P2")
ap.add_argument("--rules", default="raw,utsw")
ap.add_argument("--references", default="manual,fets")
ap.add_argument("--min-voxels", type=int, default=10, help="R2 threshold")
ap.add_argument("--no-r1", action="store_true", help="keep misregistered cases")
ap.add_argument("--exclude-ids", nargs="*", default=None,
                help="extra exclusions: ids or one file ('ID  # comment' lines ok)")
ap.add_argument("--ids", default=None, help="restrict to these patients (file or list)")
ap.add_argument("--et-thresholds", default="100,200,500,1000",
                help="ET-volume sensitivity thresholds (voxels); '' to skip")
ap.add_argument("--labels-csv", default=None, help="grade table (default: data-dir)")
ap.add_argument("--split", default="test",
                help="mode A on a BraTS run (mmtseg_eval_v3.py CSV has a split column): "
                     "which split to score")
ap.add_argument("--out", default=None)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--compare", nargs=2, default=None, metavar=("A", "B"),
                help="two scores.csv specs: path[:run=..,rule=..,reference=..,protocol=..]")
ap.add_argument("--select", default="reference=manual,rule=raw",
                help="default filter for --compare sides and the paper table")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
if args.selftest:
    args.data_dir = "./rescore_selftest/data"
    args.run = "./rescore_selftest/run"
    args.audit_dir, args.out, args.workers, args.n_boot = None, None, 1, 300
AUDIT_DIR = args.audit_dir or os.path.join(args.data_dir, "label_audit")
RUN_NAME = args.name or (os.path.basename(os.path.normpath(args.run)) if args.run else None)

SEED = 42
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
SHORT = {"FLAIR": "F", "T1ce": "Tc", "T1": "T1", "T2": "T2"}
ALL_COMBOS = []
for _r in range(1, 5):
    for _idx in itertools.combinations(range(4), _r):
        ALL_COMBOS.append(tuple(1 if i in _idx else 0 for i in range(4)))
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
MODS = {k: "+".join(SHORT[MODALITY_NAMES[i]] for i in range(4) if k[i] == "1") for k in COMBO_KEYS}
HAS_T1CE = {k: k[1] == "1" for k in COMBO_KEYS}
REGIONS = ("WT", "TC", "ET")
BRATS_MAX_DIST = 373.13
DIST_COLS = ("bahd", "ahd_voxel", "ahd_surface", "assd")
DEFAULT_PROTOCOLS = {
    "P0": {"tc": [1, 3, 4], "et": [4], "rule": None},
    "P1": {"tc": [1, 4], "et": [4], "rule": None},
    "P2": {"tc": [1, 4], "et": [4], "rule": "label3_in_et_rim"},
}


def load_protocols():
    p = os.path.join(AUDIT_DIR, "protocols.json")
    if os.path.exists(p):
        d = json.load(open(p))
        return d["protocols"], d.get("recommended_utsw", "P1"), p
    return DEFAULT_PROTOCOLS, "P1", None


PROTOCOLS, RECOMMENDED, PROTO_SRC = load_protocols()


# ═════════════════════════════════════════════════════════════════════════════
# masks, rules, metrics
# ═════════════════════════════════════════════════════════════════════════════
def fill_axial(m):
    out = np.zeros_like(m, dtype=bool)
    for z in np.nonzero(m.any(axis=(0, 1)))[0]:
        out[:, :, z] = ndi.binary_fill_holes(m[:, :, z])
    return out


def manual_regions(lab, proto):
    wt = lab > 0
    et = np.isin(lab, proto["et"])
    tc = np.isin(lab, proto["tc"])
    if proto.get("rule") == "label3_in_et_rim" and et.any():
        tc = tc | ((lab == 3) & fill_axial(et))
    return {"WT": wt, "TC": tc, "ET": et}


def fets_regions(f):
    vals = set(np.unique(f).tolist()) - {0}
    tc, et = ([1, 3, 4], [4]) if 4 in vals else (([1, 3], [3]) if 3 in vals else ([1], []))
    return {"WT": f > 0, "TC": np.isin(f, tc), "ET": np.isin(f, et)}


def r2(m):
    n = int(m.sum())
    return (np.zeros_like(m), True) if 0 < n < args.min_voxels else (m, False)


def utsw_core(tc, et):
    """UTSW translation of a predicted core: ET plus the predicted core that the
    predicted ET encircles in-plane."""
    return et | (tc & fill_axial(et)) if et.any() else np.zeros_like(tc)


_STRUCT = ndi.generate_binary_structure(3, 1)


def _crop(g, s):
    u = g | s
    idx = np.nonzero(u)
    sl = tuple(slice(max(0, int(i.min()) - 2), int(i.max()) + 3) for i in idx)
    return np.pad(g[sl], 2), np.pad(s[sl], 2)


def pair_metrics(g, s, spacing=(1.0, 1.0, 1.0)):
    """Verbatim from mmtseg_external_seg.py (= mmtseg_eval_v3.py)."""
    ng, ns = int(g.sum()), int(s.sum())
    out = {"gt_vol": ng, "pred_vol": ns}
    if ng == 0 and ns == 0:
        out.update(status="TN", dice=1.0, hd95=0.0, bahd=0.0, ahd_voxel=0.0,
                   ahd_surface=0.0, assd=0.0)
        return out
    if ng == 0 or ns == 0:
        out.update(status="FP" if ng == 0 else "FN", dice=0.0, hd95=BRATS_MAX_DIST,
                   bahd=np.nan, ahd_voxel=np.nan, ahd_surface=np.nan, assd=np.nan)
        return out
    gp, sp = _crop(g, s)
    inter = int((gp & sp).sum())
    d_to_g = ndi.distance_transform_edt(~gp, sampling=spacing)
    d_to_s = ndi.distance_transform_edt(~sp, sampling=spacing)
    s_to_g = float(d_to_g[sp].sum())
    g_to_s = float(d_to_s[gp].sum())
    gs = gp ^ ndi.binary_erosion(gp, structure=_STRUCT, border_value=0)
    ss = sp ^ ndi.binary_erosion(sp, structure=_STRUCT, border_value=0)
    d1 = ndi.distance_transform_edt(~gs, sampling=spacing)[ss]
    d2 = ndi.distance_transform_edt(~ss, sampling=spacing)[gs]
    both = np.concatenate([d1, d2])
    out.update(status="overlap" if inter > 0 else "no-overlap", dice=2.0 * inter / (ng + ns),
               hd95=float(np.percentile(both, 95)), bahd=(g_to_s / ng + s_to_g / ng) / 2.0,
               ahd_voxel=(g_to_s / ng + s_to_g / ns) / 2.0,
               ahd_surface=(float(d1.mean()) + float(d2.mean())) / 2.0, assd=float(both.mean()))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# io
# ═════════════════════════════════════════════════════════════════════════════
def read_id_list(items):
    if not items:
        return set()
    items = [items] if isinstance(items, str) else list(items)
    if len(items) == 1 and os.path.exists(items[0]):
        p = items[0]
        if p.endswith(".json"):
            v = json.load(open(p))
            return set(v if isinstance(v, list) else v.get("test", []))
        if p.endswith(".csv"):
            d = pd.read_csv(p, dtype=str)
            col = next((c for c in ("patient_id", "pid", "Subject ID") if c in d), d.columns[0])
            return set(d[col].str.strip())
        return {l.split()[0] for l in open(p) if l.strip() and not l.lstrip().startswith("#")}
    if len(items) == 1 and ("/" in items[0] or items[0].endswith((".txt", ".csv", ".json"))):
        raise SystemExit(f"  STOP: id file {items[0]} does not exist")
    return set(items)


def _grade_bin(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    t = str(v).strip().upper()
    for roman, num in (("IV", "4"), ("III", "3"), ("II", "2")):
        t = t.replace(roman, num)
    d = [c for c in t if c.isdigit()]
    return {4: 0.0, 3: 1.0, 2: 1.0}.get(int(d[-1]), np.nan) if d else np.nan


def load_grades():
    """pid → 1 LGG (WHO 2-3) / 0 HGG (WHO 4), same rule as mmtseg_external_seg.py."""
    for p in [args.labels_csv, os.path.join(args.data_dir, "labels.csv"),
              os.path.join(args.data_dir, "labels_utsw.csv"),
              os.path.join(args.data_dir, "metadata.csv")]:
        if not p or not os.path.exists(p):
            continue
        d = pd.read_csv(p, sep="\t" if p.endswith(".tsv") else ",", dtype=str)
        idc = next((c for c in ("patient_id", "Subject ID", "pid") if c in d), None)
        if idc is None:
            continue
        d[idc] = d[idc].astype(str).str.strip()
        d = d.drop_duplicates(idc).set_index(idc)
        if "grade_bin_brats" in d:
            g = pd.to_numeric(d["grade_bin_brats"], errors="coerce")
        elif "grade_bin" in d:
            g = pd.to_numeric(d["grade_bin"], errors="coerce")
        else:
            gc = next((c for c in d.columns if "grade" in c.lower()), None)
            if gc is None:
                g = pd.Series(np.nan, index=d.index)
            elif set(d[gc].dropna().astype(str).str.strip()) <= {"0", "1", "0.0", "1.0"}:
                g = pd.to_numeric(d[gc], errors="coerce")      # BraTS metadata: 1 = LGG
            else:
                g = d[gc].map(_grade_bin)
        return g.to_dict(), p
    return {}, None


def r1_ids():
    if args.no_r1:
        return set(), "off"
    p = os.path.join(args.data_dir, "diagnose_cases.csv")
    if not os.path.exists(p):
        return set(), f"{p} not found (R1 not applied)"
    dg = pd.read_csv(p, dtype={"patient_id": str})
    ids = set(dg.loc[dg.verdict.astype(str).str.startswith("misregistered"), "patient_id"])
    return ids, p


def load_pred(path):
    with np.load(path) as z:
        shp = tuple(int(v) for v in z["shape"])
        return np.unpackbits(z["bits"], count=int(np.prod(shp))).reshape(shp).astype(bool)


def load_gt(pid):
    """(manual labels, FeTS labels or None, brain or None) from the audit cache,
    else the manual labels from the data npz."""
    p = os.path.join(AUDIT_DIR, "gt_cache", f"{pid}.npz")
    if os.path.exists(p):
        with np.load(p) as z:
            shp = tuple(int(v) for v in z["shape"])
            lab = z["lab"].reshape(shp)
            f = z["fets"].reshape(shp) if z["fets"].size else None
            brain = np.unpackbits(z["brain"], count=int(np.prod(shp))).reshape(shp).astype(bool)
        return lab.astype(np.int16), (f.astype(np.int16) if f is not None else None), brain
    with np.load(os.path.join(args.data_dir, "cases", f"{pid}.npz")) as z:
        lab = (z["seg_full"] if "seg_full" in z.files else z["seg"]).astype(np.int16)
    return lab, None, None


# ═════════════════════════════════════════════════════════════════════════════
# mode A — from an existing per_patient_metrics.csv
# ═════════════════════════════════════════════════════════════════════════════
def protocol_name(tc):
    tc = sorted(tc or [])
    for k, v in PROTOCOLS.items():
        if sorted(v["tc"]) == tc and not v.get("rule"):
            return k
    return "custom" + "".join(map(str, tc))


def apply_r2_rows(d):
    """R2 on stored rows: gt regions of 1..n-1 voxels become absent."""
    d = d.copy()
    sp = (d.gt_vol > 0) & (d.gt_vol < args.min_voxels)
    pos, neg = sp & (d.pred_vol > 0), sp & (d.pred_vol == 0)
    dc = [c for c in DIST_COLS if c in d]
    d.loc[pos, "dice"], d.loc[pos, "hd95"], d.loc[pos, "status"] = 0.0, BRATS_MAX_DIST, "FP"
    d.loc[pos, dc] = np.nan
    d.loc[neg, "dice"], d.loc[neg, "hd95"], d.loc[neg, "status"] = 1.0, 0.0, "TN"
    d.loc[neg, dc] = 0.0
    d.loc[sp, "gt_vol"] = 0
    d["r2_applied"] = sp
    return d


def apply_et_rule(d, T):
    """Verbatim logic of mmtseg_eval_v3.py: drop predicted ET when < T voxels."""
    d = d.copy()
    hit = (d.region == "ET") & (d.pred_vol > 0) & (d.pred_vol < T)
    ge = d.gt_vol == 0
    dc = [c for c in DIST_COLS if c in d]
    d.loc[hit & ge, dc] = 0.0
    d.loc[hit & ~ge, dc] = np.nan
    d.loc[hit & ge, "dice"], d.loc[hit & ge, "hd95"], d.loc[hit & ge, "status"] = 1.0, 0.0, "TN"
    d.loc[hit & ~ge, "dice"], d.loc[hit & ~ge, "hd95"], d.loc[hit & ~ge, "status"] = \
        0.0, BRATS_MAX_DIST, "FN"
    d.loc[hit, "pred_vol"] = 0
    return d


def from_run_csv(run):
    p = os.path.join(run, "per_patient_metrics.csv")
    if not os.path.exists(p):
        raise SystemExit(f"  STOP: {p} not found")
    d = pd.read_csv(p, dtype={"combo": str, "pid": str})
    d["combo"] = d.combo.str.zfill(4)
    if "split" in d:
        if args.split not in set(d.split):
            raise SystemExit(f"  STOP: split {args.split} not in {sorted(set(d.split))}")
        d = d[d.split == args.split].drop(columns=["split"])
        print(f"  [mode A] split '{args.split}' of a BraTS-style run: {d.pid.nunique()} patients")
    d = d.drop_duplicates(["pid", "combo", "region"], keep="last")
    meta = {}
    mp = os.path.join(run, "csv_meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    lab = (meta.get("labels") or {})
    proto = protocol_name(lab.get("tc")) if lab.get("tc") else "native"
    d = apply_r2_rows(d)
    d.insert(0, "protocol", proto)
    d.insert(0, "reference", "manual")
    d.insert(0, "rule", "raw")
    d.insert(0, "run", args.name or os.path.basename(os.path.normpath(run)))
    info = pd.DataFrame({"pid": sorted(d.pid.unique())})
    et = d[(d.region == "ET") & (d.combo == "1111")].set_index("pid").gt_vol \
        if (d.region == "ET").any() else pd.Series(dtype=float)
    info["enhancing"] = info.pid.map(lambda p: bool(et.get(p, 0) > 0)) if len(et) else np.nan
    pi = os.path.join(run, "patient_info.csv")
    if os.path.exists(pi):
        pinf = pd.read_csv(pi, dtype={"pid": str}).drop_duplicates("pid", keep="last").set_index("pid")
        for c in ("labels_present", "inside_brain_frac", "wt_vol"):
            if c in pinf:
                info[c] = info.pid.map(pinf[c])
    spk = d[d.r2_applied].groupby("pid").region.apply(lambda s: ",".join(sorted(set(s))))
    info["r2_regions"] = info.pid.map(spk).fillna("")
    return d.drop(columns=["r2_applied"]), info, proto


# ═════════════════════════════════════════════════════════════════════════════
# mode B — from saved predictions
# ═════════════════════════════════════════════════════════════════════════════
def _dedupe(masks):
    canon, reps = {}, []
    for name, m in masks.items():
        for rn, rm in reps:
            if np.array_equal(rm, m):
                canon[name] = rn
                break
        else:
            reps.append((name, m))
            canon[name] = name
    return canon


def score_patient(pid):
    lab, fets, brain = load_gt(pid)
    pred = load_pred(os.path.join(args.run, "pred", f"{pid}.npz"))
    if pred.shape[2:] != lab.shape:
        raise RuntimeError(f"{pid}: prediction {pred.shape[2:]} vs reference {lab.shape}")
    protos = [p for p in args.protocols.split(",") if p in PROTOCOLS]
    rules = [r for r in args.rules.split(",") if r in ("raw", "utsw")]
    refs = args.references.split(",")
    # reference masks (R2 applied region by region)
    gts, r2hit = {}, []
    for pn in protos:
        rm = manual_regions(lab, PROTOCOLS[pn])
        for g in REGIONS:
            m, hit = r2(rm[g])
            gts[("manual", pn, g)] = m
            if hit:
                r2hit.append(f"{g}_{pn}" if g == "TC" else g)
    if "fets" in refs and fets is not None:
        fr = fets_regions(fets)
        for g in REGIONS:
            gts[("fets", "FeTS", g)] = r2(fr[g])[0]
    # crop everything to the union box (+ margin) → faster rule and metric code
    u = np.zeros(lab.shape, bool)
    for m in gts.values():
        u |= m
    u |= pred.any(axis=(0, 1))
    if not u.any():
        u[tuple(s // 2 for s in lab.shape)] = True
    idx = np.nonzero(u)
    bb = tuple(slice(max(0, int(i.min()) - 3), min(s, int(i.max()) + 4))
               for i, s in zip(idx, lab.shape))
    gts = {k: v[bb] for k, v in gts.items()}
    gcan = _dedupe(gts)
    memo, rows = {}, []
    for ki, key in enumerate(COMBO_KEYS):
        W, T, E = pred[ki, 0][bb], pred[ki, 1][bb], pred[ki, 2][bb]
        preds = {"raw": {"WT": W, "TC": T, "ET": E}}
        if "utsw" in rules:
            preds["utsw"] = {"WT": W, "TC": utsw_core(T, E), "ET": E}
        for rule in rules:
            for (ref, pn, g), gm in gts.items():
                s = preds[rule][g]
                skey = (rule if (g == "TC" and rule != "raw" and
                                 not np.array_equal(s, preds["raw"][g])) else "raw", g)
                mk = (gcan[(ref, pn, g)], skey, key)
                if mk not in memo:
                    memo[mk] = pair_metrics(gm, s)
                r = dict(memo[mk])
                r.update(run=RUN_NAME, rule=rule, reference=ref, protocol=pn, pid=pid,
                         combo=key, region=g)
                rows.append(r)
    info = {"pid": pid, "labels_present": ",".join(str(v) for v in (1, 2, 3, 4) if (lab == v).any()),
            "enhancing": bool(int((lab == 4).sum()) >= args.min_voxels),
            "et_vox": int((lab == 4).sum()), "has_fets": fets is not None,
            "r2_regions": ",".join(sorted(set(r2hit))),
            "inside_brain_frac": (float(((lab > 0) & brain).sum() / max(int((lab > 0).sum()), 1))
                                  if brain is not None else np.nan)}
    return rows, info


def run_full(ids, out):
    pred_dir = os.path.join(args.run, "pred")
    have = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(pred_dir, "*.npz"))}
    miss = [p for p in ids if p not in have]
    if miss:
        print(f"  [warn] {len(miss)} patient(s) without a saved prediction are skipped: {miss[:6]}")
    ids = [p for p in ids if p in have]
    if not os.path.isdir(os.path.join(AUDIT_DIR, "gt_cache")):
        print(f"  [warn] {AUDIT_DIR}/gt_cache not found — reference from the data npz, "
              f"no FeTS reference (run utsw_label_audit.py first)")
    sc_path, pi_path = os.path.join(out, "scores.csv"), os.path.join(out, "patients.csv")
    meta_path = os.path.join(out, "scores_meta.json")
    sig = {"run": os.path.abspath(args.run), "protocols": args.protocols, "rules": args.rules,
           "references": args.references, "min_voxels": args.min_voxels,
           "protocol_defs": PROTOCOLS}
    if os.path.exists(meta_path) and json.load(open(meta_path)) != json.loads(json.dumps(sig)):
        raise SystemExit(f"  STOP: {out} holds scores made with other settings; use --out")
    json.dump(sig, open(meta_path, "w"), indent=1)
    done = set(pd.read_csv(pi_path, usecols=["pid"], dtype=str).pid) if os.path.exists(pi_path) else set()
    todo = [p for p in ids if p not in done]
    print(f"  mode B: {len(ids)} patients with predictions, {len(done & set(ids))} already "
          f"scored, {len(todo)} to go ({args.workers} workers)")
    t0 = time.time()

    def write(rows, info):
        pd.DataFrame(rows).to_csv(sc_path, mode="a", header=not os.path.exists(sc_path), index=False)
        pd.DataFrame([info]).to_csv(pi_path, mode="a", header=not os.path.exists(pi_path), index=False)

    if args.workers > 1 and todo:
        with ProcessPoolExecutor(args.workers) as ex:
            for i, (rows, info) in enumerate(ex.map(score_patient, todo, chunksize=1)):
                write(rows, info)
                if (i + 1) % 10 == 0 or i + 1 == len(todo):
                    el = time.time() - t0
                    print(f"    [{i + 1}/{len(todo)}] {el / 60:.1f} min, ETA "
                          f"{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    else:
        for i, pid in enumerate(todo):
            write(*score_patient(pid))
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                print(f"    [{i + 1}/{len(todo)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    sc = pd.read_csv(sc_path, dtype={"combo": str, "pid": str})
    sc["combo"] = sc.combo.str.zfill(4)
    info = pd.read_csv(pi_path, dtype={"pid": str}).drop_duplicates("pid", keep="last")
    sc = sc[sc.pid.isin(ids)]
    return sc, info[info.pid.isin(ids)]


# ═════════════════════════════════════════════════════════════════════════════
# summaries
# ═════════════════════════════════════════════════════════════════════════════
def mean15(A):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.nanmean(np.nanmean(A, axis=0)))


def boot_ci(A, n_boot, seed=SEED):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    if n < 2 or n_boot <= 0:
        return np.nan, np.nan
    bs = [mean15(A[rng.integers(0, n, n)]) for _ in range(n_boot)]
    return float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def pivot(e, metric, combos):
    return e.pivot_table(index="pid", columns="combo", values=metric,
                         aggfunc="first").reindex(columns=combos).values.astype(float)


def summarise(e, n_boot, combos=None):
    """e: rows of one selection, one region, one stratum."""
    combos = combos or COMBO_KEYS
    e = e[e.combo.isin(combos)]
    r = {"n_patients": int(e.pid.nunique()), "n_pairs": len(e)}
    if e.empty:
        return r
    D = pivot(e, "dice", combos) * 100
    r["dice"] = mean15(D)
    r["dice_lo"], r["dice_hi"] = boot_ci(D, n_boot)
    B = pivot(e, "bahd", combos)
    r["bahd_mean"] = mean15(B)
    r["bahd_lo"], r["bahd_hi"] = boot_ci(B, n_boot)
    g = e.groupby("combo")
    r["dice_med15"] = 100 * float(g.dice.median().mean())
    r["hd95_med15"] = float(g.hd95.median().mean())
    r["bahd_med15"] = float(g.bahd.median().mean())
    b = e.bahd.dropna()
    r["bahd_median"] = float(b.median()) if len(b) else np.nan
    r["bahd_q1"], r["bahd_q3"] = ((float(b.quantile(.25)), float(b.quantile(.75)))
                                  if len(b) else (np.nan, np.nan))
    r["fail_pct"] = 100 * float(e.status.isin(["FP", "FN"]).mean())
    r["n_FP"], r["n_FN"] = int((e.status == "FP").sum()), int((e.status == "FN").sum())
    a4 = e[e.combo == "1111"]
    if len(a4):
        r["dice_all4"] = 100 * float(a4.dice.mean())
        r["bahd_med_all4"] = float(a4.bahd.median())
        r["fail_pct_all4"] = 100 * float(a4.status.isin(["FP", "FN"]).mean())
    return r


def strata_from(info, grades):
    S = [("all", set(info.pid))]
    if "enhancing" in info and info.enhancing.notna().any():
        en = info.enhancing.astype(str).str.lower().isin(["true", "1", "1.0"])
        S += [("enhancing", set(info.pid[en])), ("non-enhancing", set(info.pid[~en]))]
    if grades:
        gr = info.pid.map(grades)
        S += [("HGG", set(info.pid[gr == 0])), ("LGG", set(info.pid[gr == 1]))]
    if "inside_brain_frac" in info and pd.to_numeric(info.inside_brain_frac, errors="coerce").notna().any():
        ib = pd.to_numeric(info.inside_brain_frac, errors="coerce")
        S += [("tumour >=95% in brain", set(info.pid[ib >= 0.95])),
              ("tumour <95% in brain", set(info.pid[ib < 0.95]))]
    return [(n, s) for n, s in S if s]


def selections(sc):
    return sc[["run", "rule", "reference", "protocol"]].drop_duplicates().itertuples(index=False)


def build_summary(sc, info, grades):
    S = strata_from(info, grades)
    t1 = [k for k in COMBO_KEYS if HAS_T1CE[k]]
    nt = [k for k in COMBO_KEYS if not HAS_T1CE[k]]
    rows = []
    for sel in selections(sc):
        e0 = sc[(sc.run == sel.run) & (sc.rule == sel.rule) & (sc.reference == sel.reference)
                & (sc.protocol == sel.protocol)]
        for sname, ids in S:
            for g in REGIONS:
                e = e0[(e0.region == g) & e0.pid.isin(ids)]
                if e.empty:
                    continue
                for cname, cmb in (("all15", None), ("withT1ce8", t1), ("noT1ce7", nt)):
                    if cname != "all15" and sname not in ("all", "enhancing"):
                        continue
                    r = {**sel._asdict(), "stratum": sname, "subsets": cname, "region": g}
                    r.update(summarise(e, args.n_boot if cname == "all15" else 0, cmb))
                    rows.append(r)
    return pd.DataFrame(rows)


def build_per_combo(sc, info):
    en = set(info.pid[info.enhancing.astype(str).str.lower().isin(["true", "1", "1.0"])]) \
        if "enhancing" in info else set(info.pid)
    rows = []
    for sel in selections(sc):
        e0 = sc[(sc.run == sel.run) & (sc.rule == sel.rule) & (sc.reference == sel.reference)
                & (sc.protocol == sel.protocol)]
        for k in COMBO_KEYS:
            r = {**sel._asdict(), "combo": k, "mods": MODS[k]}
            for g in REGIONS:
                e = e0[(e0.combo == k) & (e0.region == g)]
                if g != "WT":
                    e = e[e.pid.isin(en)]
                if e.empty:
                    continue
                r[f"{g}_n"] = int(e.pid.nunique())
                r[f"{g}_dice"] = 100 * e.dice.mean()
                r[f"{g}_hd95_median"] = e.hd95.median()
                r[f"{g}_bahd_median"] = e.bahd.median()
                r[f"{g}_bahd_mean"] = e.bahd.mean()
                r[f"{g}_fail_pct"] = 100 * e.status.isin(["FP", "FN"]).mean()
            rows.append(r)
    return pd.DataFrame(rows)


def build_et_detection(sc, info):
    if "enhancing" not in info:
        return pd.DataFrame()
    en = info.set_index("pid").enhancing.astype(str).str.lower().isin(["true", "1", "1.0"])
    rows = []
    for sel in selections(sc):
        e0 = sc[(sc.run == sel.run) & (sc.rule == sel.rule) & (sc.reference == sel.reference)
                & (sc.protocol == sel.protocol) & (sc.region == "ET")]
        if e0.empty:
            continue
        pos = e0.pid.map(en).fillna(False).astype(bool)
        e0 = e0.assign(detected=e0.pred_vol > 0, positive=pos)
        for k in COMBO_KEYS + ["MEAN15"]:
            e = e0 if k == "MEAN15" else e0[e0.combo == k]
            p, n_ = e[e.positive], e[~e.positive]
            if k == "MEAN15":
                sens = p.groupby("combo").detected.mean().mean() if len(p) else np.nan
                spec = (~n_.detected).groupby(n_.combo).mean().mean() if len(n_) else np.nan
            else:
                sens = p.detected.mean() if len(p) else np.nan
                spec = (~n_.detected).mean() if len(n_) else np.nan
            rows.append({**sel._asdict(), "combo": k, "n_et_pos": int(p.pid.nunique()),
                         "n_et_neg": int(n_.pid.nunique()), "sensitivity": 100 * sens,
                         "specificity": 100 * spec})
    return pd.DataFrame(rows)


def fmt(x, d=2):
    return "  –  " if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def print_selection(summ, det, sel):
    m = summ[(summ.run == sel.run) & (summ.rule == sel.rule) & (summ.reference == sel.reference)
             & (summ.protocol == sel.protocol) & (summ.subsets == "all15")].set_index(["stratum", "region"])
    title = f"{sel.run} · rule {sel.rule} · reference {sel.reference} · protocol {sel.protocol}"
    print(f"\n  ── {title} " + "─" * max(4, 92 - len(title)))
    print(f"     {'reg':<4}{'stratum':<15}{'n':>5}  {'Dice Mean-15 [95% CI]':<24}{'ALL4':>7}"
          f"{'HD95md':>8}{'bAHDmd':>8}  {'bAHD mean [95% CI]':<24}{'fail%':>7}{'FP':>6}{'FN':>6}")
    for g, st in (("WT", "all"), ("TC", "enhancing"), ("ET", "enhancing"),
                  ("TC", "non-enhancing"), ("ET", "non-enhancing"), ("WT", "non-enhancing"),
                  ("TC", "all"), ("ET", "all")):
        if (st, g) not in m.index:
            continue
        r = m.loc[(st, g)]
        dice = f"{fmt(r.dice):>6} [{fmt(r.dice_lo)}, {fmt(r.dice_hi)}]"
        bahd = f"{fmt(r.bahd_mean):>6} [{fmt(r.bahd_lo)}, {fmt(r.bahd_hi)}]"
        print(f"     {g:<4}{st:<15}{int(r.n_patients):>5}  {dice:<24}"
              f"{fmt(r.get('dice_all4', np.nan), 1):>7}{fmt(r.hd95_med15):>8}{fmt(r.bahd_med15):>8}  "
              f"{bahd:<24}{fmt(r.fail_pct, 1):>7}{int(r.n_FP):>6}{int(r.n_FN):>6}")
    d = det[(det.run == sel.run) & (det.rule == sel.rule) & (det.reference == sel.reference)
            & (det.protocol == sel.protocol)] if len(det) else det
    if len(d):
        a, m15 = d[d.combo == "1111"].iloc[0], d[d.combo == "MEAN15"].iloc[0]
        print(f"     ET detection (patient level, pred ET > 0): sensitivity Mean-15 "
              f"{fmt(m15.sensitivity, 1)}% (ALL4 {fmt(a.sensitivity, 1)}%, n={int(m15.n_et_pos)})"
              f"   specificity Mean-15 {fmt(m15.specificity, 1)}% (ALL4 {fmt(a.specificity, 1)}%, "
              f"n={int(m15.n_et_neg)})")


def paper_table(summ, det, out):
    rows = []
    for sel in summ[["run", "rule", "reference", "protocol"]].drop_duplicates().itertuples(index=False):
        m = summ[(summ.run == sel.run) & (summ.rule == sel.rule) & (summ.reference == sel.reference)
                 & (summ.protocol == sel.protocol) & (summ.subsets == "all15")]
        for g, st in (("WT", "all"), ("TC", "enhancing"), ("ET", "enhancing"),
                      ("TC", "non-enhancing"), ("ET", "non-enhancing")):
            e = m[(m.region == g) & (m.stratum == st)]
            if e.empty:
                continue
            r = e.iloc[0]
            row = {**sel._asdict(), "region": g, "stratum": st, "n": int(r.n_patients),
                   "Dice_mean15": round(r.dice, 2), "Dice_CI": f"[{r.dice_lo:.2f}, {r.dice_hi:.2f}]",
                   "Dice_ALL4": round(r.get("dice_all4", np.nan), 2),
                   "HD95_median_mm": round(r.hd95_med15, 2),
                   "bAHD_median_mm": round(r.bahd_med15, 2),
                   "bAHD_mean_mm": round(r.bahd_mean, 2),
                   "bAHD_mean_CI": f"[{r.bahd_lo:.2f}, {r.bahd_hi:.2f}]",
                   "fail_pct": round(r.fail_pct, 1)}
            if g == "ET" and len(det):
                d = det[(det.run == sel.run) & (det.rule == sel.rule) & (det.reference == sel.reference)
                        & (det.protocol == sel.protocol) & (det.combo == "MEAN15")]
                if len(d):
                    row["ET_sensitivity_pct" if st == "enhancing" else "ET_specificity_pct"] = \
                        round(float(d.iloc[0].sensitivity if st == "enhancing" else d.iloc[0].specificity), 1)
            rows.append(row)
    pt = pd.DataFrame(rows)
    pt.to_csv(out, index=False)
    return pt


def bahd_tail(sc, sel):
    e = sc[(sc.run == sel.run) & (sc.rule == sel.rule) & (sc.reference == sel.reference)
           & (sc.protocol == sel.protocol) & sc.bahd.notna()]
    out = []
    for g in REGIONS:
        b = e[e.region == g]
        if b.empty:
            continue
        top = b.nlargest(2, "bahd")
        out.append(f"{g} max {b.bahd.max():.1f} mm (" + "; ".join(
            f"{t.pid}/{t.combo} |G|={t.gt_vol} |S|={t.pred_vol}" for t in top.itertuples()) + ")")
    return "   ".join(out)


# ═════════════════════════════════════════════════════════════════════════════
# mode C — paired comparison
# ═════════════════════════════════════════════════════════════════════════════
def parse_spec(spec):
    path, _, flt = spec.partition(":")
    f = dict(kv.split("=", 1) for kv in args.select.split(",") if "=" in kv)
    f.update(dict(kv.split("=", 1) for kv in flt.split(",") if "=" in kv))
    return path, f


def load_side(spec):
    path, f = parse_spec(spec)
    if os.path.isdir(path):
        path = os.path.join(path, "rescored", "scores.csv") \
            if os.path.exists(os.path.join(path, "rescored", "scores.csv")) else os.path.join(path, "scores.csv")
    d = pd.read_csv(path, dtype={"combo": str, "pid": str})
    d["combo"] = d.combo.str.zfill(4)
    if "protocol" in f and f["protocol"] == "auto":
        f["protocol"] = RECOMMENDED
    for k, v in f.items():
        if k in d:
            d = d[d[k].astype(str) == v]
    if d.empty:
        raise SystemExit(f"  STOP: {spec} selects no rows (filters {f})")
    if d[["run", "rule", "reference", "protocol"]].drop_duplicates().shape[0] > 1:
        raise SystemExit(f"  STOP: {spec} selects several runs/rules/protocols — add filters, "
                         f"e.g. {path}:rule=raw,protocol=P1")
    pi = os.path.join(os.path.dirname(path), "patients.csv")
    info = pd.read_csv(pi, dtype={"pid": str}).drop_duplicates("pid", keep="last") \
        if os.path.exists(pi) else pd.DataFrame({"pid": sorted(d.pid.unique())})
    lbl = " · ".join(f"{k}={d[k].iloc[0]}" for k in ("run", "rule", "reference", "protocol"))
    return d, info, lbl


def compare(spec_a, spec_b, out):
    A, ia, la = load_side(spec_a)
    B, ib, lb = load_side(spec_b)
    common = set(A.pid) & set(B.pid)
    if args.ids:
        common &= read_id_list(args.ids if os.path.exists(str(args.ids)) else args.ids.split(","))
    excl, _ = r1_ids()
    common -= excl | read_id_list(args.exclude_ids)
    if not common:
        raise SystemExit("  STOP: no common patients")
    info = ia[ia.pid.isin(common)] if "enhancing" in ia else ib[ib.pid.isin(common)]
    grades, _ = load_grades()
    S = strata_from(info, grades)
    print("=" * 110)
    print(f"  PAIRED COMPARISON on {len(common)} common patients (patient bootstrap, {args.n_boot} draws)")
    print(f"    A: {la}\n    B: {lb}")
    print("=" * 110)
    print(f"     {'stratum':<15}{'reg':<4}{'n':>5}{'A Dice':>9}{'B Dice':>9}{'Δ B−A [95% CI]':>26}"
          f"{'A bAHDmd':>10}{'B bAHDmd':>10}{'A fail%':>9}{'B fail%':>9}")
    rows = []
    rng = np.random.default_rng(SEED)
    for sname, ids in S:
        for g in REGIONS:
            a = A[(A.region == g) & A.pid.isin(ids)]
            b = B[(B.region == g) & B.pid.isin(ids)]
            if a.empty or b.empty:
                continue
            pids = sorted(set(a.pid) & set(b.pid))
            Da = a.pivot_table(index="pid", columns="combo", values="dice", aggfunc="first") \
                .reindex(index=pids, columns=COMBO_KEYS).values * 100
            Db = b.pivot_table(index="pid", columns="combo", values="dice", aggfunc="first") \
                .reindex(index=pids, columns=COMBO_KEYS).values * 100
            n = len(pids)
            delta = mean15(Db) - mean15(Da)
            bs = []
            for _ in range(args.n_boot):
                s = rng.integers(0, n, n)
                bs.append(mean15(Db[s]) - mean15(Da[s]))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            ra = {"stratum": sname, "region": g, "n": n, "A_dice": mean15(Da), "B_dice": mean15(Db),
                  "delta": delta, "delta_lo": lo, "delta_hi": hi,
                  "A_bahd_med15": a[a.pid.isin(pids)].groupby("combo").bahd.median().mean(),
                  "B_bahd_med15": b[b.pid.isin(pids)].groupby("combo").bahd.median().mean(),
                  "A_fail_pct": 100 * a[a.pid.isin(pids)].status.isin(["FP", "FN"]).mean(),
                  "B_fail_pct": 100 * b[b.pid.isin(pids)].status.isin(["FP", "FN"]).mean()}
            rows.append(ra)
            print(f"     {sname:<15}{g:<4}{n:>5}{ra['A_dice']:>9.2f}{ra['B_dice']:>9.2f}"
                  f"{delta:>+10.2f} [{lo:+6.2f}, {hi:+6.2f}]   {fmt(ra['A_bahd_med15']):>9}"
                  f"{fmt(ra['B_bahd_med15']):>10}{ra['A_fail_pct']:>9.1f}{ra['B_fail_pct']:>9.1f}")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).assign(A=la, B=lb).to_csv(os.path.join(out, "compare.csv"), index=False)
    print(f"\n  → {out}/compare.csv   (Δ > 0 = B better for Dice)")


# ═════════════════════════════════════════════════════════════════════════════
# self-test
# ═════════════════════════════════════════════════════════════════════════════
def make_selftest():
    """Cohort + gt_cache + 'BraTS-protocol' predictions + a mode-A CSV made with
    the same metric code. Kinds: A {1,2,4} enhancing; B {1,2,3,4} with label 3
    outside the rim; C {3} non-enhancing; D {2}; E {1,2} with a 2-voxel NCR
    speck. The fake model predicts the BraTS-protocol core (incl. the
    non-enhancing part) and a small false ET blob in non-enhancing tumours
    for subsets without T1ce."""
    root = os.path.dirname(args.data_dir)
    shutil.rmtree(root, ignore_errors=True)
    rng = np.random.default_rng(5)
    shape = (60, 56, 40)
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    os.makedirs(os.path.join(args.data_dir, "cases"), exist_ok=True)
    gcd = os.path.join(AUDIT_DIR, "gt_cache")
    os.makedirs(gcd, exist_ok=True)
    os.makedirs(os.path.join(args.run, "pred"), exist_ok=True)
    rows, ids, info = [], [], []
    for i, kind in enumerate("AABBCCDDEA"):
        pid = f"BT{i:04d}"
        c = np.array([rng.integers(26, 34), rng.integers(24, 32), rng.integers(17, 23)])
        rr = np.sqrt(((zz - c[0]) / 11) ** 2 + ((yy - c[1]) / 10) ** 2 + ((xx - c[2]) / 8) ** 2)
        lab = np.zeros(shape, np.uint8)
        core_brats = np.zeros(shape, bool)
        if kind in "AB":
            lab[rr < 1] = 2
            lab[rr < 0.62] = 4
            lab[rr < 0.42] = 1
            core_brats = rr < 0.62
            if kind == "B":
                side = (rr >= 0.62) & (rr < 0.85) & (zz > c[0] + 2)
                lab[side] = 3
                core_brats |= side
        else:
            lab[rr < 1] = 3 if kind == "C" else 2
            core_brats = rr < 0.7
            if kind == "E":
                lab[c[0], c[1], c[2]] = 1
                lab[c[0] + 1, c[1], c[2]] = 1
        fets = np.where(core_brats & (lab != 4), 1, np.where(lab == 4, 4, np.where(lab > 0, 2, 0))).astype(np.uint8)
        brain = np.ones(shape, bool)
        np.savez_compressed(os.path.join(gcd, f"{pid}.npz"), lab=lab, fets=fets,
                            brain=np.packbits(brain.ravel()), shape=np.array(shape, np.int32))
        np.savez_compressed(os.path.join(args.data_dir, "cases", f"{pid}.npz"),
                            x=np.zeros((4,) + shape, np.float32), seg=lab)
        pred = np.zeros((15, 3) + shape, bool)
        for k, key in enumerate(COMBO_KEYS):
            jitter = rng.integers(-1, 2)
            W = rr < 1.0 + 0.05 * jitter
            T = core_brats.copy()
            E = (lab == 4).copy()
            if kind not in "AB" and key[1] == "0":
                E = (rr < 0.2)                      # false ET without T1ce
            pred[k] = np.stack([W, T, E])
        np.savez_compressed(os.path.join(args.run, "pred", f"{pid}.npz"),
                            bits=np.packbits(pred.ravel()), shape=np.array(pred.shape, np.int32))
        # mode-A CSV with the run's protocol P0 (as mmtseg_external_seg.py v3 wrote it)
        gm = manual_regions(lab, DEFAULT_PROTOCOLS["P0"])
        for k, key in enumerate(COMBO_KEYS):
            for ci, g in enumerate(REGIONS):
                r = pair_metrics(gm[g], pred[k, ci])
                r.update(pid=pid, combo=key, region=g)
                rows.append(r)
        ids.append(pid)
        info.append({"pid": pid, "labels_present": ",".join(str(v) for v in (1, 2, 3, 4) if (lab == v).any())})
    pd.DataFrame(rows).to_csv(os.path.join(args.run, "per_patient_metrics.csv"), index=False)
    pd.DataFrame(info).to_csv(os.path.join(args.run, "patient_info.csv"), index=False)
    json.dump({"labels": {"has_full": True, "tc": [1, 3, 4], "et": [4]}},
              open(os.path.join(args.run, "csv_meta.json"), "w"))
    json.dump({"test": ids}, open(os.path.join(args.data_dir, "split_lists.json"), "w"))
    pd.DataFrame({"patient_id": ["BT0009"], "verdict": ["misregistered (test)"]}).to_csv(
        os.path.join(args.data_dir, "diagnose_cases.csv"), index=False)
    pd.DataFrame({"Subject ID": ids, "WHO Grade": ["4", "4", "4", "4", "2", "2", "3", "2", "2", "4"]}
                 ).to_csv(os.path.join(args.data_dir, "labels_utsw.csv"), index=False)


# ═════════════════════════════════════════════════════════════════════════════
# main
# ═════════════════════════════════════════════════════════════════════════════
_MADE = []


def main():
    if args.compare:
        compare(args.compare[0], args.compare[1], args.out or "./rescore_compare")
        return
    if args.selftest and not _MADE:
        make_selftest()
        _MADE.append(1)
    if not args.run:
        raise SystemExit("  STOP: pass --run <output folder of mmtseg_external_seg.py> or --compare A B")
    out = args.out or os.path.join(args.run, "rescored" + ("" if args.full else "_quick"))
    os.makedirs(out, exist_ok=True)
    excl_r1, r1_src = r1_ids()
    excl = excl_r1 | read_id_list(args.exclude_ids)
    keep = read_id_list(args.ids if (args.ids and os.path.exists(args.ids)) else
                        (args.ids.split(",") if args.ids else None))
    grades, gsrc = load_grades()
    print("=" * 110)
    print(f"  UTSW RESCORING — run {args.run}  ({'mode B: saved predictions' if args.full else 'mode A: stored metrics'})")
    print(f"  R1 exclusions ({r1_src}): {sorted(excl_r1)}   extra: {sorted(excl - excl_r1)}")
    print(f"  R2 regions < {args.min_voxels} voxels treated as absent;  protocols from "
          f"{PROTO_SRC or 'built-in defaults'} (recommended UTSW reading: {RECOMMENDED})")
    print("=" * 110)

    if args.full:
        pd_ = os.path.join(args.run, "pred")
        ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(pd_, "*.npz"))
                     if not os.path.basename(p).startswith("."))
        if not ids:
            raise SystemExit(f"  STOP: no predictions in {pd_} — run mmtseg_external_seg.py v4 (--save-pred)")
        ids = [p for p in ids if p not in excl and (not keep or p in keep)]
        sc, info = run_full(ids, out)
    else:
        sc, info, proto = from_run_csv(args.run)
        sc = sc[~sc.pid.isin(excl) & (sc.pid.isin(keep) if keep else True)]
        info = info[info.pid.isin(set(sc.pid))]
        if proto not in ("P0", "P1"):
            print(f"  [note] run protocol {proto}")
        ths = [int(t) for t in args.et_thresholds.split(",") if t.strip()]
        extra = []
        for T in ths:
            v = apply_et_rule(sc[sc.rule == "raw"], T)
            v["rule"] = f"et{T}"
            extra.append(v)
        sc = pd.concat([sc] + extra, ignore_index=True)
        sc.to_csv(os.path.join(out, "scores.csv"), index=False)
        info.to_csv(os.path.join(out, "patients.csv"), index=False)
    if sc.empty:
        raise SystemExit("  STOP: nothing to summarise")
    if grades:
        info = info.assign(grade=info.pid.map(grades))
    n = sc.pid.nunique()
    en = info.enhancing.astype(str).str.lower().isin(["true", "1", "1.0"]) if "enhancing" in info else None
    print(f"\n  patients {n}" + (f"   enhancing {int(en.sum())}   non-enhancing {int((~en).sum())}"
                                 if en is not None else "") +
          (f"   HGG {int((info.grade == 0).sum())}  LGG {int((info.grade == 1).sum())}"
           if "grade" in info else "") + (f"   (grade from {gsrc})" if gsrc else ""))
    if "r2_regions" in info:
        r2p = info[info.r2_regions.fillna("").astype(str) != ""]
        print(f"  R2 applied to {len(r2p)} patient(s): " + ", ".join(
            f"{r.pid}[{r.r2_regions}]" for r in r2p.itertuples()))

    summ = build_summary(sc, info, grades)
    det = build_et_detection(sc, info)
    pcb = build_per_combo(sc, info)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    det.to_csv(os.path.join(out, "et_detection.csv"), index=False)
    pcb.to_csv(os.path.join(out, "summary_per_combo.csv"), index=False)
    order = {"raw": 0, "utsw": 1}
    sels = sorted(selections(sc), key=lambda s: (s.reference != "manual", order.get(s.rule, 9),
                                                  s.rule, s.protocol))
    for sel in sels:
        if sel.rule.startswith("et"):
            continue
        print_selection(summ, det, sel)
        print(f"     largest defined bAHD: {bahd_tail(sc, sel)}")
    ets = sorted([s for s in sels if s.rule.startswith("et")], key=lambda s: int(s.rule[2:]))
    if ets:
        print("\n  ET-volume rule — SENSITIVITY ONLY (BraTS validation chose T = 0): "
              "ET enhancing Dice / ET specificity non-enhancing, Mean-15")
        for sel in ets:
            m = summ[(summ.rule == sel.rule) & (summ.protocol == sel.protocol) &
                     (summ.subsets == "all15") & (summ.region == "ET")]
            d = det[(det.rule == sel.rule) & (det.protocol == sel.protocol) & (det.combo == "MEAN15")]
            e = m[m.stratum == "enhancing"]
            print(f"     T = {sel.rule[2:]:>5} vox: ET Dice (enhancing) "
                  f"{fmt(e.dice.iloc[0] if len(e) else np.nan)}   ET specificity "
                  f"{fmt(d.specificity.iloc[0] if len(d) else np.nan, 1)}%   ET sensitivity "
                  f"{fmt(d.sensitivity.iloc[0] if len(d) else np.nan, 1)}%")
    paper_table(summ, det, os.path.join(out, "paper_table.csv"))
    meta = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "run": os.path.abspath(args.run),
            "mode": "B" if args.full else "A", "n_patients": int(n),
            "R1_excluded": sorted(excl_r1), "extra_excluded": sorted(excl - excl_r1),
            "R2_min_voxels": args.min_voxels, "protocols": PROTOCOLS, "protocol_source": PROTO_SRC,
            "recommended_utsw": RECOMMENDED, "rules": args.rules if args.full else "raw (+etT)",
            "references": args.references if args.full else "manual",
            "utsw_rule": "TC := ET ∪ (TC ∩ axial-hole-filled ET)",
            "et_rule": "sensitivity only; BraTS validation chose T = 0",
            "strata": "enhancing = manual ET ≥ min_voxels; grade WHO 4 = HGG, 2-3 = LGG"}
    json.dump(meta, open(os.path.join(out, "rescore_meta.json"), "w"), indent=1, default=str)
    print(f"\n  → {out}/  (scores.csv, patients.csv, summary.csv, summary_per_combo.csv, "
          f"et_detection.csv, paper_table.csv)")

    if args.selftest:
        selftest_checks(out, sc, summ)


def selftest_checks(out, sc, summ):
    # R1: BT0009 excluded; R2: BT0008 TC speck (P0) → absent
    assert "BT0009" not in set(sc.pid)
    s8 = sc[(sc.pid == "BT0008") & (sc.region == "TC") & (sc.combo == "1111") &
            (sc.reference == "manual") & (sc.rule == "raw")]
    assert (s8.gt_vol == 0).all() and (s8.status == "FP").all(), s8
    print("  [selftest] R1 / R2 — OK")
    if not args.full:
        args.full = True
        print("\n  [selftest] running mode B on the same run …")
        main()
        return
    # mode B (P0, raw, manual) reproduces mode A row by row
    a = pd.read_csv(os.path.join(args.run, "rescored_quick", "scores.csv"), dtype={"combo": str, "pid": str})
    a["combo"] = a.combo.str.zfill(4)
    a = a[a.rule == "raw"].set_index(["pid", "combo", "region"]).sort_index()
    b = sc[(sc.rule == "raw") & (sc.reference == "manual") & (sc.protocol == "P0")] \
        .set_index(["pid", "combo", "region"]).sort_index()
    j = a[["dice", "hd95", "bahd", "gt_vol", "pred_vol"]].join(
        b[["dice", "hd95", "bahd", "gt_vol", "pred_vol"]], rsuffix="_b", how="inner")
    assert len(j) == len(a) == len(b), (len(j), len(a), len(b))
    for c in ("dice", "hd95", "bahd", "gt_vol", "pred_vol"):
        x, y = j[c].values.astype(float), j[c + "_b"].values.astype(float)
        assert np.allclose(np.nan_to_num(x, nan=-1), np.nan_to_num(y, nan=-1)), c
    print("  [selftest] mode B (P0, raw) reproduces mode A row by row — OK")
    # utsw rule under P1: non-enhancing kinds C/D with T1ce → core removed → TN
    u = sc[(sc.rule == "utsw") & (sc.protocol == "P1") & (sc.reference == "manual") &
           (sc.region == "TC") & sc.pid.isin(["BT0004", "BT0006"]) & (sc.combo == "1111")]
    assert (u.status == "TN").all(), u
    r = sc[(sc.rule == "raw") & (sc.protocol == "P1") & (sc.reference == "manual") &
           (sc.region == "TC") & sc.pid.isin(["BT0004", "BT0006"]) & (sc.combo == "1111")]
    assert (r.status == "FP").all(), r
    print("  [selftest] utsw rule: BraTS-protocol core in non-enhancing tumours → absent — OK")
    # compare mode
    p = os.path.join(out, "scores.csv")
    args.full = False
    compare(f"{p}:rule=raw,protocol=P1", f"{p}:rule=utsw,protocol=P1", os.path.join(out, "cmp"))
    c = pd.read_csv(os.path.join(out, "cmp", "compare.csv"))
    tc = c[(c.stratum == "non-enhancing") & (c.region == "TC")].iloc[0]
    assert tc.delta > 0, tc
    print("  [selftest] compare mode — OK\n  [selftest] ALL OK")


if __name__ == "__main__":
    main()
