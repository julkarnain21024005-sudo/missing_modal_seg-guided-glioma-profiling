"""
═══════════════════════════════════════════════════════════════════════════════
run_head_ablation.py — component ablation of the proposed model in one (resumable)
Kaggle session: x_impute+dcls_e150 @ es + hc minus one part at a time
═══════════════════════════════════════════════════════════════════════════════
ROWS (head_arms.py v1.6, category-5 tags; every arm = the full model minus ONE part)
  full model            x_impute+dcls_e150                     (saved runs are reused)
  w/o DCLS              c1_impute_e150   (3x3x3 conv fusion)    (saved runs are reused)
  w/o imputation        c4_dcls_e150                            (saved runs are reused)
  w/o mask attention    x_impute+dcls+nomaskatt_e150
  w/o seg. stream       x_impute+dcls+noseg_e150
  w/o tumour pooling    x_impute+dcls+nowtpool_e150
  w/o seg. guidance     x_impute+dcls+noseggd_e150   (the head reads f_en only)
  w/o SSM refinement    x_impute+dcls+nossm_e150
  w/o task gate         x_impute+dcls+nogate_e150
  w/o subset code       x_impute+dcls+nodelta_e150
  w/o auxiliary heads   x_impute+dcls+noaux_e150
  w/o distillation      x_impute+dcls+nokd_e150
  w/o subset sampling   x_impute+dcls+noss_e150      (trained on ALL4, tested on all 15)
  + no training:        w/o handcrafted statistics (deep head only), w/o deep head
                        (statistics + subset code), and stacker variants (which statistics)

STEPS (each skipped when its outputs exist; rerun the same command to resume)
  train     the arms above x --seeds on the 5 dev folds (150-epoch cosine schedule trained to
            epoch 90, validation every 3 epochs; nested early stopping, as the full model),
            split over --workers processes (GPUs round-robin)
  ablation  head_arms_study.py --stage ablation: per-subset pooled out-of-fold AUC tables
            (main / deep / stacker) with paired bootstrap deltas vs the full model
  lock      OPTIONAL (--steps train,ablation,lock): the same three tables on the 140 held-out
            patients (the patients of every other table): each arm's final heads (3 seeds, es + hc,
            as the full model) via --stage lock, two at a time on two GPUs; lock folders that already
            exist (e.g. from the lock screen) are reused; then --stage ablation_lock (paired
            bootstrap over the lock patients). Each newly locked arm is one more exploratory lock
            read: disclose it. ~3 min per final head -> ~1.5 h for 10 new arms on T4 x2.

TIME on Kaggle T4 x2: ~12 min per arm and seed -> 10 new arms x 3 seeds ~ 3 h with two
workers. Stops itself before --budget-h; save the version, attach its output and rerun with
--resume-from <that output> to continue.

USAGE (Kaggle, next to head_arms.py v1.6, head_arms_study.py v1.6 and the support files)
  python run_head_ablation.py --quick                       # 3-epoch pipeline check
  python run_head_ablation.py --resume-from /kaggle/input/datasets/siamnain/completed-run/four_cats
  python run_head_ablation.py --status --resume-from ...    # what is done
  python run_head_ablation.py --steps ablation              # tables only (after training)
  python run_head_ablation.py --steps train,ablation,lock --resume-from <runs>,<lock-screen output>
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.environ.get("HEADS_OUT", "head_ablation"))
ap.add_argument("--resume-from", default=None,
                help="folder(s), comma-separated, with runs/ (and lock/) of earlier runs; searched "
                     "recursively; valid per-fold files are copied if missing here")
ap.add_argument("--status", action="store_true", help="print what is done and exit")
ap.add_argument("--full", default="x_impute+dcls", help="the proposed model (x_<tags>, no _e<N>)")
ap.add_argument("--tags", default="nomaskatt,noseg,nowtpool,noseggd,nossm,nogate,nodelta,noaux,nokd,noss",
                help="ablation tags (head_arms.MODS, category 5); each gives <full>+<tag>")
ap.add_argument("--extra", default="c1_impute,c4_dcls",
                help="other arms in the table (w/o DCLS = c1_impute, w/o imputation = c4_dcls)")
ap.add_argument("--steps", default="train,ablation")
ap.add_argument("--seeds", default="42,1042,2042")
ap.add_argument("--workers", type=int, default=0, help="parallel training processes (0 = number of "
                "GPUs, at least 1)")
ap.add_argument("--schedule", type=int, default=150)
ap.add_argument("--train-epochs", type=int, default=90)
ap.add_argument("--eval-every", type=int, default=3)
ap.add_argument("--train-eval-every", type=int, default=9)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--budget-h", type=float, default=11.6)
ap.add_argument("--quick", action="store_true", help="3-epoch arms, one seed: checks the pipeline")
ap.add_argument("--allow-cpu", action="store_true")
ap.add_argument("--study-args", default="", help="extra arguments for head_arms_study.py "
                "(e.g. --hc-egd <csv> --hc-utsw <csv> or data paths)")
args = ap.parse_args()

T0 = time.time()
if args.quick:
    args.out = args.out.rstrip("/") + "_quick"
    args.schedule, args.train_epochs, args.eval_every, args.train_eval_every = 3, 3, 1, 1
    args.n_boot, args.seeds = 50, "42"
os.makedirs(args.out, exist_ok=True)
SUF = f"_e{args.schedule}"
LOG = open(os.path.join(args.out, "run_head_ablation.log"), "a")


def log(msg):
    line = f"[{(time.time() - T0) / 3600:5.2f} h] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def left_h():
    return args.budget_h - (time.time() - T0) / 3600


sys.path.insert(0, HERE)
import head_arms as H  # noqa: E402

if not args.full.startswith("x_"):
    sys.exit("STOP: --full must be a combination x_<tag>+<tag> (e.g. x_impute+dcls)")
FULL = args.full + SUF
TAGS = [t.strip() for t in args.tags.split(",") if t.strip()]
for t in TAGS:
    if t not in H.MODS or H.MODS[t]["cat"] != 5:
        sys.exit(f"STOP: {t!r} is not an ablation tag (head_arms.py v1.6, category 5)")
ABL = [f"{args.full}+{t}{SUF}" for t in TAGS]
EXTRA = [a.strip() + SUF for a in args.extra.split(",") if a.strip()]
ARMS = [FULL] + EXTRA + ABL
for a in ARMS:
    if not H.is_arm(a):
        sys.exit(f"STOP: unknown arm {a}")
STEPS = [s.strip() for s in args.steps.split(",") if s.strip()]


def common():
    c = ["--out", args.out, "--seeds", args.seeds, "--train-epochs", args.train_epochs,
         "--eval-every", args.eval_every, "--train-eval-every", args.train_eval_every,
         "--ref-arm", FULL, "--ref-protocol", "es", "--n-boot", args.n_boot]
    return [str(v) for v in c] + (args.study_args.split() if args.study_args else [])


def study(argv, env=None, logfile=None):
    cmd = [PY, "-u", os.path.join(HERE, "head_arms_study.py")] + [str(a) for a in argv]
    log("$ " + " ".join(cmd[1:]))
    if logfile:
        with open(logfile, "a") as fh:
            return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return subprocess.run(cmd, env=env).returncode


def n_gpus():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def _valid_pkl(fp):
    try:
        import pickle
        with open(fp, "rb") as fh:
            r = pickle.load(fh)
        return isinstance(r, dict) and "meta" in r and "rows" in r
    except Exception:
        return False


def complete(arm):
    for s in args.seeds.split(","):
        d = os.path.join(args.out, "runs", f"{arm}__s{s}")
        if not all(os.path.exists(os.path.join(d, f"fold{f}.pkl")) for f in range(5)):
            return False
    return True


def copy_resume():
    """runs/<arm>__s<seed>/fold*.pkl of every arm (valid files only) and, for the lock step,
    lock/<arm>__es__es+hc/ folders of the table's arms."""
    if not args.resume_from:
        return
    for root in [r.strip() for r in args.resume_from.split(",") if r.strip()]:
        if not os.path.isdir(root):
            log(f"[warn] --resume-from {root}: not a folder (is the dataset attached?)")
            continue
        cands = [root] + glob.glob(os.path.join(root, "**"), recursive=True)
        srcs = [d for d in cands if os.path.isdir(d) and os.path.abspath(d) != os.path.abspath(args.out)
                and (os.path.isdir(os.path.join(d, "runs")) or os.path.isdir(os.path.join(d, "lock")))]
        n = bad = nl = 0
        for d in srcs:
            for rd in glob.glob(os.path.join(d, "runs", "*")):
                dst = os.path.join(args.out, "runs", os.path.basename(rd))
                for fp in glob.glob(os.path.join(rd, "fold*.pkl")):
                    t = os.path.join(dst, os.path.basename(fp))
                    if os.path.exists(t):
                        continue
                    if not _valid_pkl(fp):
                        bad += 1
                        continue
                    os.makedirs(dst, exist_ok=True)
                    shutil.copy(fp, t)
                    n += 1
            for a in ARMS:
                src = os.path.join(d, "lock", f"{a}__es__es+hc")
                dst = os.path.join(args.out, "lock", f"{a}__es__es+hc")
                if os.path.exists(os.path.join(src, "deep_lock_probs_ens.csv")) and not os.path.exists(dst):
                    shutil.copytree(src, dst)
                    nl += 1
        log(f"resume: {n} per-fold files and {nl} lock folders copied from {len(srcs)} folder(s) under "
            f"{root}" + (f"; {bad} unreadable files skipped (those folds are retrained)" if bad else ""))


def status():
    log(f"{'arm':<40} " + " ".join(f"s{s:>6}" for s in args.seeds.split(",")) + "   lock")
    for a in ARMS:
        cells = []
        for s in args.seeds.split(","):
            d = os.path.join(args.out, "runs", f"{a}__s{s}")
            cells.append(f"{sum(os.path.exists(os.path.join(d, f'fold{f}.pkl')) for f in range(5))}/5")
        lk = os.path.exists(os.path.join(args.out, "lock", f"{a}__es__es+hc", "deep_lock_probs_ens.csv"))
        log(f"{a:<40} " + " ".join(f"{c:>7}" for c in cells) + f"   {'yes' if lk else '-'}")


def train_parallel(arms):
    nw = args.workers or max(1, n_gpus())
    nw = max(1, min(nw, len(arms)))
    ng = n_gpus()
    groups = [arms[i::nw] for i in range(nw)]
    procs = []
    for w, g in enumerate(groups):
        env = dict(os.environ)
        if ng > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(w % ng)
        lf = os.path.join(args.out, f"worker_{w}.log")
        procs.append(study(["--stage", "cv", "--no-report", "--arms", ",".join(g),
                            "--time-limit-h", f"{max(left_h() - 0.5, 0.1):.2f}"] + common(),
                           env=env, logfile=lf))
        time.sleep(20)                     # stagger the cache loads
    while any(p.poll() is None for p in procs):
        time.sleep(30)
    for w, p in enumerate(procs):
        log(f"worker {w} exit {p.returncode} (log worker_{w}.log)")


def lock_parallel(arms):
    """--stage lock (es + hc, 3-seed ensemble) for every arm without a lock folder, one process per GPU."""
    nw = max(1, min(args.workers or max(1, n_gpus()), len(arms)))
    ng = n_gpus()
    queue, running, w = list(arms), [], 0
    while queue or running:
        running = [(p, a) for p, a in running if p.poll() is None]
        while queue and len(running) < nw:
            if left_h() < 0.6:
                log("time budget: no new lock runs started; rerun with --resume-from to continue")
                queue = []
                break
            a = queue.pop(0)
            env = dict(os.environ)
            if ng > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(w % ng)
            w += 1
            lf = os.path.join(args.out, f"lock_{a}.log")
            running.append((study(["--stage", "lock", "--arm", a, "--protocol", "es", "--posthoc", "es+hc",
                                   "--lock-seeds", args.seeds] + common(), env=env, logfile=lf), a))
            time.sleep(20)
        time.sleep(15)


# ── main ──────────────────────────────────────────────────────────────────────
copy_resume()
log(f"full model {FULL}; arms {len(ARMS)}; seeds {args.seeds}; steps {STEPS}; out {args.out}")
for a in ARMS:
    log(f"   {a:<40} {H.get_arm(a)['desc']}")
if args.status:
    status()
    sys.exit(0)
if n_gpus() == 0 and not args.allow_cpu and "train" in STEPS and not all(complete(a) for a in ARMS):
    sys.exit("STOP: no GPU visible. Switch the accelerator on (or --allow-cpu for --quick).")

if "train" in STEPS:
    todo = [a for a in ARMS if not complete(a)]
    if todo:
        log(f"train: {len(todo)} arms x seeds {args.seeds}: {todo}")
        train_parallel(todo)
    still = [a for a in ARMS if not complete(a)]
    if still:
        log(f"STOP after the time budget: incomplete {still}. Save this version, attach its output and "
            f"rerun with --resume-from <that output>.")
        status()
        sys.exit(0)

if "ablation" in STEPS:
    rc = study(["--stage", "ablation", "--arms", ",".join(ARMS)] + common())
    log(f"ablation stage exit {rc}; tables in {os.path.join(args.out, 'ablation')}")

if "lock" in STEPS:
    log("[!] lock step: every arm is one more (exploratory) read of the held-out set; disclose it")
    todo = [a for a in ARMS if complete(a) and not os.path.exists(
        os.path.join(args.out, "lock", f"{a}__es__es+hc", "deep_lock_probs_ens.csv"))]
    if todo:
        log(f"lock runs needed: {todo}")
        lock_parallel(todo)
    rc = study(["--stage", "ablation_lock", "--arms", ",".join(ARMS)] + common())
    log(f"lock ablation stage exit {rc}; tables in {os.path.join(args.out, 'ablation_lock')}")

status()
log("finished")
