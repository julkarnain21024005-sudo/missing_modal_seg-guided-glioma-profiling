"""
stage_runner.py - helper of the release's stage dispatchers (preprocess.py, eval_segmentation.py,
build_inputs.py). Runs the evaluated scripts unchanged, one subprocess each, with PYTHONPATH set to
src/core + the stage folder, and stops at the first failure. Paths come from the environment
(source configs/paths.env first); a missing variable stops the run before anything starts.
"""
import os
import shlex
import subprocess
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def need(*names):
    miss = [n for n in names if not os.environ.get(n)]
    if miss:
        sys.exit(f"STOP: environment variables not set: {', '.join(miss)} "
                 f"(cp configs/paths.env.example configs/paths.env, edit it, then: source configs/paths.env)")
    return [os.environ[n] for n in names]


def run(stage_dir, argv, dry=False):
    """Run `python <argv>` inside src/<stage_dir>."""
    cwd = os.path.join(SRC, stage_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(SRC, "core"), cwd] +
                                        ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    cmd = [sys.executable, "-u"] + [str(a) for a in argv]
    print(f"\n[{stage_dir}] $ {' '.join(shlex.quote(c) for c in cmd[1:])}", flush=True)
    if dry:
        return
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if r.returncode:
        sys.exit(f"STOP: {argv[0]} exited with {r.returncode}")
