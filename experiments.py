"""Runs named suites of experiments. Finished runs are skipped, so a suite can be resumed. Adapted from Tore.

Copyright (c) 2026 Yann Souetre. MIT License.

Examples:
  python experiments.py toy --jobs 2          # the toy stage of docs/SPEC.md, section 5 (CPU)
  python experiments.py toy --list            # print the runs without starting them
"""
import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

# Toy stage (docs/SPEC.md, section 5). Small models and a window of 2 tokens, so that the stacked local
# attention reaches 2 tokens (4 for the baseline) and events 5 to 11 tokens apart are out of its reach.
# Sizes and number of steps were fixed on 7 December 2026 from a pilot on T1 with the GRU and the uncoupled
# phase bank only (seed 100, not used here), before any run of this suite.
TOY = ("--T 128 --eval_T 128 --bsz 32 --steps 1500 --d_model 64 --n_low 1 --n_high 1 --block 4 --window 2 "
       "--n_groups 8 --n_drivers 8 --out runs/toy")
TOY_VARIANTS = ["phase", "phase_j0", "sl", "sl_j0", "gru", "gpt_windowed", "phase_frozen", "phase_noown", "clocks"]

SUITES = {
    # Three seeds per variant on T1 (count) and T2 (gcount). Ordered so that every seed is complete before the next.
    "toy": [f"{TOY} --task {t} --variant {v} --seed {s}"
            for s in (0, 1, 2) for t in ("count", "gcount") for v in TOY_VARIANTS],
}


def stem_of(args):
    p = argparse.ArgumentParser()
    for k, d in (("--task", "count"), ("--variant", "phase"), ("--name", ""), ("--seed", "0"), ("--out", "runs")):
        p.add_argument(k, default=d)
    a, _ = p.parse_known_args(shlex.split(args))
    return os.path.join(a.out, f"{a.task.split(':')[0]}_{a.variant}{'_' + a.name if a.name else ''}_s{a.seed}")


def run(args, device, env):
    stem = stem_of(args)
    if not os.path.exists(stem + ".json"):
        print("start", stem, flush=True)
        subprocess.run([sys.executable, "train.py", *shlex.split(args), "--device", device], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    print("done ", stem, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+", choices=sorted(SUITES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    ap.add_argument("--list", action="store_true", help="print the runs and stop")
    a = ap.parse_args()
    jobs = [j for s in a.suites for j in SUITES[s]]
    if a.list:
        print("\n".join(f"{'done ' if os.path.exists(stem_of(j) + '.json') else 'to do'} {stem_of(j)}" for j in jobs))
        return
    env = dict(os.environ)
    if a.jobs > 1:
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")   # otherwise CPU runs fight for the cores
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda j: run(j, a.device, env), jobs))


if __name__ == "__main__":
    main()
