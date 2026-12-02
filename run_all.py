"""Train all 9 runs (3 variants x 3 seeds) in parallel, then evaluate and plot.

    uv run python run_all.py --jobs 9

Writes runs/<variant>/seed<n>/{model.zip,monitor.csv}, results/eval_returns.csv,
results/summary.{csv,md}, results/learning_curves.png, results/timings.csv and
results/machine.json (CPU and settings the timings were measured with).

--variants/--seeds/--steps/--runs-dir/--results-dir exist for quick smoke tests;
the defaults are the real experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from pendulum_sac import evaluate, plot
from pendulum_sac.envs import VARIANTS
from pendulum_sac.train import RUNS_DIR, TOTAL_STEPS, TRAIN_SEEDS, train

RESULTS_DIR = Path("results")
MAX_JOBS = len(VARIANTS) * len(TRAIN_SEEDS)


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=min(MAX_JOBS, os.cpu_count() or 1),
                   help="training runs in parallel (default: number of CPUs, at most 9)")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(TRAIN_SEEDS))
    p.add_argument("--steps", type=int, default=TOTAL_STEPS)
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = p.parse_args()
    results_dir = Path(a.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(v, s) for v in a.variants for s in a.seeds]
    print(f"Training {len(jobs)} runs x {a.steps:,} steps, {a.jobs} in parallel ...", flush=True)
    run_seconds: dict[tuple[str, int], float] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures = {pool.submit(train, v, s, a.steps, a.runs_dir): (v, s) for v, s in jobs}
        for f in as_completed(futures):
            v, s = futures[f]
            run_seconds[(v, s)] = f.result()
            print(f"  done: {v} seed {s} in {run_seconds[(v, s)] / 60:.1f} min "
                  f"({time.perf_counter() - t0:.0f} s since start)", flush=True)
    timings = [(f"train {v} seed {s}", run_seconds[(v, s)]) for v, s in jobs]
    timings.append((f"train all {len(jobs)} runs (wall clock, --jobs {a.jobs})", time.perf_counter() - t0))

    print("Evaluating ...", flush=True)
    t = time.perf_counter()
    summary = evaluate.main(a.runs_dir, results_dir)
    n_eval = len(evaluate.EVAL_SEEDS)
    timings.append((f"evaluate (all agents + random, {n_eval} episodes each)", time.perf_counter() - t))

    print("Plotting ...", flush=True)
    t = time.perf_counter()
    plot.main(a.runs_dir, results_dir)
    timings.append(("plot", time.perf_counter() - t))
    timings.append(("total", time.perf_counter() - t0))

    pd.DataFrame(timings, columns=["step", "seconds"]).round(1).to_csv(results_dir / "timings.csv", index=False)
    machine = {
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "jobs": a.jobs,
        "torch_threads_per_run": 1,
        "steps_per_run": a.steps,
    }
    (results_dir / "machine.json").write_text(json.dumps(machine, indent=2) + "\n", encoding="utf-8")

    print()
    print(evaluate.to_markdown(summary))
    print(pd.read_csv(results_dir / "timings.csv").to_string(index=False))


if __name__ == "__main__":
    main()
