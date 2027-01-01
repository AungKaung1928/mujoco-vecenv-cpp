#!/usr/bin/env python3
"""Two builds of bench_vecenv, alternated window by window: did a change cost speed?

The speed of this laptop moves by several per cent within an hour, so a new run against an old
file cannot show a small cost. Here every window of build A has a window of build B right next
to it (A B, then B A, ...), and only the ratio inside a pair is used.

Rule, fixed before the first run: per thread count the median of the ratios B / A with its
distribution-free interval (order statistics, at least 95 %). Interval contains 1 = no difference shown.

    nice -n 10 python bench/ab.py --a OLD/build/bench_vecenv --b NEW/build/bench_vecenv \
        --label-a ed4456d --label-b 0a6f0fa --threads 1 2 4 --pairs 18 --seconds 10 --tag lock_and_errors
"""
import argparse
import datetime
import json
import math
import os
import statistics
import subprocess
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def window(exe, threads, seconds):
    """One timed window of the full environment: env-steps/s and the other processes that were busy at its start."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "w.json")
        subprocess.run([exe, "--threads", str(threads), "--seconds", str(seconds), "--ref-seconds", "0.5", "--out", out],
                       check=True, stdout=subprocess.DEVNULL, cwd=REPO)
        with open(out) as f:
            r = json.load(f)
    # the load average is this script's own after the first window, so only the per-process check counts
    return r["rows"][0]["env_steps_per_s"], [w for w in r["startup_warnings"] if w.startswith("CPU in use")]


def median_interval(x, level=0.95):
    """(median, low, high, coverage): the narrowest symmetric pair of order statistics that covers the median."""
    x, n = sorted(x), len(x)
    tail, k = 0.0, 0                       # k values are dropped on each side
    while k < n // 2 and 2 * (tail + math.comb(n, k) / 2 ** n) <= 1 - level:
        tail += math.comb(n, k) / 2 ** n
        k += 1
    if k == 0:
        raise SystemExit(f"{n} pairs are too few for a {level:.0%} interval")
    return statistics.median(x), x[k - 1], x[n - k], 1 - 2 * tail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", required=True)
    ap.add_argument("--label-b", required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--pairs", type=int, default=18)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    exe = {"a": os.path.abspath(a.a), "b": os.path.abspath(a.b)}
    load1 = os.getloadavg()[0]
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rates = {t: {"a": [], "b": []} for t in a.threads}
    busy = []
    for p in range(a.pairs):
        for t in a.threads:
            for side in ("ab" if p % 2 == 0 else "ba"):
                rate, warn = window(exe[side], t, a.seconds)
                rates[t][side].append(rate)
                busy += warn
            print(f"pair {p:2d}  {t} threads  {rates[t]['a'][-1]:8,.0f}  {rates[t]['b'][-1]:8,.0f}  "
                  f"{rates[t]['b'][-1] / rates[t]['a'][-1]:.4f}", flush=True)
    rows = []
    for t in a.threads:
        ratios = [b / x for x, b in zip(rates[t]["a"], rates[t]["b"])]
        med, lo, hi, cover = median_interval(ratios)
        rows.append({"threads": t, "median_a": statistics.median(rates[t]["a"]), "median_b": statistics.median(rates[t]["b"]),
                     "ratio": med, "low": lo, "high": hi, "coverage": cover, "difference_shown": not lo <= 1 <= hi,
                     "rates_a": rates[t]["a"], "rates_b": rates[t]["b"]})
        print(f"{t} threads: B / A = {med:.4f} ({lo:.4f} to {hi:.4f})")
    out = os.path.join(REPO, "runs", f"ab_{a.tag}.json")
    with open(out, "w") as f:
        json.dump({"started": started, "ended": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "a": a.label_a, "b": a.label_b, "pairs": a.pairs, "seconds": a.seconds, "load1_at_start": load1,
                   "cpus_allowed": len(os.sched_getaffinity(0)), "busy_processes": busy, "rows": rows}, f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
