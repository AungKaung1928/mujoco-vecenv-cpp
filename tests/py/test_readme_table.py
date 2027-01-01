"""README "At a glance" rows against the committed JSONs they were copied from:
the bit-identity contract (runs/contract.json), Python processes vs C++ threads at
8 workers (runs/compare_main.json, compare_contended.json), the C++ thread sweeps and the
sustained run (runs/bench_cpp_*.json), and the PPO / PD return and survival rows
(runs/ppo_backend_seeds.json)."""
import json
import os
import re

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _load(name):
    with open(os.path.join(REPO, "runs", name)) as f:
        return json.load(f)


def _row(prefix):
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as f:
        for line in f:
            if line.startswith(f"| {prefix} |"):
                return line
    raise AssertionError(f"README row not found: {prefix}")


def test_processes_vs_threads_row():
    r8 = next(r for r in _load("compare_main.json")["rows"] if r["workers"] == 8)
    want = f"{r8['python']:,.0f} vs {r8['cpp']:,.0f}, {r8['ratio']:.2f}x"
    assert want in _row("Python processes vs C++ threads"), want


def test_ppo_rows():
    s = _load("ppo_backend_seeds.json")
    for backend, label in (("cpp", "PPO 50M, C++ env"), ("python", "PPO 50M, Python env")):
        x = s[backend]["summary"]
        want = (f"{x['return_mean']['mean']:.1f} ± {x['return_mean']['sd']:.1f} · "
                f"{x['survival_mean']['mean']:.2f} ± {x['survival_mean']['sd']:.2f}")
        assert want in _row(label), (label, want)
    # the published C++ runs are older than the reward fix; the row must say so until they are repeated
    doc = open(os.path.join(REPO, "docs", "RESULTS.md"), encoding="utf-8").read()
    old, new = (float(re.search(pat, doc).group(1)) for pat in (r"weight as −(2\.0e-3)", r"raised it to −(4\.2e-2)"))
    assert f"{new / old:.0f}x weaker" in _row("PPO 50M, C++ env") and f"{new / old:.0f}x weaker" in doc


def test_pd_row():
    pd = _load("ppo_backend_seeds.json")["pd"]
    want = f"{pd['return_mean']:.1f} ± {pd['seed_std_return']:.1f}"
    assert want in _row("PD hold-pose"), want


def test_contract_row():
    c = _load("contract.json")
    want = (f"{c['bit_identical']:,} / {c['observations']:,} "
            f"({100 * c['bit_identical'] / c['observations']:.2f}%), "
            f"max abs diff {c['obs_max_abs_diff']:.1e}, {c['info_mismatches']} info mismatches | "
            f"{c['episodes']} episodes")
    assert want in _row("C++ env vs Python env"), want
    # the fixed (non-DR) cases' latency and init noise, as the condition cell states them
    fixed = [r for r in c["rows"] if not r["dr"]]
    lat = "/".join(str(x) for x in sorted({r["latency"] for r in fixed}))
    noise = "/".join(f"{x:g}" for x in sorted({r["init_noise"] for r in fixed}))
    assert f"latency {lat}, noise {noise}," in _row("C++ env vs Python env"), (lat, noise)


def test_contended_rerun_in_the_processes_vs_threads_row():
    r8 = next(r for r in _load("compare_contended.json")["rows"] if r["workers"] == 8)
    drift = [_load(f)["worst_ref_drift"] for f in ("compare_main.json", "compare_contended.json")]
    assert not any(_load(f)["stable"] for f in ("compare_main.json", "compare_contended.json"))
    assert (f"drifted by up to {100 * drift[0]:.0f}% and {100 * drift[1]:.0f}% during the two runs, "
            "so both are marked unstable") in _row("Python processes vs C++ threads")
    want = f"contended rerun {r8['python']:,.0f} vs {r8['cpp']:,.0f}, {r8['ratio']:.2f}x"
    assert want in _row("Python processes vs C++ threads"), want


def _sweep(name):
    rows = {r["threads"]: r for r in _load(name)["rows"]}
    return (f"{rows[1]['env_steps_per_s']:,.0f} → {rows[8]['env_steps_per_s']:,.0f}, "
            f"{rows[8]['speedup']:.2f}x, {100 * rows[8]['efficiency']:.0f}% efficiency")


def test_cpp_sweep_rows():
    assert _sweep("bench_cpp_env_main.json") in _row("C++ sweep, `env` mode")
    bare = _row("C++ sweep, `bare` mode")
    assert _sweep("bench_cpp_bare_main.json") in bare
    assert _load("bench_cpp_bare_main.json")["trending"] and "TRENDING verdict" in bare


def test_sustained_row():
    s = _load("bench_cpp_sustained.json")
    band = 100 * (s["band_high"] - s["band_low"]) / s["band_low"]
    want = (f"{s['band_low']:,.0f}–{s['band_high']:,.0f} ({band:.0f}% band), peak {s['peak']:,.0f} | "
            f"{len(s['rates'])} × {s['window_s']} s windows")
    assert want in _row(f"C++ sustained, {s['sustained_threads']} threads"), want


def test_cpp_case_count():
    """The C++ case count README.md and docs/RESULTS.md state is the number of TEST_CASEs in tests/cpp."""
    import glob
    import re
    n = sum(len(re.findall(r"^TEST_CASE\(", open(f, encoding="utf-8").read(), re.M))
            for f in glob.glob(os.path.join(REPO, "tests", "cpp", "*.cpp")))
    readme = ""
    for doc in ("README.md", os.path.join("docs", "RESULTS.md")):
        with open(os.path.join(REPO, doc), encoding="utf-8") as f:
            readme += f.read()
    for claim in (f"{n} cases /", f"{n} C++ cases", f"doctest, {n} cases"):
        assert claim in readme, claim


def test_cpp_sanitizer_case_count():
    """RESULTS.md's sanitizer-job count is the TEST_CASEs outside the plain-build-only blocks."""
    import glob
    import re
    guard = re.compile(r"^#if !defined\(__SANITIZE_ADDRESS__\).*?^#endif", re.M | re.S)
    n = sum(len(re.findall(r"^TEST_CASE\(", guard.sub("", open(f, encoding="utf-8").read()), re.M))
            for f in glob.glob(os.path.join(REPO, "tests", "cpp", "*.cpp")))
    with open(os.path.join(REPO, "docs", "RESULTS.md"), encoding="utf-8") as f:
        assert f"({n} there:" in f.read(), n


def test_headline_sentence():
    """The one-line summary under the title repeats two table numbers; it must move with them."""
    c = _load("contract.json")
    r8 = next(r for r in _load("compare_main.json")["rows"] if r["workers"] == 8)
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as f:
        head = " ".join(next(p for p in f.read().split("\n\n") if p.startswith("Threaded MuJoCo")).split())
    rc = next(r for r in _load("compare_contended.json")["rows"] if r["workers"] == 8)
    assert (f"bit for bit ({c['bit_identical']:,} / {c['observations']:,} observations), at {r8['ratio']:.2f}x the Python "
            f"env-steps/s on 8 workers ({rc['ratio']:.2f}x in a second run; the timing reference was unstable in both)") in head, head


def test_results_key_points():
    """docs/RESULTS.md key points: Welch test, survival spans, seed-0 gap, 8-worker efficiency."""
    with open(os.path.join(REPO, "docs", "RESULTS.md"), encoding="utf-8") as f:
        text = " ".join(f.read().split())
    s = _load("ppo_backend_seeds.json")
    t = s["cpp_minus_python"]["return_mean"]
    assert f"(Welch t {t['t']:.1f}, df {t['df']:.1f})".replace("-", "−") in text
    up = [v for b in ("cpp", "python") for v in s[b]["summary"]["upright_mean"]["values"]]
    assert f"Upright fraction is {min(up):.2f}–{max(up):.2f} for all six policies." in text
    hp = sorted(100 * v for b in ("cpp", "python") for v in s[b]["summary"]["height_p50"]["values"])
    assert f"Median trunk height is {hp[0]:.1f}–{hp[4]:.1f} cm for five" in text and hp[5] - hp[4] > 1
    ph = s["python"]["summary"]["height_p50"]["values"]
    assert f"Python seed {ph.index(max(ph))} holds {100 * max(ph):.1f} cm, the one policy that found a taller posture" in text
    svp = s["python"]["summary"]["survival_mean"]
    svc = s["cpp"]["summary"]["survival_mean"]
    assert f"the Python seeds span {svp['min']:.2f}–{svp['max']:.2f} and the C++ seeds {svc['min']:.2f}–{svc['max']:.2f}." in text
    assert f"With one seed each it read {svc['values'][0]:.2f} against {svp['values'][0]:.2f}," in text
    ev = _load("eval_v2cpp_groundcontact.json")["learned"]   # the Python eval file lives in microduck-rl
    assert (f"({ev['n_episodes']} episodes, standard errors "
            f"{ev['survival_std'] / ev['n_episodes'] ** 0.5:.3f} and") in text
    rc, rp = s["cpp"]["summary"]["return_mean"], s["python"]["summary"]["return_mean"]
    assert (f"score {rc['mean']:.1f} ± {rc['sd']:.1f} of 500 on the Python env, against "
            f"{rp['mean']:.1f} ± {rp['sd']:.1f} for the policies trained there") in text
    ss = sorted(s[b]["summary"]["survival_mean"]["sd"] for b in ("cpp", "python"))
    rs = sorted(s[b]["summary"]["return_mean"]["sd"] for b in ("cpp", "python"))
    assert f"(survival sd {ss[0]:.2f}–{ss[1]:.2f}, return sd {rs[0]:.0f}–{rs[1]:.0f} over seeds)" in text
    be = _load("bench_cpp_env_main.json")
    assert be["stable"] and (f"`runs/bench_cpp_env_main.json`, {be['timestamp'][11:16]}, freshly rebooted, 1-min load {be['load1']:.2f}, "
                             f"reference drift within {100 * abs(be['worst_ref_drift']):.1f}%, **stable**.") in text
    bt = _load("bench_cpp_bare_main.json")
    rt = bt["ref_trend"]
    assert bt["trending"] and rt["direction"] == "rising"
    assert (f"the single-thread reference rose {100 * rt['span']:.1f}% across "
            f"{['zero', 'one', 'two', 'three', 'four'][rt['run']]} consecutive windows") in text
    sm = s["cpp_minus_python"]["survival_mean"]
    assert (f"C++ minus Python, Welch over training seeds: return {t['diff']:.1f} (t {t['t']:.1f}, df {t['df']:.1f}), "
            f"survival {sm['diff']:+.2f} (t {sm['t']:.2f}, df {sm['df']:.1f}).").replace("-", "−") in text
    sv = {b: s[b]["summary"]["survival_mean"] for b in ("cpp", "python")}
    assert (f"three seeds span {sv['cpp']['min']:.2f}–{sv['cpp']['max']:.2f} (C++) and "
            f"{sv['python']['min']:.2f}–{sv['python']['max']:.2f} (Python)") in text
    assert f"{sv['cpp']['values'][0]:.2f} vs {sv['python']['values'][0]:.2f} survival" in text
    r8 = next(r for r in _load("compare_main.json")["rows"] if r["workers"] == 8)
    assert f"efficiency at 8 is {100 * r8['cpp_efficiency']:.0f}% under the Python-driven protocol" in text
    assert f"({100 * r8['python_efficiency']:.0f}% under the same Python-driven protocol)" in text
    assert f"(Python processes {100 * r8['python_efficiency']:.0f}% in the same runs)" in text
    c = _load("contract.json")
    assert (f"{c['bit_identical']:,} of {c['observations']:,} observations, every reward and every flag match "
            f"across {c['episodes']} episodes") in text
    nd = [r for r in c["rows"] if not r["dr"]]
    lat, noi = sorted({r["latency"] for r in nd}), sorted({r["init_noise"] for r in nd})
    assert len({r["kw"]["reward"] for r in c["rows"]}) == 2
    assert (f"The {c['episodes']} episodes cover both reward versions, latency {lat[0]} and {lat[1]}, "
            f"initial noise {noi[0]:g} and {noi[1]:g}") in text
    assert f"one core, 14 s on the laptop (2026-11-23). MuJoCo {c['mujoco']}," in text   # version the contract ran on
    sc = [r["kw"] for r in c["rows"] if "action_scale" in r["kw"]][0]
    assert f"action scale of {float(sc['action_scale']):g} with {['zero', 'one', 'two', 'three', 'four', 'five'][int(sc['n_pushes'])]} pushes" in text
    assert (f"| {c['episodes']} | {c['observations']:,} | {c['bit_identical']:,} "
            f"({100 * c['bit_identical'] / c['observations']:.2f}%) |") in text
    dr = sorted({(r["latency"], round(r["init_noise"], 3)) for r in c["rows"] if r["dr"]})
    assert (f"two DR cases with injected factors (latency {dr[0][0]} and {dr[1][0]}, "
            f"initial noise {dr[0][1]} and {dr[1][1]})") in text
    import numpy as np
    assert f"the float32 `OBS_SCALE` ({float(np.float32(0.05))})" in text
    rc = next(r for r in _load("compare_contended.json")["rows"] if r["workers"] == 8)
    assert f"({r8['ratio']:.2f}x, {rc['ratio']:.2f}x contended)" in text
    e8 = next(r for r in _load("bench_cpp_env_main.json")["rows"] if r["threads"] == 8)
    assert text.count(f"{100 * e8['efficiency']:.0f}% in the pure C++ sweep") == 2   # key point and section text
    b1 = _load("ppo_backend_compare.json")["cpp"]["blocks"][1]
    assert f"(clip fraction {b1['clipfrac_mean']:.2f}, KL spike to {b1['approx_kl_max']:.0f})" in text
    assert f"the clip fraction climbed to {b1['clipfrac_mean']:.2f} and the KL spiked to {b1['approx_kl_max']:.0f} in the second block" in text
    assert f"{r8['cpp']:,.0f} vs {r8['python']:,.0f} env-steps/s at 8 workers ({r8['ratio']:.2f}x" in text
    x = {b: s[b]["summary"]["return_mean"] for b in ("cpp", "python")}
    assert (f"score {x['cpp']['mean']:.1f} ± {x['cpp']['sd']:.1f} against "
            f"{x['python']['mean']:.1f} ± {x['python']['sd']:.1f} (Welch") in text


def test_diagram_numbers():
    """The mermaid diagram repeats the 8-worker rates, the ratio range and the contract count."""
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    r8 = next(r for r in _load("compare_main.json")["rows"] if r["workers"] == 8)
    rc = next(r for r in _load("compare_contended.json")["rows"] if r["workers"] == 8)
    c = _load("contract.json")
    assert f'"{r8["python"]:,.0f} env-steps/s at 8 workers"' in readme
    assert f'"{r8["cpp"]:,.0f} env-steps/s at 8 workers<br/>{r8["ratio"]:.1f}–{rc["ratio"]:.1f}x' in readme
    assert (f'"{c["bit_identical"]:,} / {c["observations"]:,} observations bit-identical<br/>'
            f'max abs diff {c["obs_max_abs_diff"]}, {c["info_mismatches"]} info mismatches"') in readme
    assert f"# the equality table: max abs diff {c['obs_max_abs_diff']}," in readme


def test_python_test_count():
    """The Python test count README.md and docs/RESULTS.md state is what pytest collects."""
    import re
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "pytest", os.path.join(REPO, "tests", "py"), "--collect-only",
                          "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, cwd=REPO).stdout
    n = int(re.search(r"^(\d+) tests? collected", out, re.M).group(1))
    readme = ""
    for doc in ("README.md", os.path.join("docs", "RESULTS.md")):
        with open(os.path.join(REPO, doc), encoding="utf-8") as f:
            readme += f.read()
    for claim in (f"· {n} tests ·", f"{n} Python tests", f"`pytest tests/py`, {n} tests"):
        assert claim in readme, claim


def _results():
    with open(os.path.join(REPO, "docs", "RESULTS.md"), encoding="utf-8") as f:
        return f.read().splitlines()


def test_results_processes_vs_threads_table():
    """docs/RESULTS.md sweep table, one row per worker count, from runs/compare_main.json."""
    lines = _results()
    for r in _load("compare_main.json")["rows"]:
        want = (f"| {r['workers']} | {r['python']:,.0f} | {r['cpp']:,.0f} | {r['ratio']:.2f}x | "
                f"{100 * r['cpp_efficiency']:.0f}% |")
        assert want in lines, want


def test_results_per_seed_table():
    """docs/RESULTS.md per-seed PPO table and its mean row, from runs/ppo_backend_seeds.json."""
    lines = _results()
    s = _load("ppo_backend_seeds.json")
    for c, p in zip(s["cpp"]["policies"], s["python"]["policies"]):
        assert c["seed"] == p["seed"]
        want = (f"| {c['seed']} | {c['return_mean']:.1f} ± {c['seed_std_return']:.1f} | {c['survival_mean']:.3f} | "
                f"{p['return_mean']:.1f} ± {p['seed_std_return']:.1f} | {p['survival_mean']:.3f} |")
        assert want in lines, want
    x = {b: s[b]["summary"] for b in ("cpp", "python")}
    want = ("| **mean ± sd over seeds** | " + " | ".join(
        f"**{x[b]['return_mean']['mean']:.1f} ± {x[b]['return_mean']['sd']:.1f}** | "
        f"**{x[b]['survival_mean']['mean']:.2f} ± {x[b]['survival_mean']['sd']:.2f}**" for b in ("cpp", "python")) + " |")
    assert want in lines, want


def test_results_final_eval_table():
    """docs/RESULTS.md final-evaluation table (seed-0 policies, PD baseline) from runs/ppo_backend_seeds.json.
    The PD pushes count is not in the JSON and stays untied."""
    lines = _results()
    s = _load("ppo_backend_seeds.json")
    for backend, label in (("cpp", "| `runs/ppo_v2cpp.pt` | C++ env |"),
                           ("python", "| microduck-rl `runs/ppo_v2.pt` | Python env |")):
        p = s[backend]["policies"][0]
        assert p["seed"] == 0
        want = (f"{label} {p['return_mean']:.1f} ± {p['seed_std_return']:.1f} | {p['survival_mean']:.2f} | "
                f"{p['upright_mean']:.2f} | {100 * p['height_p50']:.1f} cm | {p['pushes_unrecoverable']} |")
        assert want in lines, want
    pd = s["pd"]
    want = f"| PD hold-pose | — | {pd['return_mean']:.1f} ± {pd['seed_std_return']:.1f} | {pd['survival_mean']:.2f} | — | — |"
    assert any(l.startswith(want) for l in lines), want


def test_results_cpp_sweep_tables():
    """docs/RESULTS.md pure C++ sweeps (env and bare mode), every row and the run's time and load."""
    text = "\n".join(_results())
    for name in ("bench_cpp_env_main.json", "bench_cpp_bare_main.json"):
        b = _load(name)
        assert f"`runs/{name}`, {b['timestamp'][11:16]}, freshly rebooted, 1-min load {b['load1']:.2f}" in text, name
        for r in b["rows"]:
            want = (f"| {r['threads']} | {r['env_steps_per_s']:,.0f} | {r['per_thread']:,.0f} | {r['speedup']:.2f}x | "
                    f"{100 * r['efficiency']:.0f}% | {100 * r['ref_drift']:+.1f}% |").replace("-", "−")
            assert want in text, want


def test_results_training_blocks_table():
    """docs/RESULTS.md training-curve table, one row per 12.5M-step block, from runs/ppo_backend_compare.json.
    KL mean to 2 significant digits; KL max to 0.1 when >= 1, else 0.01 (the table once said 25.1 for 25.047)."""
    lines = _results()
    d = _load("ppo_backend_compare.json")

    def mx(v):
        return f"{v:.1f}" if v >= 1 else f"{v:.2f}"

    for c, p in zip(d["cpp"]["blocks"], d["python"]["blocks"]):
        assert c["steps"] == p["steps"]
        want = (f" | {c['return50_mean']:.1f} / {p['return50_mean']:.1f} | {c['clipfrac_mean']:.2f} / {p['clipfrac_mean']:.2f} | "
                f"{c['approx_kl_mean']:.2g} ({mx(c['approx_kl_max'])}) | {p['approx_kl_mean']:.2g} ({mx(p['approx_kl_max'])}) | "
                f"{c['rate_mean']:,.0f} / {p['rate_mean']:,.0f} |")
        label = f"| {c['steps'][0] / 1e6:g}–{c['steps'][1] / 1e6:g}M"
        assert any(l.startswith(label) and l.endswith(want) for l in lines), (label, want)
    r = [c["rate_mean"] / p["rate_mean"] for c, p in zip(d["cpp"]["blocks"], d["python"]["blocks"])]
    text = " ".join(" ".join(lines).split())
    assert (f"The gain is {min(r[:2]):.2f}–{max(r[:2]):.2f}x while every update runs its full 5 epochs, "
            f"and {min(r[2:]):.2f}–{max(r[2:]):.2f}x once the KL stop") in text


def test_results_sustained_table():
    """docs/RESULTS.md sustained run: every window rate, run time, and the peak / trough / recovery sentence."""
    text = " ".join("\n".join(_results()).split())
    s = _load("bench_cpp_sustained.json")
    r = s["rates"]
    assert f"`runs/bench_cpp_sustained.json`, {s['timestamp'][11:16]}, `env` mode" in text
    assert "| env-steps/s | " + " | ".join(f"{x:,.0f}" for x in r) + " |" in text
    lo = min(range(len(r)), key=r.__getitem__)
    hi = max(range(lo, len(r)), key=r.__getitem__)
    assert (f"Peak {max(r):,.0f}, a monotonic fall to {r[lo]:,.0f} at window {lo}, "
            f"a climb to {r[hi]:,.0f} at window {hi}") in text
    pk = r.index(max(r))
    assert all(a >= b for a, b in zip(r[pk:lo], r[pk + 1:lo + 1]))     # "monotonic fall" from peak to trough


def test_ppo_wall_clock_copies_match_results_seconds():
    """README and RESULTS hour / speed-up ranges come from the per-seed seconds in RESULTS.md."""
    import re
    res = open(os.path.join(REPO, "docs", "RESULTS.md")).read()
    readme = open(os.path.join(REPO, "README.md")).read()
    cpp0 = int(re.search(r"\*\*Wall-clock for 50M steps:\*\* ([\d,]+) s", res).group(1).replace(",", ""))
    py0 = int(re.search(r"That is about ([\d,]+) s", res).group(1).replace(",", ""))
    m = re.search(r"C\+\+ ([\d,]+) s and ([\d,]+) s\s*\n?\(.*?\), Python ([\d,]+) s and ([\d,]+) s", res, re.S)
    c1, c2, p1, p2 = (int(g.replace(",", "")) for g in m.groups())
    cpp, py = [cpp0, c1, c2], [py0, p1, p2]
    h = lambda xs: f"{min(xs) / 3600:.1f}–{max(xs) / 3600:.1f} h"
    ratios = [p / c for p, c in zip(py, cpp)]
    r = f"{min(ratios):.2f}x–{max(ratios):.2f}x"
    assert f"{h(cpp)} vs {h(py)}, {r}" in readme
    assert f"in {h(cpp)} against {h(py)}. The C++ runs" in res and f"The end-to-end gain is {r}" in res
    assert f"in about {h(cpp)}\nper run against {h(py)}." in res
    assert f"0.{round(100 * cpp0 / py0)} of" in res


def _flat():
    return " ".join("\n".join(_results()).split())


def test_results_two_comparison_runs():
    """docs/RESULTS.md: how far the contended rerun is from the main one, row by row (it once said within 10%)."""
    main, second = ({r["workers"]: r for r in _load(f"compare_{n}.json")["rows"]} for n in ("main", "contended"))
    up = {k: {w: f"{100 * (second[w][k] / main[w][k] - 1):.0f}%" for w in (2, 4, 8)} for k in ("python", "cpp")}
    a, b = ({w: f"{x[w]['ratio']:.2f}x" for w in (2, 4, 8)} for x in (main, second))
    p, c = up["python"], up["cpp"]
    text = _flat()
    for want in (
        f"gave 8 workers {second[8]['python']:,.0f} vs {second[8]['cpp']:,.0f}, a {b[8]} ratio.",
        f"at 8 workers (Python +{p[8]}, C++ +{c[8]} in this one) but not at 2 and 4, where the Python rows are {p[2]} and "
        f"{p[4]} higher and the C++ rows {c[2]} and {c[4]}: the ratio moves from {a[2]} to {b[2]} at 2 workers, "
        f"from {a[4]} to {b[4]} at 4 and from {a[8]} to {b[8]} at 8.",
        f"the ratio was {a[8]} and {b[8]} at 8 workers and moved between {min(a[2], a[4], b[2], b[4])} and "
        f"{max(a[2], a[4], b[2], b[4])} at 2 and 4",
        f"(scatter up to {100 * _load('compare_main.json')['worst_ref_drift']:.0f}% between windows)",
    ):
        assert want in text, want


def test_results_sweep_prose():
    """docs/RESULTS.md: the sentences under the env, bare and sustained tables."""
    env, bare, warm = (_load(f"bench_cpp_{n}.json") for n in ("env_main", "bare_main", "bare_chained"))
    s = _load("bench_cpp_sustained.json")
    r, last = s["rates"], sum(s["rates"][-3:]) / 3
    text = _flat()
    for want in (
        f"{100 * env['rows'][-1]['efficiency']:.0f}% at 8 threads is close to what the Python",
        f"rose {100 * bare['ref_trend']['span']:.1f}% across three consecutive windows",
        " / ".join(f"{x['env_steps_per_s']:,.0f}" for x in warm["rows"]) + " (`runs/bench_cpp_bare_chained.json`): "
        f"{100 * (1 - warm['rows'][-1]['env_steps_per_s'] / bare['rows'][-1]['env_steps_per_s']):.0f}% down at 8 threads",
        f"({100 * bare['rows'][-1]['efficiency']:.0f}% against {100 * env['rows'][-1]['efficiency']:.0f}% at 8 threads)",
        f"The 1-thread bare row ({bare['baseline']:,.0f}) sits *below* the 1-thread env row ({env['baseline']:,.0f})",
        f"and {r[-1]:,.0f} at the end. Plateau over the last six windows **{min(r[-6:]):,.0f} to {max(r[-6:]):,.0f}, "
        f"a {100 * (max(r[-6:]) / min(r[-6:]) - 1):.0f}% band**; last three windows average {last:,.0f}, "
        f"{100 * (1 - last / max(r)):.0f}% under the peak.",
    ):
        assert want in text, want


def test_step_lock_speed_comparison():
    """The new / old speed ratios of bench/ab.py, medians and intervals computed again from the raw rates."""
    from math import comb
    from statistics import median
    readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
    doc = open(os.path.join(REPO, "docs", "RESULTS.md"), encoding="utf-8").read()

    def middle(x):
        x, n = sorted(x), len(x)
        k = max(k for k in range(1, n // 2) if 1 - 2 * sum(comb(n, i) for i in range(k)) / 2 ** n >= 0.95)
        return median(x), x[k - 1], x[n - k]

    d = _load("ab_lock_and_errors.json")
    assert (d["a"], d["b"], d["pairs"], d["seconds"]) == ("ed4456d", "0a6f0fa", 18, 10)
    assert [r["threads"] for r in d["rows"]] == [1, 2, 4]
    said = []
    for r in d["rows"]:
        ratios = [b / a for a, b in zip(r["rates_a"], r["rates_b"])]
        assert len(ratios) == 18
        for x in (ratios, ratios[5:]):                                  # all pairs, and without the first five
            med, low, high = middle(x)
            assert low <= 1 <= high                                     # "no difference is shown"
        said.append("{:.3f} {:.3f} {:.3f}".format(*middle(ratios)).split())
    busy = [int(w.split("(")[1].split("%")[0]) for w in d["busy_processes"]]
    assert f"{len(busy)} of the {3 * 2 * 18} windows started while another program used {min(busy)} to {max(busy)} % of one core" in doc
    one, two, four = said
    assert (f"new / old speed {one[0]} on 1 thread (95 % interval {one[1]} to {one[2]}), {two[0]} on 2 ({two[1]} to {two[2]}), "
            f"{four[0]} on 4 ({four[1]} to {four[2]})") in readme
    for m, lo, hi in said:
        assert f"{m} ({lo} to {hi})" in doc
