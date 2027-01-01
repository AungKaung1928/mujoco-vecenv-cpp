# Issues to open on GitHub

One block per issue: title, then body. This list was written at the first commit (2026-09-22), before
anything was measured. Four of its items are done, with the results in [RESULTS.md](RESULTS.md):

- the sweep at 1, 2, 4 and 8 threads, `env` and `bare` (2026-09-22)
- the sustained run and its plateau band (2026-09-22)
- Python processes against C++ threads in the same hour (2026-09-22): 1.93x at 8 workers
- the 50M-step PPO run on this backend, three training seeds (2026-09-29 to 10-01)

Open:

---

**Repeat the C++ PPO runs with the corrected reward weight**

The three published C++ runs trained with the old v2 joint-velocity weight (−2.0e-3, today −4.2e-2; correction of
2026-11-21 in RESULTS.md). Until they are repeated, the comparison with the Python-trained policies also compares
two rewards. About 3.1–3.2 h per seed on the laptop.

---

**numpy-equivalent seeding, or decide not to**

Same integer seed, different push schedule than the Python env. Full
equivalence needs SeedSequence, numpy's `choice` without replacement and its
ziggurat normal. The contract test does not need it (it injects the draw).
Decide whether a training-run replay across backends is worth ~400 lines.

---

**Offscreen rendering through the MuJoCo C API**

Image observations in C++ (`mjr_*`, EGL or OSMesa). Deferred: the arm repos
are the ones that consume images, and on the laptop this was written on only
GLFW through WSLg works. Needs a machine with a working EGL first.

---

**Second robot behind the same interface**

`EnvConfig` and `Env` are Microduck-shaped (14 actuators, STAND keyframe,
trunk_base). so-arm100-sim's tasks are the next candidate; the threading
layer is already model-agnostic.
