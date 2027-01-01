# mujoco-vecenv-cpp

[![ci](https://github.com/AungKaung1928/mujoco-vecenv-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/mujoco-vecenv-cpp/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](.github/workflows/ci.yml)

Threaded MuJoCo vector environment in C++ that returns the same observations, rewards and flags as the Python reference, bit for bit (6,275 / 6,275 observations), at 1.93x the Python env-steps/s on 8 workers (2.04x in a second run; the timing reference was unstable in both). One exception: on CPUs with AVX-512 the older v1 reward can differ in its last bits.

```mermaid
flowchart LR
    subgraph PY["microduck-rl · Python VecEnv"]
        direction TB
        P0["main process<br/>fork, pickle"]
        P1["env process 1<br/>MicroduckEnv"]
        P2["env process 2"]
        P8["env process 8"]
        P0 -- pipe --> P1
        P0 -- pipe --> P2
        P0 -- pipe --> P8
    end
    subgraph CPP["mujoco-vecenv-cpp · C++ VecEnv"]
        direction TB
        C0["one process<br/>atomic generation counter"]
        C1["thread 1<br/>own mjModel + mjData"]
        C2["thread 2"]
        C8["thread 8"]
        C0 -- shared buffers --> C1
        C0 -- shared buffers --> C2
        C0 -- shared buffers --> C8
    end
    PPO["ppo.py, unchanged<br/>8 envs × 256-step rollouts, 50M steps"]
    PY -- "6,385 env-steps/s at 8 workers" --> PPO
    CPP -- "12,327 env-steps/s at 8 workers<br/>1.9–2.0x, same hour, same box" --> PPO
    PY -. "6,275 / 6,275 observations bit-identical<br/>max abs diff 0.0, 0 info mismatches" .- CPP
```

| method | metric | value | condition |
|---|---|---|---|
| C++ env vs Python env | observations bit-identical | 6,275 / 6,275 (100.00%), max abs diff 0.0e+00, 0 info mismatches | 25 episodes, both reward versions, latency 0/2, noise 0/0.02, two held-out variants, two DR cases, sensor noise off |
| Python processes vs C++ threads | env-steps/s at 8 workers | 6,385 vs 12,327, 1.93x | random actions, same hour, `compare_main.json`; contended rerun 6,668 vs 13,612, 2.04x; the 1-process timing reference drifted by up to 39% and 13% during the two runs, so both are marked unstable: read about 2x |
| C++ sweep, `env` mode | env-steps/s, 1 → 8 threads | 5,639 → 20,287, 3.60x, 45% efficiency | `groundcontact`, reward v2, stable reference |
| C++ sweep, `bare` mode | env-steps/s, 1 → 8 threads | 5,404 → 27,011, 5.00x, 62% efficiency | 10 × `mj_step`, TRENDING verdict, rows reproduced within 1% |
| C++ sustained, 8 threads | plateau band | 13,329–16,238 (22% band), peak 20,829 | 18 × 20 s windows, `env` mode |
| PPO 50M, C++ env | return of 500 · survival | 339.4 ± 2.3 · 0.94 ± 0.06 | 3 training seeds, evaluated on the Python env, 100 episodes × 5 eval seeds; trained with an older v2 reward, its joint-velocity penalty was 21x weaker ([correction](docs/RESULTS.md#ppo-on-the-c-env--measured-2026-09-2930)) |
| PPO 50M, Python env | return of 500 · survival | 348.1 ± 8.1 · 0.87 ± 0.14 | same protocol, current v2 reward |
| PD hold-pose | return of 500 | 175.8 ± 0.2 | baseline, no learning |
| PPO 50M wall-clock | C++ vs Python | 3.1–3.2 h vs 3.8–4.4 h, 1.25x–1.43x | per training seed, same laptop |
| Tests | C++ · Python · CI | 47 cases / 418,539 assertions · 106 tests · ASan+UBSan and TSan | every commit, microduck-rl pinned |

The speed and wall-clock rows were measured from 2026-09-22 to 2026-10-01. On 2026-12-31 `step()` got a lock that makes `close()` safe while a step runs (f623915, one uncontended mutex per step), and it now passes an exception from an env to the caller (0a6f0fa). Both changes together against the build before them, 18 alternated pairs of 10 s windows on 2027-01-01: new / old speed 1.006 on 1 thread (95 % interval 0.987 to 1.042), 1.004 on 2 (0.985 to 1.066), 0.992 on 4 (0.906 to 1.033). No difference is shown; 8 threads were not repeated, and a cost smaller than these intervals would not be seen ([details](docs/RESULTS.md#design)).

## Quick start

Linux, C++17 compiler, CMake ≥ 3.18, Python 3.10 or 3.12 (CI runs both), CPU only. Needs [microduck-rl](https://github.com/AungKaung1928/microduck-rl) next to this repo (the robot meshes are fetched by its script, never committed).

```bash
git clone https://github.com/AungKaung1928/microduck-rl.git   # first time only
git clone <this repo URL>
cd mujoco-vecenv-cpp
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # first time only
(cd ../microduck-rl && ./fetch_assets.sh)   # first time only; load-tests the model, so it needs the active venv
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
./build/vecenv_tests && python -m pytest tests/py -q
python scripts/contract_report.py   # the equality table: max abs diff 0.0, 14 s on one laptop core
```

`./verify.sh` runs the same steps in order. Sanitizer builds, the PPO run and the Python API: [docs/RESULTS.md](docs/RESULTS.md#reproducing).

Memory-safety check: `cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g" -DVECENV_SANITIZE=address,undefined && cmake --build build-san -j2 && ./build-san/vecenv_tests`. On 2026-12-24 the C++ suite, three short rollouts and the Python tests ran under AddressSanitizer and UBSan with no report, and the C++ suite under ThreadSanitizer; the Python command and what this does not cover (the prebuilt MuJoCo library, one test, threads on the Python side) are in [docs/RESULTS.md](docs/RESULTS.md#reproducing).

## How it works

One `mjModel` + `mjData` per environment, N environments on T threads of one process, workers released by an atomic generation counter and writing into shared buffers. A pybind11 module exposes a drop-in `VecEnv`, so microduck-rl's `ppo.py` runs unchanged. Bit equality needed numpy's pairwise mean and libm `pow` reproduced in C++; how each mismatch was found is in [docs/RESULTS.md](docs/RESULTS.md#what-had-to-be-matched-and-how-it-was-found).

## License

MIT. `third_party/doctest/doctest.h` is MIT (Viktor Kirilov). MuJoCo is Apache-2.0, used through its pip wheel. The Microduck model and meshes belong to Pollen Robotics (code Apache-2.0, 3D files CC BY-SA-NC) and are fetched, never redistributed, by microduck-rl.
