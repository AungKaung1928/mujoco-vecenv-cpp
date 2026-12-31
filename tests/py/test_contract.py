"""C++ Env == Python MicroduckEnv, to the bit: observations, rewards, reward terms, trunk height, upright cosine
and flags. One term, the v1 height term, may be one rounding step off: contract.mismatches says why."""
import numpy as np
import pytest

from vecenv_cpp import contract


def _run(py, kw, seed, dr):
    r = contract.compare_episode(py, kw, seed, dr=dr)
    assert contract.mismatches(r) == [], r
    assert r["done_py"] and r["done_cpp"]
    return r


@pytest.mark.parametrize("kw", contract.CASES, ids=lambda k: "-".join(f"{a}={b}" for a, b in k.items()))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_episode_matches_python(py, cpp, kw, seed):
    _run(py, kw, seed, dr=False)


@pytest.mark.parametrize("kw", contract.DR_CASES, ids=lambda k: "-".join(f"{a}={b}" for a, b in k.items()))
@pytest.mark.parametrize("seed", [3, 4])
def test_episode_matches_python_under_domain_randomisation(py, cpp, kw, seed):
    r = _run(py, kw, seed, dr=True)
    assert r["latency"] in (0, 1, 2)
    assert r["init_noise"] > 0.02 or r["init_noise"] == pytest.approx(0.02)


def test_a_wrong_push_is_detected(py, cpp):
    """The comparison is sensitive: shift one push by a step and it fails."""
    import numpy as np
    from vecenv_cpp import Env, episode_params, make_config
    kw = dict(variant="groundcontact", reward="v2")
    pe = py.env.MicroduckEnv(seed=5, **kw)
    pe.reset(seed=5)
    qi, vi = py.common.actuated_qpos_index(pe.model), py.common.actuated_qvel_index(pe.model)
    at = pe._push_at.copy()
    at[0] += 1
    ce = Env(make_config(**kw), 5)
    ce.reset(episode_params(pe.data.qpos[qi], pe.data.qvel[vi], at, pe._push_vel))
    rng = np.random.default_rng(5)
    diverged = False
    for _ in range(int(at[0]) + 3):
        a = rng.uniform(-1, 1, 14)
        o1 = pe.step(a)[0]
        o2 = ce.step(a)[0]
        diverged |= not np.array_equal(o1, o2)
    assert diverged


def test_a_nan_action_does_the_same_in_both_envs(py, cpp, tmp_path, monkeypatch):
    """np.clip keeps a NaN, so the Python env lets it through; the C++ env must do exactly that:
    the same NaN observation slot (prev_action of that joint, once), the same two NaN rewards
    (the action-rate term, this step and the next), and bit-equal finite values around them."""
    import numpy as np
    monkeypatch.chdir(tmp_path)      # MuJoCo logs the bad ctrl to MUJOCO_LOG.TXT in the working directory
    from vecenv_cpp import Env, episode_params, make_config
    kw = dict(variant="groundcontact", reward="v2")
    pe = py.env.MicroduckEnv(seed=3, **kw)
    pe.reset(seed=3)
    qi, vi = py.common.actuated_qpos_index(pe.model), py.common.actuated_qvel_index(pe.model)
    ce = Env(make_config(**kw), 3)
    ce.reset(episode_params(pe.data.qpos[qi], pe.data.qvel[vi], pe._push_at, pe._push_vel))
    rng = np.random.default_rng(0)
    nan_rewards, nan_slots = [], []
    for t in range(30):
        a = rng.uniform(-1, 1, 14)
        if t == 10:
            a[3] = np.nan
        o1, r1, _, _ = pe.step(a)
        o2, r2, _, _ = ce.step(a)
        assert np.array_equal(o1, o2, equal_nan=True), t
        assert r1 == r2 or (np.isnan(r1) and np.isnan(r2)), (t, r1, r2)
        if np.isnan(r2):
            nan_rewards.append(t)
        nan_slots += [(t, int(j)) for j in np.flatnonzero(np.isnan(o2))]
    assert nan_rewards == [10, 11]
    assert nan_slots == [(10, 28 + 3)]


def test_a_nan_from_cpp_is_not_a_match(py, cpp, monkeypatch):
    """A NaN must fail the tolerances: builtin max(running, nan) keeps the running value."""
    import numpy as np
    real_env = contract.Env

    class NanAt10:
        def __init__(self, *a):
            self.e, self.t = real_env(*a), 0

        def reset(self, *a):
            return self.e.reset(*a)

        def step(self, a, terms):
            o, r, d, i = self.e.step(a, terms)
            self.t += 1
            if self.t == 10:
                o, r = np.full_like(o, np.nan), float("nan")
                i["terms"] = {k: float("nan") for k in i["terms"]}
            return o, r, d, i

    monkeypatch.setattr(contract, "Env", NanAt10)
    r = contract.compare_episode(py, dict(variant="groundcontact", reward="v2"), 0, steps=20)
    for k in ("obs_max_abs_diff", "reward_max_rel_diff", "term_max_abs_diff"):
        assert not r[k] <= 1e-6, (k, r[k])


def _perturbed(py, monkeypatch, at_reset=False, **change):
    """compare_episode with the C++ env wrapped: at step 10 (or at reset) one output
    is changed by a known finite amount. Every field the report claims must see it."""
    import numpy as np
    real_env = contract.Env

    class Perturb:
        def __init__(self, *a):
            self.e, self.t = real_env(*a), 0

        def reset(self, *a):
            o = self.e.reset(*a)
            if at_reset:
                o = o.copy()
                o[0] += np.float32(1e-3)
            return o

        def step(self, a, terms):
            o, r, d, i = self.e.step(a, terms)
            self.t += 1
            if self.t == 10:
                if "obs" in change:
                    o = o.copy()
                    o[3] += np.float32(change["obs"])
                if "reward" in change:
                    r = r * (1 + change["reward"])
                if "info" in change:
                    i[change["info"]] = not i[change["info"]]
                if "done" in change:
                    d = not d
                if "height" in change:
                    i["trunk_height"] += change["height"]
            return o, r, d, i

    monkeypatch.setattr(contract, "Env", Perturb)
    return contract.compare_episode(py, dict(variant="groundcontact", reward="v2"), 0, steps=20)


def test_report_counts_a_finite_obs_difference(py, cpp, monkeypatch):
    r = _perturbed(py, monkeypatch, obs=1e-3)
    assert r["obs_exact_steps"] == r["obs_compared"] - 1 and r["obs_max_abs_diff"] > 5e-4


def test_report_counts_a_reset_obs_difference(py, cpp, monkeypatch):
    r = _perturbed(py, monkeypatch, at_reset=True)
    assert r["obs_exact_steps"] == r["obs_compared"] - 1


def test_report_sees_a_one_percent_reward_difference(py, cpp, monkeypatch):
    r = _perturbed(py, monkeypatch, reward=0.01)
    assert abs(r["reward_max_rel_diff"] - 0.01) < 1e-6


@pytest.mark.parametrize("key", ["pushed", "fallen", "truncated", "terminated"])
def test_report_lists_an_info_flag_mismatch(py, cpp, monkeypatch, key):
    r = _perturbed(py, monkeypatch, info=key)
    assert [m[:2] for m in r["info_mismatches"]] == [(9, key)]


def test_report_lists_a_done_mismatch(py, cpp, monkeypatch):
    r = _perturbed(py, monkeypatch, done=True)
    assert [m[:2] for m in r["info_mismatches"]] == [(9, "done")]


def test_report_measures_trunk_height(py, cpp, monkeypatch):
    r = _perturbed(py, monkeypatch, height=1e-3)
    assert abs(r["trunk_height_max_abs_diff"] - 1e-3) < 1e-9


def _numpy_height(py, i):
    """The v1 height term as the Python env computes it. The C++ one may already be a rounding step off (AVX-512)."""
    return float(np.exp(-((i["trunk_height"] - py.env.STAND_HEIGHT) / 0.03) ** 2))


@pytest.mark.parametrize("reward,shift,ok", [("v1", 2.0 ** -53, True), ("v1", 1e-12, False), ("v2", 2.0 ** -53, False)])
def test_only_the_v1_height_term_may_be_one_rounding_step_off(py, cpp, monkeypatch, reward, shift, ok):
    real_env = contract.Env

    class Shifted:
        def __init__(self, *a):
            self.e = real_env(*a)

        def reset(self, *a):
            return self.e.reset(*a)

        def step(self, a, terms):
            o, r, d, i = self.e.step(a, terms)
            height = _numpy_height(py, i) if reward == "v1" else i["terms"]["height"]
            i["terms"] = dict(i["terms"], height=height + shift)
            return o, float(np.cumsum(list(i["terms"].values()))[-1]), d, i   # the env's own left-to-right sum

    kw = dict(variant="groundcontact", reward=reward)
    assert contract.mismatches(contract.compare_episode(py, kw, 0, steps=20)) == []
    monkeypatch.setattr(contract, "Env", Shifted)
    bad = contract.mismatches(contract.compare_episode(py, kw, 0, steps=20))
    assert (bad == []) == ok and all(b.startswith(("term height", "reward")) for b in bad), bad


@pytest.mark.parametrize("towards", [0.0, 2.0])
def test_the_reward_limit_holds_where_the_v1_reward_is_near_zero(py, cpp, monkeypatch, towards):
    """One rounding step on the height term of every step of every v1 case. A relative reward limit fails here."""
    real_env, relative = contract.Env, []

    class OneStepOff:
        def __init__(self, *a):
            self.e = real_env(*a)

        def reset(self, *a):
            return self.e.reset(*a)

        def step(self, a, terms):
            o, r, d, i = self.e.step(a, terms)
            i["terms"] = dict(i["terms"], height=float(np.nextafter(_numpy_height(py, i), towards)))
            return o, float(np.cumsum(list(i["terms"].values()))[-1]), d, i

    monkeypatch.setattr(contract, "Env", OneStepOff)
    for dr, cases, seeds in ((False, contract.CASES, (0, 1, 2)), (True, contract.DR_CASES, (3, 4))):
        for kw in (c for c in cases if c["reward"] == "v1"):
            for seed in seeds:
                r = contract.compare_episode(py, kw, seed, dr=dr)
                assert contract.mismatches(r) == [], r
                relative.append(r["reward_max_rel_diff"])
    assert max(relative) > 1e-15      # the limit used on 2026-12-31 before this test
