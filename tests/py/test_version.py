def test_header_library_and_python_wheel_are_one_version(cpp):
    import mujoco
    major, minor, patch = (int(v) for v in mujoco.__version__.split(".")[:3])
    assert cpp.mujoco_version() == cpp.header_version()
    assert cpp.header_version() == major * 1_000_000 + minor * 1_000 + patch
    cpp.check_library_version()


def test_constants_match_the_python_env(cpp, py):
    assert cpp.OBS_DIM == py.env.OBS_DIM == 48
    assert cpp.ACT_DIM == py.env.ACT_DIM == 14
    assert cpp.MAX_WORKERS == py.vec_env.MAX_WORKERS == 8
    assert cpp.ACTION_SCALE == py.env.ACTION_SCALE
    assert cpp.FALL_HEIGHT == py.env.FALL_HEIGHT
    assert cpp.STAND_HEIGHT == py.env.STAND_HEIGHT
    import numpy as np
    assert np.array_equal(cpp.obs_scale(), py.env.OBS_SCALE.astype(np.float64))
    assert cpp.term_names("v1") == list(py.env.REWARD_V1)
    assert cpp.term_names("v2") == list(py.env.REWARD_V2)
    # the weights too: a stale v2 joint_vel weight (-2e-3 vs -4.2e-2) once went unnoticed here
    assert cpp.term_weights("v1") == list(py.env.REWARD_V1.values())
    assert cpp.term_weights("v2") == list(py.env.REWARD_V2.values())
    assert np.allclose(cpp.act_param_lo(), py.dr.ACT_PARAM_LO)
    assert np.allclose(cpp.act_param_hi(), py.dr.ACT_PARAM_HI)


def test_dockerfile_and_ci_pin_the_same_microduck_rl():
    # the image kept the old commit when CI moved on, and 17 tests failed inside it
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    image = re.findall(r"MICRODUCK_RL_COMMIT=([0-9a-f]{40})", (root / "Dockerfile").read_text())
    ci = re.findall(r"ref: ([0-9a-f]{40})", (root / ".github/workflows/ci.yml").read_text())
    assert len(image) == 1 and ci
    assert set(ci) == set(image)
