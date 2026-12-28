"""bench_vecenv refuses arguments its statistics cannot handle (exit 2), instead of writing them.

--windows 1 used to read rates[-1] and write band_low 1.6e-322 with exit 0; --windows 0 segfaulted.
"""
import json
import os
import subprocess

import pytest

BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "build", "bench_vecenv")


@pytest.mark.parametrize("windows", ["0", "1"])
def test_too_few_windows_is_refused(windows, tmp_path):
    if not os.path.exists(BENCH):
        pytest.skip("build/bench_vecenv not built")
    out = tmp_path / "b.json"
    r = subprocess.run([BENCH, "--mode", "bare", "--sustained", "1", "--windows", windows, "--seconds", "1",
                        "--out", str(out)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2, (r.returncode, r.stderr[-300:])
    assert "--windows must be >= 2" in r.stderr
    assert not out.exists()


@pytest.mark.parametrize("args", [["--threads", "1"], ["--sustained", "1", "--windows", "2"]])
def test_a_result_that_cannot_be_written_is_an_error(args, tmp_path):
    """It used to measure for minutes, print "wrote ...", exit 0 and leave no file."""
    if not os.path.exists(BENCH):
        pytest.skip("build/bench_vecenv not built")
    cmd = [os.path.abspath(BENCH), "--mode", "bare", "--seconds", "0.05", *args]
    r = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=60)   # no runs/ here
    assert r.returncode == 2, (r.returncode, r.stdout[-300:])
    assert "cannot write runs/bench_cpp_bare.json" in r.stderr and "wrote" not in r.stdout
    (tmp_path / "runs").mkdir()
    r = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-300:]
    assert json.loads((tmp_path / "runs" / "bench_cpp_bare.json").read_text())["mode"] == "bare"
