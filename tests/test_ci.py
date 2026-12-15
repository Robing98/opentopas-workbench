"""CI runs every test: the workflow installs each package a test asks for, and a skipped test fails the run.

The case behind it: the tests of tools/mrt_overlay skip themselves without SimpleITK and pydicom, the workflow
installed neither, and a change that broke the tool passed with a green run on every Python version.
"""
import glob
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# packages whose name on PyPI differs from the name they are imported by
PYPI = {"PIL": "pillow"}


def run_lines():
    """The commands of the workflow, one per `run:` line or line of a `run: |` block."""
    out = []
    for line in open(os.path.join(ROOT, ".github", "workflows", "ci.yml"), encoding="utf-8"):
        line = line.strip()
        if line.startswith("#"): continue
        out.append(re.sub(r"^-?\s*run:\s*", "", line))
    return out


def asked_for():
    """Top-level modules that a test asks for with importorskip, each with the files that do."""
    mods = {}
    for path in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
        if os.path.samefile(path, __file__): continue
        for m in re.findall(r"importorskip\(\s*[\"']([\w.]+)[\"']", open(path, encoding="utf-8").read()):
            mods.setdefault(m.split(".")[0], set()).add(os.path.basename(path))
    return mods


def test_workflow_installs_every_package_a_test_asks_for():
    mods = asked_for()
    # the scan itself works: these two files are known to ask for these packages
    assert "test_mrt_overlay.py" in mods["SimpleITK"] and "test_letd.py" in mods["PIL"]
    installed = {w.lower() for line in run_lines() if line.startswith("pip install") for w in line.split()[2:]}
    assert "pytest" in installed
    missing = {m: sorted(f) for m, f in mods.items() if PYPI.get(m, m).lower() not in installed}
    assert missing == {}, f"ci.yml installs none of these, so the tests that need them are skipped in CI: {missing}"


def test_workflow_fails_on_a_skipped_test():
    runs = [line for line in run_lines() if line.split()[:1] == ["pytest"]]
    assert len(runs) == 1 and "--no-skips" in runs[0].split(), runs


def pytest_in(folder, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=str(folder),
                          env=env, capture_output=True, text=True, timeout=120)


def test_no_skips_turns_a_skipped_run_red(tmp_path):
    shutil.copy(os.path.join(HERE, "conftest.py"), str(tmp_path / "conftest.py"))
    (tmp_path / "test_module.py").write_text(
        "import pytest\npytest.importorskip('no_such_package_a')\ndef test_never(): assert False\n")
    (tmp_path / "test_function.py").write_text(
        "import pytest\ndef test_ok(): pass\ndef test_needs(): pytest.importorskip('no_such_package_b')\n"
        "@pytest.mark.xfail\ndef test_known(): assert False\n")
    # as CI ran before: both skips pass as a green run
    plain = pytest_in(tmp_path)
    assert plain.returncode == 0 and "2 skipped" in plain.stdout, plain.stdout + plain.stderr
    strict = pytest_in(tmp_path, "--no-skips")
    assert strict.returncode == 1, strict.stdout + strict.stderr
    assert "2 skipped, none allowed" in strict.stdout
    assert "no_such_package_a" in strict.stdout and "no_such_package_b" in strict.stdout
    assert "test_known" not in strict.stdout


def test_no_skips_leaves_a_complete_run_green(tmp_path):
    shutil.copy(os.path.join(HERE, "conftest.py"), str(tmp_path / "conftest.py"))
    (tmp_path / "test_all.py").write_text("def test_ok(): pass\n")
    r = pytest_in(tmp_path, "--no-skips")
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout + r.stderr
