"""Tests for tools/calibrated_cases.py: the calibrated case text and the mesh copies next to it."""
import os, subprocess, sys

import pytest

pytest.importorskip("numpy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "tools", "calibrated_cases.py")
CASE = "s:Ge/Pins/InputFile = \"part\"\nd:So/Beam/BeamEnergy = 100 MeV\nu:So/Beam/BeamEnergySpread = 0.5\n"
# 100 MeV lies halfway between the two rows of the table: 101.5 MeV and 1.0 %
CALIBRATED = ("# Calibrated copy of case.txt: nominal 100.0 MeV -> TOPAS 101.500 MeV, spread 1.000 % (from kal.csv)\n"
              "s:Ge/Pins/InputFile = \"part\"\nd:So/Beam/BeamEnergy = 101.500 MeV\nu:So/Beam/BeamEnergySpread = 1.0000\n")
FIXED = 1_600_000_000   # a time stamp that no copy of this test carries by itself


@pytest.fixture
def src(tmp_path):
    (tmp_path / "kal.csv").write_text("energy_label_MeV,energy_topas_MeV,energy_spread_percent\n90,91.0,0.8\n110,112.0,1.2\n")
    d = tmp_path / "src"; d.mkdir()
    (d / "case.txt").write_text(CASE)
    (d / "part.stl").write_bytes(b"old mesh")
    return d


def calibrate(src, dst):
    r = subprocess.run([sys.executable, SCRIPT, "--cal", str(src.parent / "kal.csv"), "--dst", str(dst), str(src / "case.txt")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_a_mesh_written_again_under_the_same_name_replaces_the_stale_copy(src, tmp_path):
    dst = tmp_path / "dst"
    out = calibrate(src, dst)
    assert (dst / "part.stl").read_bytes() == b"old mesh" and "renewed" not in out   # a first copy stays silent
    (src / "part.stl").write_bytes(b"new mesh, written again under the same name")
    out = calibrate(src, dst)
    assert (dst / "part.stl").read_bytes() == b"new mesh, written again under the same name"
    assert f"renewed part.stl in {dst}" in out.splitlines()


def test_the_calibrated_case_keeps_its_text(src, tmp_path):
    dst = tmp_path / "dst"
    assert calibrate(src, dst).splitlines()[-1] == f"1 calibrated cases in {dst}"
    assert (dst / "case.txt").read_bytes() == CALIBRATED.encode()
    assert (src / "case.txt").read_text() == CASE


def test_a_read_only_mesh_is_renewed_on_every_round(src, tmp_path):
    dst = tmp_path / "dst"
    for mesh in (b"old mesh", b"new mesh, written again under the same name", b"a third one"):
        os.chmod(src / "part.stl", 0o644)
        (src / "part.stl").write_bytes(mesh)
        os.chmod(src / "part.stl", 0o444)   # a read-only mesh gives a read-only copy, renewed all the same
        calibrate(src, dst)
        assert (dst / "part.stl").read_bytes() == mesh


def test_an_unchanged_mesh_is_not_written_again(src, tmp_path):
    dst = tmp_path / "dst"
    calibrate(src, dst)
    os.utime(dst / "part.stl", (FIXED, FIXED))   # copy2 would bring the time of the source back
    out = calibrate(src, dst)
    assert os.stat(dst / "part.stl").st_mtime == FIXED and "renewed" not in out


def test_dst_equal_to_the_source_folder_does_not_raise(src):
    calibrate(src, src)
    out = calibrate(src, src)
    assert (src / "part.stl").read_bytes() == b"old mesh" and "renewed" not in out


def test_a_ply_and_an_upper_case_ending_are_copied_and_renewed_too(src, tmp_path):
    dst = tmp_path / "dst"
    (src / "body.ply").write_bytes(b"ply 1"); (src / "CAP.STL").write_bytes(b"cap 1")
    calibrate(src, dst)
    assert (dst / "body.ply").read_bytes() == b"ply 1" and (dst / "CAP.STL").read_bytes() == b"cap 1"
    (src / "body.ply").write_bytes(b"ply 2, changed"); (src / "CAP.STL").write_bytes(b"cap 2, changed")
    out = calibrate(src, dst).splitlines()
    assert (dst / "body.ply").read_bytes() == b"ply 2, changed" and (dst / "CAP.STL").read_bytes() == b"cap 2, changed"
    assert f"renewed body.ply in {dst}" in out and f"renewed CAP.STL in {dst}" in out and len(out) == 3


def test_a_folder_named_like_a_mesh_is_left_alone(src, tmp_path):
    dst = tmp_path / "dst"
    (src / "folder.stl").mkdir(); (src / "blocked.stl").write_bytes(b"a mesh")
    (dst / "blocked.stl").mkdir(parents=True)   # a folder in the way of a copy: not a mesh either
    calibrate(src, dst)
    assert not (dst / "folder.stl").exists() and (dst / "blocked.stl").is_dir()
    assert (dst / "part.stl").read_bytes() == b"old mesh"
