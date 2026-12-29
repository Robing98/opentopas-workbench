"""Phase space source of the plan writer (tools/plan_mc/topas_writer.py): one Geant4 run per field instead of one per spot.

These tests check the file and the sampling without TOPAS. tools/plan_mc/checks/phsp_equal.py compares dose and LETd
of both sources in TOPAS.
"""
import math, os, re, sys

import pytest

np = pytest.importorskip("numpy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from plan_mc import beam_model, iec, plan as pl, topas_writer as tw  # noqa: E402

REC = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("u", "<f4"), ("v", "<f4"), ("e", "<f4"), ("w", "<f4"),
                ("pdg", "<i4"), ("neg", "?"), ("new", "?")])


def rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def local_to_parent(rot_x, rot_y):
    """TOPAS component, angles in rad: G4PVPlacement turns the daughter by the inverse of Ry*Rx."""
    return rx(-rot_x) @ iec.ry(-rot_y)


def model(sigma=(4.0, 3.0), div=(2.0, 3.0), corr=(-0.4, 0.5), spread=0.6, energies=(100.0, 120.0, 140.0)):
    m = beam_model.generic(energies=list(energies), spread=spread)
    for r in m.rows:
        r.update(sigma_x=sigma[0], sigma_y=sigma[1], div_x=div[0], div_y=div[1], corr_x=corr[0], corr_y=corr[1])
    return m


def plan_with(layers, gantry=30.0):
    f = pl.Field("F1", 1, gantry, 0.0, (0.0, 0.0, 0.0), layers, "MU")
    return pl.Plan("synth", "HFS", [f])


def read(path):
    return np.fromfile(path + ".phsp", dtype=REC)


def test_auto_takes_the_phase_space_only_for_many_proton_spots():
    assert tw.resolve_source("auto", tw.PHSP_MIN_SPOTS - 1, "proton") == "spots"
    assert tw.resolve_source("auto", tw.PHSP_MIN_SPOTS, "proton") == "phsp"
    assert tw.resolve_source("auto", 5000, "GenericIon(6,12)") == "spots"
    assert tw.resolve_source("spots", 5000, "proton") == "spots"
    with pytest.raises(ValueError): tw.resolve_source("phsp", 10, "GenericIon(6,12)")
    with pytest.raises(ValueError): tw.resolve_source("random", 10, "proton")


def test_default_stays_one_run_per_spot():
    p = plan_with([pl.Layer(100.0, [0.0, 10.0], [0.0, 5.0], [1.0, 1.0])])
    text, meta = tw.field_file(p, p.fields[0], model(), {}, "/x/patient.txt", 1000)
    assert meta["source"] == "spots" and 's:So/Field/Type = "Emittance"' in text and "PhaseSpace" not in text


def test_phase_space_file_holds_exactly_the_histories_of_every_spot(tmp_path):
    # one energy per spot and no spread, so each primary names its spot by its energy
    layers = [pl.Layer(e, [x], [y], [w]) for e, x, y, w in
              ((100.0, -30.0, 20.0, 1.0), (110.0, 0.0, 0.0, 2.0), (120.0, 45.0, -10.0, 3.0), (130.0, 5.0, 60.0, 0.5))]
    p = plan_with(layers)
    m = model(spread=0.0, energies=(100.0, 110.0, 120.0, 130.0))
    path = str(tmp_path / "field1")
    text, meta = tw.field_file(p, p.fields[0], m, {}, "/x/patient.txt", 20000, source="phsp", phsp=path, seed=7)
    spots, _ = tw.spot_sequence(p.fields[0], m, 20000, seed=7)
    r = read(path)
    assert os.path.getsize(path + ".phsp") == 34 * len(r) == 34 * meta["histories"]
    assert meta["source"] == "phsp" and meta["phsp"] == path
    for s in spots:
        assert int(np.isclose(r["e"], s[0]).sum()) == s[4]
    assert (r["pdg"] == 2212).all() and r["new"].all() and not r["neg"].any() and (r["w"] == 1).all()
    head = open(path + ".header").read()
    assert f"Number of Original Histories: {len(r)}\n" in head and "Number of Bytes per Particle: 34" in head
    # spots shuffled, so that every thread sees all energies
    assert len(set(r["e"][:200].round(3))) == 4
    # one run: no time features, no spot group, the phase space at the nozzle
    assert "Tf/" not in text and "Ge/Spot/" not in text
    assert 's:So/Field/Type = "PhaseSpace"' in text and 's:So/Field/Component = "Nozzle"' in text
    assert f's:So/Field/PhaseSpaceFileName = "{path}"' in text
    # the same seed gives the same file
    tw.field_file(p, p.fields[0], m, {}, "/x/patient.txt", 20000, source="phsp", phsp=str(tmp_path / "again"), seed=7)
    assert open(path + ".phsp", "rb").read() == open(str(tmp_path / "again.phsp"), "rb").read()


def test_phase_space_needs_a_path():
    p = plan_with([pl.Layer(100.0, [0.0], [0.0], [1.0])])
    with pytest.raises(ValueError): tw.field_file(p, p.fields[0], model(), {}, "/x/patient.txt", 100, source="phsp")


def test_primaries_follow_the_emittance_source_in_the_turned_spot_frame(tmp_path):
    """Takes one off-axis spot apart again with an independent matrix: in the Spot frame, position and angle must have
    the beam model's sigma, divergence and correlation, the energy its spread, and the central ray the spot's
    direction (tan tx, -tan ty, 1) in the nozzle."""
    m = model()
    x_iso, y_iso = 80.0, -55.0
    p = plan_with([pl.Layer(120.0, [x_iso], [y_iso], [1.0])])
    path = str(tmp_path / "f")
    n = 200_000
    tw.field_file(p, p.fields[0], m, {}, "/x/patient.txt", n, source="phsp", phsp=path, seed=3)
    r = read(path)
    assert len(r) == n
    px, py, ax, ay = (v[0] for v in tw.spot_frames([[120.0, x_iso, y_iso, 1.0, n]], m))
    M = local_to_parent(ax, ay)
    _, _, tx, ty = m.spot_at_source(x_iso, y_iso)
    centre = M @ [0, 0, 1.0]
    assert np.allclose(centre, np.array([math.tan(tx), -math.tan(ty), 1.0]) / math.hypot(math.tan(tx), math.tan(ty), 1.0))
    pos = np.stack([r["x"], r["y"], r["z"]]).astype(float) * 10.0 - np.array([[px], [py], [0.0]])
    w = np.sqrt(np.maximum(0.0, 1.0 - r["u"].astype(float) ** 2 - r["v"].astype(float) ** 2))
    d = np.stack([r["u"].astype(float), r["v"].astype(float), w])
    q, dl = M.T @ pos, M.T @ d                        # back into the Spot frame
    assert np.abs(q[2]).max() < 1e-3                  # all primaries start in the source plane
    xp, yp = np.arctan(dl[0] / dl[2]), np.arctan(dl[1] / dl[2])
    par = m.at(120.0)
    tol = 4 / math.sqrt(n)                            # about 4 standard errors
    assert q[0].std() == pytest.approx(par["sigma_x"], rel=tol) and q[1].std() == pytest.approx(par["sigma_y"], rel=tol)
    assert xp.std() == pytest.approx(par["div_x"] / 1000, rel=tol) and yp.std() == pytest.approx(par["div_y"] / 1000, rel=tol)
    assert np.corrcoef(q[0], xp)[0, 1] == pytest.approx(par["corr_x"], abs=2 * tol)
    assert np.corrcoef(q[1], yp)[0, 1] == pytest.approx(par["corr_y"], abs=2 * tol)
    assert abs(np.corrcoef(q[0], q[1])[0, 1]) < 2 * tol
    assert abs(q[0].mean()) < 4 * par["sigma_x"] / math.sqrt(n) and abs(xp.mean()) < 4 * par["div_x"] / 1000 / math.sqrt(n)
    e = r["e"].astype(float)
    assert e.mean() == pytest.approx(par["mean"], abs=4 * par["mean"] * par["spread_pct"] / 100 / math.sqrt(n))
    assert e.std() == pytest.approx(par["mean"] * par["spread_pct"] / 100, rel=tol)



def test_equality_check_passes_equal_grids_and_catches_a_one_percent_shift():
    pytest.importorskip("scipy")
    from plan_mc.checks import phsp_equal as E
    rng = np.random.default_rng(5)
    shape = (8, 20, 20, 20)
    base = np.exp(-((np.arange(20) - 10.0) ** 2) / 30.0)
    D0 = base[:, None, None] * base[None, :, None] * base[None, None, :]
    L0 = 2.0 + 0.1 * np.arange(20)[None, None, :] * np.ones((20, 20, 20))
    noisy = lambda m, rel: m * (1 + rel * rng.standard_normal(shape))
    R, V = noisy(D0, 0.02), noisy(D0, 0.02)
    RL, VL = noisy(L0, 0.01), noisy(L0, 0.01)
    assert E.compare(R, RL, V, VL)["equal"]
    o = E.compare(R, RL, noisy(D0 * 1.01, 0.02), VL)
    assert not o["equal"] and o["total_dose"]["rel_diff_pct"] == pytest.approx(1.0, abs=0.2)
    assert not E.compare(R, RL, V, noisy(L0 * 1.01, 0.01))["equal"]


def test_equality_inputs_hold_both_sources_per_seed(tmp_path):
    from plan_mc.checks import phsp_equal as E
    E.write(str(tmp_path), 2, 3000)
    runs = __import__("json").load(open(tmp_path / "runs.json"))["runs"]
    assert [(r["source"], r["seed"]) for r in runs] == [("spots", 1), ("phsp", 1), ("spots", 2), ("phsp", 2)]
    assert runs[0]["histories"] == runs[1]["histories"] and runs[0]["spots"] == 726
    assert "Tf/Spot/Times" in (tmp_path / "ref_s1.txt").read_text() and (tmp_path / "ps_s1.phsp").exists()
