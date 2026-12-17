"""Tests for the ripple filter tools: kernel geometry, STL thickness, 1D equivalents, and the kernel fit."""
import importlib.util, re, os, struct, sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rifi_kernel_fit as kf  # noqa: E402

spec = importlib.util.spec_from_file_location("ripple_filter", os.path.join(ROOT, "opentopas_workbench", "generators", "ripple_filter.py"))
rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)


def bragg(z, r=60.0, s=0.9):
    """Rough Bragg curve: rising plateau plus a peak that falls off as an error function (enough for the fit tests)."""
    from scipy.special import erfc
    plateau = 0.3 + 0.2 * z / r
    peak = np.exp(-0.5 * ((z - r + 1.0) / 1.6) ** 2) * 0.9 + 0.35 * np.exp(-(r - z).clip(0) / 6.0)
    return (plateau + peak) * 0.5 * erfc((z - r) / (np.sqrt(2) * s))


def convolved(z, d, samples):
    t, w, m, s = kf.hist_kernel(samples)
    return sum(wi * kf.shifted(z, z, d, ti) for ti, wi in zip(t, w)), m, s


# ------------------------------------------------------------------ geometry
@pytest.mark.parametrize("kind,mean,sd", [("pyramid", 1 / 3, 1 / np.sqrt(18)), ("uniform", 1 / 2, 1 / np.sqrt(12))])
def test_pin_kernel_moments(kind, mean, sd):
    s = kf.profile_samples(kind, 4.0, base=0.2)
    assert s.mean() == pytest.approx(0.2 + 4.0 * mean, abs=1e-3)
    assert s.std() == pytest.approx(4.0 * sd, abs=1e-3)


def test_one_d_triangle_is_uniform():
    s = kf.ridge_samples([0, 0.75, 1.5], [0.0, 3.0, 0.0], 1.5)
    t, w, m, sd = kf.hist_kernel(s, step=0.1)
    assert m == pytest.approx(1.5, abs=1e-3) and sd == pytest.approx(3 / np.sqrt(12), abs=1e-3)
    assert w[1:-1].std() / w[1:-1].mean() < 0.02            # flat


def test_area_is_exact_for_a_straight_line():
    x = np.linspace(0.0, 3.0, 31)
    assert kf.area(2.0 * x + 1.0, x) == pytest.approx(12.0)


def test_crossed_filters_convolve():
    a = kf.hist_kernel(kf.ridge_samples([0, 0.5, 1.0], [0.0, 2.0, 0.0], 1.0))
    c = kf.convolve_kernels(a, a)
    assert c[2] == pytest.approx(2 * a[2], abs=1e-3)
    assert c[3] == pytest.approx(np.sqrt(2) * a[3], abs=2e-3)


def mesh_ok(stl):
    n = struct.unpack("<I", stl[80:84])[0]
    key = lambda p: tuple(round(c, 4) for c in p)
    edges = {}
    vol = 0.0
    for k in range(n):
        v = struct.unpack("<9f", stl[84 + 50 * k + 12: 84 + 50 * k + 48])
        a, b, c = np.array(v[0:3]), np.array(v[3:6]), np.array(v[6:9])
        vol += np.dot(a, np.cross(b, c)) / 6
        tri = [key(a), key(b), key(c)]
        for i, j in ((0, 1), (1, 2), (2, 0)): edges[(tri[i], tri[j])] = edges.get((tri[i], tri[j]), 0) + 1
    closed = all(cnt == 1 and edges.get((b, a)) == 1 for (a, b), cnt in edges.items())
    return closed, vol


@pytest.mark.parametrize("profile", ["uniform", "pyramid"])
def test_pin_stl_closed_and_thickness_matches_rings(tmp_path, profile):
    stl = rf.pins_stl(4.0, half=4.5, profile=profile)
    closed, vol = mesh_ok(stl)
    assert closed and vol > 0                                  # watertight, normals outwards
    p = tmp_path / "pins.stl"; p.write_bytes(stl)
    T = kf.stl_thickness(kf.read_stl(str(p)), region=6.0)
    zr, sr = rf.pin_rings(4.0, profile=profile)
    zz = np.linspace(zr[0], zr[-1], 100001); a = (np.interp(zz, zr, sr) / 0.75) ** 2
    mean = zr[0] + kf.area(a, zz); sd = np.sqrt(zr[0] ** 2 + kf.area(2 * zz * a, zz) - mean ** 2)
    assert T.mean() == pytest.approx(mean, abs=2e-3) and T.std() == pytest.approx(sd, abs=2e-3)
    assert vol / (9.0 * 9.0) == pytest.approx(mean, abs=2e-3)  # volume per area = mean thickness


@pytest.mark.parametrize("profile", ["uniform", "pyramid"])
def test_equivalent_ridge_has_same_distribution(profile):
    xs, zs = rf.equivalent_ridge(4.0, profile=profile)
    assert all(b > a for a, b in zip(xs, xs[1:]))
    r = kf.ridge_samples(np.round(xs, 3), np.round(zs, 3), 1.5)  # as written into the parameter file
    zr, sr = rf.pin_rings(4.0, profile=profile)
    zz = np.linspace(zr[0], zr[-1], 100001); a = (np.interp(zz, zr, sr) / 0.75) ** 2
    mean = zr[0] + kf.area(a, zz)
    assert r.mean() == pytest.approx(mean, abs=2e-3)


def test_generator_writes_pyramids_and_equivalents():
    v = {f["key"]: f.get("default") for f in rf.FIELDS}
    v.update(energies="100", variants=["pyr4", "pyr4e", "pin4e"])
    files = dict(rf.generate(v))
    assert set(files) == {"mess_p100_pyr4.txt", "mess_p100_pyr4e.txt", "mess_p100_pin4e.txt", "pyr_4mm_p1p5.stl"}
    assert '"pyr_4mm_p1p5"' in files["mess_p100_pyr4.txt"] and "TsRidgeFilter" in files["mess_p100_pyr4e.txt"]


@pytest.mark.parametrize("gen", ["ripple_filter", "nozzle"])
def test_pin_stl_carries_its_period_in_the_name(gen):
    # the mesh is built from the period, so two periods must not share a file name, and each case names its own mesh
    spec = importlib.util.spec_from_file_location(gen, os.path.join(ROOT, "opentopas_workbench", "generators", gen + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    seen = {}
    for lam in (1.5, 2.0, 1.25):
        v = {f["key"]: f.get("default") for f in mod.FIELDS}
        v.update(energies="100", ions=["p"], variants=["pin4", "pyr4"], period=lam)
        files = dict(mod.generate(v))
        stl = {n: c for n, c in files.items() if n.endswith(".stl")}
        assert len(stl) == 2 and not set(stl) & set(seen)
        for n, c in stl.items():
            assert c == rf.pins_stl(4.0, lam, profile="uniform" if n.startswith("pins") else "pyramid")
            mine = [t for k, t in files.items() if k.endswith(".txt") and re.search(("pin" if n.startswith("pins") else "pyr") + r"4(_|\.)", k)]
            assert mine and all(f'InputFile  = "{n[:-4]}"' in t for t in mine)
        seen.update(stl)
    assert sorted(seen) == ["pins_4mm_p1p25.stl", "pins_4mm_p1p5.stl", "pins_4mm_p2.stl",
                            "pyr_4mm_p1p25.stl", "pyr_4mm_p1p5.stl", "pyr_4mm_p2.stl"]


def test_true_kernel_from_parameter_files(tmp_path):
    v = {f["key"]: f.get("default") for f in rf.FIELDS}
    v.update(energies="100", variants=["pyr4", "pyr4e", "rifi2"])
    for name, content in rf.generate(v):
        (tmp_path / name).write_bytes(content) if isinstance(content, bytes) else (tmp_path / name).write_text(content)
    args = type("A", (), {"pin": None, "stl": None, "heightmap": None, "ridge": None, "spr": 1.16, "stl_units": 1.0})()
    k2d = kf.true_kernel(kf.topas_info(str(tmp_path / "IDD_mess_p100_pyr4.csv")), args)
    k1d = kf.true_kernel(kf.topas_info(str(tmp_path / "IDD_mess_p100_pyr4e.csv")), args)
    assert k2d[2] == pytest.approx(k1d[2], abs=3e-3) and k2d[3] == pytest.approx(k1d[3], abs=3e-3)
    kx = kf.true_kernel(kf.topas_info(str(tmp_path / "IDD_mess_p100_rifi2.csv")), args)
    single = kf.hist_kernel(kf.ridge_samples([0.0, 0.009, 0.46, 0.54, 0.991, 1.0], [0.4, 0.4, 2.0, 2.0, 0.4, 0.4], 1.0) * 1.16)
    assert kx[2] == pytest.approx(2 * single[2], abs=3e-3) and "⊗" in kx[4]


# ------------------------------------------------------------------ case names
NAMES = {"ions": ["p"], "energies": "70.2, 70.4", "variants": ["rifi0"], "histories": 1000, "spread": 0.2, "period": 1.5,
         "prefix": "mess"}


def test_energies_that_round_alike_get_names_of_their_own():
    topas, fluka = rf.generate(NAMES), rf.generate_fluka(NAMES)
    assert [n for n, _ in topas] == ["mess_p070p2_rifi0.txt", "mess_p070p4_rifi0.txt"]
    assert [n for n, _ in fluka] == ["mess_p070p2_rifi0.inp", "mess_p070p4_rifi0.inp"]
    for name, text in topas:
        assert re.search(r'^s:Sc/IDD/OutputFile\s*=\s*"(.*)"', text, re.M).group(1) == "IDD_" + name[:-4]


def test_whole_energies_keep_their_names():
    assert rf.frame("p", 70, "rifi0", "mess")[0] == rf.frame("p", 70.0, "rifi0", "mess")[0] == "mess_p070_rifi0"
    assert rf.frame("c", 430, "t4", "mess")[0] == "mess_c430_t4" and rf.frame("a", 8, "t4", "mess")[0] == "mess_a008_t4"
    assert rf.frame("p", 132.5, "rifi0", "mess")[0] == "mess_p132p5_rifi0"
    assert rf.frame("p", 70.25, "rifi0", "mess")[0] == "mess_p070p25_rifi0"


def test_a_repeated_energy_is_written_once():
    v = dict(NAMES, energies="70, 70.0, 132, 70")
    assert [n for n, _ in rf.generate(v)] == ["mess_p070_rifi0.txt", "mess_p132_rifi0.txt"]
    assert [n for n, _ in rf.generate_fluka(v)] == ["mess_p070_rifi0.inp", "mess_p132_rifi0.inp"]


@pytest.mark.parametrize("write", ["generate", "generate_fluka"])
def test_two_cases_with_one_name_are_refused(monkeypatch, write):
    monkeypatch.setattr(rf, "energy_tag", lambda e_u: f"{int(round(e_u)):03d}")
    with pytest.raises(ValueError) as x: getattr(rf, write)(NAMES)
    msg = str(x.value)
    assert "mess_p070_rifi0" in msg and "70.2" in msg and "70.4" in msg and "overwrite the first" in msg


def test_topas_file_of_a_fractional_energy_reads_back_to_its_fluka_input():
    v = dict(NAMES, energies="70.2")
    (name, text), = rf.generate(v)
    assert rf.fluka_from_topas(text) == dict(rf.generate_fluka(v))[name[:-4] + ".inp"]


# ------------------------------------------------------------------ fit
@pytest.mark.parametrize("kind,shape", [("pyramid", "pyramid"), ("uniform", "box")])
def test_fit_recovers_kernel_and_shape(kind, shape):
    z = np.arange(0.05, 90, 0.1); d0 = bragg(z)
    d1, m, s = convolved(z, d0, kf.profile_samples(kind, 3.9, 0.1) * 1.16)
    d0n, d1n = d0 / d0.max(), d1 / d1.max()
    res = {sh: kf.fit_param(z, d0n, z, d1n, sh, [1.0, m - 0.2, s * 1.1]) for sh in kf.SHAPES}
    best = min(res, key=lambda k: res[k][2])
    assert best == shape
    p = res[best][0]
    assert p[1] == pytest.approx(m, abs=0.01) and p[2] == pytest.approx(s, abs=0.01)
    t, k, A, tm, sg, rms = kf.fit_free(z, d0n, z, d1n, tmax=6.5)
    assert tm == pytest.approx(m, abs=0.03) and sg == pytest.approx(s, abs=0.03)


def test_quadrature_shortcut_overestimates():
    z = np.arange(0.05, 90, 0.1); d0 = bragg(z)
    d1, m, s = convolved(z, d0, kf.profile_samples("uniform", 3.7, 0.3, dim=1) * 1.16)
    q = np.sqrt(kf.metrics(z, d1)["BPW80"] ** 2 - kf.metrics(z, d0)["BPW80"] ** 2)
    assert q > 1.3 * s


def test_readers(tmp_path):
    (tmp_path / "a.mcc").write_text("BEGIN_SCAN\nBEGIN_DATA\n\t0.0\t1.0\n\t1.5\t2.0\nEND_DATA\nEND_SCAN\n")
    z, d, _ = kf.read_curve(str(tmp_path / "a.mcc")); assert list(z) == [0.0, 1.5] and list(d) == [1.0, 2.0]
    (tmp_path / "b.txt").write_text("# depth; dose\n0,5; 10,0\n1,5; 12,5\n")
    z, d, _ = kf.read_curve(str(tmp_path / "b.txt")); assert list(z) == [0.5, 1.5] and list(d) == [10.0, 12.5]
    assert kf.energy_from_name("100MeV_ohne.mcc") == 100 and kf.energy_from_name("IDD_mess_a058_pin3.csv") == 58
    assert kf.energy_from_name("IDD_mess_p070p2_rifi0.csv") == 70.2 and kf.energy_from_name("IDD_mess_p070_rifi0.csv") == 70
    assert kf.energy_from_name("IDD_mess_a058p5_pin3.csv") == 58.5 and kf.energy_from_name("IDD_mess_c088p25_t3.csv") == 88.25


TOPAS_HEAD = "# X in 1 bin of 20 cm\n# Y in 1 bin of 20 cm\n# Z in 4 bins of 0.1 cm\n"
TWO_COLUMNS = "".join(f"0, 0, {k}, {10 + k}, {k / 10:g}\n" for k in range(4))    # dose 10..13, error 0..0.3


def topas_csv(tmp_path, stats, rows=TWO_COLUMNS, name="IDD_p063_t4_fluka.csv"):
    """A TOPAS style depth dose in a folder of its own, so that no parameter file is near and the dose stays as
    written (read_curve divides by the histories when it finds one)."""
    run = tmp_path / "run"; run.mkdir(exist_ok=True)
    (run / name).write_text(TOPAS_HEAD + (f"# DoseToMedium ( Gy ) : {stats}\n" if stats else "") + rows)
    return str(run / name)


def test_read_curve_takes_the_dose_not_its_error(tmp_path):
    """With Sum and Standard_Deviation the last column is the error: the fit would run on it without a warning."""
    z, d, _ = kf.read_curve(topas_csv(tmp_path, "Sum   Standard_Deviation"))
    assert list(d) == [10, 11, 12, 13] and list(z) == pytest.approx([0.5, 1.5, 2.5, 3.5])


@pytest.mark.parametrize("stats,rows,dose", [
    ("Sum", "".join(f"0, 0, {k}, {10 + k}\n" for k in range(4)), [10, 11, 12, 13]),     # one value column, as before
    ("Standard_Deviation   Sum", TWO_COLUMNS, [0, 0.1, 0.2, 0.3]),                      # the place in the header decides
    ("Mean   Standard_Deviation", TWO_COLUMNS, [10, 11, 12, 13]),                       # no Sum: Mean has the same shape
    ("Standard_Deviation   Mean", TWO_COLUMNS, [0, 0.1, 0.2, 0.3]),
    ("Mean   Sum", TWO_COLUMNS, [0, 0.1, 0.2, 0.3]),                                    # Sum wins over Mean
    (None, TWO_COLUMNS, [10, 11, 12, 13]),                                              # no statistics line: column 3
], ids=["sum_only", "sum_second", "mean_first", "mean_second", "sum_over_mean", "no_header"])
def test_read_curve_finds_the_dose_column_in_the_header(tmp_path, stats, rows, dose):
    z, d, _ = kf.read_curve(topas_csv(tmp_path, stats, rows))
    assert list(d) == pytest.approx(dose)


def test_read_curve_refuses_a_file_without_dose(tmp_path):
    with pytest.raises(ValueError) as x: kf.read_curve(topas_csv(tmp_path, "Standard_Deviation   Count_In_Bin"))
    msg = str(x.value)
    assert "IDD_p063_t4_fluka.csv" in msg and "Standard_Deviation" in msg and "Count_In_Bin" in msg
    with pytest.raises(ValueError, match="column 4"):                # the header promises a column that no row has
        kf.read_curve(topas_csv(tmp_path, "Standard_Deviation   Sum", "".join(f"0, 0, {k}, 1\n" for k in range(4))))


@pytest.mark.parametrize("with_errors", [True, False])
def test_read_curve_reads_what_the_fluka_converter_writes(tmp_path, with_errors):
    """Writer and reader together: to_csv() of the FLUKA backend adds the error column when FLUKA gives errors."""
    spec = importlib.util.spec_from_file_location("rt_fluka", os.path.join(ROOT, "opentopas_workbench", "generators", "_fluka.py"))
    fk = importlib.util.module_from_spec(spec); spec.loader.exec_module(fk)
    m = rf.case_model("p", 63, "t4", 1000, 0.2, 1.5, "fk")
    m["phantom"]["zbins"] = 4
    vals = [1e-3, 2e-3, 4e-3, 3e-3]
    run = tmp_path / "run"; run.mkdir()
    path = run / "IDD_fk_p063_t4_fluka.csv"
    path.write_text(fk.to_csv(vals, [1.0, 2.0, 0.5, 4.0] if with_errors else None, m))
    z, d, _ = kf.read_curve(str(path))
    width = 2 * m["phantom"]["hl_cm"][2] / 4 * 10
    assert list(z) == pytest.approx([(k + 0.5) * width for k in range(4)])
    assert list(d) == pytest.approx([v * fk.GY_PER_GEV_G * fk.primaries(m) for v in vals], rel=1e-5)


def test_discover_pairs_across_folders(tmp_path):
    (tmp_path / "IDD_x_p063_rifi0.csv").write_text("")
    sub = tmp_path / "rifi2d"; sub.mkdir()
    for v in ("pyr4", "pin4e"): (sub / f"IDD_x_p063_{v}.csv").write_text("")
    pairs = kf.discover(str(sub), None, "rifi0", None)
    assert sorted(p[2] for p in pairs) == ["pin4e", "pyr4"] and all(p[0].endswith("IDD_x_p063_rifi0.csv") for p in pairs)


@pytest.mark.parametrize("ref_in_parent", [False, True])
def test_discover_keeps_topas_and_fluka_apart(tmp_path, ref_in_parent):
    """The workbench puts IDD_NAME.csv and IDD_NAME_fluka.csv into one folder: a reference pairs only with curves of
    its own code, never with itself, and the two codes do not share a variant name."""
    sub = tmp_path / "run"; sub.mkdir()
    for v in ("rifi0", "t4", "pin4"):
        for code in ("", "_fluka"):
            ((tmp_path if ref_in_parent and v == "rifi0" else sub) / f"IDD_p063_{v}{code}.csv").write_text("")
    name = lambda pairs: sorted((os.path.basename(a), os.path.basename(b), v) for a, b, v in pairs)
    both = [("IDD_p063_rifi0.csv", "IDD_p063_pin4.csv", "pin4"), ("IDD_p063_rifi0.csv", "IDD_p063_t4.csv", "t4"),
            ("IDD_p063_rifi0_fluka.csv", "IDD_p063_pin4_fluka.csv", "pin4_fluka"), ("IDD_p063_rifi0_fluka.csv", "IDD_p063_t4_fluka.csv", "t4_fluka")]
    assert name(kf.discover(str(sub), None, "rifi0", None)) == both
    assert name(kf.discover(str(sub), None, "rifi0", {"t4"})) == [both[1], both[3]]     # --variants names the filter, for both codes


# ------------------------------------------------------------------ binary plates, stacks and crossed pairs
@pytest.mark.parametrize("variant,levels,step", [("bin4", 2, 2.0), ("stk4", 4, 1.0), ("stk4x3", 8, 0.5)])
def test_binary_stacks_give_equally_frequent_thickness_steps(tmp_path, variant, levels, step):
    v = {f["key"]: f.get("default") for f in rf.FIELDS}
    v.update(energies="100", variants=[variant])
    for name, content in rf.generate(v):
        (tmp_path / name).write_text(content)
    text = (tmp_path / f"mess_p100_{variant}.txt").read_text()
    assert text.count('"TsRidgeFilter"') == len(rf.shape_plates(variant, 1.5))
    args = type("A", (), {"pin": None, "stl": None, "heightmap": None, "ridge": None, "spr": 1.0, "stl_units": 1.0})()
    t, w, mean, sd, _ = kf.true_kernel(kf.topas_info(str(tmp_path / f"IDD_mess_p100_{variant}.csv")), args)
    plates = len(rf.shape_plates(variant, 1.5))
    expect = plates * rf.BASE + step * np.arange(levels)                # PMMA mm, spr 1 here
    # 0.1 mm window: steps are 0.5 mm or more, and the tool's 0.02 mm histogram bins drift a little per convolution
    for e in expect:                                                    # each thickness carries 1/levels of the area
        assert w[np.abs(t - e) < 0.1].sum() == pytest.approx(1 / levels, abs=0.01)
    assert mean == pytest.approx(expect.mean(), abs=0.01)


def kernel_of(variant, tmp_path):
    v = {f["key"]: f.get("default") for f in rf.FIELDS}
    v.update(energies="100", variants=[variant])
    for name, content in rf.generate(v):
        (tmp_path / name).write_text(content)
    args = type("A", (), {"pin": None, "stl": None, "heightmap": None, "ridge": None, "spr": 1.0, "stl_units": 1.0})()
    return kf.true_kernel(kf.topas_info(str(tmp_path / f"IDD_mess_p100_{variant}.csv")), args)


@pytest.mark.parametrize("pair,height", [("pair4", 2.0), ("pair4v", 4.0)])
def test_pairs_are_two_crossed_triangles(tmp_path, pair, height):
    k2 = kernel_of(pair, tmp_path)
    t = kf.ridge_samples([0, 0.01, 0.71, 0.79, 1.49, 1.5], [0.3, 0.3, height, height, 0.3, 0.3], 1.5)   # one triangle
    # two independent copies of the triangle: mean doubles, spread grows by sqrt 2
    assert k2[2] == pytest.approx(2 * t.mean(), abs=0.01) and k2[3] == pytest.approx(np.sqrt(2) * t.std(), abs=0.01)


@pytest.mark.parametrize("variant,plates", [("bin4", [(80.0, 0)]), ("stk4", [(80.0, 0), (78.3, 90)]),
                                            ("stk4x3", [(80.0, 0), (78.3, 90), (76.6, 45)]),
                                            ("pair4", [(80.0, 0), (78.3, 90)])])
def test_plate_positions_and_rotations(variant, plates):
    block = rf.variant_block(variant, 1.5)
    tz = [float(x) for x in re.findall(r"TransZ\s*=\s*([\d.]+) cm", block)]
    rot = [float(x) for x in re.findall(r"RotZ\s*=\s*([\d.]+) deg", block)]
    assert list(zip(tz, rot)) == plates


@pytest.mark.parametrize("lam", [1.5, 1.0, 1.0025, 2.005, 2.009, 0.8, 3.0])
def test_binary_xpoints_rise_strictly_as_written(lam):
    block = rf.variant_block("stk4x3", lam)
    for line in re.findall(r"XPoints = \d+ ([\d. ]+) mm", block):
        xs = [float(x) for x in line.split()]
        assert all(b > a for a, b in zip(xs, xs[1:])), (lam, xs)


def test_shape_variant_names_are_checked():
    for bad in ("bin4v", "pair4x3", "stk"):
        with pytest.raises(ValueError):
            rf.shape_plates(bad, 1.5)


@pytest.mark.parametrize("variant,height,period", [("stp4", 4.0, 1.5), ("stp3", 3.0, 1.5), ("stp4g", 4.0, 6.0)])
def test_staircase_has_four_equal_steps_and_an_open_lowest_one(tmp_path, variant, height, period):
    """The open step is a gap between ridges, so a quarter of the area carries no material at all (no base plate)."""
    t, w, mean, _, _ = kernel_of(variant, tmp_path)
    step = height / 4
    for k in range(4):
        assert w[np.abs(t - k * step) < 0.05].sum() == pytest.approx(0.25, abs=0.005)
    assert mean == pytest.approx(1.5 * step, abs=0.005)                 # 3/8 of the design height
    block = rf.variant_block(variant, 1.5)
    disp = [float(x) for x in re.search(r"Displacement = \d+ ([-\d. ]+) mm", block).group(1).split()]
    assert np.diff(disp) == pytest.approx(period)
    assert float(re.search(r"Width\s+= ([\d.]+) mm", block).group(1)) == pytest.approx(0.75 * period)
    xs = [float(x) for x in re.search(r"XPoints = \d+ ([\d. ]+) mm", block).group(1).split()]
    assert all(b > a for a, b in zip(xs, xs[1:])) and xs[-1] == pytest.approx(0.75 * period)
    assert abs(disp[0]) == pytest.approx(60.0, abs=period)              # 12 cm wide like the other filters
    assert len(disp) == int(round(120 / period)) + 1


@pytest.mark.parametrize("lam", [1.5, 1.4, 1.2, 1.0025])
def test_staircase_width_is_written_on_the_xpoints_grid(lam):
    """The width closes the profile: written with a float tail it would sit an ulp past the last XPoint."""
    block = rf.variant_block("stp4", lam)
    width = re.search(r"Width\s+= (\S+) mm", block).group(1)
    last = re.search(r"XPoints = \d+ ([\d. ]+) mm", block).group(1).split()[-1]
    assert float(width) == float(last) and len(width.split(".")[-1]) <= 3, (width, last)


def test_ridge_pitch_defaults_to_the_width():
    """The ridges of the older variants stand edge to edge, as before the pitch existed."""
    disp = re.search(r"Displacement = \d+ ([-\d. ]+) mm", rf.variant_block("t4", 1.5)).group(1).split()
    assert np.diff([float(x) for x in disp]) == pytest.approx(1.5)
    assert kf.pitch("3 -1.5 0 1.5 mm") == pytest.approx(1.5) and kf.pitch("1 0 mm") is None


# ------------------------------------------------------------------ gap and tilt: laminate and crossed plates
@pytest.mark.parametrize("variant", ["stp4s10", "xb4s10"])
def test_separate_plates_give_the_same_four_steps_as_the_staircase(tmp_path, variant):
    """Three aligned plates of 75/50/25 % cover, or two crossed binary plates without base, read 0, 1, 2, 3 mm."""
    t, w, mean, _, _ = kernel_of(variant, tmp_path)
    for k in range(4):
        assert w[np.abs(t - k) < 0.05].sum() == pytest.approx(0.25, abs=0.005)
    # crossed plates convolve, and each convolution moves the tool's 0.02 mm bins by one half bin
    assert mean == pytest.approx(1.5, abs=0.005 if variant.startswith("stp") else 0.03)


def test_laminate_plates_stand_apart_by_the_gap():
    block = rf.variant_block("stp4s10", 1.5)
    tz = [float(x) for x in re.findall(r"TransZ\s*=\s*([\d.]+) cm", block)]
    assert tz == pytest.approx([80.0, 78.9, 77.8])                     # 1 mm plates, 10 mm air between
    assert [float(x) for x in re.findall(r"Width\s+= ([\d.]+) mm", block)] == pytest.approx([1.125, 0.75, 0.375])
    assert "RotY" not in block
    assert [float(x) for x in re.findall(r"TransX\s*=\s*(\S+) mm", block)] == pytest.approx([0.1875, 0.375])   # the first plate needs none
    for d in re.findall(r"Displacement = \d+ ([-\d. ]+) mm", block):  # symmetric, or ridges leave the envelope box
        d = [float(x) for x in d.split()]
        assert min(d) == pytest.approx(-max(d))
    contact = rf.variant_block("stp4s0", 1.5)
    assert [float(x) for x in re.findall(r"TransZ\s*=\s*([\d.]+) cm", contact)] == pytest.approx([80.0, 79.9, 79.8])
    xb = rf.variant_block("xb4s10", 1.5)
    assert [float(x) for x in re.findall(r"TransZ\s*=\s*([\d.]+) cm", xb)] == pytest.approx([80.0, 78.85])  # 2 mm, 10 mm air, 1 mm


def test_tilt_slides_the_downstream_plates_by_tilt_times_distance(tmp_path):
    """15 mrad over 11 and 22 mm moves plates 2 and 3 by 0.165 and 0.33 mm against plate 1.

    The plates share their right edge. Slid back (+15) they stay inside the plate before them and the kernel keeps its
    four quarters; slid forward (-15) they overhang the open quarter: worked by hand with q = 0.375 mm, the open and
    the 3 mm share are (q - 0.33) / 1.5 = 3 % each, the 1 and 2 mm share 47 % each."""
    block = rf.variant_block("stp4s10n15", 1.5)
    assert re.findall(r"RotY\s*=\s*(\S+) mrad", block) == ["15", "15", "15"]
    assert [float(x) for x in re.findall(r"TransX\s*=\s*(\S+) mm", block)] == pytest.approx([0.0, 0.1875 - 0.165, 0.375 - 0.33])
    t, w, mean, _, _ = kernel_of("stp4s10n15", tmp_path)
    assert [w[np.abs(t - k) < 0.05].sum() for k in range(4)] == pytest.approx([0.25] * 4, abs=0.005)
    t, w, mean, _, _ = kernel_of("stp4s10n-15", tmp_path)
    assert mean == pytest.approx(1.5, abs=0.005)                       # material does not change, only where it sits
    assert [w[np.abs(t - k) < 0.05].sum() for k in range(4)] == pytest.approx([0.03, 0.47, 0.47, 0.03], abs=0.005)
    tx, wx, _, _, _ = kernel_of("xb4s10n15", tmp_path)
    for k in range(4):                                                 # crossed: a slide across the stripes changes nothing
        assert wx[np.abs(tx - k) < 0.05].sum() == pytest.approx(0.25, abs=0.005)


def test_untilted_staircase_variants_keep_their_files():
    assert "RotY" not in rf.variant_block("stp4", 1.5) and "TransX" not in rf.variant_block("stp4g", 1.5)
    assert re.findall(r"RotY\s*=\s*(\S+) mrad", rf.variant_block("stp4n15", 1.5)) == ["15"]
    for bad in ("xb4", "stp4x", "xb4s"):
        with pytest.raises(ValueError):
            rf.variant_block(bad, 1.5)


def stair_ridge_tris(steps=6, width=0.8, rise=0.96, base=0.8, periods=3, length=10.0):
    """Closed boxes side by side: a sawtooth ridge filter of `periods` periods with `steps` flat steps each, along y."""
    tris = []
    for p in range(periods):
        for i in range(steps):
            x0 = (p * steps + i) * width; x1 = x0 + width; h = base + i * rise
            c = [(x, y, z) for z in (0.0, h) for y in (0.0, length) for x in (x0, x1)]  # 8 corners
            for f in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
                a, b, cc, d = (c[k] for k in f)
                tris += [(a, b, cc), (a, cc, d)]
    return np.array(tris, float)


def write_stl(path, tris):
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris: fh.write(struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0))


def test_full_footprint_gives_exact_stair_kernel_and_period():
    tris = stair_ridge_tris()
    T = kf.stl_thickness(tris, region=0)
    k = np.arange(6)
    assert T.mean() == pytest.approx(0.8 + 0.96 * k.mean(), abs=1e-3)       # 3.20
    assert T.std() == pytest.approx(0.96 * k.std(), abs=2e-3)               # 1.6395
    r = kf.profile_report(T, 14.4 / T.shape[1])
    assert r["period"] == pytest.approx(4.8, abs=0.01) and r["periods"] == pytest.approx(3.0, abs=0.01)
    assert r["base"] == pytest.approx(0.8) and r["peak"] == pytest.approx(5.6)
    assert r["period_spread"] < 1e-9 and r["row_spread"] < 1e-9
    assert abs(kf.stl_thickness(tris, region=12.0).std() - 0.96 * k.std()) > 0.01   # a centre window is biased


def write_3mf(path, tris, components=False):
    """Plain 3MF (mesh in 3D/3dmodel.model) or slicer style (mesh in 3D/Objects, a component with a transform)."""
    import zipfile
    v, idx = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    mesh = ("<mesh><vertices>" + "".join(f'<vertex x="{a}" y="{b}" z="{c}"/>' for a, b, c in v) + "</vertices><triangles>"
            + "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in idx) + "</triangles></mesh>")
    ns = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"'
    with zipfile.ZipFile(path, "w") as z:
        if components:
            z.writestr("3D/Objects/object_1.model", f'<model unit="millimeter" {ns}><resources><object id="1" type="model">{mesh}</object></resources></model>')
            z.writestr("3D/3dmodel.model", f'<model unit="millimeter" {ns}><resources><object id="2" type="model"><components>'
                       '<component p:path="/3D/Objects/object_1.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
                       '</components></object></resources><build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 128 128 3"/></build></model>')
        else:
            z.writestr("3D/3dmodel.model", f'<model unit="millimeter" {ns}><resources><object id="1" type="model">{mesh}</object></resources>'
                       '<build><item objectid="1"/></build></model>')


@pytest.mark.parametrize("components", [False, True])
def test_3mf_reads_like_stl(tmp_path, components):
    tris = stair_ridge_tris()
    write_stl(tmp_path / "r.stl", tris); write_3mf(tmp_path / "r.3mf", tris, components)
    a = kf.read_mesh(str(tmp_path / "r.stl")); b = kf.read_mesh(str(tmp_path / "r.3mf"))
    assert len(a) == len(b)
    if components: assert b[:, :, 0].min() == pytest.approx(128.0) and b[:, :, 2].min() == pytest.approx(3.0)
    Ta, Tb = kf.stl_thickness(a, region=0), kf.stl_thickness(b, region=0)
    assert Tb.mean() == pytest.approx(Ta.mean(), abs=1e-6) and Tb.std() == pytest.approx(Ta.std(), abs=1e-6)


@pytest.mark.parametrize("periods", [2, 3, 5])
def test_profile_period_from_two_periods_up(periods):
    T = kf.stl_thickness(stair_ridge_tris(periods=periods), region=0)
    r = kf.profile_report(T, 4.8 * periods / T.shape[1])
    assert r["period"] == pytest.approx(4.8, abs=0.01) and r["period_spread"] < 1e-9


def test_profile_without_repeat_has_no_period():
    x = np.linspace(-5, 5, 1000)
    r = kf.profile_report(np.exp(-x ** 2)[None, :], 0.01)
    assert "period" not in r
