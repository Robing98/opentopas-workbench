"""Tests for the rifi/v1 filter definitions (generators/_rifi.py): templates, kernel, TOPAS output, SVG, library."""
import hashlib, importlib.util, json, math, os, re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "opentopas_workbench", "generators")


def load(name, path=None):
    spec = importlib.util.spec_from_file_location("t_" + name, path or os.path.join(GEN, name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


R = load("_rifi")
GOLDEN = json.load(open(os.path.join(ROOT, "tests", "data", "rifi_golden.json")))
sha = lambda t: hashlib.sha256(t if isinstance(t, bytes) else t.encode()).hexdigest()


# ------------------------------------------------------------------ reproducibility of the old variants
def test_variant_blocks_unchanged():
    """Every variant writes the same geometry as before the definitions, for several periods (old studies rerun)."""
    rf = load("ripple_filter")
    bad = [k for k, h in GOLDEN["block"].items() if sha(rf.variant_block(k.split("|")[0], float(k.split("|")[1]))) != h]
    assert not bad
    assert len(GOLDEN["block"]) == 140


def test_cases_and_nozzle_unchanged():
    rf, nz = load("ripple_filter"), load("nozzle")
    for v, h in GOLDEN["case"].items():
        n, t = rf.case("p", 100, v, 1000, 0.2, 1.5, "mess")
        assert sha(n + t) == h, v
    vals = {f["key"]: f.get("default") for f in nz.FIELDS}
    vals["variants"] = [v for v in rf.VARIANTS if not v.startswith("lib-") and v not in rf.PRINTED]   # the old ones
    files = dict(nz.generate(vals))
    assert set(files) == set(GOLDEN["nozzle"])
    assert all(sha(files[n]) == h for n, h in GOLDEN["nozzle"].items())


def test_templates_go_through_definitions():
    rf = load("ripple_filter")
    for v in rf.TEMPLATES:
        d = rf.template(v, 1.5)
        assert d is not None and R.validate(d)["name"] == v
    assert rf.template("pin4", 1.5) is None and rf.template("stp4s10", 1.5) is None and rf.template("stp4g", 1.5) is None


# ------------------------------------------------------------------ definitions
def plate(step, **kw):
    return dict(dict(period=1.5, base=0.3, steps=[[0.5, 0.0], [0.5, step]]), **kw)


def defn(*layers, name="x"):
    return R.validate({"schema": "rifi/v1", "name": name, "layers": list(layers)})


@pytest.mark.parametrize("bad, msg", [
    ({"name": "a b", "layers": [plate(1)]}, "name"),
    ({"name": "a", "layers": []}, "layers"),
    ({"name": "a", "layers": [dict(period=1.5, steps=[[0.5, 0], [0.4, 1]])]}, "add up to 1"),
    ({"name": "a", "layers": [dict(period=1.5, profile=[[0, 0], [1, 1], [0.9, 0]])]}, "rise strictly"),
    ({"name": "a", "layers": [dict(period=1.5, profile=[[0, 0], [2, 1]])]}, "above the period"),
    ({"name": "a", "layers": [dict(period=-1, profile=[[0, 0], [1, 1]])]}, "period"),
    ({"name": "a", "schema": "rifi/v9", "layers": [plate(1)]}, "schema"),
    ({"name": "abc\n", "layers": [plate(1)]}, "name"),
    ({"name": "NUL", "layers": [plate(1)]}, "device"),
    ({"name": "a", "layers": [plate(1, rotz=180)]}, "rotz"),
    ({"name": "a", "layers": [plate(1, rotz=90, shift=0.75)]}, "offset"),
    ({"name": "a", "layers": [dict(period=1, steps=[[0.5, 0], [0.0004, 1], [0.4996, 2]])]}, "wide"),
    ({"name": "a", "layers": [dict(period=0.05, steps=[[0.5, 0], [0.01, 1], [0.49, 2]])]}, "wide"),
    ({"name": "a", "layers": [dict(period=1.5, profile=[[0, 0], [0.5, 1], [0.5004, 0.5], [1, 0]])]}, "rise strictly"),
])
def test_validate_refuses(bad, msg):
    with pytest.raises(ValueError, match=msg):
        R.validate(bad)


def test_steps_give_the_old_profiles():
    rf = load("ripple_filter")
    for lam in (1.5, 1.3, 2.0):
        xs, zs, w = R.layer_points(R.validate({"name": "b", "layers": [plate(1.0, period=lam)]})["layers"][0])
        assert (xs, zs) == tuple(map(list, rf.binary(1.0, lam))) and w == lam
        p = 4 * round(lam / 4, 3)
        L = R.validate({"name": "s", "layers": [dict(period=p, steps=[[0.25, 1], [0.25, 2], [0.25, 3], [0.25, 0]])]})["layers"][0]
        sx, sz, sw = rf.staircase(4.0, lam)
        xs, zs, w = R.layer_points(L)
        assert [round(v, 6) for v in xs] == [round(v, 6) for v in sx] and zs == sz and w == sw


def test_kernel_aligned_adds_crossed_convolves():
    a = R.kernel(defn(plate(2.0), plate(1.0, gap=0)))                    # aligned: same half thick on both, 2 levels
    levels = [round(t, 1) for t, w in zip(a["t"], a["w"]) if w > 0.01]
    assert len(levels) == 2 and a["mean"] == pytest.approx(1.16 * (0.6 + 1.5), abs=0.01)
    c = R.kernel(defn(plate(2.0), plate(1.0, rotz=90, gap=15)))         # crossed: 4 equally frequent levels
    w = [x for x in c["w"] if x > 0.01]
    assert len(w) == 4 and all(abs(x - 0.25) < 0.01 for x in w)
    assert c["mean"] == pytest.approx(1.16 * 2.1, abs=0.01)
    assert c["sigma"] == pytest.approx(1.16 * math.sqrt(1.0 + 0.25), abs=0.01)
    assert R.design_spacing(c["t"], c["w"]) == pytest.approx(1.16 * 4, abs=0.02)


def saw(p, **kw):
    return dict(dict(period=p, profile=[[0, 0], [p, p]]), **kw)        # sawtooth: height = period, no base plate


def test_kernel_adds_aligned_layers_of_different_periods():
    """Two aligned sawtooths of 2 mm and 1 mm repeat together every 2 mm: their thicknesses are correlated, so they
    add point by point over the common period. Convolved as if independent they give sqrt(5/12) = 0.6455 mm at
    every offset (task 4770)."""
    sums = {}
    for shift, var in ((0.5, 7 / 12), (0.0, 1 / 3)):                    # teeth rising together, and half a tooth apart
        d = R.validate({"name": "s", "spr": 1.0, "layers": [saw(2.0), saw(1.0, shift=shift)]})
        k = R.kernel(d)
        assert len(k["parts"]) == 1 and sum(k["w"]) == pytest.approx(1)
        assert k["mean"] == pytest.approx(1.5, abs=1e-3)
        assert k["sigma"] == pytest.approx(math.sqrt(var), abs=1e-3), shift
        a, b = R.ridges(d)                                              # the same sum, straight from the placed ridges
        assert (a["x0"] - b["x0"]) % 1.0 == pytest.approx(0.5 - shift)
        q = [(i + 0.5) * 2.0 / 4000 for i in range(4000)]               # x from the left edge of a 2 mm tooth
        t = [x + (x + a["x0"] - b["x0"]) % 1.0 for x in q]
        m = sum(t) / len(t)
        assert math.sqrt(sum((v - m) ** 2 for v in t) / len(t)) == pytest.approx(k["sigma"], abs=1e-3)
        sums[shift] = k
    top = lambda k: max(t for t, w in zip(k["t"], k["w"]) if w > 0)
    assert top(sums[0.5]) == pytest.approx(3.0, abs=0.02) and top(sums[0.0]) == pytest.approx(2.5, abs=0.02)
    # 1.5 mm on 2 mm repeat every 6 mm, and the order of the layers does not matter
    d = R.validate({"name": "s", "spr": 1.0, "layers": [saw(1.5), saw(2.0)]})
    assert R.common_period(R.ridges(d)) == pytest.approx(6.0)
    k = R.kernel(d)
    a, b = R.ridges(d)
    t = [(x + a["x0"]) % 1.5 + (x + b["x0"]) % 2.0 for x in ((i + 0.5) * 6.0 / 12000 for i in range(12000))]
    m = sum(t) / len(t)
    assert len(k["parts"]) == 1 and k["mean"] == pytest.approx(m, abs=1e-3)
    assert k["sigma"] == pytest.approx(math.sqrt(sum((v - m) ** 2 for v in t) / len(t)), abs=1e-3)
    # crossed layers of different periods stay independent
    k = R.kernel(R.validate({"name": "s", "spr": 1.0, "layers": [saw(2.0), saw(1.0, rotz=90)]}))
    assert len(k["parts"]) == 2 and k["sigma"] == pytest.approx(math.sqrt(5 / 12), abs=1e-3)


def test_layers_without_a_common_period_are_independent_and_named():
    """11 mm on 13 mm would repeat after 143 mm, beyond the filter: the kernel convolves them and the notes say so."""
    d = R.validate({"name": "s", "spr": 1.0, "layers": [saw(11.0), saw(13.0)]})
    assert R.common_period(R.ridges(d)) is None
    k = R.kernel(d)
    assert len(k["parts"]) == 2 and k["sigma"] == pytest.approx(math.sqrt((121 + 169) / 12), abs=1e-2)
    warn = [x["en"] for x in R.hints(d) if x["level"] == "warn"]
    assert len(warn) == 1 and "without a common period" in warn[0] and "Aligned layers 1, 2" in warn[0]
    h = R.hints(R.validate({"name": "s", "spr": 1.0, "layers": [saw(2.0), saw(1.0)]}))
    assert not [x for x in h if x["level"] == "warn"]
    info = [x for x in h if "different periods" in x["en"]]
    assert len(info) == 1 and info[0]["level"] == "info" and "common period of 2 mm" in info[0]["en"]
    assert "gemeinsame Periode von 2 mm" in info[0]["de"]
    assert not [x for x in R.hints(defn(plate(2.0), plate(1.0, gap=0))) if "period" in x["en"]]   # one period: no note


def test_kernel_matches_the_shape_comparison():
    """Means and sigmas of task 3176 (kernfit, TOPAS parameter files) for the templates at 1.5 mm."""
    rf = load("ripple_filter")
    study = {"t4": (2.58, 1.316), "bin4": (1.508, 1.159), "stk4": (2.44, 1.296), "stk4x3": (3.08, 1.328), "pair4": (2.746, 0.854)}
    for v, (m, s) in study.items():
        k = R.kernel(R.validate(rf.template(v, 1.5)))
        assert k["mean"] == pytest.approx(m, abs=0.01) and k["sigma"] == pytest.approx(s, abs=0.01), v


def test_ripple_matches_the_shape_comparison_model():
    """ripple_<delta>_model of auswertung.csv (task 3176), protons: the designer's model on the embedded curves."""
    rf = load("ripple_filter")
    want = {("t4", "110"): (1.74, 2.59, 1.26), ("bin4", "63"): (31.44, 22.44, 20.13), ("stk4", "63"): (10.68, 10.47, 2.37)}
    for (v, e), vals in want.items():
        k = R.kernel(R.validate(rf.template(v, 1.5)))
        got = R.ripple_table(k["t"], k["w"], [3.0, 4.0, 4.64])[e]["filter"]
        assert got == pytest.approx(vals, abs=1.0), (v, e, got)


def test_lateral_scales_with_root_of_mean():
    a, b = R.lateral(1.0), R.lateral(4.0)
    assert set(a) == {"63", "80", "94", "110"}
    assert all(b[e] == pytest.approx(2 * a[e], abs=0.02) for e in a)
    assert a["63"] > a["110"]


def test_hints():
    h = R.hints(defn(plate(2.0), plate(1.0, gap=5)))
    text = " ".join(x["en"] for x in h)
    assert "have air between them" in text and "base plate 0.3 mm matches no standard plate" in text
    assert "all steps match standard plates" in text
    h = R.hints(defn(plate(0.6, base=0), plate(1.0, rotz=90, gap=5, base=0)))
    text = " ".join(x["en"] for x in h)
    assert "air between" not in text and "steps of 0.6 mm match no standard plate" in text and "no base plate" in text


# ------------------------------------------------------------------ TOPAS output, SVG, library
def test_topas_block_of_a_definition():
    rf = load("ripple_filter")
    d = defn(dict(period=2.0, base=0.5, profile=[[0, 0], [1.0, 2.0], [2.0, 0]], shift=0.25),
             plate(1.0, period=2.0, rotz=90, gap=10, base=0))
    text = rf.definition_block(d)
    assert text.count('"TsRidgeFilter"') == 2
    assert "dv:Ge/RiFi1/ZPoints = 3 0.500 2.500 0.500 mm" in text and "d:Ge/RiFi1/TransX   = 0.2500 mm" in text
    tz2 = float(re.search(r"d:Ge/RiFi2/TransZ   = ([\d.]+) cm", text).group(1))
    assert tz2 == pytest.approx(80.0 - (2.5 / 2 + 10 + 1.0 / 2) / 10)
    assert "d:Ge/RiFi2/RotZ     = 90 deg" in text and "dv:Ge/RiFi2/Displacement = 61 " in text


def test_svg_mask():
    import xml.etree.ElementTree as ET
    d = defn(plate(2.0), plate(1.0, rotz=90, gap=15))
    root = ET.fromstring(R.svg_mask(d, 1))
    ns = "{http://www.w3.org/2000/svg}"
    assert root.get("width") == "140mm" and root.get("viewBox") == "0 0 140 140"
    assert len(root.findall(f"{ns}circle")) == 4
    g = root.find(f"{ns}g")
    assert "rotate(-90" in g.get("transform")
    xs = sorted(float(r.get("x")) for r in g.findall(f"{ns}rect"))
    assert len(xs) >= 2 * 80 and 10.0 <= xs[0] and xs[-1] <= 130.0


def test_svg_mask_turned_keeps_corners_and_holes():
    import xml.etree.ElementTree as ET
    d = defn(plate(2.0), plate(1.0, rotz=45, gap=15))
    a, b = (ET.fromstring(R.svg_mask(d, i)) for i in (0, 1))
    assert a.get("viewBox") == b.get("viewBox")                # holes of both layers at the same place
    side = float(b.get("viewBox").split()[2])
    assert side >= 120 * math.sqrt(2)                           # the corners of the turned square stay inside
    ns = "{http://www.w3.org/2000/svg}"
    holes = lambda r: [(c.get("cx"), c.get("cy")) for c in r.findall(f"{ns}circle")]
    assert holes(a) == holes(b)


@pytest.mark.parametrize("d", [4, 6, 12, 20])
def test_design_spacing_of_tall_triangles(d):
    """A continuous kernel fills its own width (the ridge above its 0.3 mm base, in water), also when its slope falls
    below the level threshold per bin: t12 once came out at twice its width."""
    c = R.kernel(R.validate(load("ripple_filter").template(f"t{d}", 1.5)))
    assert R.design_spacing(c["t"], c["w"]) == pytest.approx((d - 0.3) * 1.16, rel=0.02)


def test_design_spacing_of_one_level():
    assert R.design_spacing([1.0], [1.0]) == 0.0


def test_library_skips_a_renamed_file(tmp_path):
    R.save({"schema": "rifi/v1", "name": "mine", "layers": [plate(1.0)]}, wb=str(tmp_path))
    os.rename(tmp_path / "rifi" / "mine.json", tmp_path / "rifi" / "other.json")
    assert R.library(str(tmp_path)) == {}


def test_library_variant_in_both_generators(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTOPAS_WB_DIR", str(tmp_path))
    d = {"schema": "rifi/v1", "name": "mine", "title": "my stack", "layers": [plate(2.0), plate(1.0, rotz=90, gap=15)]}
    R.save(d)
    assert json.load(open(tmp_path / "rifi" / "mine.json"))["name"] == "mine"
    rf, nz = load("ripple_filter"), load("nozzle")
    assert "lib-mine" in rf.VARIANTS and "lib-mine" in [o[0] for f in nz.FIELDS if f["key"] == "variants" for o in f["options"]]
    files = dict(rf.generate({"ions": ["p"], "energies": "100", "variants": ["lib-mine"], "histories": 1000, "spread": 0.2}))
    text = files["mess_p100_lib-mine.txt"]
    assert text.count('"TsRidgeFilter"') == 2 and "my stack (library)" in text
    vals = {f["key"]: f.get("default") for f in nz.FIELDS}
    vals["variants"] = ["lib-mine"]
    names = [n for n, _ in nz.generate(vals)]
    assert names and all("lib-mine" in n for n in names)
    R.remove("mine")
    assert "lib-mine" not in load("ripple_filter").VARIANTS


def test_server_rifi_api(tmp_path):
    import sys
    sys.path.insert(0, ROOT)
    from opentopas_workbench import server
    server.STATE["root"] = str(tmp_path)
    lst = server.rifi_api("list", {})
    assert [d["name"] for d in lst["templates"]][:3] == ["t3", "t4", "t6"] and lst["library"] == []
    d = next(x for x in lst["templates"] if x["name"] == "stk4")
    r = server.rifi_api("eval", {"def": d})
    assert r["mean"] == pytest.approx(2.44, abs=0.01) and r["design"] == pytest.approx(4.64, abs=0.05)
    assert set(r["ripple"]) == {"63", "80", "94", "110"} and len(r["ripple"]["63"]["filter"]) == len(r["deltas"])
    assert abs(sum(w for _, w in r["kernel"]) - 1) < 1e-3 and "RiFi2" in r["topas"] and r["kernel_step"] == 0.05
    saved = server.rifi_api("save", {"def": dict(d, name="kopie")})
    assert saved["variant"] == "lib-kopie" and [x["name"] for x in server.rifi_api("list", {})["library"]] == ["kopie"]
    assert [f["name"] for f in server.rifi_api("svg", {"def": d})["files"]] == ["stk4_lage1.svg", "stk4_lage2.svg"]
    server.rifi_api("delete", {"name": "kopie"})
    assert server.rifi_api("list", {})["library"] == []
    with pytest.raises(ValueError):
        server.rifi_api("eval", {"def": {"name": "x", "layers": []}})


def _tri(period, h, base=0.0, rotz=0.0, gap=5.0):
    return {"period": period, "base": base, "rotz": rotz, "gap": gap, "profile": [[0, 0], [period / 2, h], [period, 0]]}


def test_thin_filters_keep_the_fine_bins():
    """Below MAX_BINS the kernel keeps its 0.01 mm bins, so every result of a thin filter stays as it was."""
    rf = load("ripple_filter")
    for v in list(rf.TEMPLATES) + list(rf.PRINTED):
        k = R.kernel(R.validate(rf.template(v, 1.5)))
        assert k["step"] == 0.01 and R.ripple_step(k["t"]) == 0.05, v


def test_tall_crossed_stack_keeps_its_moments():
    """3 crossed 50 mm triangles (task 3288: 11 s per keystroke before the cap): the coarse bins keep mean and sigma."""
    k = R.kernel(R.validate({"name": "st3", "spr": 1.16, "layers": [_tri(1.5, 50, rotz=r) for r in (0, 90, 45)]}))
    assert k["step"] > 0.01 and len(k["w"]) <= R.MAX_BINS
    m, s = R.moments(k["t"], k["w"])
    assert m == pytest.approx(k["mean"], rel=0.01) and s == pytest.approx(k["sigma"], rel=0.01)
    assert k["mean"] == pytest.approx(3 * 25 * 1.16, rel=1e-3)          # a triangle is half its height on average


def test_coarse_ripple_bins_take_whole_kernel_bins(monkeypatch):
    """A 50 mm triangle at SPR 1.1995 gives kernel bins of 0.04 mm; ripple bins of 0.15 mm would take 3 or 4 of them
    and put a comb into the kernel (ripple 4 % low). The ripple step is a whole multiple of the kernel step instead."""
    d = R.validate({"name": "x", "spr": 1.1995, "layers": [_tri(1.5, 50)]})
    k = R.kernel(d)
    rs = R.ripple_step(k["t"])
    assert k["step"] > 0.01 and abs(rs / k["step"] - round(rs / k["step"])) < 1e-6
    monkeypatch.setattr(R, "MAX_BINS", 10 ** 9)
    fine = R.kernel(d)
    got = R.ripple_table(k["t"], k["w"], [3.0, 5.0, 8.0])["110"]["filter"]
    want = R.ripple_table(fine["t"], fine["w"], [3.0, 5.0, 8.0])["110"]["filter"]
    assert got == pytest.approx(want, rel=0.01)

def test_eval_of_the_worst_valid_definition_is_live(tmp_path):
    """6 tall triangle layers (base 50, height 50, spr 5.0, 3 rotations x 2 periods without a common period inside the
    filter = 6 independent parts) evaluate fast enough to follow typing. About 0.3 s on the laptop; the bound has headroom for slower CI machines, and the bin
    caps that set the cost are checked strictly."""
    import sys, time
    sys.path.insert(0, ROOT)
    from opentopas_workbench import server
    server.STATE["root"] = str(tmp_path)
    d = {"name": "worst", "spr": 5.0, "layers": [_tri(p, 50, base=50, rotz=r) for r in (0, 45, 90) for p in (11.0, 13.0)]}
    k = R.kernel(R.validate(d))
    assert len(k["parts"]) == 6 and len(k["w"]) <= R.MAX_BINS
    assert (k["t"][-1] - k["t"][0]) / R.ripple_step(k["t"]) <= R.MAX_RIPPLE_BINS
    t0 = time.perf_counter()
    r = server.rifi_api("eval", {"def": d})
    assert time.perf_counter() - t0 < 2.0
    assert r["mean"] == pytest.approx(6 * (50 + 25) * 5.0, rel=1e-3) and r["kernel_step"] >= k["step"]
    assert abs(sum(w for _, w in r["kernel"]) - 1) < 1e-3
    # six aligned layers with a long common period (115.5 mm): one part with the most samples that part_samples takes
    d = {"name": "long", "spr": 5.0, "layers": [_tri(p, 50, base=50) for p in (0.3, 0.5, 0.7, 1.1, 0.3, 0.5)]}
    t0 = time.perf_counter()
    r = server.rifi_api("eval", {"def": d})
    assert time.perf_counter() - t0 < 4.0
    assert r["mean"] == pytest.approx(6 * (50 + 25) * 5.0, rel=1e-3)
    assert len(R.kernel(R.validate(d))["parts"][0]) == 6000 * R.MAX_OVERSAMPLE


# ------------------------------------------------------------------ printed filters in PLA (task 4391)
# The Cowork reckoning at SPR 1.102 (mean water equivalent thickness, sigma_t, mm water) and the expected mass at
# 1.19 g/cm3; geometry from the CAD meshes, checked against rifi_kernel_fit.py in task 4389.
PRINTED = {"v1": (2.779, 1.852, 10.95, 3.2, 6.00, 19, [60.8, 60.0]),
           "v2": (3.791, 1.826, 14.15, 9.6, 6.08, 6, [57.6, 60.0]),
           "v2b": (3.526, 1.807, 13.16, 4.8, 5.60, 12, [57.6, 60.0])}


@pytest.mark.parametrize("v", sorted(PRINTED))
def test_printed_filters_match_the_cad_reckoning(v):
    wet, sig, mass, period, tip, ridges, ap = PRINTED[v]
    rf = load("ripple_filter")
    d = R.validate(rf.template(v, 1.5))
    assert d["material"] == "PLA" and d["density"] == 1.19 and d["spr"] == pytest.approx(1.102, abs=5e-4)
    assert d["aperture"] == ap
    k = R.kernel(d)
    # 0.001 mm: the 1 um flanks that TsRidgeFilter needs at a step take 0.0004 mm off sigma_t of v2b
    assert k["mean"] == pytest.approx(wet, abs=1e-3) and k["sigma"] == pytest.approx(sig, abs=1e-3)
    r = R.ridges(d)[0]
    assert r["pitch"] == period and max(r["z"]) == pytest.approx(tip) and min(r["z"]) == pytest.approx(0.8)
    assert r["n"] + 1 == ridges and ridges * period == pytest.approx(ap[0])
    assert R.scale_check(d, k["mean"])["mass_expected"] == pytest.approx(mass, abs=0.01)
    assert rf.template(v, 3.0) == rf.template(v, 1.5)          # the period field of the generators does not apply


def test_v1_profile_has_plateau_and_valley_floor():
    L = load("ripple_filter").template("v1", 1.5)["layers"][0]
    top = [x for x, z in L["profile"] if z == 5.2]
    floor = [x for x, z in L["profile"] if z == 0]
    assert top[-1] - top[0] == pytest.approx(0.4) and floor == [0.0, 0.1, 3.1, 3.2]


def test_pla_spr_follows_the_density():
    d = R.validate({"name": "p", "material": "PLA", "spr": 9.0, "density": 1.25, "layers": [plate(1.0)]})
    assert d["spr"] == pytest.approx(0.926 * 1.25) and d["density"] == 1.25
    assert R.validate({"name": "p", "material": "PLA", "layers": [plate(1.0)]})["density"] == 1.19
    assert "density" not in R.validate({"name": "p", "layers": [plate(1.0)]})
    for bad in (0.1, "x"):
        with pytest.raises(ValueError, match="density"):
            R.validate({"name": "p", "material": "PLA", "density": bad, "layers": [plate(1.0)]})
    with pytest.raises(ValueError, match="aperture"):
        R.validate({"name": "p", "aperture": [60], "layers": [plate(1.0)]})
    info = R.material_info(d)
    assert info["band"] == [1.11, 1.26] and info["spr_band"] == pytest.approx([0.926 * 1.11, 0.926 * 1.26], abs=1e-4)
    assert R.material_info(R.validate({"name": "p", "layers": [plate(1.0)]})) is None


def test_scale_check_density_cancels():
    rf = load("ripple_filter")
    base = rf.template("v1", 1.5)
    out = []
    for rho in (1.11, 1.19, 1.26):                       # the density of the definition must not move the mass result
        d = R.validate(dict(base, density=rho))
        out.append(R.scale_check(d, R.kernel(d)["mean"], 10.95))
    assert all(s["wet"] == pytest.approx(0.926 * 10950 / (60.8 * 60), abs=1e-4) for s in out)
    assert len({s["wet"] for s in out}) == 1
    assert out[1]["percent"] == pytest.approx(100, abs=0.1) and out[1]["in_band"]
    assert all(s["density_implied"] == pytest.approx(1.19, abs=0.002) for s in out)
    d = R.validate(base); mean = R.kernel(d)["mean"]
    light, heavy = R.scale_check(d, mean, 9.5), R.scale_check(d, mean, 12.0)   # 1.03 and 1.30 g/cm3: geometry differs
    assert not light["in_band"] and not heavy["in_band"] and light["percent"] < 90
    lo, hi = R.scale_check(d, mean)["mass_band"]
    assert R.scale_check(d, mean, lo + 0.01)["in_band"] and R.scale_check(d, mean, hi - 0.01)["in_band"]
    wide = R.scale_check(d, mean, 10.95, aperture=[121.6, 60])    # twice the area: half the thickness
    assert wide["wet"] == pytest.approx(out[1]["wet"] / 2, abs=1e-4)
    with pytest.raises(ValueError, match="aperture"):
        R.scale_check(R.validate({k: v for k, v in base.items() if k != "aperture"}), mean, 10.0)
    for bad in (5, [1], {"x": 1}):
        with pytest.raises(ValueError, match="aperture"):
            R.scale_check(d, mean, 10.0, aperture=bad)
    with pytest.raises(ValueError, match="PLA"):
        R.scale_check(R.validate(defn(plate(1.0))), 1.0, 10.0)


def test_printed_filter_in_topas_and_fluka():
    rf = load("ripple_filter")
    block = rf.definition_block(R.validate(rf.template("v2b", 1.5)))
    assert 's:Ge/RiFi1/Material = "PLA"' in block and "d:Ma/PLA/Density = 1.19 g/cm3" in block
    fr = re.search(r"uv:Ma/PLA/Fractions = 3 (\S+) (\S+) (\S+)", block)
    assert sum(float(x) for x in fr.groups()) == pytest.approx(1, abs=1e-5)
    assert block.count("Ma/PLA/Density") == 1 and "Ma/PLA" not in rf.definition_block(R.validate(rf.template("t4", 1.5)))
    v = {"ions": ["p"], "energies": "100", "variants": ["v1"], "histories": 1000, "spread": 0.2}
    files = dict(rf.generate(v))
    assert "d:Ma/PLA/Density" in files["mess_p100_v1.txt"]
    fk = dict(rf.generate_fluka(v))                      # PLA of a given density has no FLUKA material here: named, not lost
    assert "PLA" in fk["FLUKA_not_written.txt"]


def test_server_printed_and_scale_check(tmp_path):
    import sys
    sys.path.insert(0, ROOT)
    from opentopas_workbench import server
    server.STATE["root"] = str(tmp_path)
    lst = server.rifi_api("list", {})
    assert [d["name"] for d in lst["printed"]] == ["v1", "v2", "v2b"] and lst["materials"]["PLA"]["s_m"] == 0.926
    d = lst["printed"][0]
    r = server.rifi_api("eval", {"def": d, "mass": 10.95})
    assert r["material"]["density"] == 1.19 and r["scale"]["wet"] == pytest.approx(2.779, abs=1e-3) and r["scale"]["in_band"]
    assert "wet" not in server.rifi_api("eval", {"def": d})["scale"]
    assert "mass" in server.rifi_api("eval", {"def": d, "mass": -1})["scale"]["error"]
    assert server.rifi_api("eval", {"def": lst["templates"][0]})["scale"] is None
