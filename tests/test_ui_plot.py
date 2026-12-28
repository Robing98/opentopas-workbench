"""Plot helpers of ui.html, run in Node: the page has no build step, so the test reads the function from the file."""
import json, math, os, re, shutil, subprocess

import pytest

from opentopas_workbench import server as wb

UI = os.path.join(os.path.dirname(wb.__file__), "ui.html")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed, the JavaScript of ui.html cannot run")


def ui_text():
    with open(UI, encoding="utf-8") as f:
        return f.read()


def js_function(name):
    m = re.search(r"^function %s\(.*$" % re.escape(name), ui_text(), re.M)
    assert m, f"ui.html has no top-level function {name}"
    return m.group(0).rstrip()


def norm_factor(x, y, norm):
    src = js_function("normFactor") + "\nconsole.log(JSON.stringify(normFactor(%s,%s,%s)))" % (
        json.dumps(x), json.dumps(y), json.dumps(norm))
    out = subprocess.run([NODE, "-e", src], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def curve(step, shape=lambda x: math.exp(-((x - 30) / 6) ** 2), scale=1.0):
    x = [i * step for i in range(int(round(60 / step)) + 1)]
    return x, [scale * shape(v) for v in x]


def test_area_norm_same_shape_on_two_grids():
    # a simulation in 0.5 mm bins over a measurement in 1 mm steps: same shape, so both lie on each other
    xs, ys = curve(0.5, scale=3.0)
    xm, ym = curve(1.0, scale=7.0)
    fs, fm = norm_factor(xs, ys, "sum"), norm_factor(xm, ym, "sum")
    peak_s, peak_m = max(ys) / fs, max(ym) / fm
    assert peak_s == pytest.approx(peak_m, rel=1e-3)
    # the factor is the area under the curve in the units of the x axis
    assert fs == pytest.approx(3.0 * 6 * math.sqrt(math.pi), rel=1e-3)


def test_area_norm_uneven_points():
    # measured points that are dense in the peak and sparse outside it
    x = [0, 10, 20, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 40, 50, 60]
    y = [2.0] * len(x)
    assert norm_factor(x, y, "sum") == pytest.approx(120.0)


def test_area_norm_descending_axis_and_single_point():
    x, y = curve(1.0)
    assert norm_factor(x[::-1], y[::-1], "sum") == pytest.approx(norm_factor(x, y, "sum"))
    assert norm_factor([5.0], [4.0], "sum") == 4.0


def test_other_norms_unchanged():
    x, y = [0, 1, 2, 3, 4, 5, 6], [1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 0.0]
    assert norm_factor(x, y, "max") == 9.0
    assert norm_factor(x, y, "first") == pytest.approx(3.0)
    assert norm_factor(x, y, "none") == 1


def test_plot_normalises_on_the_plotted_axis():
    # the curves are divided by the factor of the x values that are drawn (after the unit factor), in drawPlot itself
    line = next(l for l in ui_text().splitlines() if l.lstrip().startswith("let series=one.map("))
    assert "x=d.x.map(v=>v*uf)" in line and "normFactor(x,y,norm)" in line
