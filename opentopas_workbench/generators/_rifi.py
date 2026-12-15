"""Ripple filter definitions (rifi/v1): layers of a periodic filter, their thickness kernel, checks, and SVG masks.

Shared by the ripple_filter and nozzle generators, the RiFi designer of the web UI (server.py) and
tools/rifi_kernel_fit.py. Pure Python (no numpy): the workbench server runs on the standard library alone.

A definition is JSON:
    {"schema": "rifi/v1", "name": "t4", "title": "...", "material": "G4_PLEXIGLASS", "spr": 1.16, "layers": [LAYER, ...]}
A layer is one TsRidgeFilter, a strip profile repeated with its period:
    period   mm, spacing of the ridges
    profile  [[x, z], ...] over one ridge, x rising from 0 to the ridge width (mm), z the height above the base plate
    steps    instead of a profile: [[fraction, height], ...], equally high stripes covering a fraction of the period each
             (a staircase or a binary plate); zero-height steps at the end with no base plate are open
    width    mm, ridge width when it is narrower than the period (profile only; the rest of the period is open)
    base     mm, base plate under the profile (0 = none)
    rotz     deg, turn about the beam axis (0 or 90; 45 for a third plate)
    shift    mm, sideways offset of the ridges
    gap      mm of air between this layer and the one before it (ignored for the first layer)
    count    number of ridges (default: as many as fit into 120 mm)
Layers with the same orientation add up point by point, over their common period when their periods differ; crossed
layers are independent (their kernels convolve).
"""
import bisect, json, math, os, re

SCHEMA = "rifi/v1"
EDGE = 0.001          # mm, flank of a step: TsRidgeFilter needs XPoints that rise strictly
EXTENT = 120.0        # mm, filter size: number of ridges and length of the strips
FIRST_CM = 80.0       # cm, TransZ of the first layer (ripple_filter.py places its filters there)
SPR_PMMA = 1.16       # PMMA to water, as in the shape comparison (task 3176)
# Printed materials. The mass stopping power ratio to water (s_m) belongs to the composition, the density to the print,
# and SPR = s_m * density: so a printed filter takes its density as input, never a looked-up SPR. PLA: s_m from protons
# (Zou 2015: SPR 1.102 at the nominal 1.19 g/cm3); the band is the spread of density over ten centres printing nominally
# 100 % infill (Jones 2026). It is wider than the step from PLA to PMMA, so a printed filter is a calibrated part.
MATERIALS = {
    "PLA": {"s_m": 0.926, "density": 1.19, "band": (1.11, 1.26), "label": "PLA (C3H4O2)",
            "elements": (("Carbon", 3, 12.011), ("Hydrogen", 4, 1.008), ("Oxygen", 2, 15.999))},
}
PLATES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)   # mm, standard PMMA plate thicknesses
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}")   # used with fullmatch: $ would let a trailing newline in
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{d}{k}" for d in ("COM", "LPT") for k in range(1, 10)}   # Windows device names
ROTATIONS = (0.0, 45.0, 90.0)   # the turns of the stack (ripple_filter.STACK); 180 would mirror an aligned profile


def name_ok(name):
    return bool(NAME_RE.fullmatch(name)) and name.split(".")[0].upper() not in RESERVED


# ------------------------------------------------------------------ definition and validation
def _num(v, what, lo=None, hi=None):
    try: f = float(v)
    except (TypeError, ValueError): raise ValueError(f"{what}: not a number ({v!r})")
    if not math.isfinite(f) or (lo is not None and f < lo) or (hi is not None and f > hi):
        raise ValueError(f"{what}: {f:g} out of range")
    return f


def validate(d):
    """A cleaned copy of definition d, or ValueError naming the first fault."""
    if not isinstance(d, dict): raise ValueError("definition must be an object")
    if d.get("schema", SCHEMA) != SCHEMA: raise ValueError(f"schema must be {SCHEMA}")
    name = str(d.get("name", ""))
    if not name_ok(name): raise ValueError("name: letters, digits, _ . - only, at most 40 characters, no device name")
    layers = d.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 6: raise ValueError("layers: 1 to 6 layers")
    mat = str(d.get("material") or "G4_PLEXIGLASS")
    out = {"schema": SCHEMA, "name": name, "title": " ".join(str(d.get("title", "")).split())[:120], "material": mat,
           "spr": None if mat in MATERIALS else _num(d.get("spr", SPR_PMMA), "spr", 0.1, 5.0), "layers": []}
    if not re.match(r"^[A-Za-z0-9_]+$", out["material"]): raise ValueError("material: a TOPAS material name")
    m = MATERIALS.get(out["material"])
    if m:                                                 # SPR follows from the density, a typed one is overwritten
        out["density"] = _num(d.get("density", m["density"]), "density (g/cm3)", 0.5, 3.0)
        out["spr"] = round(m["s_m"] * out["density"], 6)
    if d.get("aperture") is not None:
        a = d["aperture"]
        if not isinstance(a, (list, tuple)) or len(a) != 2: raise ValueError("aperture: [x, y] in mm")
        out["aperture"] = [_num(a[0], "aperture x", 1, 500), _num(a[1], "aperture y", 1, 500)]
    for i, L in enumerate(layers):
        w = f"layer {i + 1}"
        if not isinstance(L, dict): raise ValueError(f"{w}: must be an object")
        c = {"period": _num(L.get("period"), f"{w} period", 0.05, 100.0), "base": _num(L.get("base", 0), f"{w} base", 0, 50),
             "rotz": _num(L.get("rotz", 0), f"{w} rotz", -360, 360), "shift": _num(L.get("shift", 0), f"{w} shift", -100, 100),
             "gap": _num(L.get("gap", 0), f"{w} gap", 0, 1000)}
        if c["rotz"] not in ROTATIONS: raise ValueError(f"{w} rotz: 0, 45 or 90 degrees")
        # shift goes into TransX, which runs along the stripes of a turned plate: only an unturned plate can be offset
        if c["rotz"] and c["shift"]: raise ValueError(f"{w}: an offset needs rotz 0")
        if L.get("count") is not None: c["count"] = int(_num(L["count"], f"{w} count", 1, 10000))
        if L.get("steps") is not None:
            st = [[_num(f, f"{w} step fraction", 0, 1), _num(h, f"{w} step height", 0, 50)] for f, h in L["steps"]]
            if len(st) < 2: raise ValueError(f"{w}: at least two steps")
            if abs(sum(f for f, _ in st) - 1) > 1e-6: raise ValueError(f"{w}: step fractions must add up to 1")
            if any(f <= 0 for f, _ in st): raise ValueError(f"{w}: every step needs a fraction above 0")
            c["steps"] = st
            b = [0.0] + _bounds(st, c["period"])
            if any(y - x < 2 * EDGE for x, y in zip(b, b[1:])):   # flanks of EDGE need room, or XPoints stop rising
                raise ValueError(f"{w}: every step must be at least {2 * EDGE:g} mm wide")
        else:
            pr = L.get("profile")
            if not isinstance(pr, list) or len(pr) < 2: raise ValueError(f"{w}: profile needs at least two points")
            pts = [[_num(x, f"{w} profile x", 0, 100), _num(z, f"{w} profile z", 0, 50)] for x, z in pr]
            if pts[0][0] != 0: raise ValueError(f"{w}: profile must start at x = 0")
            # the geometry prints x with 3 decimals, so points closer than that would collapse there
            if any(round(b[0], 3) <= round(a[0], 3) for a, b in zip(pts, pts[1:])):
                raise ValueError(f"{w}: profile x must rise strictly, by at least 0.001 mm")
            width = _num(L.get("width", pts[-1][0]), f"{w} width", 0.01, 100)
            if abs(width - pts[-1][0]) > 1e-9: raise ValueError(f"{w}: profile must end at the ridge width")
            if width > c["period"] + 1e-9: raise ValueError(f"{w}: ridge width above the period")
            c["profile"] = pts
            if L.get("width") is not None: c["width"] = width
        out["layers"].append(c)
    return out


def _bounds(st, p):
    """Right edges (mm) of the steps st over the period p, as the geometry prints them."""
    out, acc = [], 0.0
    for f, _ in st: acc += f; out.append(round(acc * p, 3))
    return out


def layer_points(L):
    """XPoints, ZPoints (mm, base plate included) and ridge width of a layer for TsRidgeFilter."""
    p, b = L["period"], L["base"]
    if "profile" in L:
        xs = [x for x, _ in L["profile"]]; zs = [b + z for _, z in L["profile"]]
        return xs, zs, L.get("width", p)
    st = list(L["steps"])
    open_end = 0
    while b == 0 and st and st[-1][1] == 0: open_end += st.pop()[0]
    if not st: raise ValueError("a layer of steps needs material")
    bounds = _bounds(st, p)
    xs, zs = [0], [b + st[0][1]]
    for k in range(1, len(st)):
        c = bounds[k - 1]; xs += [c - EDGE, c]; zs += [b + st[k - 1][1], b + st[k][1]]
    if open_end:                                       # vertical end, the open steps are the gap to the next ridge
        xs.append(bounds[-1]); zs.append(b + st[-1][1])
        return xs, zs, bounds[-1]
    xs += [bounds[-1] - EDGE, bounds[-1]]; zs += [b + st[-1][1], b + st[0][1]]
    return xs, zs, p                                    # closes back to the first step, so the next ridge joins on


def layer_height(L):
    return max(layer_points(L)[1])


def ridges(d, first_cm=FIRST_CM):
    """The TsRidgeFilter of each layer: name, profile, width, pitch, count, TransZ (cm), RotZ, shift, left edge x0.

    TransZ is the centre of the layer's envelope (its full height); a gap is air between two envelopes."""
    out, tz, prev_h = [], first_cm, None
    for i, L in enumerate(d["layers"]):
        xs, zs, width = layer_points(L)
        h = max(zs)
        if prev_h is not None: tz = round(tz - (prev_h / 2 + L["gap"] + h / 2) / 10, 4)
        n = L.get("count") or int(EXTENT / L["period"])
        x0 = -(n // 2) * L["period"] - width / 2 + L["shift"]   # as rifi_kernel_fit.left_edge reads it back
        out.append({"name": f"RiFi{i + 1}", "x": xs, "z": zs, "width": width, "pitch": L["period"], "n": n, "tz": tz,
                    "rotz": L["rotz"], "shift": L["shift"], "x0": x0, "material": d["material"], "height": h})
        prev_h = h
    return out


# ------------------------------------------------------------------ thickness kernel
def interp(q, x, z):
    """Linear interpolation of the profile (x rising, equal x allowed: the later point wins, as numpy.interp)."""
    i = bisect.bisect_right(x, q) - 1
    if i < 0: return z[0]
    if i >= len(x) - 1: return z[-1]
    x0, x1 = x[i], x[i + 1]
    return z[i] if x1 <= x0 else z[i] + (z[i + 1] - z[i]) * (q - x0) / (x1 - x0)


def ridge_samples(x, z, width=None, n=200001, pitch=None, offset=0.0, span=None):
    """Thickness along one period of a TsRidgeFilter profile (TOPAS closes the profile at 0 on both ends).

    With a ridge spacing (pitch) wider than the ridge, the gap between two ridges holds no material. offset (mm) is
    where the ridge starts on the common grid, so plates of one period sampled with their own offsets add point by
    point (a laminate, or plates slid against each other by a tilt). span (mm) is the length that the n samples
    cover when it is not one period: the common period of plates with different periods."""
    x = [float(v) for v in x]; z = [float(v) for v in z]
    width = width or x[-1]
    if x[0] > 0: x = [0.0] + x; z = [0.0] + z
    if x[-1] < width: x = x + [width]; z = z + [0.0]
    period = max(pitch or width, width)
    if period > width * (1 + 1e-9): x += [math.nextafter(width, math.inf), period]; z += [0.0, 0.0]
    step = (span or period) / n
    return [interp(((k * step + step / 2) - offset) % period, x, z) for k in range(n)]


def ridge_period(r):
    """Period (mm) of a ridge: its spacing, or its width where no spacing is given."""
    return max(r.get("pitch") or 0, r["width"] or r["x"][-1])


PERIOD_UNIT = 1e-6     # mm, the grid on which two periods count as a whole-number ratio
MAX_OVERSAMPLE = 16    # a common period of several ridge periods gets that many times the samples, at most


def common_period(rs, limit=EXTENT):
    """The shortest length (mm) that holds a whole number of periods of every ridge in rs, or None.

    None when a period is off the PERIOD_UNIT grid or the common period is longer than limit, the size of the
    filter: such a filter never repeats, so no whole pattern lies in it."""
    ps = [ridge_period(r) for r in rs]
    if all(abs(p - ps[0]) < 1e-9 for p in ps): return ps[0]
    ks = [round(p / PERIOD_UNIT) for p in ps]
    if any(k < 1 or abs(k * PERIOD_UNIT - p) > 1e-9 for k, p in zip(ks, ps)): return None
    c = math.lcm(*ks) * PERIOD_UNIT
    return c if c <= limit * (1 + 1e-9) else None


def group_ridges(rs):
    """The combination rule of the thickness kernel: [(rotz, [ridges], aligned)], one entry per independent part.

    Ridges with the same orientation (RotZ mod 180) are aligned when they share a period or a common period
    (common_period): their thicknesses add point by point at their positions. A beam that crosses 1 mm ridges on
    2 mm ridges meets each pair of thicknesses in a fixed pattern, so the two are correlated and their kernels must
    not be convolved. Crossed ridges, and ridges of one orientation without a common period inside the filter,
    count as independent."""
    groups = {}
    for r in rs: groups.setdefault(round(float(r["rotz"]) % 180), []).append(r)
    out = []
    for rot, g in sorted(groups.items()):
        if common_period(g) is not None: out.append((rot, g, True))
        else: out.extend((rot, [r], False) for r in g)
    return out


def part_samples(group, spr, n):
    """Water equivalent thickness along one period of an aligned group (or one ridge), the common period of the
    group when its periods differ. A common period of several ridge periods gets more samples (MAX_OVERSAMPLE)."""
    rs = group
    x0 = rs[0].get("x0") or 0.0
    span = None
    if len(rs) > 1 and any(abs(ridge_period(r) - ridge_period(rs[0])) >= 1e-9 for r in rs):
        span = common_period(rs)
        if span is None: raise ValueError("ridges without a common period do not add point by point")
        n *= min(MAX_OVERSAMPLE, math.ceil(span / max(ridge_period(r) for r in rs) - 1e-9))
    tot = None
    for r in rs:
        s = ridge_samples(r["x"], r["z"], r["width"], n=n, pitch=r.get("pitch"), offset=(r.get("x0") or 0.0) - x0, span=span)
        f = spr(r["material"])
        tot = [v * f for v in s] if tot is None else [a + v * f for a, v in zip(tot, s)]
    return tot


def histogram(samples, step):
    lo = math.floor(min(samples) / step) * step
    nb = int((max(samples) - lo) / step) + 2
    w = [0] * nb
    for s in samples: w[min(int((s - lo) / step), nb - 1)] += 1
    while w and w[-1] == 0: w.pop()
    tot = float(len(samples))
    return [lo + (i + 0.5) * step for i in range(len(w))], [c / tot for c in w]


def convolve(a, b, step):
    ta, wa = a; tb, wb = b
    w = [0.0] * (len(wa) + len(wb) - 1)
    for i, x in enumerate(wa):
        if x:
            for j, y in enumerate(wb): w[i + j] += x * y
    return [ta[0] + tb[0] - step / 2 + (k + 0.5) * step for k in range(len(w))], w


def moments(t, w):
    m = sum(a * b for a, b in zip(t, w)); return m, math.sqrt(max(sum(b * (a - m) ** 2 for a, b in zip(t, w)), 0.0))


MAX_BINS = 2000        # bins of the convolved kernel; convolve() costs bins times bins in pure Python
MAX_RIPPLE_BINS = 400  # kernel bins in filtered(); its cost is curve points times bins per energy


def kernel_step(spans, step=0.01, nparts=1):
    """Histogram step (mm water) for parts of these spans: step itself, or a whole multiple of it once the convolved
    kernel would pass MAX_BINS. Each part adds up to two bins beyond its span, hence the margin."""
    room = MAX_BINS - 2 * nparts
    return step * max(1, math.ceil(sum(spans) / step / room - 1e-9))


def kernel(d, step=0.01, n=6000):
    """Thickness kernel of a definition in mm water: grid, weights (sum 1), mean, sigma, raw samples per part, step.

    Thin filters keep step; a tall continuous stack gets coarser bins (kernel_step), so a live evaluation stays
    cheap for every valid definition. Mean and sigma come from the samples, so the bins do not change them."""
    spr = lambda mat: 1.0 if mat.upper() in ("G4_WATER", "WATER") else d["spr"]
    parts = [part_samples(g, spr, n) for _, g, _aligned in group_ridges(ridges(d))]
    step = kernel_step([max(p) - min(p) for p in parts], step, len(parts))
    k = None
    for s in parts:
        h = histogram(s, step)
        k = h if k is None else convolve(k, h, step)
    t, w = k
    # moments from the samples, not the bins: independent parts add their means and their variances
    ms = [sum(p) / len(p) for p in parts]
    var = sum(sum((x - m) ** 2 for x in p) / len(p) for p, m in zip(parts, ms))
    return {"t": t, "w": w, "mean": sum(ms), "sigma": math.sqrt(var), "parts": parts, "step": step}


def rebin(t, w, step):
    """The kernel on coarser bins of width step (a whole multiple of its own), centres at (k + 0.5) step."""
    out = {}
    for a, b in zip(t, w):
        if b > 0: k = math.floor(a / step); out[k] = out.get(k, 0.0) + b
    return [(k + 0.5) * step for k in sorted(out)], [out[k] for k in sorted(out)]


def design_spacing(t, w, tol=1e-3, discrete=0.98):
    """Layer spacing (mm water) the kernel is made for: its full width, plus one level spacing for discrete levels.

    N equally spaced levels s apart fill a gap of N s (a 4-step staircase of 1 mm: 4 mm PMMA); a continuous kernel
    fills its own width. The kernel counts as discrete when its levels (bins above tol) hold nearly all the weight;
    the flanks of steps hold the rest. A continuous slope may also fall below tol per bin once it is tall."""
    if len(t) < 2: return 0.0                           # one level: nothing to fill
    step = t[1] - t[0]
    runs = []                                           # runs of occupied bins = discrete levels
    for x, y in zip(t, w):
        if y <= tol: continue
        if runs and x - runs[-1][-1][0] < 1.5 * step: runs[-1].append((x, y))
        else: runs.append([(x, y)])
    if not runs: return 0.0
    held = sum(y for r in runs for _, y in r) / (sum(w) or 1.0)
    if 2 <= len(runs) <= 16 and all(len(r) <= 3 for r in runs) and held >= discrete:
        c = [sum(x * y for x, y in r) / sum(y for _, y in r) for r in runs]
        return (c[-1] - c[0]) * len(c) / (len(c) - 1)
    occ = [x for x, y in zip(t, w) if y > 0]
    return occ[-1] - occ[0] + step


# ------------------------------------------------------------------ printed material and the scale check
def material_block(d):
    """TOPAS material of a printed filter (Ma/PLA at the definition's density), or "" for a Geant4 material."""
    m = MATERIALS.get(d["material"])
    if not m: return ""
    tot = sum(n * a for _, n, a in m["elements"])
    names = " ".join(f'"{e}"' for e, _, _ in m["elements"])
    fr = " ".join(f"{n * a / tot:.6f}" for _, n, a in m["elements"])
    k, mat = len(m["elements"]), d["material"]
    return (f"\n# {m['label']} printed, s_m {m['s_m']:g}: SPR {d['spr']:.3f} at {d['density']:g} g/cm3; no I value given, "
            f"so Geant4 takes Bragg's rule of the elements\n"
            f"sv:Ma/{mat}/Components = {k} {names}\nuv:Ma/{mat}/Fractions = {k} {fr}\n"
            f"d:Ma/{mat}/Density = {d['density']:g} g/cm3\ns:Ma/{mat}/DefaultColor = \"grey\"\n")


def material_info(d):
    """s_m, density, its band and the SPR band of a printed filter, or None for a material with a typed SPR."""
    m = MATERIALS.get(d["material"])
    if not m: return None
    lo, hi = m["band"]
    return {"material": d["material"], "s_m": m["s_m"], "density": d["density"], "nominal": m["density"],
            "band": [lo, hi], "spr": d["spr"], "spr_band": [round(m["s_m"] * lo, 4), round(m["s_m"] * hi, 4)]}


def scale_check(d, mean_wet, mass_g=None, aperture=None):
    """The scale check of a printed filter: what its mass says about its mean water equivalent thickness.

    Mean thickness = volume / area and volume = mass / density, so the mean water equivalent thickness is
    s_m * mass / area: the density cancels. It is the one number that a poor print cannot falsify (a sagging flank or
    an underfilled layer only moves material, the mass counts it). The mass says nothing about sigma_t.
    mean_wet is the kernel mean of the drawing (mm water at the definition's density); aperture [x, y] mm defaults to
    the definition's. Returns the expected masses over the density band and, with a mass, the check."""
    m = MATERIALS.get(d["material"])
    if not m: raise ValueError(f"scale check: material {d['material']} has no mass stopping power ratio here (PLA has)")
    ap = aperture or d.get("aperture")
    if not ap: raise ValueError("scale check: the aperture (x and y in mm) is missing")
    if not isinstance(ap, (list, tuple)) or len(ap) != 2: raise ValueError("scale check: aperture must be [x, y] in mm")
    ax, ay = _num(ap[0], "aperture x", 1, 500), _num(ap[1], "aperture y", 1, 500)
    area = ax * ay                                                     # mm2
    t_mat = mean_wet / d["spr"]                                        # mm material in the drawing
    vol_cm3 = t_mat * area / 1000.0
    lo, hi = m["band"]
    out = {"aperture": [ax, ay], "volume_cm3": round(vol_cm3, 4), "mean_mat": round(t_mat, 4),
           "mass_expected": round(vol_cm3 * d["density"], 3), "mass_band": [round(vol_cm3 * lo, 3), round(vol_cm3 * hi, 3)]}
    if mass_g is None: return out
    mass = _num(mass_g, "mass (g)", 0.001, 100000)
    wet = m["s_m"] * mass * 1000.0 / area                              # mm water; water is 1 g/cm3 = 1e-3 g/mm3
    rho = mass / vol_cm3
    out.update({"mass": mass, "wet": round(wet, 4), "percent": round(100.0 * wet / mean_wet, 2),
                "density_implied": round(rho, 4), "in_band": lo <= rho <= hi})
    return out


# ------------------------------------------------------------------ ripple and lateral width from reference curves
REF_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rifi_ref.json")
LAYERS = 6            # SOBP layers, as auswertung.py of the shape comparison


def reference():
    with open(REF_FILE, encoding="utf-8") as fh: return json.load(fh)


def _lin(z, y):
    n = len(z); mz = sum(z) / n; my = sum(y) / n
    sxx = sum((a - mz) ** 2 for a in z) or 1.0
    b = sum((a - mz) * (c - my) for a, c in zip(z, y)) / sxx
    return b, my - b * mz


def _shift(z0, dz, d, q):
    """Curve value at depth q, zero beyond its end and its first value before it."""
    f = (q - z0) / dz
    if f <= 0: return d[0]
    i = int(f)
    if i >= len(d) - 1: return 0.0 if f > len(d) - 1 else d[-1]
    return d[i] + (d[i + 1] - d[i]) * (f - i)


def sobp_ripple(z0, dz, d, delta):
    """Peak-to-peak (%) of LAYERS copies shifted by delta, over two whole periods in the middle of the plateau,
    after a straight line is taken off (as sobp() in workspace/offen/rifi_formvergleich/auswertung.py)."""
    zs = [z0 + i * dz for i in range(len(d))]
    peak = zs[max(range(len(d)), key=d.__getitem__)]
    lo, hi = peak - (LAYERS - 2.5) * delta, peak - 1.5 * delta
    idx = [i for i, z in enumerate(zs) if lo <= z <= hi]
    if len(idx) < 3: return None
    s = [sum(_shift(z0, dz, d, zs[i] + k * delta) for k in range(LAYERS)) for i in idx]
    zz = [zs[i] for i in idx]
    b, a = _lin(zz, s)
    rest = [v - (a + b * z) for v, z in zip(s, zz)]
    return 100 * (max(rest) - min(rest)) / (sum(s) / len(s))


def ripple_step(t, step=0.05):
    """Bin width (mm water) for filtered(): step, or for a kernel wider than MAX_RIPPLE_BINS of it a whole multiple of
    the kernel's own bin width, so every ripple bin takes the same number of kernel bins (no comb in the kernel)."""
    if len(t) < 2: return step
    want = (t[-1] - t[0]) / MAX_RIPPLE_BINS
    if want <= step: return step
    ks = round(t[1] - t[0], 9)
    return round(ks * math.ceil(max(want, step) / ks - 1e-9), 9)


def filtered(curve, t, w, step=0.05):
    """The curve without filter, convolved with the kernel (rebinned to step for speed): IDD(z) = sum K(t) IDD0(z + t).

    A wide kernel is rebinned coarser (ripple_step), so the cost stays bounded."""
    rs = ripple_step(t, step)
    if rs == step:                                      # thin kernels: offsets k step, as always
        tb = {}
        for a, b in zip(t, w):
            if b > 0: k = round(a / step); tb[k] = tb.get(k, 0.0) + b
        offs = [(k * step, b) for k, b in tb.items()]
    else:                                               # floor bins as rebin(): round() would split ties unevenly
        offs = list(zip(*rebin(t, w, rs)))
    dz, d = curve["dz"], curve["d"]
    n, out = len(d), [0.0] * len(d)
    for off, b in offs:                                 # one pass per kernel bin: the curve shifted by off, as _shift
        f = off / dz
        if f <= 0:                                      # no thickness: before the curve it keeps its first value
            out = [o + b * _shift(0.0, 1.0, d, i + f) for i, o in enumerate(out)]; continue
        j = int(f); fr = f - j
        sh = [a + (c - a) * fr for a, c in zip(d[j:], d[j + 1:])]
        if j < n and fr == 0: sh.append(d[-1])
        out = [o + b * v for o, v in zip(out, sh)] + out[len(sh):]
    return out


def ripple_table(t, w, deltas):
    """Ripple (%) per reference energy and spacing delta (mm water), with filter and without."""
    ref = reference()
    out = {}
    for e, c in ref["curves"].items():
        f = filtered(c, t, w)
        out[e] = {"filter": [sobp_ripple(c["z0"], c["dz"], f, dl) for dl in deltas],
                  "none": [sobp_ripple(c["z0"], c["dz"], c["d"], dl) for dl in deltas]}
    return out


def lateral(mean_wet):
    """Estimated extra lateral sigma (mm) at the isocentre per energy: c(E) * sqrt(mean thickness in mm water)."""
    ref = reference()
    return {e: round(c * math.sqrt(max(mean_wet, 0.0)), 2) for e, c in ref["lateral_coef"].items()}


# ------------------------------------------------------------------ manufacturing hints
def hints(d):
    """Notes for building the filter: [(level, text_en, text_de)], level 'ok', 'info' or 'warn'."""
    out = []
    rs = ridges(d)
    for i, (L, r) in enumerate(zip(d["layers"], rs)):
        tag = f"Layer {i + 1}", f"Lage {i + 1}"
        xs, zs = r["x"], r["z"]
        seg = [(b0 - a0, za) for a0, b0, za, zb in zip(xs, xs[1:], zs, zs[1:]) if abs(zb - za) < 1e-9 and b0 - a0 > 1.5 * EDGE]
        gapw = L["period"] - r["width"]
        if gapw <= 1e-6 and len(seg) > 1 and abs(zs[0] - zs[-1]) < 1e-9 and seg[0][1] == zs[0] and seg[-1][1] == zs[-1] \
                and xs[1] - xs[0] > 1.5 * EDGE and xs[-1] - xs[-2] > 1.5 * EDGE:
            seg = [(seg[0][0] + seg[-1][0], zs[0])] + seg[1:-1]        # the flat at the end runs on into the next ridge
        flats = [w for w, _ in seg]
        feat = min(flats + ([gapw] if gapw > 1e-6 else [])) if flats or gapw > 1e-6 else None
        if feat is not None:
            lvl = "warn" if feat < 0.2 else "info"
            out.append((lvl, f"{tag[0]}: smallest feature {feat + EDGE:.2f} mm", f"{tag[1]}: kleinste Strukturbreite {feat + EDGE:.2f} mm".replace(".", ",")))
        std = lambda x: any(abs(x - q) < 1e-6 for q in PLATES)
        plates = ", ".join(f"{q:g}" for q in PLATES)
        if d["material"] in MATERIALS:                  # printed: no plates to match, the scale check calibrates it
            out.append(("info", f"{tag[0]}: printed in {d['material']}, base plate {L['base']:g} mm; weigh it (scale check)",
                        f"{tag[1]}: gedruckt in {d['material']}, Grundplatte {L['base']:g} mm; wiegen (Waageprobe)".replace(".", ",")))
            continue
        if "steps" in L:
            hs = sorted({h for _, h in L["steps"]})
            odd = sorted({round(b - a, 4) for a, b in zip(hs, hs[1:]) if not std(round(b - a, 4))})
            if odd:
                v = ", ".join(f"{x:g}" for x in odd)
                out.append(("warn", f"{tag[0]}: steps of {v} mm match no standard plate ({plates} mm)",
                            f"{tag[1]}: Stufen von {v} mm passen zu keiner Standardplatte ({plates} mm)".replace(".", ",")))
            else:
                out.append(("ok", f"{tag[0]}: all steps match standard plates", f"{tag[1]}: alle Stufen passen zu Standardplatten"))
        else:
            out.append(("info", f"{tag[0]}: continuous profile, milled or printed", f"{tag[1]}: stetiges Profil, gefräst oder gedruckt"))
        if not L["base"]:
            out.append(("info", f"{tag[0]}: no base plate", f"{tag[1]}: keine Grundplatte"))
        elif std(L["base"]):
            out.append(("ok", f"{tag[0]}: base plate {L['base']:g} mm", f"{tag[1]}: Grundplatte {L['base']:g} mm".replace(".", ",")))
        else:
            out.append(("warn", f"{tag[0]}: base plate {L['base']:g} mm matches no standard plate",
                        f"{tag[1]}: Grundplatte {L['base']:g} mm passt zu keiner Standardplatte".replace(".", ",")))
    same = {}                                           # layers per orientation, as group_ridges sorts them
    for k, r in enumerate(rs): same.setdefault(round(float(r["rotz"]) % 180), []).append(k)
    for idx in same.values():
        g = [rs[k] for k in idx]
        cp = common_period(g)
        ks = ", ".join(str(k + 1) for k in idx)
        if cp is None:                                  # the kernel convolves them: true only on average over the filter
            out.append(("warn", f"Aligned layers {ks} have periods without a common period inside the filter ({EXTENT:g} mm): the kernel treats them as independent, which holds only on average over the whole filter, not for one beam spot",
                        f"Gleich ausgerichtete Lagen {ks} haben Perioden ohne gemeinsame Periode innerhalb des Filters ({EXTENT:g} mm): der Kern behandelt sie als unabhängig, das gilt nur im Mittel über den ganzen Filter, nicht für einen Strahlfleck"))
        elif any(abs(ridge_period(r) - cp) >= 1e-9 for r in g):   # different periods: say over which length they were added
            out.append(("info", f"Aligned layers {ks} have different periods: the kernel adds them over their common period of {cp:g} mm, so it depends on their offsets",
                        f"Gleich ausgerichtete Lagen {ks} haben verschiedene Perioden: der Kern addiert sie über ihre gemeinsame Periode von {cp:g} mm, er hängt also von ihrem Versatz ab".replace(".", ",")))
        # a layer of another orientation between two aligned ones also keeps them apart
        if cp is not None and any(b != a + 1 or d["layers"][b]["gap"] > 0 for a, b in zip(idx, idx[1:])):
            out.append(("warn", "Aligned layers " + ", ".join(str(k + 1) for k in idx) + " have air between them: laminated layers must touch (task 3176), only crossed ones tolerate a gap",
                        "Gleich ausgerichtete Lagen " + ", ".join(str(k + 1) for k in idx) + " haben Luft dazwischen: laminierte Lagen müssen anliegen (Task 3176), nur gekreuzte vertragen Spalt"))
    return [{"level": a, "en": b, "de": c} for a, b, c in out]


# ------------------------------------------------------------------ SVG mask for the laser lab
def svg_mask(d, i, margin=10.0, hole=3.0):
    """Top view of layer i in millimetres (1 user unit = 1 mm): stripes shaded by height, cut lines at every step,
    and four registration holes at the same place on every layer, so pins through them line the layers up."""
    L = d["layers"][i]; r = ridges(d)[i]
    # a turned plate needs room for its corners; every layer gets the size of the widest, so the holes coincide
    turn = lambda r: abs(math.cos(math.radians(r))) + abs(math.sin(math.radians(r)))
    size = round(EXTENT * max(turn(M["rotz"]) for M in d["layers"]) + 2 * margin, 3)
    off = (size - EXTENT) / 2
    xs, zs = r["x"], r["z"]
    hmax = max(zs) or 1.0
    # flat runs of the profile, as (start, end, height) within one ridge
    runs = []
    for a, b, za, zb in zip(xs, xs[1:], zs, zs[1:]):
        if b - a <= 1.5 * EDGE: continue
        runs.append((a, b, (za + zb) / 2))
    rects = []
    for k in range(r["n"] + 1):
        left = r["x0"] + k * r["pitch"]
        for a, b, h in runs:
            x1, x2 = max(left + a, -EXTENT / 2), min(left + b, EXTENT / 2)
            if x2 <= x1: continue
            g = int(235 - 175 * h / hmax)
            rects.append(f'<rect x="{x1 + EXTENT / 2 + off:.3f}" y="{off:.3f}" width="{x2 - x1:.3f}" height="{EXTENT:.3f}" '
                         f'fill="rgb({g},{g},{g})" stroke="#000" stroke-width="0.05"/>')
    c = size / 2
    rot = f' transform="rotate({-L["rotz"]:g} {c:.3f} {c:.3f})"' if L["rotz"] else ""
    holes = "".join(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{hole / 2:g}" fill="none" stroke="#d00" stroke-width="0.1"/>'
                    for x in (margin / 2, size - margin / 2) for y in (margin / 2, size - margin / 2))
    label = f'{d["name"]} layer {i + 1}: period {L["period"]:g} mm, height {hmax:g} mm, rotz {L["rotz"]:g} deg, base {L["base"]:g} mm'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size:g}mm" height="{size:g}mm" viewBox="0 0 {size:g} {size:g}">\n'
            f'<title>{label}</title>\n<rect x="0" y="0" width="{size:g}" height="{size:g}" fill="none" stroke="#000" stroke-width="0.1"/>\n'
            f'<g{rot}>\n' + "\n".join(rects) + f'\n</g>\n{holes}\n'
            f'<text x="{margin:.1f}" y="{size - 1.5:.1f}" font-size="2.5" font-family="sans-serif">{label}</text>\n</svg>\n')


# ------------------------------------------------------------------ library in the workspace
def library_dir(wb=None):
    wb = wb or os.environ.get("OPENTOPAS_WB_DIR")
    return os.path.join(wb, "rifi") if wb else None


def library(wb=None):
    """Saved definitions by name; a broken file is skipped."""
    p = library_dir(wb); out = {}
    if not p or not os.path.isdir(p): return out
    for f in sorted(os.listdir(p)):
        if not f.endswith(".json"): continue
        try:
            with open(os.path.join(p, f), encoding="utf-8") as fh: d = validate(json.load(fh))
            if d["name"] == f[:-5]: out[d["name"]] = d   # keyed as remove() finds it
        except (OSError, ValueError, TypeError, KeyError): continue
    return out


def save(d, wb=None):
    d = validate(d); p = library_dir(wb)
    if not p: raise ValueError("no workspace")
    os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, d["name"] + ".json"), "w", encoding="utf-8") as fh: json.dump(d, fh, indent=1, ensure_ascii=False)
    return d


def remove(name, wb=None):
    p = library_dir(wb)
    if not p or not name_ok(name): raise ValueError("bad name")
    f = os.path.join(p, name + ".json")
    if os.path.exists(f): os.remove(f)
