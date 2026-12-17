#!/usr/bin/env python3
"""Builds matRad proton machines for plan comparisons from a template machine: a constant WET layer grid, optionally
with a ripple filter folded into every depth dose and its extra spot size added in air.

Layer grid: the template's energies are about 3 mm WET apart (protons_Generic), too coarse for a 2 mm grid. So the
machine gets one energy per target peak position p_k = anchor + k * spacing (anchor: a target's distal edge, default
the template's deepest peak), made from the template entry with the nearest peak, its depth tables shifted by p_k - peakPos (at most half the template step; over 1.5 mm the Bragg peak
width barely changes). The energy is interpolated over the peak position. With matRad's longitudinal spot spacing set
below the grid (e.g. 0.5 mm), every energy of the machine stays available and the grid is exactly the one built here.

Filter: Weber and Kraft 1999 as in rifi_kernel_fit.py and the convolution model of rifi_formvergleich:
    Z_with(z) = sum_i w_i * Z_without(z + t_i)
with the kernel (t_i, w_i) of the filter in mm WET. Lateral tables and LET move with the mean thickness. The peak
range (R80) is taken from the folded curve; the peak position written is p_k, made from the template curve whose own
peak lies at p_k + mean thickness, so machines with and without a filter share one grid phase. Without that, a filter machine built from the same
energies has its peaks about the mean thickness shallower, and a target edge can fall between two layers (2.4 mm short
for stp4 at the cube of the plan comparison, which showed as 4.9 % ripple and a hot last layer).

Extra spot size: the filter's angular spread adds sigma_x(E) in quadrature to the spot size in air at the isocentre,
sigma_x(E) = a * (E / 100 MeV)^b, fitted to TOPAS values behind the nozzle model (rifi_position, rifi_treppe).
With --filter-dist L (filter to isocentre, mm) the spread theta = sigma_x / L keeps growing on its way (sigma(z), task
4174): the focus table gets theta * (L - SAD + dist) over the source distance, so the skin sees the spot as wide as it is
there, and the lateral kernels get theta^2 * (2 L z + z^2) at water depth z on top, the growth inside the patient
(Fermi-Eyges: an initial angular spread adds theta^2 * distance^2 to the variance, independent of the scattering in
the patient). The depth term takes the skin at the isocentre; for a skin d before it the term is too large by
2 theta^2 d z, a few percent of the filter's share at 108 cm.
Without --filter-dist only the spot size in air at the isocentre changes.

Kernels: stepsN:MEAN:SIGMA (N equal steps: steps4 for stp4 and stp3, steps2 for one binary plate), box:MEAN:SIGMA (t4), gauss:MEAN:SIGMA, none.
Usage:
  python3 filter_machine.py --template protons_Generic.mat --name PV_stp4_464 --spacing 4.64 \
      --kernel steps4:1.74:1.30 --extra-sigma 4.40:-1.07 --anchor 90 --out protons_PV_stp4_464.mat
"""
import argparse, copy, datetime, os, sys
import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rifi_kernel_fit import kernel as smooth_kernel  # noqa: E402

DEPTH_KEYS = ("sigma", "sigma1", "sigma2", "weight", "LET")


def filter_kernel(spec):
    """'steps4:1.74:1.30' -> thicknesses [mm WET] and weights (sum 1); 'none' -> no filter."""
    if spec in (None, "", "none"): return np.array([0.0]), np.array([1.0])
    shape, mean, sig = spec.split(":"); mean, sig = float(mean), float(sig)
    if shape.startswith("steps") and shape[5:].isdigit():
        # n steps of equal area, step height h: sd = h * sqrt((n^2 - 1) / 12), so h * sqrt(1.25) for stp4 and h / 2
        # for one binary plate (steps2, the half plate of a switchable filter)
        n = int(shape[5:])
        if n < 2: raise ValueError(f"filter kernel {spec}: stepsN needs N >= 2")
        h = sig / np.sqrt((n * n - 1) / 12.0)
        return mean + h * (np.arange(n) - (n - 1) / 2.0), np.full(n, 1.0 / n)
    return smooth_kernel(shape, mean, sig)


def extra_sigma(spec, energy):
    """Added spot sigma in air at the isocentre [mm] for 'a:b' (a * (E/100)^b), 0 for none."""
    if spec in (None, "", "none"): return 0.0
    a, b = (float(x) for x in spec.split(":"))
    return a * (energy / 100.0) ** b


def r80_after_peak(z, y):
    i = int(np.argmax(y)); lvl = 0.8 * y[i]
    for k in range(i, len(y) - 1):
        if y[k] >= lvl > y[k + 1]: return z[k] + (z[k + 1] - z[k]) * (y[k] - lvl) / (y[k] - y[k + 1])
    return float("nan")


def fine_peak(z, y):
    """Peak position from a parabola through the maximum and its neighbours (the tables are 0.2 mm near the peak)."""
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1 and z[i + 1] - z[i] == z[i] - z[i - 1]:
        d = y[i - 1] - 2 * y[i] + y[i + 1]
        if d < 0: return z[i] + 0.5 * (z[i] - z[i - 1]) * (y[i - 1] - y[i + 1]) / d
    return z[i]


def dense(z, y, step=0.05):
    """Curve on a uniform grid (the template grid is irregular, which biases the parabola of fine_peak)."""
    zz = np.arange(0.0, float(z[-1]) + 1e-9, step)
    return zz, np.interp(zz, np.asarray(z, float), np.asarray(y, float))


def col(x): return np.asarray(x, float).reshape(-1, 1)


def scalar(x):
    """A number from loadmat, which wraps it in one or more 1 x 1 (object) arrays."""
    while isinstance(x, np.ndarray): x = x.ravel()[0]
    return float(x)


def _fold(ent, P, E, p_src, t, w):
    """Template curve shifted so that its unfolded peak sits at p_src, on a dense grid, and folded with the kernel."""
    j = int(np.argmin(abs(P - p_src))); s = p_src - P[j]; e0 = ent[j]
    z = e0["depths"].ravel().astype(float)
    # shifted template curve: value at depth z is the template's at z - s (deeper peak for s > 0)
    Z0 = np.interp(z - s, z, e0["Z"].ravel(), left=e0["Z"].ravel()[0], right=0.0)
    # dense uniform grid so that folding and the peak search do not depend on the irregular template grid
    zz = np.arange(0.0, z[-1] + s + 1e-9, 0.05)
    Zd = np.interp(zz, z, Z0, left=Z0[0], right=0.0)
    Zf = sum(wi * np.interp(zz + ti, zz, Zd, left=Zd[0], right=0.0) for ti, wi in zip(t, w))
    return dict(e0=e0, z=z, s=s, zz=zz, Zf=Zf, energy=float(np.interp(p_src, P, E)))


def build(template, spacing, kernel_spec="none", sigma_spec="none", depth_min=0.0, depth_max=None, anchor=None, filter_dist=None):
    """New data array (1 x N record array like the template's) and a list of (energy, peak, range, sigma_air).

    The peaks of the built machine, after folding, lie on anchor + k * spacing (default anchor: the template's deepest
    peak). So machines with and without a filter share one grid phase, and a target edge at the anchor gets a layer.
    """
    data = template["machine"]["data"][0, 0]
    sad = scalar(template["machine"]["meta"][0, 0]["SAD"]) if filter_dist else None
    ent = [data[0, j] for j in range(data.shape[1])]
    E = np.array([float(e["energy"].ravel()[0]) for e in ent])
    # peaks from the curves: the template's peakPos differs from the maximum of its own Z by up to a few tenths of a mm
    P = np.array([fine_peak(*dense(e["depths"].ravel(), e["Z"].ravel())) for e in ent])
    t, w = filter_kernel(kernel_spec)
    tmean = float(np.sum(t * w))
    a = P[-1] if anchor is None else float(anchor)
    hi = P[-1] if depth_max is None else min(depth_max, P[-1])
    lo = max(P[0], depth_min)
    targets = a + spacing * np.arange(np.floor((lo - a) / spacing) - 2, np.ceil((hi - a) / spacing) + 1)
    out, info = [], []
    for p in targets:
        # the filter pulls the peak back by about its mean thickness: start from the unfolded peak that lands on p
        # the nominal peak of a filter layer is the unfolded one pulled back by the mean thickness, the centre of its
        # sub-peaks; the maximum of a step-folded curve jumps between sub-peaks and would make the grid irregular
        if not lo - 1e-9 <= p <= hi + 1e-9 or not P[0] - 1e-9 <= p + tmean <= P[-1] + 1e-9: continue
        f = _fold(ent, P, E, p + tmean, t, w)
        e0, z, s, zz, Zf, energy, peak = f["e0"], f["z"], f["s"], f["zz"], f["Zf"], f["energy"], float(p)
        r80 = r80_after_peak(zz, Zf)
        # output depth grid as in the template: coarse plateau, 0.1 mm around the peak, 0.5 mm in the tail
        last = zz[np.where(Zf > 1e-4 * Zf.max())[0][-1]]
        g = np.unique(np.round(np.concatenate([np.arange(0, max(peak - 15, 0), 1.0), np.arange(max(peak - 15, 0), peak + 8, 0.1),
                                               np.arange(peak + 8, last + 0.5, 0.5)]), 3))
        e = copy.deepcopy(e0)
        e["energy"] = np.array([[energy]]); e["peakPos"] = np.array([[peak]]); e["range"] = np.array([[r80]])
        e["depths"] = col(g); e["Z"] = col(np.interp(g, zz, Zf))
        for k in DEPTH_KEYS:
            if k in e.dtype.names:
                v = e0[k].ravel().astype(float)
                e[k] = col(np.interp(g - s + tmean, z, v, left=v[0], right=v[-1]))
        if "sigma1" in e.dtype.names: e["sigma1"][0, 0] = 0.0      # as in the template: no spread at the surface
        if "sigma" in e.dtype.names: e["sigma"][0, 0] = 0.0
        sp = e["energySpectrum"][0, 0]
        rel = float(sp["sigma"].ravel()[0]) / float(sp["mean"].ravel()[0])
        sp["mean"] = np.array([[energy]]); sp["sigma"] = np.array([[energy * rel]])
        f = e["initFocus"][0, 0]
        add2 = extra_sigma(sigma_spec, energy) ** 2
        if filter_dist and add2 > 0:
            theta = np.sqrt(add2) / filter_dist                  # rad, angular spread of the filter
            d0 = np.ravel(f["dist"]).astype(float); s0 = np.ravel(f["sigma"]).astype(float)
            dist = np.unique(np.concatenate([d0, np.arange(d0.min(), d0.max() + 1e-9, 50.0)]))
            grow = theta * np.clip(filter_dist - sad + dist, 0.0, None)
            f["dist"] = dist.reshape(1, -1)
            f["sigma"] = np.sqrt(np.interp(dist, d0, s0) ** 2 + grow ** 2).reshape(1, -1)
            zg = e["depths"].ravel()
            dz2 = theta ** 2 * (2 * filter_dist * zg + zg ** 2)
            for k in ("sigma", "sigma1", "sigma2"):
                if k in e.dtype.names: e[k] = col(np.sqrt(e[k].ravel() ** 2 + dz2))
        else:
            f["sigma"] = np.sqrt(f["sigma"].astype(float) ** 2 + add2)
        f["SisFWHMAtIso"] = np.array([[float(np.sqrt((float(f["SisFWHMAtIso"].ravel()[0]) / 2.3548) ** 2 + add2) * 2.3548)]])
        em = f["emittance"][0, 0]
        for k in ("sigmaX", "sigmaY"):
            em[k] = np.array([[float(np.sqrt(float(em[k].ravel()[0]) ** 2 + add2))]])
        out.append(e)
        info.append((energy, peak, r80, float(f["SisFWHMAtIso"].ravel()[0]) / 2.3548))
    arr = np.empty((1, len(out)), dtype=data.dtype)
    for j, e in enumerate(out): arr[0, j] = e
    return arr, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--template", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--spacing", type=float, required=True, help="constant peak distance [mm WET]")
    ap.add_argument("--kernel", default="none", help="filter kernel, e.g. steps4:1.74:1.30 or box:2.58:1.32")
    ap.add_argument("--extra-sigma", default="none", help="a:b for sigma_x = a * (E/100 MeV)^b [mm], added in quadrature")
    ap.add_argument("--filter-dist", type=float, help="filter to isocentre [mm]: the extra spread grows in air and in the patient (sigma(z))")
    ap.add_argument("--depth-min", type=float, default=0.0, help="shallowest peak to keep [mm]")
    ap.add_argument("--depth-max", type=float, help="deepest peak, start of the grid [mm] (default: the template's)")
    ap.add_argument("--anchor", type=float, help="depth [mm] that gets a peak, e.g. a target's distal edge (default: the template's deepest peak)")
    ap.add_argument("--out")
    a = ap.parse_args()
    tpl = sio.loadmat(a.template)
    arr, info = build(tpl, a.spacing, a.kernel, a.extra_sigma, a.depth_min, a.depth_max, a.anchor, a.filter_dist)
    mach = copy.deepcopy(tpl["machine"])
    mach["data"][0, 0] = arr
    meta = mach["meta"][0, 0]
    meta["name"] = np.array([a.name]); meta["created_by"] = np.array(["filter_machine.py (OpenTOPAS Workbench)"])
    meta["created_on"] = np.array([datetime.date.today().strftime("%d-%b-%Y")])
    meta["description"] = np.array([f"{len(info)} energies {a.spacing} mm WET apart from {os.path.basename(a.template)}, "
                                    f"filter kernel {a.kernel}, extra spot sigma {a.extra_sigma}"
                                    + (f", growing from a filter {a.filter_dist:g} mm before the isocentre" if a.filter_dist else "")])
    out = a.out or f"protons_{a.name}.mat"
    sio.savemat(out, {"machine": mach}, do_compression=True)
    gaps = np.diff([i[1] for i in info])
    print(f"-> {out}: {len(info)} energies {info[0][0]:.1f}-{info[-1][0]:.1f} MeV, peaks {info[0][1]:.1f}-{info[-1][1]:.1f} mm, "
          f"gaps {gaps.min():.2f}-{gaps.max():.2f} mm, spot sigma {info[0][3]:.2f}-{info[-1][3]:.2f} mm")


if __name__ == "__main__":
    main()
