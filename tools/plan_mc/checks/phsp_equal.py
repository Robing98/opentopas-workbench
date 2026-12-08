"""Same dose and LETd from one phase space run per field as from one TOPAS run per spot (topas_writer source phsp).

One synthetic field (gantry 30, spots off axis, beam model with divergence, correlation and energy spread) in a water
box, written both ways for several seeds. The comparison follows workspace/offen/perf/spot_runs/scripts/auswerten.py
gleich: Welch t of the total dose and of the LETd over the grid, and a voxel t test (dose where the dose is above 10 %
of its maximum, LETd where the dose is above 50 %), whose share of voxels beyond the 95 % bound should be near 5 %.

    python3 phsp_equal.py write OUTDIR [--seeds 8] [--histories 100000]
    python3 phsp_equal.py check OUTDIR [--workspace WS]

Queue the files with wbqueue.py. --workspace adds the wall times of the workbench record (only meaningful when no
other TOPAS run was active). The phase space files ps_s*.phsp follow from the seeds and can be deleted after the runs.
"""
import argparse, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from plan_mc import beam_model, plan as pl, topas_io, topas_writer as tw  # noqa: E402

HALF, BIN = 90.0, 4.0                      # water cube around the isocenter [mm]
ENERGIES = (100.0, 110.0, 120.0, 130.0, 140.0, 150.0)
GRID = np.arange(-30.0, 30.1, 6.0)         # spot positions at the isocenter [mm]


def field():
    layers = []
    for k, e in enumerate(ENERGIES):
        x, y = np.meshgrid(GRID, GRID + 0.5 * k)
        w = 1.0 + 0.5 * k + 0.02 * (x + 30.0)          # weights vary, so the rounding to histories differs per spot
        layers.append(pl.Layer(e, x.ravel().tolist(), y.ravel().tolist(), w.ravel().tolist()))
    f = pl.Field("F1", 1, 30.0, 0.0, (0.0, 0.0, 0.0), layers, "particles")
    return pl.Plan("phsp_equal", "HFS", [f]), f


def model():
    m = beam_model.generic(energies=list(ENERGIES), spread=0.6)
    for r in m.rows: r.update(sigma_x=4.0, sigma_y=3.0, div_x=2.0, div_y=3.0, corr_x=-0.4, corr_y=0.5)
    return m


def write(out, seeds, histories):
    out = os.path.abspath(out); os.makedirs(out, exist_ok=True)
    nb = int(2 * HALF / BIN)
    pat = os.path.join(out, "patient_box.txt")
    open(pat, "w").write(tw.patient_block("box", "Patient", box={"center": (0.0, 0.0, 0.0), "half": (HALF,) * 3,
                                                                  "bins": (nb,) * 3}))
    p, f = field(); m = model()
    runs = []
    for s in range(1, seeds + 1):
        for src, tag in (("spots", "ref"), ("phsp", "ps")):
            name = f"{tag}_s{s}"
            t, meta = tw.field_file(p, f, m, {}, pat, histories, out_name=name, seed=s, source=src,
                                    phsp=os.path.join(out, name))
            open(os.path.join(out, name + ".txt"), "w").write(t)
            runs.append({"name": name, "source": src, "seed": s, "spots": meta["spots"], "histories": meta["histories"]})
    json.dump({"seeds": seeds, "histories": histories, "runs": runs}, open(os.path.join(out, "runs.json"), "w"), indent=1)
    print(f"{len(runs)} files ({runs[0]['spots']} spots, about {histories} histories each) in {out}")


def tstat(a, b):
    """Welch t per element along axis 0, and its standard error."""
    se = np.sqrt(a.var(0, ddof=1) / a.shape[0] + b.var(0, ddof=1) / b.shape[0])
    return (b.mean(0) - a.mean(0)) / se, se


def grids(out, tag, seeds):
    D, L = [], []
    for s in seeds:
        base = os.path.join(out, f"{tag}_s{s}")
        D.append(topas_io.read(base + "_dose")[1]["Sum"]); L.append(topas_io.read(base + "_let")[1]["Mean"])
    return np.array(D), np.array(L)


def compare(R, RL, V, VL):
    """R, V dose [seed, ...]; RL, VL LETd per voxel. Reference R, candidate V. Returns the figures and a verdict."""
    from scipy import stats
    n = R.shape[0]; dof = 2 * n - 2
    if n < 3: raise ValueError("at least 3 seeds per source")
    tc, tc99 = stats.t.ppf(0.975, dof), stats.t.ppf(0.995, dof)
    ax = tuple(range(1, R.ndim))
    o = {"seeds": n, "dof": dof, "t_95": float(tc)}
    RDL, VDL = R * RL, V * VL
    ok = True
    for nm, a, b in (("total_dose", R.sum(ax), V.sum(ax)),
                     ("letd_grid", RDL.sum(ax) / R.sum(ax), VDL.sum(ax) / V.sum(ax))):
        t, se = tstat(a, b)
        o[nm] = {"ref": float(a.mean()), "phsp": float(b.mean()), "rel_diff_pct": float(100 * (b.mean() / a.mean() - 1)),
                 "rel_se_pct": float(100 * se / a.mean()), "t": float(t), "p": float(2 * stats.t.sf(abs(t), dof))}
        ok &= abs(float(t)) < tc99
    mean = 0.5 * (R.mean(0) + V.mean(0))
    for nm, a, b, m in (("voxel_dose", R, V, mean > 0.1 * mean.max()),
                        ("voxel_letd", RL, VL, mean > 0.5 * mean.max())):
        t, _ = tstat(a[:, m], b[:, m])
        t = t[np.isfinite(t)]
        share = float((np.abs(t) > tc).mean())
        o[nm] = {"voxels": int(t.size), "t_mean": float(t.mean()), "t_std": float(t.std()),
                 "t_std_expected": float(math.sqrt(dof / (dof - 2))), "share_beyond_95": share, "expected": 0.05}
        # neighbouring voxels share tracks, so the share scatters more than a binomial would; 8 % keeps false alarms rare
        ok &= share < 0.08 and abs(o[nm]["t_mean"]) < 0.5
    o["equal"] = bool(ok)
    return o


def check(out, ws=None):
    out = os.path.abspath(out)
    d = json.load(open(os.path.join(out, "runs.json")))
    seeds = list(range(1, d["seeds"] + 1))
    R, RL = grids(out, "ref", seeds); V, VL = grids(out, "ps", seeds)
    o = compare(R, RL, V, VL)
    if ws:
        from plan_mc.checks.runtime_split import seconds
        t = {src: [seconds(ws, os.path.join(out, r["name"] + ".txt")) for r in d["runs"] if r["source"] == src]
             for src in ("spots", "phsp")}
        o["wall_s_median"] = {k: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v)
                              else None for k, v in t.items()}
    json.dump(o, open(os.path.join(out, "equal.json"), "w"), indent=1)
    for k in ("total_dose", "letd_grid"):
        print(f"{k}: {o[k]['rel_diff_pct']:+.3f} % (SE {o[k]['rel_se_pct']:.3f} %, t {o[k]['t']:+.2f}, p {o[k]['p']:.2f})")
    for k in ("voxel_dose", "voxel_letd"):
        print(f"{k}: {o[k]['voxels']} voxels, {100 * o[k]['share_beyond_95']:.2f} % beyond the 95 % bound (expected 5),"
              f" mean t {o[k]['t_mean']:+.3f}, std {o[k]['t_std']:.3f} (expected {o[k]['t_std_expected']:.3f})")
    if "wall_s_median" in o: print(f"wall time median: {o['wall_s_median']}")
    print("equal within statistics" if o["equal"] else "DIFFERENT: see equal.json")
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write"); w.add_argument("out")
    w.add_argument("--seeds", type=int, default=8); w.add_argument("--histories", type=int, default=100_000)
    k = sub.add_parser("check"); k.add_argument("out"); k.add_argument("--workspace")
    a = ap.parse_args()
    if a.cmd == "write": write(a.out, a.seeds, a.histories)
    else: sys.exit(0 if check(a.out, a.workspace)["equal"] else 1)
