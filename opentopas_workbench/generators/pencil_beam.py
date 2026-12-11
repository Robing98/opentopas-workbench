"""Generator: pencil beam into a homogeneous phantom with a depth-dose (or 2D) scorer.

Plugin interface (see README): NAME, DESCRIPTION, FIELDS, generate(values) -> [(relative path, text or bytes)].
"""
import importlib.util, math, os


def _monitor_helper():
    """The shared monitor option in _monitors.py, loaded by path like the generators themselves."""
    spec = importlib.util.spec_from_file_location("wbgen__monitors", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_monitors.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


MON = _monitor_helper()

NAME = {"en": "Pencil beam in a phantom", "de": "Pencil Beam im Phantom"}
DESCRIPTION = {
    "en": "One parameter file per particle and energy: beam, box phantom, depth-dose scorer. Optional 2D (x-z) map.",
    "de": "Eine Parameterdatei je Teilchen und Energie: Strahl, Box-Phantom, Tiefendosis-Scorer. Optional 2D-Karte (x-z).",
}

PARTICLES = {  # key: (TOPAS particle, nucleons, charge, label)
    "p": ("proton", 1, 1, {"en": "Proton", "de": "Proton"}),
    "a": ("alpha", 4, 2, {"en": "Helium-4", "de": "Helium-4"}),
    "li": ("GenericIon(3,7)", 7, 3, {"en": "Lithium-7", "de": "Lithium-7"}),
    "c": ("GenericIon(6,12)", 12, 6, {"en": "Carbon-12", "de": "Kohlenstoff-12"}),
    "o": ("GenericIon(8,16)", 16, 8, {"en": "Oxygen-16", "de": "Sauerstoff-16"}),
    "e": ("e-", 0, 1, {"en": "Electron (energy in MeV)", "de": "Elektron (Energie in MeV)"}),
}

FIELDS = [
    {"key": "particles", "type": "multi", "label": {"en": "Particles", "de": "Teilchen"}, "default": ["p"],
     "options": [[k, v[3]] for k, v in PARTICLES.items()]},
    {"key": "mode", "type": "select", "label": {"en": "Values are", "de": "Werte sind"}, "default": "energy",
     "options": [["energy", {"en": "Energies [MeV/u]", "de": "Energien [MeV/u]"}],
                 ["range", {"en": "Ranges in water [mm] (same range for every particle)", "de": "Reichweiten in Wasser [mm] (gleiche Reichweite für jedes Teilchen)"}]]},
    {"key": "energies", "type": "text", "label": {"en": "Values, comma separated", "de": "Werte, durch Komma getrennt"},
     "default": "70, 150, 220"},
    {"key": "material", "type": "select", "label": {"en": "Phantom material", "de": "Phantommaterial"}, "default": "G4_WATER",
     "options": [["G4_WATER", "G4_WATER"], ["G4_PLEXIGLASS", "G4_PLEXIGLASS (PMMA)"], ["G4_POLYSTYRENE", "G4_POLYSTYRENE"],
                 ["G4_BONE_COMPACT_ICRU", "G4_BONE_COMPACT_ICRU"], ["G4_LUNG_ICRP", "G4_LUNG_ICRP"], ["G4_A-150_TISSUE", "G4_A-150_TISSUE"]]},
    {"key": "world", "type": "select", "label": {"en": "World material", "de": "Material der Welt"}, "default": "G4_AIR",
     "options": [["G4_AIR", {"en": "Air", "de": "Luft"}], ["G4_Galactic", {"en": "Vacuum", "de": "Vakuum"}]]},
    {"key": "gap", "type": "number", "label": {"en": "Source to phantom distance [cm]", "de": "Abstand Quelle zu Phantom [cm]"}, "default": 10},
    {"key": "side", "type": "number", "label": {"en": "Phantom side length [cm]", "de": "Seitenlänge Phantom [cm]"}, "default": 20},
    {"key": "bin", "type": "number", "label": {"en": "Depth bin width [mm]", "de": "Tiefen-Binbreite [mm]"}, "default": 0.5},
    {"key": "quantity", "type": "select", "label": {"en": "Scored quantity", "de": "Messgröße"}, "default": "DoseToMedium",
     "options": [["DoseToMedium", "DoseToMedium"], ["DoseToWater", "DoseToWater"], ["EnergyDeposit", "EnergyDeposit"], ["ProtonLET", "ProtonLET"]]},
    {"key": "map2d", "type": "bool", "label": {"en": "Additional 2D map x-z (1 mm lateral)", "de": "Zusätzlich 2D-Karte x-z (1 mm lateral)"}, "default": False},
    {"key": "histories", "type": "number", "label": {"en": "Histories", "de": "Historien"}, "default": 100000},
    {"key": "spread", "type": "number", "label": {"en": "Energy spread [%]", "de": "Energiebreite [%]"}, "default": 0.2},
    {"key": "sigma", "type": "number", "label": {"en": "Spot sigma [mm]", "de": "Spot-Sigma [mm]"}, "default": 3.0},
    {"key": "prefix", "type": "text", "label": {"en": "File name prefix", "de": "Präfix Dateiname"}, "default": "pb"},
] + MON.FIELDS


def csda_cm(nucleons, charge, e_u):
    """Rough water range [cm]: Bragg-Kleeman for protons, scaled with A/Z^2."""
    if nucleons == 0:
        return 0.5 * e_u / 2.0 + 1  # electrons: about 0.5 cm per MeV
    return 0.0022 * e_u ** 1.77 * nucleons / charge ** 2


def energy_for_range(nucleons, charge, r_mm):
    """Inverse Bragg-Kleeman in water: energy per nucleon [MeV/u] for a CSDA range [mm]. About 2 % for protons."""
    return (r_mm / 10 * charge ** 2 / (0.0022 * nucleons)) ** (1 / 1.77)


def parse_energies(s):
    out = []
    for tok in str(s).replace(";", ",").split(","):
        tok = tok.strip()
        if tok:
            v = float(tok)
            if v <= 0: raise ValueError(f"energy must be positive: {tok}")
            out.append(v)
    if not out: raise ValueError("no energies given")
    return out


def num(v): return f"{v:g}"


def frame(v, key, val):
    """Name, energy per nucleon, total energy, phantom depth (cm), depth bins, half the world's z less half the depth
    (cm), and whether the value was a range: shared by the TOPAS file and the case model."""
    _, a, z, _ = PARTICLES[key]
    gap, bin_mm = float(v["gap"]), float(v["bin"])
    by_range = v.get("mode") == "range" and a > 0
    e = round(energy_for_range(a, z, val), 2) if by_range else val
    total = e * (a or 1)
    depth = max(4.0, math.ceil(csda_cm(a, z, e) * 1.2 + 2))
    depth = min(depth, 100.0)
    nbins = max(1, int(round(depth * 10 / bin_mm)))
    name = f"{v['prefix']}_{key}_R{num(val).replace('.', 'p')}mm" if by_range else f"{v['prefix']}_{key}{num(e).replace('.', 'p')}"
    hlz_world = (depth + gap) / 2 + 5
    return name, e, total, depth, nbins, hlz_world, by_range


def generate(v):
    files = []
    side, gap = float(v["side"]), float(v["gap"])
    for key in v.get("particles") or []:
        part, a, z, label = PARTICLES[key]
        for val in parse_energies(v["energies"]):
            name, e, total, depth, nbins, hlz_world, by_range = frame(v, key, val)
            t = f"""# {label['en']} {num(e)} MeV/u ({num(total)} MeV total) into {v['material']}. Generated by OpenTOPAS Workbench (pencil_beam).{chr(10) + "# Energy chosen for a water range of " + num(val) + " mm (inverse Bragg-Kleeman, about 2 %)." if by_range else ""}
# Phantom entrance at z = 0, beam along -z from {num(gap)} cm upstream. Depth bin 0 = entrance.
i:Ts/NumberOfThreads            = 0
i:Ts/ShowHistoryCountAtInterval = {max(1000, int(v['histories']) // 50)}
b:Ts/PauseBeforeQuit            = "False"
s:Ge/World/Material = "{v['world']}"
d:Ge/World/HLX      = {num(side / 2 + 5)} cm
d:Ge/World/HLY      = {num(side / 2 + 5)} cm
d:Ge/World/HLZ      = {num(hlz_world + depth / 2)} cm

s:Ge/Phantom/Type     = "TsBox"
s:Ge/Phantom/Parent   = "World"
s:Ge/Phantom/Material = "{v['material']}"
d:Ge/Phantom/HLX      = {num(side / 2)} cm
d:Ge/Phantom/HLY      = {num(side / 2)} cm
d:Ge/Phantom/HLZ      = {num(depth / 2)} cm
d:Ge/Phantom/TransZ   = -{num(depth / 2)} cm
d:Ge/Phantom/RotX     = 180. deg
i:Ge/Phantom/ZBins    = {nbins}

d:Ge/BeamPosition/TransZ = {num(gap)} cm
s:So/Demo/BeamParticle           = "{part}"
d:So/Demo/BeamEnergy             = {num(total)} MeV
u:So/Demo/BeamEnergySpread       = {num(float(v['spread']))}
s:So/Demo/BeamPositionDistribution = "Gaussian"
d:So/Demo/BeamPositionSpreadX    = {num(float(v['sigma']))} mm
d:So/Demo/BeamPositionSpreadY    = {num(float(v['sigma']))} mm
d:So/Demo/BeamAngularSpreadX     = 1.0 mrad
d:So/Demo/BeamAngularSpreadY     = 1.0 mrad
i:So/Demo/NumberOfHistoriesInRun = {int(v['histories'])}

s:Sc/Depth/Quantity   = "{v['quantity']}"
s:Sc/Depth/Component  = "Phantom"
s:Sc/Depth/OutputType = "csv"
s:Sc/Depth/IfOutputFileAlreadyExists = "Overwrite"
s:Sc/Depth/OutputFile = "{name}_depth"
"""
            if v.get("map2d"):
                t += f"""
# 2D map: a parallel world copy of the phantom with lateral x binning
s:Ge/Map/Type     = "TsBox"
s:Ge/Map/Parent   = "World"
b:Ge/Map/IsParallel = "True"
s:Ge/Map/Material = "{v['material']}"
d:Ge/Map/HLX      = {num(min(side / 2, 5))} cm
d:Ge/Map/HLY      = {num(side / 2)} cm
d:Ge/Map/HLZ      = {num(depth / 2)} cm
d:Ge/Map/TransZ   = -{num(depth / 2)} cm
d:Ge/Map/RotX     = 180. deg
i:Ge/Map/XBins    = {int(round(min(side, 10) * 10))}
i:Ge/Map/ZBins    = {nbins}
s:Sc/Map/Quantity   = "{v['quantity']}"
s:Sc/Map/Component  = "Map"
s:Sc/Map/OutputType = "csv"
s:Sc/Map/IfOutputFileAlreadyExists = "Overwrite"
s:Sc/Map/OutputFile = "{name}_map"
"""
            # monitors: just after the source and at the phantom surface
            t += MON.block(v, name, [gap - 0.5, 0] if gap > 1 else [0], total, (side / 2 + 5) * 10, (hlz_world + depth / 2) * 10)
            if total > 500 and not part.startswith("GenericIon"):
                t += "\n# Total kinetic energy above the default EM table range for this particle (500 MeV in TOPAS 3.9, 600 MeV in OpenTOPAS).\nd:Ph/Default/EMRangeMax = " + num(max(1000, math.ceil(total * 1.2 / 100) * 100)) + " MeV\n"
            files.append((name + ".txt", t))
    if not files: raise ValueError("select at least one particle")
    return files


# ---------------------------------------------------------------- the case as a model, for the FLUKA writer (_fluka.py)
def _helper(name):
    spec = importlib.util.spec_from_file_location("wbgen_" + name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


FK = _helper("_fluka")
FLUKA_PARTICLES = ("p", "a", "c")           # what _fluka.write takes: protons, helium-4, carbon-12


def case_model(v, key, val):
    """World, phantom, beam and depth scorer of the TOPAS case of generate() as data, in the TOPAS frame.

    What FLUKA cannot score 1:1 raises _fluka.Unsupported: other quantities than DoseToMedium, other particles than
    p, 4He and 12C, and materials without a definition in _fluka.MATERIALS. The 2D map and the beam monitors lie in
    a parallel world without matter; they are left out and named in the input."""
    part, a, z, label = PARTICLES[key]
    if key not in FLUKA_PARTICLES:
        raise FK.Unsupported(f"{label['en']}: the FLUKA writer takes protons, helium-4 and carbon-12")
    if v["quantity"] != "DoseToMedium":
        raise FK.Unsupported(f"quantity {v['quantity']}: only DoseToMedium is written for FLUKA")
    for m in (v["material"], v["world"]): FK.material(m)
    name, e, total, depth, nbins, hlz_world, _ = frame(v, key, val)
    side, gap, sigma = float(v["side"]), float(v["gap"]), float(v["sigma"])
    notes = []
    if v.get("map2d"): notes.append("Left out: the 2D map, a parallel world copy of the phantom; only the depth dose is scored.")
    if v.get("mon_pos") or v.get("mon_auto"): notes.append("Left out: the beam profile monitors, in a parallel world without matter.")
    return {"title": f"{name}: {label['en']} {num(e)} MeV/u in {v['material']}", "notes": notes,
            "world": {"hl_cm": [side / 2 + 5, side / 2 + 5, hlz_world + depth / 2], "material": v["world"]},
            "phantom": {"hl_cm": [side / 2, side / 2, depth / 2], "tz_cm": -depth / 2, "material": v["material"],
                        "zbins": nbins},
            "beam": {"particle": part, "energy_mev": total, "spread_pct": float(v["spread"]),
                     "sigma_mm": [sigma, sigma], "div_mrad": [1.0, 1.0], "z_cm": gap, "histories": int(v["histories"])},
            "filters": [],
            "score": {"name": f"{name}_depth", "short": "Depth"}}


def generate_fluka(v):
    """FLUKA inputs (name.inp) of the cases that generate() writes for TOPAS; cases without a 1:1 translation are
    listed in FLUKA_not_written.txt instead of being left out silently."""
    files, skipped = [], []
    for key in v.get("particles") or []:
        for val in parse_energies(v["energies"]):
            name = frame(v, key, val)[0]
            try: files.append((name + ".inp", FK.write(case_model(v, key, val))))
            except FK.Unsupported as x: skipped.append(f"{name}: {x}")
    if skipped: files.append(("FLUKA_not_written.txt", "Cases without a FLUKA input:\n" + "\n".join(skipped) + "\n"))
    if not files: raise ValueError("select at least one particle")
    return files
