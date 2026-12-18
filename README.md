# OpenTOPAS Workbench

A local web UI for [OpenTOPAS](https://github.com/OpenTOPAS/OpenTOPAS) and TOPAS 3.9: edit parameter files, run them in a queue, and plot scorer output. Pure Python standard library, no dependencies.

![Results tab: depth-dose curves with Bragg peak metrics](docs/results_dark_en.png)

> Community project, not affiliated with the TOPAS collaboration or TOPAS MC Inc.

## Features

- **Files**: browse, edit, rename, copy, and trash files in a workspace folder. The editor highlights TOPAS syntax, checks it while you type (missing type prefix, unquoted strings, missing units, vector counts, missing `includeFile` targets), and suggests parameter names.
- **Runs**: queue parameter files for one or more TOPAS installations. Progress per run and per spot step, end time per job and for the queue as a whole and per folder (see [Progress and end times](#progress-and-end-times)), live log with highlighted errors and without a known harmless Geant4 warning that can come thousands of times (see [Geant4 warnings in the log](#geant4-warnings-in-the-log)), stop button, optional output subfolder. Existing results are detected, also when the cases were run outside the workbench. The queue survives a restart of the workbench (see [Restart and Ctrl+C](#restart-and-ctrlc)).
- **Overview**: every result in the workspace in one table, filtered by particle, energy, folder, or file-name tags. Beam data come from the parameter file that wrote the output. R80, BPW80, deviations to a reference (for example the case without filter), a Bragg-Kleeman range check, your own formula columns, CSV export, and an image gallery with full-screen view.
- **Results**: plot TOPAS CSV scorer output and measured curves (PTW `.mcc`, IBA `.asc`, column files). Overlay curves with normalisation, log axis, drag zoom, hover read-out, and difference or ratio to a reference. Bragg peak metrics (R80, BPW80, D80-D20, ΔR80, filter BPW80). 2D and 3D binnings show as a heat map.
- **Beam profile**: the monitor planes and 3D dose grids of a folder. x and y profiles (integrated or as a cut through the centroid, linear or logarithmic for the halo) and the 2D map per plane; the envelope, sigma, FWHM, centroid, or halo share along the beam line for several cases at once; energy spectra; lateral dose profiles at a depth picked with a slider, and sigma against depth. Every profile gets a Gaussian core fit (sigma, mean), FWHM, rms, the share outside 3 sigma, and a double Gaussian (core and halo sigma, halo share) where the profile has a halo.
- **Machines**: view matRad machine files (`.mat` base data) without MATLAB: depth doses per energy, lateral widths over depth, peak position and range over energy, all fields of `meta` and `data` as a tree, and two machines compared. See [Machines view](#machines-view).
- **Export**: plots as PNG or SVG in a print style, plotted data as CSV, results and images as ZIP. Plot settings can be saved as named views.
- **Variations**: copy a parameter file with one parameter set to a list of values; output names get a matching suffix.
- **Notifications and keep-awake**: browser or Windows notification when runs fail or the queue is done; system sleep is blocked while runs are queued or running, optionally the display stays on as well (see [Long runs on Windows laptops](#long-runs-on-windows-laptops)).
- **RiFi designer**: build periodic ripple filters from layers, see the thickness kernel, the SOBP ripple and manufacturing notes at once, and use the filter in the generators. See [RiFi designer](#rifi-designer).
- **Generators**: plugins that write parameter sets from a form.
  - `pencil_beam`: any particle from protons to oxygen, an energy list, phantom material, depth dose, and an optional 2D map. Sets `EMRangeMax` for light ions above the default table range.
  - `ripple_filter`: depth-dose studies with 1D, crossed, and 2D ripple filters (pins and pyramids written as binary STL, plus 1D ridges with the same thickness distribution as a 2D filter).
  - `nozzle`: the horizontal HIT nozzle from public values (Parodi et al. 2012, Tessonnier et al. 2015): vacuum window, MWPC 1, three ionisation chambers, MWPC 2, then air, a ripple filter of any `ripple_filter` variant at any distance (default 108 cm), and a water phantom at the isocenter. Monitor models: water layers (Parodi method 1), MWPCs as tungsten on water (method 2), or single tungsten wires, and "none" as the reference. HIT momentum spread by energy, depth dose and the lateral fluence of the primaries at the isocenter, and an optional TOPAS phase space at the end of the monitors for a `PhaseSpace` source. The element positions apart from the end of the monitors (112 cm) are not public: they are a field.
  - All three can add beam profile monitors: thin scoring planes in a parallel world, so they do not change the physics, at a list of positions (cm before the isocenter) or before and after every component. Each plane scores a 2D fluence map (default 0.5 mm bins over ±40 mm), optionally split into protons, electrons, and other particles, and an energy spectrum. Outputs are named `mon_<position>_<case>_<p|e|o|all>.bin` and `mon_<position>s_<case>_<spec|espec>.csv`, with `p` for the decimal point (`19p52`).
- **Navigation**: tabs follow the workflow from generating cases to comparing results; "plot results" links in Runs, the queue, and the Overview lead straight to the curves. The address keeps the tab, the open file, and the plotted curves, so Back, Forward, and bookmarks work. Press `?` for the keyboard shortcuts (`1` to `8` switch tabs, `/` focuses the filter).
- **Large workspaces**: hundreds of cases and big non-TOPAS files (matRad `.mat`, DICOM) are fine. Only parameter files and scorer output are read, parsed facts are cached, and the lists refresh in the background.
- English and German UI, light and dark theme.

| Files | Runs | Generators |
|---|---|---|
| ![](docs/files_light_en.png) | ![](docs/run_dark_en.png) | ![](docs/gen_dark_en.png) |

| Beam profile: profiles (log) | Beam profile: envelope | Beam profile: sigma against depth |
|---|---|---|
| ![](docs/beam_profiles_dark_en.png) | ![](docs/beam_envelope_light_en.png) | ![](docs/beam_sigmaz_dark_en.png) |

## Requirements

- Python 3.9 or later
- OpenTOPAS or TOPAS 3.9 on Linux, macOS, or Windows via WSL

## Install and start

```
pip install git+https://github.com/Robing98/opentopas-workbench
opentopas-workbench --workspace PATH_TO_YOUR_CASES
```

Without installing, from a clone of this repository:

```
./workbench.sh PATH_TO_YOUR_CASES
```

On Windows with TOPAS in WSL, run `workbench.bat PATH_TO_YOUR_CASES` from a Command Prompt, or double-click it. Without a folder, both launchers use a folder named `workspace` next to them if it exists (it is in `.gitignore`), otherwise the current folder.

The browser opens the start link, `http://localhost:8765/?token=...`, which the workbench also prints in its terminal. The page needs that link once per browser and session: the plain address without the token shows a note instead. A second start for a workspace whose workbench already runs opens the page of the running one and ends. Options: `--port`, `--no-browser`.

On first start the workbench looks for TOPAS binaries in `~/.local/bin/topas4`, `~/Applications/TOPAS/OpenTOPAS-install/bin/topas`, `~/topas/topas/bin/topas`, and `topas` on `PATH`. To add or change one, open **Settings**. Environment variables such as `TOPAS_G4_DATA_DIR` go there too.

Settings, job history, logs, and a cache of parsed files (`index.json`, safe to delete) live in `WORKSPACE/.workbench/`.

## Restart and Ctrl+C

The queue is kept in `WORKSPACE/.workbench/jobs.json` and continues when the workbench starts again, whether it was ended with Ctrl+C, by a closing terminal, or by a shutdown of WSL or the computer:

- Waiting jobs keep waiting and start in their old order.
- The job that ran when the workbench ended is queued again, once, and starts from the beginning. The queue shows "re-queued after server restart" next to it.
- If the workbench ends a second time while that job runs, the job is marked "aborted" and the queue goes on with the next one. A run that takes the workbench down can therefore not repeat forever. Queue it again by hand when the cause is gone.

To start with an empty queue, remove the waiting jobs in the Runs tab before you end the workbench, or right after the start.

The file keeps every job that waits, runs, or is held, and the last 500 finished ones. It is written in one step, so a workbench that ends while it saves leaves the earlier file whole. A `jobs.json` that cannot be read is kept as `jobs.broken.json` next to it, the workbench says so in the terminal, and the queue starts empty.

While a job runs, the first Ctrl+C in the terminal only prints a warning, and a second one within 3 seconds ends the workbench and stops the job. With no job running, one Ctrl+C is enough. A closing terminal and `kill` end the workbench at once.

## Machines view

The **Machines** tab shows matRad machine files, the base data matRad uses for proton and ion plans. It needs numpy and scipy, and h5py for files saved as MATLAB v7.3:

```
python3 -m pip install --user numpy scipy h5py
```

1. Open the **Machines** tab. It lists the `.mat` files of `%USERPROFILE%\matRad\machines` (on Linux and macOS `~/matRad/machines`), where matRad keeps your own machines. To use another folder, type it in the folder field and press **Load**; the folder is remembered. On WSL a Windows path such as `C:\Users\me\matRad\machines` works as typed.
2. The list shows per file the radiation mode, data type, number of energies, energy range, depth grid, and file format (v7 or v7.3). Click a row or pick it as **A** to view it.
3. The view plots the depth dose of the chosen energies (normalized to the maximum or absolute, depth in mm), a quantity over depth (`sigma`, `sigma1`, `sigma2`, `weight`, and for carbon `LET`, `alpha`, `beta`, whatever the file holds), and a quantity over energy (peak position, range, `offset`, `initFocus`). The tree lists every field of `meta` and of one `data` element, also fields the view does not know.
4. Pick a second file as **B** to compare: the depth doses of the same or nearest energies on top of each other, the difference in percent, and the shift of R80 and of the peak. The numbers come from the same code as `tools/compare_idd_matrad.py`.
5. Every plot exports as PNG or SVG, the plotted curves as CSV.

The files are read where they lie. Nothing of them is copied into the workspace or written to a log; only the folder path is kept, in `WORKSPACE/.workbench/config.json`.

## Progress and end times

The Runs tab shows for every job how far it is and when it should end, and for the queue the same in total and per folder, for example "arc/phantom/laeufe: 17 of 25, ends about 01:34".

- Size of a job: the histories and the number of runs come from the parameter file, including its `includeFile` chain. Histories given by a time feature (`i:So/Beam/NumberOfHistoriesInRun = Tf/Spot/Value`) are summed over the sequential times, so a spot-step input counts one run per spot. For a phase space source, the histories come from the header of the phase space file beside the input.
- Progress: from the history lines that TOPAS prints at `i:Ts/ShowHistoryCountAtInterval`, with the run they belong to. Where Geant4 warns once per run (Run10035, see below), the count of those warnings also tells how many runs have begun. The phase changes to "Simulation" when the first run begins.
- Time left: from the measured rate. Before a rate exists, or for a run that prints no progress, from a runtime model fitted to finished jobs of the same program, thread count, kind of input, and folder. Such a time is marked "≈" and its bar is striped. A job that runs past its estimate shows "overdue by" instead of an end time in the past.

A run prints its progress only with `i:Ts/ShowHistoryCountAtInterval` set above 0. The generators of the workbench set it. For parameter files written elsewhere, add:

```
i:Ts/ShowHistoryCountAtInterval = 50000
```

For a single run, use about the histories divided by 200. For spot steps written as time features, use a large value such as 1000000: TOPAS then prints one line at the start of each run, which is enough to count the steps without filling the log.

## Geant4 warnings in the log

Geant4 prints the warning below once per run when a run has fewer histories than threads. TOPAS sets the event modulo before every run and has no parameter to turn the warning off, so a case with thousands of short runs, such as spot steps written as time features, fills its log with it:

```
-------- WWWW ------- G4Exception-START -------- WWWW -------
*** G4Exception : Run10035
      issued by : G4MTRunManager::InitializeEventLoop()
Event modulo is reduced to 1 to distribute events to all threads.
*** This is just a warning message. ***
-------- WWWW -------- G4Exception-END --------- WWWW -------
```

It is harmless. The workbench leaves complete blocks of it, with the empty line before and after, out of the job log, counts them, and ends the log with one line:

```
# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 2624 times
```

The Runs tab shows the count under the log, and `/api/jobs` and the MCP tools carry it as the job field `g4_hidden`. Only this warning is on the list. Every other Geant4 warning and every error stays in the log unchanged, and so does a block with this code that is not a plain warning, comes from another place in Geant4, or holds any other line.

For a raw log, clear "Hide known harmless Geant4 warnings in the log" in Settings, or set `"g4_filter": false` in `WORKSPACE/.workbench/config.json`. TOPAS then writes the log itself, as before. The setting holds from the next run on. The log view applies the same filter to logs that were written without it, in the last 500 kB that it reads, and ends with the number it left out of that part; the files stay as they are.

With the filter on, the output of TOPAS passes through the workbench. If the workbench process is killed outright, the run ends at its next output instead of going on without a queue; it is queued again at the next start, as described above. If the log cannot be written, for example on a full disk, the run goes on without a log and the job record names the error as `log_error`.

## MCP server

`opentopas-workbench mcp` lets an MCP client such as Claude Code or Claude Desktop drive the workbench: read cases and results, create cases with a generator, queue and stop runs, and read logs. It is a local stdio server (one JSON-RPC message per line) and a thin layer over the HTTP API of a running workbench, so runs it queues show in the Runs tab like any other.

Claude Code, in Linux or in WSL next to TOPAS:

```
claude mcp add opentopas-workbench -- opentopas-workbench mcp --workspace /path/to/cases
```

Claude Desktop on Windows with TOPAS in WSL, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "opentopas-workbench": {
      "command": "wsl.exe",
      "args": ["-e", "/home/USER/.local/bin/opentopas-workbench", "mcp", "--workspace", "/mnt/c/path/to/cases"]
    }
  }
}
```

`wsl.exe -e` starts the program without a login shell, so `~/.local/bin` is usually not on the `PATH` there: give the full path (`which opentopas-workbench` in WSL prints it). Without installing, from a clone: `"args": ["--cd", "/path/to/clone", "-e", "python3", "-m", "opentopas_workbench", "mcp", "--workspace", "..."]`.

Finding the workbench: a running workbench writes `WORKSPACE/.workbench/server.json` with its address, token, and process id (readable only by you) and removes it on exit. The MCP server reads it; a file left by a process that no longer runs is ignored. When no workbench runs for the workspace, the MCP server starts one in the background (log in `.workbench/server.log`), so the queue keeps running after the client exits. Options:

- `--workspace DIR`: default is the nearest folder upward that holds `.workbench`, else the current folder.
- `--read-only`: offer only the tools that read; the others are hidden and refused.
- `--no-start`: report an error with the start command instead of starting a workbench.
- `--url URL --token TOKEN` (or `OPENTOPAS_WORKBENCH_TOKEN`): use a workbench at this address.

Tools that read: `info`, `list_files`, `list_cases`, `read_file`, `lint`, `list_generators`, `list_results` (particle, energy, R80, BPW80, distal fall-off), `get_curve` (downsampled, peak kept; 2D and 3D as a grid), `queue_status`, `job_log`, `case_outputs`. Tools that write: `write_file`, `generate`, `enqueue`, `dequeue`, `stop`. Paths are relative to the workspace and cannot leave it. Through MCP, nothing in `.workbench` can be written (its settings name the programs that runs execute, and generator plugins are Python), and `server.json` cannot be read. `--read-only` still starts a workbench when none runs; add `--no-start` to change nothing at all.

For scripts and shells without MCP, two commands use the same discovery:

```
opentopas-workbench enqueue case1.txt case2.txt [--binary NAME] [--subdir DIR] [--skip-existing]
opentopas-workbench jobs [--history N] [--json]
```

`enqueue` starts a workbench when none runs; `jobs` never does.

Runs started outside the queue: on Linux and WSL, the Runs tab also lists TOPAS processes (`topas`, `topas4`, and the configured programs) whose working folder or parameter file lies in the workspace, marked "external", with file, start, and elapsed time. They cannot be stopped from the workbench. `queue_status` and `jobs` list them too. On macOS this list stays empty.

## Writing a generator plugin

Put a Python file into `WORKSPACE/.workbench/generators/` (or into `opentopas_workbench/generators/` to ship it). It needs four names:

```python
NAME = {"en": "My study", "de": "Meine Studie"}
DESCRIPTION = {"en": "What it generates."}
FIELDS = [
    {"key": "energies", "type": "text", "label": {"en": "Energies [MeV]"}, "default": "100, 150"},
    {"key": "histories", "type": "number", "label": {"en": "Histories"}, "default": 100000},
    {"key": "material", "type": "select", "label": {"en": "Material"}, "default": "G4_WATER",
     "options": [["G4_WATER", "Water"], ["G4_PLEXIGLASS", "PMMA"]]},
]

def generate(values):
    """Return a list of (relative path, content). Content is str for text or bytes for binary files."""
    return [(f"case_{e.strip()}.txt", f"d:So/Demo/BeamEnergy = {e.strip()} MeV\n")
            for e in values["energies"].split(",")]
```

Field types: `text`, `number`, `select`, `multi` (checkboxes, value is a list), and `bool`. Labels and option names are plain strings or `{"en": ..., "de": ...}`.

## Security

The server listens on `127.0.0.1` only, rejects requests with a foreign `Host` header, requires a per-session token for every API call and for the page itself (the start link carries it, and it is printed to a terminal only, never to a log file), and only reads or writes inside the workspace. The one exception is the Machines tab: it reads any `.mat` file the page names, also outside the workspace, and never writes there. It runs the TOPAS binaries you configure, so do not expose it to a network.

## Known limits

- The Results tab plots TOPAS CSV output and measured curves. Binary output is read only by the Beam profile tab, ROOT output not at all.
- The double Gaussian is left out when its two widths differ by less than a factor of 1.2 or the halo would carry more than half the area: such a fit only splits a profile without a halo in two. Just behind a ripple filter the profile carries the groove pattern, so read sigma there rather than the FWHM.
- The syntax check is heuristic. It checks that `includeFile` targets exist but does not merge their parameters.
- One job runs at a time. TOPAS itself uses all cores with `i:Ts/NumberOfThreads = 0`; a FLUKA job uses several through [sub-runs](#sub-runs-on-several-cores).

## Contributing

Issues and pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).

## RiFi designer

The tab **RiFi designer** builds a periodic ripple filter and shows at once what it does to the depth dose, without a Monte Carlo run. For the depth dose only the distribution of water equivalent thickness across one period counts (the kernel); the convolution model behind it agrees with TOPAS to 0.4 percentage points in the ripple of protons.

![RiFi designer: two crossed binary plates (stk4)](docs/rifi_designer_dark_en.png)

1. **Load** a template (`t3`, `t4`, `t6`, Grevillot `rifi1` and `rifi2`, `bin4`, `stk4`, `stk4x3`, `stp4`, `stp3`, `pair4`, `pair4v`) or a filter from your library.
2. Edit the **layers**. Each layer is one strip filter: a **profile** (points x, z over one ridge) or **steps** (area fraction and height of each step, e.g. 0.5 / 0 and 0.5 / 2 for a binary plate; zero-height steps at the end without a base plate stay open), its period, base plate, turn about the beam axis (0 or 90 degrees), sideways offset, and the air gap to the layer before. Layers with the same orientation add up point by point; crossed layers are independent.
3. Read the result on the right, updated while you type:
   - cross-section of every layer over three periods;
   - the kernel as a histogram in mm water, with mean thickness, sigma_t and the design spacing (the layer spacing the kernel fills: its width, plus one step for discrete levels);
   - the SOBP ripple against the layer spacing for 63, 80, 94 and 110 MeV protons: the depth dose without filter (TOPAS runs of the shape comparison, embedded in the package) convolved with the kernel, six layers;
   - an estimate of the extra lateral width at the isocentre (filter 80 cm upstream), scaled with the square root of the mean thickness and calibrated on the TOPAS runs, with the spread of those runs;
   - manufacturing notes: smallest feature width, steps and base plates that match no standard plate (0.5, 0.75, 1, 1.5, 2, 3 mm), and aligned layers with air between them (laminated layers must touch; crossed ones tolerate a gap).
4. **Save to library** stores the definition in `.workbench/rifi/NAME.json` of the workspace. The generators `ripple_filter` and `nozzle` then offer it as variant `lib-NAME`; the TOPAS geometry is one `TsRidgeFilter` per layer, with the distance and turn of each layer (expand **TOPAS geometry** to see it).
5. **SVG masks** downloads one mask per layer at original size (1 unit = 1 mm) for a laser cutter: stripes shaded by height, a cut line at every step, and four registration holes at the same place on every layer, so pins through them line the layers up.

A definition is plain JSON (schema `rifi/v1`, described in `opentopas_workbench/generators/_rifi.py`); `#rifi?n=NAME` opens a template or library filter directly. The built-in variants are written from the same definitions and give the same parameter files as before. `tools/make_rifi_ref.py` rebuilds the embedded reference curves.

## FLUKA backend

The `ripple_filter` generator also writes its cases as FLUKA inputs (`.inp`): choose **Backend: FLUKA** in the Generators tab. The input comes from the same case model as the TOPAS file (`generators/_fluka.py`), with the card syntax of the public FLUKA manual (4-5); no user routine is needed. Cases without a 1:1 translation (2D pins from STL, tilted plates, ions other than protons, helium-4 and carbon-12, and carbon above 125 MeV/u, where FLUKA needs DPMJET and RQMD linked in) are named in `FLUKA_not_written.txt` instead of being left out.

- Frame: the TOPAS frame turned by 180 degrees about y, so the beam runs along +z, as FLUKA's BEAM card expects.
- Filters: each layer is cut into slabs between the break points of its profile (planes `PLA`, one zone of PMMA and one of air per slab). `LATTICE` would need one `ROT-DEFI` per cell, more than its index range allows.
- Materials: water, PMMA and air with the densities and mean excitation energies of the Geant4 materials (78, 74 and 85.7 eV, `MAT-PROP`).
- Beam: Gaussian in position, angle and momentum (FWHM on the card, from the TOPAS sigma); `DEFAULTS HADROTHErapy`.
- Scoring: `USRBIN` of `DOSE` on the TOPAS depth grid, 5 cycles.

Thresholds of the two codes:

| | TOPAS (Geant4) | FLUKA input |
|---|---|---|
| Production of e-, e+, gamma | range cut 0.05 mm (about 60 keV e- in water) | `EMFCUT` PROD-CUT: e+- 100 keV, gamma 10 keV |
| Transport of e+-, gamma | to zero | `EMFCUT`: e+- 100 keV, gamma 10 keV |
| Delta rays | range cut 0.05 mm | `DELTARAY` 100 keV |
| Hadron transport | to zero | 100 keV (`HADROTHErapy`) |

A FLUKA input enters the queue **on hold**: it runs only after you press **Start** in the Runs tab. The job runs `rfluka` in sub-runs (below), merges all their cycles with `usbsuw`, prints them with `usbrea`, and writes `IDD_NAME_fluka.csv` (Gy summed over the primaries that ran, like the TOPAS scorer), so Results and the comparisons read it like a TOPAS result. The programs are called from the folder set under **Settings, FLUKA** (`fluka_dir`), never from `PATH`. FLUKA is not part of the workbench; it needs its own licence and installation.

### Sub-runs on several cores

FLUKA uses one core, so the workbench splits a case into independent sub-runs, runs them side by side and merges them.

1. Under **Settings, FLUKA**, set **FLUKA sub-runs per case** (1 to 16), or leave it empty: the job then takes the cores that are free when it starts, minus two, at most 16 (`fluka_parts`). Free cores are measured over one second from `/proc/stat`; without `/proc` (macOS) from the CPU shares of the running processes in `ps`.
2. Queue the `.inp` and press **Start**, as before. It stays one job: the Runs tab shows the primaries handled over all sub-runs, and Stop ends all their processes.
3. The results lie where they always did: `IDD_NAME_fluka.csv`, `NAME_21.bnn` and `NAME_21.txt`.

- Each sub-run has the folder `NAME_fluka_runs/01`, `02` and so on, with its `run.inp`, FLUKA's outputs and `console.log`. The folder is emptied when the case runs again.
- The inputs differ only in `RANDOMIZ` WHAT(2) and `START` WHAT(1). The primaries add up to those of the case and are spread evenly. The seeds follow from the case's seed and the number of the sub-run, so the same case with the same number of sub-runs repeats exactly, and cases with the seeds 1 and 2 share no sequence. Set a fixed number where a result must be repeatable, since the automatic one depends on the load.
- From 5 sub-runs on, each runs one cycle. With 2 to 4, each runs 5 cycles. With 1, the input runs unchanged (`rfluka -N0 -M5`), also one without a `RANDOMIZ` or `START` card. More than 1 needs exactly one of each in the input. The error per bin comes from all cycles of all sub-runs.
- If one sub-run fails or leaves no result, the job stops the others and merges nothing. Its last lines are in the job's log.
- `fluka_dir` must be an absolute path. A job whose programs are missing, or that is stopped before its sub-runs start, leaves the sub-runs of the earlier run untouched.

## Ripple filter tools

In `tools/` (need numpy, scipy, matplotlib):

- `rifi_kernel_fit.py FOLDER` fits the filter kernel from depth doses with and without filter: the curve with filter is the curve without, convolved with the distribution of water equivalent thickness across one filter period. It reports mean thickness and spread per energy for a Gaussian, uniform, pyramid, and free-form kernel and compares them with the kernel computed from the filter geometry in the TOPAS parameter file. `--show-kernel --stl FILE` analyses the STL or 3MF of a printed filter without any curves; add `--stl-region 0` for a ridge filter to sample its whole footprint and get its period, base, peak, mean, and sigma.
- `rifi_shapes_figure.py shapes` and `rifi_shapes_figure.py convolution WITHOUT WITH` draw the relation between filter shape and kernel, and the depth dose with filter as a sum of shifted copies.
- `topas2matrad.py` builds a matRad machine file from TOPAS depth doses.

## Long runs on Windows laptops

Many current laptops use Modern Standby instead of classic sleep. To check, run `powercfg /a` in a Command Prompt: "Standby (S0 Low Power Idle)" means Modern Standby. On these laptops Windows can enter standby once the display is off or the computer is locked, even while the workbench blocks sleep. TOPAS in WSL then pauses until you wake the computer.

To keep runs going:

1. In **Settings**, turn on **Keep the display on as well**.
2. To lock the computer during runs without the display turning off, set the display timeout of the lock screen to never (on mains power):

   ```
   powercfg /setacvalueindex SCHEME_CURRENT SUB_VIDEO VIDEOCONLOCK 0
   powercfg /setactive SCHEME_CURRENT
   ```

3. Keep the laptop on mains power with the lid open, or set the lid action for mains power to **Do nothing**.

The workbench holds the requests for the whole queue, from the first waiting job until the last run has ended. While a run is queued or running, `powercfg /requests` lists `powershell.exe` under SYSTEM and EXECUTION, and under DISPLAY with the option on.
