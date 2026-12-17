#!/usr/bin/env python3
"""OpenTOPAS Workbench: a small local web UI for OpenTOPAS and TOPAS.

Manage parameter files, run them in a queue, look at scorer output, and generate parameter sets from plugins.
Pure Python standard library. Runs on Linux, macOS and WSL.

    opentopas-workbench [--workspace DIR] [--port 8765] [--no-browser]
    python3 -m opentopas_workbench [...]

Security: listens on 127.0.0.1 only, checks the Host header and requires a per-session token for every API call,
and only touches files inside the workspace. The one exception is the Machines view: it reads matRad machine files
(.mat) that the page names, by default from the matRad folder in the user's home, and writes nothing there.
"""
import argparse, base64, bisect, csv, filecmp, fnmatch, hashlib, io, zipfile, importlib.util, json, math, os, pathlib, re, secrets, shlex, shutil, signal, socketserver, subprocess, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import urllib.request

from . import __version__ as VERSION
from . import beamprofile, fall, fall_setup, letd, machines, pet_run, physics
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
TEXT_EXT = {".txt", ".py", ".sh", ".bat", ".json", ".csv", ".md", ".log", ".in", ".mac", ".xml", ".header", ".binheader", ".mcc", ".asc", ".dat", ".tsv"}
TRASH = "_trash"
TOKEN = secrets.token_urlsafe(24)
STATE = {"root": None, "cfg": {}, "lock": threading.Lock(), "jobs": [], "proc": None, "stop": False, "next_id": 1, "rev": 0}

NOTE_REQUEUED = "re-queued after server restart"
NOTE_ABORTED = "aborted: the server ended twice during this run"
HISTORY_KEPT = 500   # finished jobs that jobs.json keeps; active ones are always kept
AWAKE_EVERY = 5   # seconds between two keep-awake steps while a job runs
CTRL_C_WINDOW = 3   # seconds in which a second Ctrl+C ends the server while a job runs

# ------------------------------------------------------------------ config
def wb_dir(): return os.path.join(STATE["root"], ".workbench")


def detect_binaries():
    home = os.path.expanduser("~")
    found = []
    if os.path.exists(os.path.join(home, ".local/bin/topas4")):
        found.append({"name": "OpenTOPAS (topas4)", "cmd": os.path.join(home, ".local/bin/topas4"), "env": {}, "subdir": ""})
    ot = os.path.join(home, "Applications/TOPAS/OpenTOPAS-install/bin/topas")
    if os.path.exists(ot):
        found.append({"name": "OpenTOPAS (Applications)", "cmd": ot, "env": {"TOPAS_G4_DATA_DIR": os.path.join(home, "Applications/GEANT4/G4DATA")}, "subdir": ""})
    t39 = os.path.join(home, "topas/topas/bin/topas")
    if os.path.exists(t39):
        found.append({"name": "TOPAS 3.9", "cmd": t39, "env": {"TOPAS_G4_DATA_DIR": os.path.join(home, "topas/G4Data")}, "subdir": ""})
    p = shutil.which("topas")
    if p and p not in [b["cmd"] for b in found]:
        found.append({"name": "topas (PATH)", "cmd": p, "env": {}, "subdir": ""})
    return found


_DETECTED = {"t": 0.0, "found": []}


def detected_binaries():
    """detect_binaries() at most once a minute: shutil.which walks PATH, which under WSL includes many slow /mnt/c folders."""
    if time.time() - _DETECTED["t"] > 60: _DETECTED.update(t=time.time(), found=detect_binaries())
    return _DETECTED["found"]


def load_cfg():
    path = os.path.join(wb_dir(), "config.json")
    cfg = {}
    try:
        with open(path) as fh: cfg = json.load(fh)
    except (OSError, ValueError): pass
    if not cfg.get("binaries"): cfg["binaries"] = detect_binaries()
    cfg.setdefault("lang", "en")
    cfg.setdefault("g4_filter", True)   # written to config.json, so the switch for a raw log can be found there
    STATE["cfg"] = cfg


CFG_LOCK = threading.Lock()


def save_cfg():
    """Atomic and one at a time: the LETd run saves its record from its own thread while requests save too, and a
    half-written config.json would load as {} and lose every setting."""
    os.makedirs(wb_dir(), exist_ok=True)
    path = os.path.join(wb_dir(), "config.json")
    with CFG_LOCK:
        tmp = path + ".tmp"
        with open(tmp, "w") as fh: json.dump(STATE["cfg"], fh, indent=1)
        os.replace(tmp, path)


def load_jobs():
    path = os.path.join(wb_dir(), "jobs.json")
    try:
        with open(path) as fh: jobs = json.load(fh)
        if not (isinstance(jobs, list) and all(isinstance(j, dict) and "id" in j and "status" in j for j in jobs)):
            raise ValueError("it does not hold a list of jobs")
        STATE["jobs"] = jobs
    except FileNotFoundError: STATE["jobs"] = []
    except (OSError, ValueError) as e:
        # The next save would write over the file, and with it over whatever of the queue can still be read by hand.
        STATE["jobs"] = []
        kept = os.path.join(wb_dir(), "jobs.broken.json")
        try: os.replace(path, kept); where = f"The file was kept as {kept}."
        except OSError as e2: where = f"It could not be set aside ({e2}) and will be written over by the next save."
        print(f"The queue could not be read from {path}: {e}. The queue starts empty. {where}", file=sys.stderr)
    # Waiting jobs keep waiting. The job that ran when the server ended runs once more; if the server ends again during
    # that second attempt, the job is given up, so a run that takes the server down cannot loop.
    changed = False
    for j in STATE["jobs"]:
        if j["status"] != "running": continue
        changed = True
        if j.get("restarts", 0) >= 1:
            j["status"] = "aborted"; j["note"] = NOTE_ABORTED
        else:
            # a FLUKA run goes back on hold: only its user starts FLUKA, also after a restart
            j["status"] = "held" if j.get("binary") == "FLUKA" else "queued"
            j["restarts"] = j.get("restarts", 0) + 1; j["note"] = NOTE_REQUEUED
            for k in ("start", "t0", "threads", "subruns"): j.pop(k, None)
    STATE["next_id"] = max([j["id"] for j in STATE["jobs"]] + [0]) + 1
    if changed: save_jobs()   # the count must be on disk before the job starts again


def save_jobs():
    STATE["rev"] += 1   # lets the page skip re-rendering the queue when nothing changed
    os.makedirs(wb_dir(), exist_ok=True)
    # Only the history is shortened: a job that waits, runs, or is held must survive a restart however many entries
    # stand behind it.
    left, keep = HISTORY_KEPT, []
    for j in reversed(STATE["jobs"]):
        if j["status"] in ("queued", "running", "held"): keep.append(j)
        elif left > 0: keep.append(j); left -= 1
    keep.reverse()
    # Atomic: a server that ends in the middle of a write would leave half a file, which loads as an empty queue.
    # Every caller that runs beside another thread holds STATE["lock"], so one temporary file is enough.
    path = os.path.join(wb_dir(), "jobs.json"); tmp = path + ".tmp"
    with open(tmp, "w") as fh: json.dump(keep, fh, indent=0)
    try: os.replace(tmp, path)
    except OSError:
        # Windows refuses the move while another program holds jobs.json open. The queue worker saves from its own
        # thread and must not end over that, so the file is then written in place, as it was before.
        with open(path, "w") as fh: json.dump(keep, fh, indent=0)

# ------------------------------------------------------------------ paths
def resolve(rel):
    root = root_real()
    p = os.path.realpath(os.path.join(root, rel or ""))
    if p != root and not p.startswith(root + os.sep): raise ValueError("path outside workspace")
    return p


_ROOT_REAL = {}


def root_real():
    r = STATE["root"]
    if r not in _ROOT_REAL: _ROOT_REAL[r] = os.path.realpath(r)   # realpath stats every path component; slow on /mnt/c
    return _ROOT_REAL[r]


def ws_path(rel):
    """Absolute path for a workspace path the workbench produced itself (walk results, job records checked at enqueue).
    Only a lexical check: realpath stats every path component, about a millisecond each on WSL /mnt/c, which adds up
    to seconds for a few hundred cases. Paths from requests always go through resolve()."""
    root = root_real()
    p = os.path.normpath(os.path.join(root, rel or ""))
    if p != root and not p.startswith(root + os.sep): raise ValueError("path outside workspace")
    return p


def inside_ws(path):
    """True if a symlink found during a walk points into the workspace."""
    try: resolve(relp(path)); return True
    except ValueError: return False


def relp(p):
    root = root_real()
    if p.startswith(root + os.sep): return p[len(root) + 1:].replace(os.sep, "/")   # the common case, no syscalls
    r = os.path.relpath(p, root).replace(os.sep, "/")
    return "" if r == "." else r


def natkey(s): return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

# ------------------------------------------------------------------ parameter files
# A "c" after the type (dc:, ic:, dvc:) marks a parameter as changeable at run time. It does not change the value
# syntax, so the type is read without it.
PARAM_TYPES = r"(?:d|u|i|b|s|dv|uv|iv|bv|sv)"
PARAM_RE = re.compile(r"^\s*(?:(" + PARAM_TYPES + r")c?:)?([A-Za-z0-9_/\.\-]+)\s*=\s*(.*?)\s*$")
PARAM_HINT_RE = re.compile(r"^\s*" + PARAM_TYPES + r"c?:(Ge|So|Sc|Ph|Ts|Gr|Ma|El|Tf|Vr)/", re.M)


def is_param_file(path):
    if not path.endswith(".txt"): return False
    try:
        with open(path, errors="replace") as fh: head = fh.read(6000)
    except OSError: return False
    return bool(PARAM_HINT_RE.search(head)) or "includeFile" in head


def includes(text, base_dir=None):
    """includeFile targets: list of (line, name, path relative to the workspace or None if missing)."""
    out = []
    for n, raw in enumerate(text.splitlines(), 1):
        m = re.match(r"^\s*includeFile\s*=\s*(.+?)\s*$", raw.split("#", 1)[0])
        if not m: continue
        for name in m.group(1).replace('"', " ").split():
            rel = None
            if base_dir is not None:
                try:
                    cand = resolve(relp(os.path.join(base_dir, name)))
                    if os.path.isfile(cand): rel = relp(cand)
                except ValueError:
                    pass
            out.append([n, name, rel])
    return out


def lint(text, base_dir=None):
    """Light syntax check of a TOPAS parameter file. Returns list of (line, severity, message-key, detail)."""
    issues = []
    if base_dir is not None:
        for n, name, rel in includes(text, base_dir):
            if rel is None: issues.append([n, "error", "lint_include", name])
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line: continue
        if line.startswith("includeFile"):
            continue
        m = PARAM_RE.match(line)
        if not m:
            issues.append([n, "error", "lint_syntax", raw.strip()[:60]]); continue
        typ, name, val = m.groups()
        if typ is None:
            issues.append([n, "error", "lint_notype", name]); continue
        if typ == "b" and val.strip('"').lower() not in ("true", "false", "t", "f", "1", "0") and "/" not in val:
            issues.append([n, "warn", "lint_bool", val])
        if typ == "s" and not (val.startswith('"') and val.endswith('"')) and "/" not in val:
            issues.append([n, "warn", "lint_string", val])
        if typ == "d" and val and not re.search(r"[A-Za-z]", val):
            issues.append([n, "warn", "lint_unit", val])
        if typ in ("i",) and not re.fullmatch(r"-?\d+", val) and "/" not in val:
            issues.append([n, "warn", "lint_int", val])
        if typ.endswith("v"):
            toks = val.replace('"', ' " ').split() if typ == "sv" else val.split()
            if toks and toks[0].isdigit():
                cnt = int(toks[0])
                rest = toks[1:]
                if typ in ("dv",) and rest and re.fullmatch(r"[A-Za-z/%]+\w*", rest[-1]): rest = rest[:-1]
                if typ == "sv":
                    rest = re.findall(r'"[^"]*"', val)
                if len(rest) != cnt:
                    issues.append([n, "warn", "lint_count", f"{cnt} / {len(rest)}"])
    return issues


# ------------------------------------------------------------------ run plan: histories and runs of an input
TIME_MS = {"s": 1e3, "ms": 1.0, "us": 1e-3, "mus": 1e-3, "ns": 1e-6, "min": 6e4, "h": 3.6e6}
MAX_RUNS = 200_000   # sequential times up to which the histories of every run are added up
PLAN_HINT_RE = re.compile(r"includeFile|Tf/|PhaseSpace", re.I)
HIST_LITERAL_RE = re.compile(r"^\s*ic?:So/[^/]+/NumberOfHistoriesInRun\s*=\s*(\d+)\s*(?:#.*)?$", re.M | re.I)


def param_map(text, base_dir=None, depth=0):
    """Parameters of a file and of the files it includes, as {lower-case name: value text}. TOPAS reads the included
    file first, so the including file wins; names do not depend on case."""
    out = {}
    if base_dir is not None and depth < 6:
        for _, _, rel in includes(text, base_dir):
            if rel is None: continue
            try:
                p = ws_path(rel)
                with open(p, errors="replace") as fh: out.update(param_map(fh.read(TXT_MAX), os.path.dirname(p), depth + 1))
            except (OSError, ValueError):
                pass
    for raw in text.splitlines():
        m = PARAM_RE.match(raw.split("#", 1)[0])
        if m and m.group(1): out[m.group(2).lower()] = m.group(3)
    return out


def _vector(val):
    """Numbers and unit of a TOPAS vector value 'n v1 v2 ... [unit]', or (None, None)."""
    toks = (val or "").split()
    if not toks or not toks[0].isdigit(): return None, None
    n = int(toks[0]); nums = []
    for tok in toks[1:1 + n]:
        v = _num(tok)
        if v is None: return None, None
        nums.append(v)
    return (nums, toks[1 + n] if len(toks) > 1 + n else "") if len(nums) == n else (None, None)


def _time_ms(val):
    toks = (val or "").split()
    v = _num(toks[0]) if toks else None
    return None if v is None or len(toks) != 2 or toks[1] not in TIME_MS else v * TIME_MS[toks[1]]


def phsp_histories(name, base_dir, original=False):
    """Histories of a TOPAS phase space file from its header: those that reached the phase space, which is what a source
    replays, or the original ones when the source includes empty histories. None if the header cannot be read."""
    if base_dir is None or not name: return None
    try:
        with open(resolve(relp(os.path.join(base_dir, name + ".header"))), errors="replace") as fh: head = fh.read(4000)
    except (OSError, ValueError):
        return None
    m = re.search(r"^Number of Original Histories:\s*(\d+)" if original else r"^Number of Original Histories that Reached Phase Space:\s*(\d+)", head, re.M)
    return int(m.group(1)) if m else None


def run_plan(text, base_dir=None, per_run=False):
    """How much an input simulates: {"hist": histories of all runs, "runs": number of runs, "kind", "threads", "silent"}.

    TOPAS does one run per sequential time and takes, for each run, the largest history count of all sources
    (TsSourceManager::GetNumberOfHistoriesInRun). kind is "plain" (one run), "steps" (several sequential times, as for
    spots given as time features), "phsp" (a phase space source) or "random" (random time mode: one history per run).
    A count that cannot be worked out is None. silent: the input switches the history lines of the log off.
    With per_run, "per_run" holds the histories of each run."""
    plan = {"hist": None, "runs": 1, "kind": "plain", "threads": None, "silent": False}
    if not PLAN_HINT_RE.search(text):   # the usual file: no include, no time feature, no phase space
        vals = [int(v) for v in HIST_LITERAL_RE.findall(text)]
        pm = {k: v for k, v in ((m.group(2).lower(), m.group(3)) for m in map(PARAM_RE.match, re.findall(r"^\s*ic?:Ts/[^\n#]+", text, re.M | re.I)) if m)}
        plan["hist"] = max(vals) if vals else None
    else:
        pm = param_map(text, base_dir)
        vals = None
    thr = pm.get("ts/numberofthreads", "1")
    plan["threads"] = int(thr) if re.fullmatch(r"-?\d+", thr) else None
    plan["silent"] = pm.get("ts/showhistorycountatinterval", "1") == "0"
    if vals is not None:
        if per_run: plan["per_run"] = [plan["hist"]] if plan["hist"] is not None else None
        return plan

    steps = {}   # time feature name -> (end times in ms, values, repetition in ms), None if it is no step function

    def step_value(tf, t):
        if tf not in steps:
            times, unit = _vector(pm.get(f"tf/{tf}/times")); values, _ = _vector(pm.get(f"tf/{tf}/values"))
            ok = pm.get(f"tf/{tf}/function", "").strip('"').lower() == "step" and times and values and len(times) == len(values) and unit in TIME_MS
            steps[tf] = ([x * TIME_MS[unit] for x in times], values, _time_ms(pm.get(f"tf/{tf}/repetitioninterval"))) if ok else None
        if steps[tf] is None: return None
        times, values, rep = steps[tf]
        if rep: t = t % rep
        lo, hi = 0, len(times) - 1   # a value holds until its time is reached; after the last time the last value stays
        while lo < hi:
            mid = (lo + hi) // 2
            if t < times[mid] - 1e-9: hi = mid
            else: lo = mid + 1
        return values[lo]

    def integer(expr, t, depth=0):
        """An integer value at time t: a number, another parameter, a time feature value, or number * one of these."""
        expr = expr.strip()
        if re.fullmatch(r"-?\d+", expr): return int(expr)
        m = re.fullmatch(r"(?:(-?[\d.]+)\s*\*\s*)?([A-Za-z0-9_/\.\-]+)", expr)
        if not m or depth > 6: return None
        name = m.group(2).lower(); tf = re.fullmatch(r"tf/(.+)/value", name)
        v = step_value(tf.group(1), t) if tf else (integer(pm[name], t, depth + 1) if name in pm else None)
        return None if v is None else int(round(float(m.group(1) or 1) * v))

    flag = lambda name: pm.get(name, "").strip('"').lower() in ("true", "t", "1")
    sources = sorted({k.split("/")[1] for k in pm if k.startswith("so/") and k.count("/") == 2})
    phsp = [s for s in sources if pm.get(f"so/{s}/type", "").strip('"').lower() == "phasespace"]

    def histories(s, t):
        if s in phsp and pm.get(f"so/{s}/phasespacemultipleuse", "1") != "0":
            n = phsp_histories(pm.get(f"so/{s}/phasespacefilename", "").strip('"'), base_dir, flag(f"so/{s}/phasespaceincludeemptyhistories"))
            use = integer(pm.get(f"so/{s}/phasespacemultipleuse", "1"), t)
            return None if n is None or use is None else n * use
        return integer(pm.get(f"so/{s}/numberofhistoriesinrun", "0"), t)

    if flag("tf/randomizetimedistribution"):
        vals = [integer(pm.get(f"so/{s}/numberofhistoriesinrandomjob", "0"), 0) for s in sources]
        plan["kind"] = "random"
        plan["hist"] = plan["runs"] = max(vals) if vals and None not in vals else None
        return plan
    n = integer(pm.get("tf/numberofsequentialtimes", "1"), 0)
    # TOPAS defaults: TimelineEnd = TimelineStart (TsDefaultParameters.cc, OpenTOPAS 4.3 and TOPAS 3.9); run k at start + k * (end - start) / n (TsSequenceManager.cc)
    start = _time_ms(pm.get("tf/timelinestart", "0 s")); end = _time_ms(pm.get("tf/timelineend")) if "tf/timelineend" in pm else start
    plan["kind"] = "phsp" if phsp else "steps" if (n or 1) > 1 else "plain"
    if not n or n < 1 or start is None or end is None: plan["runs"] = n if n and n > 0 else None; return plan
    plan["runs"] = n
    if not sources or n > MAX_RUNS: return plan
    runs = []
    for k in range(n):
        vals = [histories(s, start + k * (end - start) / n) for s in sources]
        if None in vals: return plan
        runs.append(max(vals))
    plan["hist"] = sum(runs)
    if per_run: plan["per_run"] = runs
    return plan


def total_histories(text, base_dir=None):
    """Histories of all runs of an input, None if they cannot be worked out. See run_plan."""
    return run_plan(text, base_dir)["hist"]


def _seed(text):
    """i:Ts/Seed of a parameter file, None if this file does not set it (TOPAS then uses 1)."""
    m = re.search(r"^\s*ic?:Ts/Seed\s*=\s*(\d+)", text, re.M)
    return int(m.group(1)) if m else None


ENERGY_TOTAL_RE = re.compile(r"^\s*d:So/[^/]+/BeamEnergy\s*=\s*([\d.eE+\-]+)\s*(\w+)", re.M)
UNIT_MEV = {"eV": 1e-6, "keV": 1e-3, "MeV": 1, "GeV": 1e3}
SIZE_KEYS = ("hist", "etot", "runs", "threads", "kind", "silent")


def job_size(path, max_age=10.0):
    """(histories, total beam energy in MeV) of a parameter file. The queue estimate asks for every waiting job on each
    poll, so a file checked within max_age seconds is not stat'ed again."""
    info = file_info(path, max_age=max_age)
    return (info["hist"], info["etot"]) if info else (None, None)


LIVE_CAP = 0.99   # share that a running job reaches at most between two signs of progress: only its end makes it 1
LIVE = {}   # job id -> what the polls have learned about the running job: its plan, when its first run began, progress samples
TICK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def proc_usage(pgid):
    """CPU ticks, resident memory and number of threads of all processes in a process group (Linux /proc), or None."""
    if not os.path.isdir("/proc"): return None
    ticks = rss = threads = 0; found = False
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            with open(f"/proc/{d}/stat") as fh: st = fh.read()
            f = st[st.rindex(")") + 2:].split()
            if int(f[2]) != pgid: continue        # field 5 (pgrp)
            ticks += int(f[11]) + int(f[12]); rss += int(f[21]) * PAGE_SIZE; threads += int(f[17]); found = True   # utime, stime, rss, num_threads
        except (OSError, ValueError, IndexError):
            continue
    return (ticks, rss, threads) if found else None


RUN_HIST_RE = re.compile(rb"Run:\s*(\d+),\s*History:\s*(\d+)")
HIST_RE = re.compile(rb"History:\s*(\d+)")
RUN_MARK_RE = re.compile(rb"Begin processing for Run|TimeFeature updated:|Updating Time Features for time interval")
END_MARK_RE = re.compile(rb"run sequence complete|Results have been written|Execution done")


def log_signal(path):
    """What the end of a log tells about progress: the highest run number with the highest history number printed in it
    (TOPAS prints 'Begin processing for Run: R, History: N' at Ts/ShowHistoryCountAtInterval, and for history 0 of every
    run), whether a run has started, whether the run sequence is complete, and the last meaningful line."""
    sig = {"run": None, "hist": None, "started": False, "complete": False, "last": ""}
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - 65536)); tail = fh.read()
    except OSError:
        return sig
    pairs = [(int(r), int(h)) for r, h in RUN_HIST_RE.findall(tail)]
    if pairs: sig["run"], sig["hist"] = max(pairs)
    else:
        nums = [int(x) for x in HIST_RE.findall(tail)]   # a program that prints the history without the run
        if nums: sig["hist"] = max(nums)
    sig["complete"] = bool(END_MARK_RE.search(tail))
    sig["started"] = sig["hist"] is not None or sig["complete"] or bool(RUN_MARK_RE.search(tail))
    lines = [l.strip() for l in tail.decode("utf-8", "replace").splitlines() if l.strip() and not l.startswith("# ")]
    sig["last"] = lines[-1][:160] if lines else ""
    return sig


def job_plan(job):
    """The run plan of a running job with the histories before each run, worked out once per job."""
    L = LIVE.setdefault(job["id"], {})
    if "plan" not in L:
        plan = {"hist": job.get("total"), "runs": job.get("runs") or 1, "kind": job.get("kind") or "plain", "per_run": None}
        try:
            p = ws_path(job["file"])
            with open(p, errors="replace") as fh: plan = run_plan(fh.read(TXT_MAX), os.path.dirname(p), per_run=True)
        except (OSError, ValueError):
            pass
        per = plan.get("per_run")
        if per:
            cum = [0]
            for n in per: cum.append(cum[-1] + n)
            plan["cum"] = cum
        L["plan"] = plan
    return L["plan"]


def live_info(job):
    """Live status of the running job: phase, progress, histories per second, CPU cores in use, memory, last log line.

    Progress comes from what the run reports: history lines, and for an input with several runs the run number in them
    or, where Geant4 warns once per run (Run10035), the count of those warnings. A FLUKA job's log has no histories:
    they come from the outputs of its sub-runs. "frac" is that measured share and is missing when the run reports
    nothing. The phase changes to "run" with the first of these signs or when the program has started its worker
    threads, which it does at the start of the first run."""
    now = time.time(); L = LIVE.setdefault(job["id"], {})
    sig = log_signal(ws_path(job["log"])) if job.get("log") else {"run": None, "hist": None, "started": False, "complete": False, "last": ""}
    proc = STATE.get("proc"); u = None
    if proc is not None and proc.poll() is None: u = proc_usage(proc.pid)
    frac = done = step = None
    if job.get("subruns"):
        total, runs = job.get("total"), 1
        info = {"last": sig["last"], "elapsed": round(now - job.get("t0", now)), "runs": 1, "kind": "fluka", "silent": False}
        done = L["fluka_done"] = max(L.get("fluka_done", 0), fluka_done(job))   # files move when a cycle ends
        sig = dict(sig, started=done > 0, complete=bool(total) and done >= total)
    else:
        plan = job_plan(job)
        total, runs, cum = plan.get("hist") or job.get("total"), plan.get("runs") or 1, plan.get("cum")
        info = {"last": sig["last"], "elapsed": round(now - job.get("t0", now)), "runs": runs, "kind": plan.get("kind"), "silent": bool(job.get("silent"))}
        warned = (job.get("g4_hidden") or {}).get("Run10035", 0)   # one warning per run that has begun
        if plan.get("kind") == "random":
            if sig["run"] is not None: done = sig["run"]; step = done + 1
        elif runs > 1:
            # runs that have ended; never all of them before the end mark, even when the signs outrun a wrong plan
            before = min(max(sig["run"] or 0, warned - 1, 0), runs - 1)
            if sig["run"] is not None or warned: step = min(before + 1, runs)
            if step is None: pass   # no sign yet: nothing is measured, not even zero
            elif cum and before < len(cum): done = cum[before] + (sig["hist"] or 0 if sig["run"] == before else 0)
            else: frac = before / runs
        else:
            done = sig["hist"]
    if done is not None and total: done = min(done, total); frac = done / total
    # the sub-runs of a FLUKA job are several processes from the start, so their thread count says nothing
    if sig["started"] or step is not None or (u and u[2] > 1 and not job.get("subruns")): L.setdefault("run_t0", now)
    info["phase"] = "output" if sig["complete"] else "run" if "run_t0" in L else "init"
    if info["phase"] == "init": L["init_seen"] = True
    if step is not None and runs > 1: info["step"] = step
    if done is not None: info["done"] = done
    if frac is not None:
        info["frac"] = frac
        if frac > 0:
            if "first" not in L: L["first"] = (now, frac)
            if L.get("lastp", (0, -1))[1] != frac: L["lastp"] = (now, frac)
            (ta, fa), (tb, fb) = L["first"], L["lastp"]
            if fb > fa and tb > ta:
                rate = (fb - fa) / (tb - ta)   # share per second since the first sign, so without the initialisation
                info["frac"] = max(fb, min(LIVE_CAP, fb + rate * (now - tb)))   # goes on smoothly between two signs
                info["eta"] = round((1 - info["frac"]) / rate)
                if total: info["rate"] = rate * total; info["est_done"] = info["frac"] * total
            elif frac < 1:
                # one sign only: the share against the time it took. The start of the first run is known only when a
                # poll saw the initialisation before it; else the whole time of the job counts, which errs on the long side.
                span = now - (L["run_t0"] if L.get("init_seen") else job.get("t0", now))
                if span > 0: info["eta"] = round(span * (1 - frac) / frac)
    if "run_t0" in L: info["run_elapsed"] = round(now - L["run_t0"])
    if u:
        if L.get("cpu") and now > L["cpu"][0]:
            info["cores"] = round((u[0] - L["cpu"][1]) / TICK / (now - L["cpu"][0]), 1)
        elif L.get("cores") is not None:
            info["cores"] = L["cores"]
        if L.get("cpu") is None or now - L["cpu"][0] > 1.5:
            L["cpu"] = (now, u[0]); L["cores"] = info.get("cores")
        info["rss_mb"] = round(u[1] / 1e6); info["threads"] = u[2]
    return info


# ------------------------------------------------------------------ runtime model and queue overview
MODEL_JOBS = 40   # finished jobs of one kind that a fit uses
_MODEL = {"key": None, "fits": {}}


def job_measures(j):
    """(key, runs, weight) of a job for the runtime model. The key holds what must be equal for two jobs to share a fit:
    program, thread count, whether the weight is histories x MeV ("e"), histories ("h") or unknown (""), and the folder,
    since the inputs of one study share geometry and physics.
    A record from before these fields existed, and a waiting job, are completed from the parameter file."""
    hist, energy, runs, threads = j.get("total"), j.get("energy"), j.get("runs"), j.get("threads")
    # a FLUKA job has its primaries from the enqueue on and no TOPAS plan to read
    if j["binary"] != FLUKA_BINARY and ("runs" not in j or (j["status"] == "queued" and "total" not in j)):
        try: info = file_info(ws_path(j["file"]), max_age=10.0)
        except ValueError: info = None
        if info:
            if j["status"] == "queued": hist, energy = info.get("hist"), info.get("etot")
            runs, threads = info.get("runs"), info.get("threads")
    kind = "e" if hist and energy else "h" if hist else ""
    return (j["binary"], threads, kind, os.path.dirname(j["file"])), runs or 1, (hist * energy if kind == "e" else hist or 0)


def model_keys(k):
    """The key of a job and its wider forms, the closest first: the same folder with any thread count, then any folder.
    A job whose histories are unknown is not compared across folders: nothing but the folder says how large it is."""
    keys = [k, (k[0], None, k[2], k[3])]
    if k[2]: keys += [(k[0], k[1], k[2], None), (k[0], None, k[2], None)]
    return list(dict.fromkeys(keys))


def _solve(A, b):
    """Solution of a small linear system by elimination, None if it has none."""
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12 * max(1.0, max(abs(v) for row in M for v in row)): return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_runtime(rows):
    """Coefficients (a, b, c) of seconds = a + b x runs + c x weight for rows of (seconds, runs, weight), or None.

    Least squares of the relative error, so a long job does not outweigh the short ones. Every choice of the three terms
    is tried; one with a negative coefficient is dropped, since no term can make a run shorter, and a term is only added
    when it brings the error down clearly. With one finished job this is the plain rule of three."""
    rows = [r for r in rows if r[0] > 0]
    if not rows: return None
    has_w = all(r[2] > 0 for r in rows)
    best = None
    for cols in ((2,), (0,), (1,), (0, 2), (1, 2), (0, 1), (0, 1, 2)):
        if (2 in cols and not has_w) or len(rows) < len(cols) + (len(cols) > 1): continue
        X = [[(1.0, r[1], r[2])[c] / r[0] for c in cols] for r in rows]   # each row divided by its seconds: relative error
        A = [[sum(x[i] * x[j] for x in X) for j in range(len(cols))] for i in range(len(cols))]
        sol = _solve(A, [sum(x[i] for x in X) for i in range(len(cols))])
        if sol is None or min(sol) < 0: continue
        err = sum((sum(s * v for s, v in zip(sol, x)) - 1) ** 2 for x in X)
        if best is None or err < best[0] * 0.8 - 1e-12:
            coef = [0.0, 0.0, 0.0]
            for c, s in zip(cols, sol): coef[c] = s
            best = (err, tuple(coef))
    if not best: return None
    ratios = sorted(r[0] / (best[1][0] + best[1][1] * r[1] + best[1][2] * r[2]) for r in rows)
    mid = ratios[len(ratios) // 2] if len(ratios) % 2 else (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2]) / 2
    return tuple(c * mid for c in best[1])   # half of the jobs took longer than the fit says, half took less


def runtime_model(finished):
    """Fits per kind of job from the finished jobs: {key: (a, b, c)}, also under the wider keys of model_keys for a job
    whose folder or thread count has no finished job yet. Fitted again only when a job has finished."""
    done = [j for j in finished if j["status"] == "done" and j.get("seconds")]
    key = (STATE["root"], len(done), done[-1]["id"] if done else None)
    if _MODEL["key"] == key: return _MODEL["fits"]
    groups = {}
    for j in done:
        k, runs, w = job_measures(j)
        for kk in model_keys(k): groups.setdefault(kk, []).append((j["seconds"], runs, w))
    fits = {k: f for k, f in ((k, fit_runtime(rows[-MODEL_JOBS:])) for k, rows in groups.items()) if f}
    _MODEL.update(key=key, fits=fits)
    return fits


def predict_seconds(fits, j):
    """Expected run time of a job from the model, None when no job of its kind has finished."""
    k, runs, w = job_measures(j)
    f = next((fits[kk] for kk in model_keys(k) if kk in fits), None)
    return None if f is None else f[0] + f[1] * runs + f[2] * w


def queue_overview(jobs, now=None):
    """Progress of the queue as a whole and per folder, and per active job its expected time.

    The queue counts from the moment its oldest waiting or running job was queued: jobs that ended after that belong to
    it. A job's time left is measured when the run reports progress, else it comes from the runtime model and is marked
    as an estimate; a running job past its estimate counts as overdue and adds nothing. Jobs run one after the other,
    so a folder ends when its last job does. Returns ({"total": ..., "groups": [...]}, {job id: {...}})."""
    now = now or time.time()
    active = [j for j in jobs if j["status"] in ("queued", "running")]
    if not active: return None, {}
    since = min(j.get("queued") or j.get("start") or "" for j in active)
    batch = [j for j in jobs if j["status"] not in ("queued", "running") and (j.get("end") or "") >= since and since]
    fits = runtime_model([j for j in jobs if j["status"] not in ("queued", "running")])
    groups, per_job = {}, {}
    total = {"n": 0, "done": 0, "failed": 0, "used": 0, "left": 0, "unknown": 0, "estimated": 0, "share": 0.0, "overdue": 0}

    def group(j):
        name = os.path.dirname(j["file"])
        g = groups.setdefault(name, {"name": name, "n": 0, "done": 0, "failed": 0, "running": 0, "used": 0, "left": 0,
                                     "unknown": 0, "estimated": 0, "share": 0.0, "overdue": 0, "finish": None})
        return g

    def add(g, **kw):
        for d in (g, total):
            for k, v in kw.items(): d[k] += v

    for j in batch:
        ok = j["status"] == "done"
        add(group(j), n=1, done=1 if ok else 0, failed=0 if ok else 1, used=j.get("seconds") or 0, share=1.0)
    ahead = 0.0
    for j in active:
        g = group(j); pred = predict_seconds(fits, j); e = {}
        if pred is not None: e["est"] = round(pred)
        if j["status"] == "running":
            el = now - j.get("t0", now); g["running"] += 1
            if j.get("eta") is not None: left = j["eta"]; share = j.get("progress") or 0.0
            elif pred is not None:
                left = max(0.0, pred - el); share = min(el / pred, 0.99) if pred > 0 else 0.0
                e.update(left=round(left), share=share, estimated=True)
                if el > pred: e["overdue"] = round(el - pred); add(g, overdue=e["overdue"])
            else: left = None; share = 0.0
            add(g, n=1, used=round(el), share=share)
        else:
            left = pred; add(g, n=1)
            if pred is not None: e["estimated"] = True
        if left is None: add(g, unknown=1)
        else:
            add(g, left=left, estimated=1 if e.get("estimated") else 0); ahead += left
        g["finish"] = now + ahead   # the last job of the folder so far ends here, after everything queued before it
        if e: per_job[j["id"]] = e
    for d in list(groups.values()) + [total]:
        d["left"] = round(d["left"]); d["share"] = round(d["share"] / d["n"], 4) if d["n"] else 0.0
    for g in groups.values():   # a folder whose jobs have all ended has no end time ahead
        if g["finish"] is not None: g["finish"] = round(g["finish"])
    total["finish"] = round(now + ahead)
    order = sorted(groups.values(), key=lambda g: (g["finish"] is None, g["finish"] or 0, g["name"]))
    return {"total": total, "groups": order}, per_job


def queue_estimate(jobs):
    """Remaining time of the queue: {"seconds", "unknown" (jobs without an estimate), "finish" (clock time)}, None while
    no active job has an estimate. The short form of queue_overview."""
    ov, _ = queue_overview(jobs)
    if not ov or ov["total"]["unknown"] == sum(1 for j in jobs if j["status"] in ("queued", "running")): return None
    t = ov["total"]
    return {"seconds": t["left"], "unknown": t["unknown"], "finish": time.strftime("%H:%M", time.localtime(t["finish"]))}


ERR_RE = re.compile(r"(?i)(\berror\b|exception|quitting|exiting|segmentation|abort|unknown parameter)")
ERR_IGNORE = re.compile(r"(?i)not necessarily an error")


def log_hints(path, limit=4):
    """Last log lines that look like errors."""
    try:
        with open(path, errors="replace") as fh: lines = fh.readlines()[-3000:]
    except OSError:
        return []
    hits = [l.strip() for l in lines if ERR_RE.search(l) and not ERR_IGNORE.search(l)]
    return hits[-limit:]


# ------------------------------------------------------------------ Geant4 warnings
# Warnings known to be harmless that Geant4 prints once per run, so thousands of times in a job with many short runs.
# An entry names the text for the summary line and the only lines its block may hold between the code and the closing
# "just a warning" line. A block with any other line, another severity, or another origin stays in the log.
# Run10035: TOPAS sets /run/eventModulo before every run, and Geant4 lowers it when a run has fewer histories than threads.
G4_HARMLESS = {b"Run10035": {"text": "Event modulo reduced to 1", "lines": (
    re.compile(rb"\s*issued by : G4(MT|Task)RunManager::InitializeEventLoop\(\)$"),
    re.compile(rb"Event modulo is reduced to \d+( \(was \d+\))? to distribute events to all threads\.$"))}}
G4_START = re.compile(rb"-+ WWWW -+ G4Exception-START -+ WWWW -+$")
G4_END = re.compile(rb"-+ WWWW -+ G4Exception-END -+ WWWW -+$")
G4_CODE = re.compile(rb"\*\*\* G4Exception : (\S+)$")
G4_WARNING = b"*** This is just a warning message. ***"
PUMP_WAIT = 30          # seconds the queue waits, after a run has ended, for the rest of its output
G4_BLOCK_MAX = 12       # lines; a longer block is not one of the short known warnings and is passed on at once
G4_LINE_MAX = 65536     # bytes without a line end that are held back before they are passed on unfiltered
LOG_TAIL = 12000        # characters of a log that the page shows
LOG_WINDOW = 500_000    # bytes read instead when that end holds a warning block, as in a log written without the filter


class G4Filter:
    """Drops complete blocks of the known harmless Geant4 warnings from a stream and counts them per code.

    Output arrives in arbitrary chunks, so lines are put together first and a warning block is held back until its
    end line shows whether it may go. Geant4 puts an empty line before and after a block; both go with it."""

    def __init__(self):
        self.counts = {}
        self.part = b""          # the start of a line whose end has not arrived
        self.held = []           # an empty line that may belong to a block, or the lines of an open block
        self.block = False
        self.skip_blank = False  # the empty line after a dropped block is still to come
        self.long = False        # the start of the current line was passed on unfiltered, its end is still to come

    def feed(self, data):
        lines = (self.part + data).split(b"\n")
        self.part = lines.pop()
        out = []
        if self.long and lines:   # the rest of a line that is no warning line: it goes on as it is, with its line end
            out.append(lines.pop(0) + b"\n"); self.long = False
        for l in lines: self._line(l + b"\n", out)
        if self.long or len(self.part) > G4_LINE_MAX:   # no line of a known block is that long, so nothing is held back for it
            out.extend(self.held); out.append(self.part)
            self.held = []; self.part = b""; self.block = False; self.skip_blank = False; self.long = True
        return b"".join(out)

    def _line(self, raw, out):
        s = raw.rstrip(b"\r\n")
        if self.block:
            if G4_START.match(s):   # the open block never ended: it stays, and this line opens the next one
                out.extend(self.held); self.held = [raw]
                return
            self.held.append(raw)
            if G4_END.match(s): self._close(out)
            elif len(self.held) > G4_BLOCK_MAX: out.extend(self.held); self.held = []; self.block = False
            return
        if self.skip_blank:
            self.skip_blank = False
            if not s: return
        if G4_START.match(s):
            self.held.append(raw); self.block = True
            return
        out.extend(self.held); self.held = []
        if s: out.append(raw)
        else: self.held.append(raw)

    def _close(self, out):
        lines = [l.rstrip(b"\r\n") for l in self.held]
        inner = lines[(0 if G4_START.match(lines[0]) else 1) + 1:-1]
        code = G4_CODE.match(inner[0]) if inner else None
        known = G4_HARMLESS.get(code.group(1)) if code else None
        if known and len(inner) >= 3 and inner[-1] == G4_WARNING and all(any(p.match(l) for p in known["lines"]) for l in inner[1:-1]):
            key = code.group(1).decode()
            self.counts[key] = self.counts.get(key, 0) + 1
            self.skip_blank = True
        else:
            out.extend(self.held)
        self.held = []; self.block = False

    def finish(self):
        """What is still held back when the stream ends: an unfinished block or line stays in the log."""
        out = b"".join(self.held) + self.part
        self.held = []; self.part = b""; self.block = False; self.skip_blank = False; self.long = False
        return out


def g4_summary(counts, lang="en"):
    """One line per hidden warning code for the end of a log. It starts with '# ' like the head lines of a log."""
    form = "# Geant4-Warnung {c} ({t}) {n}-mal ausgeblendet\n" if lang == "de" else "# Geant4 warning {c} ({t}) hidden {n} times\n"
    return "".join(form.format(c=c, t=G4_HARMLESS[c.encode()]["text"], n=n) for c, n in sorted(counts.items()))


def g4_enabled(): return STATE["cfg"].get("g4_filter", True) is not False


class LogPump(threading.Thread):
    """Copies the output of a run into its log through the filter, until the output ends.

    It reads on whatever happens: a pipe that nobody reads would stop TOPAS, and a closed one would end it. So after a
    failed write, or once the queue has gone on without it, the rest of the output is read and thrown away."""

    def __init__(self, src, log, flt, job):
        super().__init__(daemon=True)
        self.src, self.log, self.flt, self.job = src, log, flt, job
        self.lock = threading.Lock()   # the run thread ends the log while this thread may still write
        self.ended = False
        self.last = b"\n"
        self.error = None
        self.raw = None          # why the filter was given up; the output then goes into the log as it comes

    def _write(self, data):
        if not data or self.ended or self.error: return
        try: self.log.write(data); self.log.flush(); self.last = data[-1:]
        except (OSError, ValueError) as e: self.error = str(e)

    def run(self):
        try:
            while True:
                data = os.read(self.src.fileno(), 65536)
                if not data: break
                with self.lock:
                    if self.ended: continue   # the log has its summary line: the count must not move past it
                    n = sum(self.flt.counts.values())
                    if self.raw: out = data
                    else:
                        try: out = self.flt.feed(data)
                        except Exception as e:   # a defect in the filter must not cost the log: what it held goes on with the rest
                            out = b"".join(self.flt.held) + self.flt.part + data
                            self.flt.held = []; self.flt.part = b""; self.raw = f"filter: {e}"
                    self._write(out)
                    if sum(self.flt.counts.values()) != n:
                        with STATE["lock"]: self.job["g4_hidden"] = dict(self.flt.counts)   # the record is saved under this lock
        except (OSError, ValueError):
            pass
        finally:
            self.end()
            try: self.src.close()
            except OSError: pass

    def end(self):
        """Writes what the filter still holds and the summary line, once. Called by the run thread when the output outlives the run."""
        with self.lock:
            if self.ended: return
            rest = self.flt.finish()
            summary = g4_summary(self.flt.counts, STATE["cfg"].get("lang", "en")).encode()
            if summary and not (rest or self.last).endswith(b"\n"): rest += b"\n"
            self._write(rest + summary)
            self.ended = True


def log_tail(path):
    """The end of a log for the page. With the filter on, the known warnings are also left out of a log written without it,
    as far as the last LOG_WINDOW bytes reach."""
    def read(n):
        with open(path, "rb") as fh:
            fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - n))
            return fh.read(), size > n
    raw, cut = read(LOG_TAIL)
    if g4_enabled() and b"G4Exception" in raw:   # a log written with the filter seldom gets here, so the usual poll stays a short read
        raw, cut = read(LOG_WINDOW)
        if cut: raw = raw[raw.find(b"\n") + 1:]
        if cut:   # a window that begins inside a block would leave the end of that block standing
            pos = 0
            for l in raw.split(b"\n", G4_BLOCK_MAX)[:G4_BLOCK_MAX]:
                pos += len(l) + 1
                if G4_START.match(l.rstrip(b"\r")): break
                if G4_END.match(l.rstrip(b"\r")): raw = raw[pos:].lstrip(b"\r\n"); break
        flt = G4Filter(); raw = flt.feed(raw) + flt.finish()
        # the file has no summary line, so the view says what it left out of the part it read; else it could come out empty
        raw = raw[-LOG_TAIL:] + (b"" if raw.endswith(b"\n") or not raw else b"\n") + g4_summary(flt.counts, STATE["cfg"].get("lang", "en")).encode()
    return raw.decode("utf-8", "replace")[-LOG_TAIL:]


OUT_EXT = (".csv", ".bin", ".binheader", ".root", ".xml", ".phsp", ".header", ".dcm")


def has_output(names, base):
    """True if a TOPAS output file for scorer base name 'base' is among names."""
    return any(n.startswith(base + ".") and n.lower().endswith(OUT_EXT) for n in names)


def scorer_outputs(text):
    """Base names of scorer output files declared in a parameter file."""
    return re.findall(r'^\s*s:Sc/[^/]+/OutputFile\s*=\s*"([^"]+)"', text, re.M)

# ------------------------------------------------------------------ job queue
class KeepAwake:
    """Blocks system sleep while jobs are queued or running, optionally also display power-off.

    WSL: a hidden PowerShell holds power requests (system and execution required, display required on request) plus
    SetThreadExecutionState, and exits once a heartbeat file in .workbench gets stale. On laptops with Modern Standby,
    Windows may still enter standby once the display is off or the session is locked; keeping the display on avoids that.
    macOS: caffeinate bound to this process. Linux: systemd-inhibit bound to this process."""

    def __init__(self):
        self.proc, self.flag, self.method, self.error, self.last, self.display = None, None, None, None, 0, False

    @staticmethod
    def platform():
        if sys.platform == "darwin": return "macos"
        try:
            with open("/proc/version") as fh:
                if "microsoft" in fh.read().lower(): return "wsl"
        except OSError:
            pass
        return "linux" if sys.platform.startswith("linux") else None

    def active(self):
        return self.proc is not None and self.proc.poll() is None

    def touch(self):
        if self.flag and time.time() - self.last > 20:
            try:
                with open(self.flag, "w") as fh: fh.write(str(time.time()))
                self.last = time.time()
            except OSError:
                pass

    def start(self, display=False):
        if self.active() and bool(display) != self.display: self.stop()   # option changed: restart with the new requests
        if self.active(): self.touch(); return
        if self.proc is not None:   # it was running and has ended: keep the reason visible, retry at most once a minute
            rc = self.proc.poll(); self.proc = None
            self.error = f"helper exited with code {rc}, see .workbench/keepawake.log"
            self.retry_at = time.time() + 60
        if time.time() < getattr(self, "retry_at", 0): self.touch(); return
        plat = self.platform(); pid = str(os.getpid())
        try:
            if plat == "wsl":
                os.makedirs(wb_dir(), exist_ok=True)
                self.flag = os.path.join(wb_dir(), "keepawake.flag"); self.last = 0; self.touch()
                win = subprocess.run(["wslpath", "-w", self.flag], capture_output=True, text=True, timeout=10).stdout.strip()
                # power request types: 0 display, 1 system, 3 execution required; ES flags 0x80000001 or 0x80000003 with display
                types, es = ("0,1,3", "0x80000003") if display else ("1,3", "0x80000001")
                ps = ("$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';"   # no CLIXML progress noise in the log
                      "Add-Type -Name P -Namespace W -MemberDefinition '"
                      "[StructLayout(LayoutKind.Sequential,CharSet=CharSet.Unicode)] public struct RC{public uint V;public uint F;public string S;}"
                      "[DllImport(\"kernel32.dll\",SetLastError=true)] public static extern IntPtr PowerCreateRequest(ref RC c);"
                      "[DllImport(\"kernel32.dll\",SetLastError=true)] public static extern bool PowerSetRequest(IntPtr h,int t);"
                      "[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(int f);';"
                      "$c=New-Object W.P+RC;$c.V=0;$c.F=1;$c.S='OpenTOPAS Workbench: TOPAS runs queued';"
                      "$h=[W.P]::PowerCreateRequest([ref]$c);"
                      f"$ok=foreach($t in {types}){{[W.P]::PowerSetRequest($h,$t)}};"
                      f"$r=[W.P]::SetThreadExecutionState({es});"  # PowerShell reads 0x8000000x as Int32, hence the int parameter
                      f"$f='{win}';\"$(Get-Date -f s) started pid $PID, PowerSetRequest({types})=$($ok -join '/'), SetThreadExecutionState=$r, flag=$f\";"
                      "while((Test-Path $f) -and (((Get-Date)-(Get-Item $f).LastWriteTime).TotalSeconds -lt 120)){Start-Sleep 15};"
                      "\"$(Get-Date -f s) stopped: flag missing or older than 120 s\"")
                enc = base64.b64encode(ps.encode("utf-16-le")).decode()  # avoids quoting problems across the WSL boundary
                log = open(os.path.join(wb_dir(), "keepawake.log"), "ab")
                self.proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-EncodedCommand", enc],
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd="/mnt/c")
                log.close()
                self.method = "Windows power request" + (", display on" if display else ""); self.error = None
            elif plat == "macos":
                self.proc = subprocess.Popen(["caffeinate", "-di" if display else "-i", "-w", pid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.method = "caffeinate" + (", display on" if display else "")
            elif plat == "linux" and shutil.which("systemd-inhibit"):
                self.proc = subprocess.Popen(["systemd-inhibit", "--what=sleep:idle", "--who=OpenTOPAS Workbench", "--why=TOPAS run",
                                              "tail", f"--pid={pid}", "-f", "/dev/null"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.method = "systemd-inhibit"
            else:
                self.error = "not supported on this system"
            self.display = bool(display)
        except (OSError, subprocess.SubprocessError) as e:
            self.proc = None; self.error = str(e)

    def stop(self):
        self.retry_at = 0
        if self.flag:
            try: os.remove(self.flag)
            except OSError: pass
        if self.proc is not None and self.proc.poll() is None:
            try: self.proc.terminate()
            except OSError: pass
            if self.flag:   # the Windows helper is ended before it can write its own last line, so the log gets it from here
                try:
                    with open(os.path.join(os.path.dirname(self.flag), "keepawake.log"), "a") as fh:
                        fh.write(time.strftime("%Y-%m-%dT%H:%M:%S") + " stopped by the workbench\n")
                except OSError: pass
        self.proc = None

    def status(self):
        return {"active": self.active(), "method": self.method if self.active() else None, "error": self.error}


AWAKE = KeepAwake()


def windows_toast(title, text):
    """Windows notification from WSL, used when no browser page is open."""
    if KeepAwake.platform() != "wsl" or not STATE["cfg"].get("toast", True): return
    q = lambda v: str(v).replace("'", "''")[:200]
    ps = ("[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]>$null;"
          "$x=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
          f"$t=$x.GetElementsByTagName('text');[void]$t.Item(0).AppendChild($x.CreateTextNode('{q(title)}'));[void]$t.Item(1).AppendChild($x.CreateTextNode('{q(text)}'));"
          "$n=[Windows.UI.Notifications.ToastNotification]::new($x);"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show($n)")
    try:
        subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-EncodedCommand",
                          base64.b64encode(ps.encode("utf-16-le")).decode()], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, cwd="/mnt/c")
    except OSError:
        pass


def notify_job(job):
    """Server-side notification when no page has asked for the job list recently (the page notifies itself otherwise)."""
    if time.time() - STATE.get("last_poll", 0) < 60: return
    name = os.path.basename(job["file"])
    if job["status"] in ("failed",):
        windows_toast("OpenTOPAS Workbench", f"Run failed: {name}")
    elif not any(j["status"] in ("queued", "running") for j in STATE["jobs"] if j is not job):
        windows_toast("OpenTOPAS Workbench", f"Queue finished, last run: {name} ({job['status']})")


def tend_awake():
    """One keep-awake step: hold the helper while a job waits or runs, release it once the queue is empty.

    The Windows helper ends by itself when the heartbeat file gets older than 120 s, so this has to be called
    every few seconds for as long as the queue is busy, also from inside a run."""
    busy = STATE["proc"] is not None or any(j["status"] in ("queued", "running") for j in STATE["jobs"])
    if busy and STATE["cfg"].get("keep_awake", True): AWAKE.start(STATE["cfg"].get("keep_display", False))
    elif AWAKE.active() or AWAKE.flag: AWAKE.stop()


def worker_step():
    """Starts the next waiting job, if none runs, and returns when it has ended."""
    tend_awake()
    with STATE["lock"]:
        if STATE["proc"] is not None: return
        job = next((j for j in STATE["jobs"] if j["status"] == "queued"), None)
        if job is None: return
        job["status"] = "running"; job["start"] = time.strftime("%Y-%m-%d %H:%M:%S"); save_jobs()
    run_job(job)


def job_worker():
    while True:
        time.sleep(0.5)
        worker_step()


# ------------------------------------------------------------------ FLUKA jobs
# FLUKA is licensed to its user personally: the workbench never starts it on its own. A FLUKA input enters the queue
# held, and only the Start button of the queue (/api/release) lets it run.
FLUKA_BINARY = "FLUKA"
FLUKA_DIR_DEFAULT = "/home/robin/fluka/fluka4-5.2/bin"
FLUKA_UNIT = 21     # the USRBIN unit of generators/_fluka.py: rfluka names the cycle files NAME001_fort.21 and so on
# FLUKA runs on one core, so a case is split into sub-runs (sub_runs of generators/_fluka.py), one process each.
FLUKA_PARTS_MAX = 16
FLUKA_SPARE_CORES = 2
FLUKA_RUN = "run"   # every sub-run's input is run.inp in a folder of its own: short names for FLUKA and usbsuw
FLUKA_MARK = ".workbench-subruns"   # in a sub-run folder that the workbench made, the only kind that it empties
MARK_TEXT = "Sub-runs of one case, emptied when it runs again.\n"
RUN_ENV = "WORKBENCH_RUN"   # inherited by each process of a run, so a stop also finds one that left the process group
STOP_GRACE = 5      # seconds between SIGTERM and SIGKILL


def fluka_dir(): return os.path.expanduser(STATE["cfg"].get("fluka_dir") or FLUKA_DIR_DEFAULT)


def usable_cores():
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1


def free_cores(seconds=1.0):
    """Cores that idle now. Measured over a second and not taken from the load average, which still counts the case
    that ended just before this one and would leave the next case of a queue two or three cores."""
    def cpu():
        with open(os.path.join(PROC_DIR, "stat")) as fh: v = [int(x) for x in fh.readline().split()[1:9]]
        return v[3] + v[4], sum(v)   # idle and iowait, all
    n = usable_cores()
    try:
        i0, t0 = cpu(); time.sleep(seconds); i1, t1 = cpu()
        return min(n, round((i1 - i0) / (t1 - t0) * (os.cpu_count() or n)))
    except (OSError, ValueError, IndexError, ZeroDivisionError):
        pass
    # No /proc (macOS): the CPU shares of the processes alive now, as ps gives them. Not the load average, which
    # still counts the case that just ended; ps lists only processes that still exist.
    try:
        r = subprocess.run(["ps", "-A", "-o", "%cpu="], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            busy = sum(float(x.replace(",", ".")) for x in r.stdout.split()) / 100
            return max(0, min(n, round(n - busy)))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return n


def fluka_parts():
    """Sub-runs of the case that starts now: the setting, else the free cores minus two, at most 16."""
    try: n = int(STATE["cfg"].get("fluka_parts") or 0)
    except (TypeError, ValueError): n = 0
    return max(1, min(FLUKA_PARTS_MAX, n if n > 0 else free_cores() - FLUKA_SPARE_CORES))


_FLUKA_MOD = []


def fluka_module():
    """generators/_fluka.py, loaded once: the walk asks it for every .inp file of the workspace."""
    if not _FLUKA_MOD:
        spec = importlib.util.spec_from_file_location("wb_fluka", os.path.join(TOOL_DIR, "generators", "_fluka.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _FLUKA_MOD.append(mod)
    return _FLUKA_MOD[0]


FLUKA_RUNS_SUFFIX = "_fluka_runs"
def fluka_runs_dir(name): return name + FLUKA_RUNS_SUFFIX


def fluka_check():
    """The installation that a job needs, checked before anything of an earlier run is deleted. The folder must be
    absolute: the sub-runs start from folders of their own, where a relative one would point elsewhere."""
    d = fluka_dir()
    if not os.path.isabs(d): raise RuntimeError(f"the FLUKA folder '{d}' is not an absolute path (Settings: FLUKA)")
    for p in ("rfluka", "usbsuw", "usbrea"):
        f = os.path.join(d, p)
        if not (os.path.isfile(f) and os.access(f, os.X_OK)): raise RuntimeError(f"FLUKA program {p} not found in {d} (Settings: FLUKA)")


def fluka_prepare(param, out, name):
    """A fresh folder per sub-run below NAME_fluka_runs, each with its input. (folder, primaries of a cycle of each,
    cycles of each), or None when the job was stopped meanwhile. Fresh, because rfluka goes on from a seed file that
    an earlier run left beside the input. Nothing of the earlier run is deleted before the installation was found and
    the job was not stopped: those sub-runs are often the only result of a long run."""
    fluka_check()
    with open(param) as fh: text = fh.read()
    inputs, starts, cycles = fluka_module().sub_runs(text, fluka_parts())
    if STATE["stop"] or STATE.get("closing"): return None   # the measurement of the free cores takes a second
    top = os.path.join(out, fluka_runs_dir(name))
    mark = os.path.join(top, FLUKA_MARK)
    if os.path.lexists(top):
        ours = not os.path.islink(top) and os.path.isdir(top) and (not os.listdir(top) or os.path.isfile(mark))
        if not ours: raise RuntimeError(f"{fluka_runs_dir(name)} exists and was not made by the workbench: move it away")
        try: shutil.rmtree(top)
        except OSError:   # half emptied: the mark goes back, or every later run would refuse the folder as foreign
            if os.path.isdir(top) and not os.path.exists(mark):
                with open(mark, "w") as fh: fh.write(MARK_TEXT)
            raise
    os.makedirs(top)
    with open(mark, "w") as fh: fh.write(MARK_TEXT)
    for k, body in enumerate(inputs, 1):
        os.mkdir(os.path.join(top, f"{k:02d}"))
        with open(os.path.join(top, f"{k:02d}", FLUKA_RUN + ".inp"), "w") as fh: fh.write(body)
    return top, starts, cycles


def fluka_script(name, parts, cycles):
    """The shell steps of one FLUKA job in its output folder: the sub-runs side by side, then usbsuw merges the binary
    USRBIN files of all their cycles (file names one a line, a blank line, the output name) and usbrea prints the
    merged file as text (input name, output name). Both read their answers from stdin, as the manual's description of
    the programs gives them. The first sub-run that fails, or that ends without its results, ends the job unmerged.

    Every program is called by its path in the fluka_dir setting, never through PATH: a wrong setting must fail the
    job, not start another FLUKA found on PATH. The loop polls, since 'wait -n' needs a newer bash than macOS has."""
    q, d = shlex.quote, fluka_dir()
    dirs = [f"{k:02d}" for k in range(1, parts + 1)]
    results = [f"{FLUKA_RUN}{c:03d}_fort.{FLUKA_UNIT}" for c in range(1, cycles + 1)]
    files = " ".join(f"{p}/{r}" for p in dirs for r in results)
    return "\n".join([
        "set -e",
        f"for p in rfluka usbsuw usbrea; do [ -x {q(d)}/$p ] || {{ echo \"FLUKA program $p not found in {d} (Settings: FLUKA)\"; exit 127; }}; done",
        f"cd {q('./' + fluka_runs_dir(name))}",   # with ./ bash does not search CDPATH
        f"set -- {' '.join(dirs)}",
        "pids=()",
        'for s in "$@"; do',
        f'  ( cd "./$s" && exec {q(d + "/rfluka")} -N0 -M{cycles} {FLUKA_RUN} ) > "$s/console.log" 2>&1 &',
        "  pids+=($!)",
        "done",
        f'echo "Started $# sub-runs, cycles each: {cycles}"',
        "left=$#",
        'while [ "$left" -gt 0 ]; do',
        "  i=0",
        '  for s in "$@"; do',
        '    pid="${pids[$i]}"',
        '    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then',
        '      rc=0; wait "$pid" || rc=$?',
        f'      for r in {" ".join(results)}; do [ "$rc" -ne 0 ] || [ -s "$s/$r" ] || rc=1; done',
        '      if [ "$rc" -ne 0 ]; then',
        '        tail -n 20 "$s/console.log"',
        '        echo "error: sub-run $s of $# failed (rc $rc), nothing merged"',
        '        exit "$rc"',
        "      fi",
        '      pids[$i]=""; left=$((left - 1)); echo "Sub-run $s of $# finished"',
        "    fi",
        "    i=$((i + 1))",
        "  done",
        '  [ "$left" -eq 0 ] || sleep 0.5',
        "done",
        f"{{ printf '%s\\n' {files}; printf '\\nmerged.bnn\\n'; }} > usbsuw.in",
        f"{q(d + '/usbsuw')} < usbsuw.in",
        f"printf 'merged.bnn\\nmerged.txt\\n' | {q(d + '/usbrea')}",
        f"mv -f merged.bnn ../{q(f'{name}_{FLUKA_UNIT}.bnn')}",
        f"mv -f merged.txt ../{q(f'{name}_{FLUKA_UNIT}.txt')}",
        ""])


def fluka_done(job):
    """Primaries handled over all sub-runs of a running job. A cycle whose result file is there counts in full; the
    current one by the last progress line of its standard output, which lies in rfluka's fluka_NNNN folder while it
    runs. Links are skipped: that folder also links into the installation."""
    sr, fk = job["subruns"], fluka_module()
    def handled(path, start):
        with open(path, "rb") as fh:
            fh.seek(0, 2); fh.seek(max(0, fh.tell() - 65536))
            return fk.read_handled(fh.read().decode("utf-8", "replace"), start)
    done = 0
    for k, start in enumerate(sr["starts"], 1):
        here = os.path.join(ws_path(sr["dir"]), f"{k:02d}")
        for c in range(1, sr["cycles"] + 1):
            if os.path.isfile(os.path.join(here, f"{FLUKA_RUN}{c:03d}_fort.{FLUKA_UNIT}")): done += start; continue
            best = 0
            try:
                cand = [os.path.join(here, f"{FLUKA_RUN}{c:03d}.out")]
                with os.scandir(here) as it:
                    tmp = [e.path for e in it if e.name.startswith("fluka_") and e.is_dir(follow_symlinks=False)]
                for t in tmp:
                    with os.scandir(t) as it:
                        cand += [e.path for e in it if (e.name.endswith(".out") or e.name == "fort.11")   # unit 11: standard output
                                 and e.is_file(follow_symlinks=False)]
            except OSError:
                break   # rfluka removes its folder between two cycles
            for p in cand:
                try: best = max(best, handled(p, start))
                except OSError: pass
            done += best
            break
    return done


def run_pids(pgid, mark):
    """The processes of a run that are alive: its process group, and whoever carries its mark in the environment.
    Without /proc the whole group as one negative number, as os.kill takes it."""
    if not os.path.isdir(PROC_DIR):
        try: os.kill(-pgid, 0); return [-pgid]
        except OSError: return []
    found, tag = [], f"{RUN_ENV}={mark}".encode()
    for d in os.listdir(PROC_DIR):
        if not d.isdigit() or int(d) == os.getpid(): continue
        try:
            st = _proc_read(d, "stat").rsplit(")", 1)[1].split()
            if st[0] in ("Z", "X"): continue
            if int(st[2]) == pgid or tag in _proc_read(d, "environ", True).split(b"\0"): found.append(int(d))
        except (OSError, ValueError, IndexError):
            continue   # gone meanwhile, or another user's process
    return found


def end_run(pgid, mark):
    """Ends every process of a run: SIGTERM, and SIGKILL for what is left after STOP_GRACE seconds."""
    for sig, wait in ((signal.SIGTERM, STOP_GRACE), (signal.SIGKILL, 2)):
        pids = run_pids(pgid, mark)
        for p in pids:
            try: os.kill(p, sig)
            except OSError: pass
        end = time.time() + wait
        while pids and time.time() < end:
            time.sleep(0.1); pids = run_pids(pgid, mark)
        if not pids: return


def fluka_version():
    """The FLUKA version as the name of the installation folder gives it (fluka4-5.2/bin gives 4-5.2), or None. Only
    the setting is read, never the installation itself (zone rule: FLUKA files are Robin's licence)."""
    for part in reversed(fluka_dir().replace("\\", "/").split("/")):   # a folder of its own, not any path with "fluka" in it
        m = re.fullmatch(r"fluka[-_]?(\d[\w.\-]*)", part, re.I)
        if m: return m.group(1).rstrip(".-")
    return None


def fluka_convert(param, out, parts=None, ran=None):
    """usbrea's text output to the workbench CSV, named like the TOPAS scorer file of the same case plus _fluka, so
    both results of a case can sit in one folder (IDD_NAME.csv and IDD_NAME_fluka.csv). Its head names the code,
    version, histories and seed, so the result shows its code without the job record or its folder name.

    ran: the primaries that the job ran (START of every sub-run times its cycles). The case record in the input only
    says what the writer asked for; an input whose START card was changed by hand runs another count, and the dose
    sum and the "Histories" line must follow the run."""
    fk = fluka_module()
    with open(param) as fh: text = fh.read()
    m = fk.read_case(text)
    if ran is None: ran = fk.primaries(m)
    seed = re.search(r"^(?=RANDOMIZ).{20}(.{10})", text, re.M)   # WHAT(2), columns 21 to 30
    meta = [("FLUKA Version", fluka_version()), ("Histories", ran),
            ("Seed", _num_text(seed.group(1)) if seed else None), ("Sub-runs", parts if parts and parts > 1 else None)]
    name = os.path.splitext(os.path.basename(param))[0]
    with open(os.path.join(out, f"{name}_{FLUKA_UNIT}.txt")) as fh:
        vals, errs = fk.read_usbrea(fh.read(), m["phantom"]["zbins"])
    path = os.path.join(out, m["score"]["name"] + "_fluka.csv")
    with open(path, "w") as fh: fh.write(fk.to_csv(vals, errs, m, meta, ran))
    return path


def job_code(job, param):
    """The code of a finished job as the head of its first result names it, with the histories and seed of its case;
    None when it wrote no result that names a code."""
    for o in job.get("outputs") or []:
        if o.lower().endswith(".csv"):
            c = result_code(resolve(o))
            if c: return with_case(c, file_info(param))
    return None


def _num_text(x):
    """A FLUKA card field as the number it means: "54217137." gives "54217137"."""
    try: v = float(x)
    except ValueError: return None
    return str(int(v)) if v == int(v) else str(v)


GEN_HEAD_RE = re.compile(r"Generated by OpenTOPAS Workbench \((\w+)\)")


_CONVERTER = {}
def topas_converter():
    """generators/_topas_fluka.py, loaded once like fluka_module."""
    if "mod" not in _CONVERTER:
        spec = importlib.util.spec_from_file_location("wb_topas_fluka", os.path.join(TOOL_DIR, "generators", "_topas_fluka.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _CONVERTER["mod"] = mod
    return _CONVERTER["mod"]


def fluka_text_from_topas(text, f):
    """The FLUKA input text of a TOPAS file's text (f its workspace path, for the name): through the generator that
    wrote it, else through the converter for plain TOPAS files. ValueError says why there is none."""
    m = GEN_HEAD_RE.search(text.split("\n", 1)[0])
    mod = load_generators().get(m.group(1)) if m else None
    body, why = None, None
    if mod is not None and hasattr(mod, "fluka_from_topas"):
        try: body = mod.fluka_from_topas(text)
        except ValueError as e: why = f"the generator {m.group(1)}: {e}"
    if body is None:
        try: body = topas_converter().convert(text, os.path.splitext(os.path.basename(f))[0])
        except ValueError as e: raise ValueError(f"{why}; as a plain TOPAS file, {e}" if why else str(e)) from None
    return body


def fluka_input_from_topas(f):
    """The FLUKA input (workspace path) of a TOPAS file, written beside it as NAME.inp, the name that a generator's own
    FLUKA backend gives it. A file that a generator wrote goes through that generator, which knows its case; any other,
    or one the generator refuses, through the converter for plain TOPAS files. ValueError says why a file has none,
    with the line numbers. An existing NAME.inp with other content is left alone: it may be edited by hand, and the
    queue must not run something else under its name."""
    with open(resolve(f), errors="replace") as fh: body = fluka_text_from_topas(fh.read(), f)
    inp = os.path.splitext(f)[0] + ".inp"
    q = resolve(inp)
    try:    # "x" and not an exists() check first: a NAME.inp that appears in between is never overwritten
        with open(q, "x") as fh: fh.write(body)
        invalidate_cache(soft=True)
    except FileExistsError:
        with open(q, errors="replace") as fh:
            if fh.read() != body: raise ValueError(f"{os.path.basename(inp)} exists with other content: rename or delete it")
    return inp


def physics_of(f):
    """Both codes' physics of the case of an input file (workspace path), for the run detail. The other code's text is
    the input beside it (NAME.txt, NAME.inp) when there is one, because that is what the queue runs; a TOPAS file
    without one gets the FLUKA text that would be written for it, without writing it. Nothing here starts anything."""
    def read(rel):
        try:
            with open(resolve(rel), errors="replace") as fh: return fh.read()
        except (OSError, ValueError): return None
    stem, ext = os.path.splitext(f)
    own = read(f)
    if own is None: raise ValueError(f"{f}: not readable")
    out = {"file": f}
    if ext.lower() == ".inp":
        topas = read(stem + ".txt")
        out["topas_from"] = stem + ".txt" if topas is not None else None
        out["fluka_from"] = f
        fluka = own
    else:
        topas, out["topas_from"] = own, f
        fluka = read(stem + ".inp")
        out["fluka_from"] = stem + ".inp" if fluka is not None else None
        if fluka is None:
            try: fluka, out["fluka_from"] = fluka_text_from_topas(own, f), "written for this file"
            except ValueError as e: out["fluka_why"] = str(e)
    out.update(physics.compare(topas, fluka))
    return out


def release_jobs(ids=None, group=None):
    """Held FLUKA jobs to queued: the start by the user's hand. None releases every held job, group only those of one
    "compute in both codes" selection (its "Start comparison" button)."""
    n = 0
    with STATE["lock"]:
        for j in STATE["jobs"]:
            if j["status"] != "held": continue
            if (group is not None and j.get("group") == group) or (group is None and (ids is None or j["id"] in ids)):
                j["status"] = "queued"; n += 1
        save_jobs()
    return n


def copy_geometry(src, out):
    """Copy the companion geometry files (STL/PLY) of a case into its result subfolder, so relative InputFile paths
    work there. A copy that differs from its source is replaced: a mesh that was generated again under the same name
    would otherwise leave the run on the old geometry, with nothing in the case or its log that says so."""
    if out == src: return
    for f in os.listdir(src):
        if not f.lower().endswith((".stl", ".ply")): continue
        a, b = os.path.join(src, f), os.path.join(out, f)
        if not os.path.isfile(a) or (os.path.exists(b) and (not os.path.isfile(b) or filecmp.cmp(a, b, shallow=False))): continue
        if os.path.exists(b): os.chmod(b, os.stat(b).st_mode | 0o200)   # copy2 carried the mode of a read-only source
        shutil.copy2(a, b)


def run_job(job):
    fluka = job["binary"] == FLUKA_BINARY and job["file"].lower().endswith(".inp")
    binary = None if fluka else next((b for b in STATE["cfg"]["binaries"] if b["name"] == job["binary"]), None)
    logdir = os.path.join(wb_dir(), "logs"); os.makedirs(logdir, exist_ok=True)
    job["log"] = relp(os.path.join(logdir, f"job{job['id']:05d}.log"))
    try:
        param = resolve(job["file"])
        out = resolve(os.path.join(os.path.dirname(job["file"]), job.get("subdir") or ""))
        os.makedirs(out, exist_ok=True)
        if binary is None and not fluka: raise RuntimeError(f"binary '{job['binary']}' not configured")
        env = dict(os.environ, **{k: os.path.expanduser(v) for k, v in (binary or {}).get("env", {}).items()})
        mark = None
        if fluka:   # the case's input stays beside its results, each sub-run has its own below them
            name = os.path.splitext(os.path.basename(param))[0]
            prepared = fluka_prepare(param, out, name)
            if prepared is None:
                if STATE.get("closing"): return   # the record stays "running": the next start runs it again
                with open(resolve(job["log"]), "w") as log: log.write(f"# {job['start']}  stopped before the sub-runs started\n")
                job["status"] = "stopped"; return
            top, starts, cycles = prepared
            if out != os.path.dirname(param): shutil.copy2(param, os.path.join(out, name + ".inp"))
            job["subruns"] = {"dir": relp(top), "starts": starts, "cycles": cycles}
            job["threads"] = len(starts)   # the cores that the job holds, for whoever watches the computer's load
            with STATE["lock"]: save_jobs()   # so jobs.json shows the held cores as the API does
            LIVE.pop(job["id"], None)
            mark = secrets.token_hex(8); env[RUN_ENV] = mark
            cmd = ["bash", "-c", fluka_script(name, len(starts), cycles)]
        else:
            cmd = [os.path.expanduser(binary["cmd"]), param]
        copy_geometry(os.path.dirname(param), out)
        def snapshot():
            return {f: os.path.getmtime(os.path.join(out, f)) for f in os.listdir(out) if os.path.isfile(os.path.join(out, f))}
        before = snapshot()
        if fluka: job["total"], job["energy"] = sum(starts) * cycles, None
        else:
            size = file_info(param) or {}   # read again if the file was edited right before the start
            job["total"], job["energy"] = size.get("hist"), size.get("etot")
            job["runs"], job["threads"], job["kind"], job["silent"] = size.get("runs"), size.get("threads"), size.get("kind"), bool(size.get("silent"))
            LIVE.pop(job["id"], None)
        t0 = time.time(); job["t0"] = t0
        # FLUKA writes no Geant4 output; switched off, TOPAS writes into the log itself, as it always did
        flt = G4Filter() if g4_enabled() and not fluka else None
        with STATE["lock"]:
            for k in ("g4_hidden", "log_error"): job.pop(k, None)
        with open(resolve(job["log"]), "wb") as log:
            # not the script itself: its error messages would show in every log as errors
            what = f"{fluka_dir()}/rfluka -N0 -M{cycles} {FLUKA_RUN}, {len(starts)} sub-runs in {top}" if fluka else binary["cmd"] + " " + param
            log.write(f"# {job['start']}  {what}\n# cwd: {out}\n".encode("utf-8", "replace")); log.flush()
            proc, rc, pump = None, None, None
            with STATE["lock"]:   # one step with stop_current, so a stop during the preparation starts nothing
                # nor does the end of the server: shut_down ignores signals, and a process started now would inherit that
                if not STATE["stop"] and not STATE.get("closing"):
                    proc = subprocess.Popen(cmd, cwd=out, stdout=subprocess.PIPE if flt else log, stderr=subprocess.STDOUT,
                                            env=env, start_new_session=True)
                    STATE["proc"], STATE["mark"] = proc, mark
            if flt and proc is not None and getattr(proc, "stdout", None) is not None:
                pump = LogPump(proc.stdout, log, flt, job); pump.start()
            while proc is not None:   # this thread is the only one that feeds the keep-awake heartbeat, so it must not block for the whole run
                try: rc = proc.wait(timeout=AWAKE_EVERY); break
                except subprocess.TimeoutExpired:
                    tend_awake()
                    if mark and STATE["stop"]: end_run(proc.pid, mark)
            if mark and proc is not None and (rc != 0 or STATE["stop"]): end_run(proc.pid, mark)   # the other sub-runs still run
            # the output ends with the run; a child that outlives it and keeps the pipe open must not hold up the queue
            if pump is not None and not STATE.get("closing"):
                pump.join(PUMP_WAIT); pump.end()
                if pump.error or pump.raw: job["log_error"] = pump.error or pump.raw
        if STATE.get("closing"): return   # the server is ending: the record stays "running", so the next start runs the job again
        if fluka and rc == 0 and not STATE["stop"]:
            try: fluka_convert(param, out, len(starts), sum(starts) * cycles)
            except (OSError, ValueError, KeyError) as e:
                rc = 1
                with open(resolve(job["log"]), "a") as log: log.write(f"\nFLUKA result not converted: {e}\n")
        job["seconds"] = round(time.time() - t0)
        job["outputs"] = sorted(relp(os.path.join(out, f)) for f, mt in snapshot().items()
                                if before.get(f) != mt and not f.lower().endswith((".stl", ".ply")))
        job["code"] = job_code(job, param)
        job["status"] = "stopped" if STATE["stop"] else ("done" if rc == 0 else "failed")
        job["rc"] = rc
        job["hints"] = log_hints(resolve(job["log"]))
        if job["status"] == "failed" and not job["hints"]:
            with open(resolve(job["log"]), errors="replace") as fh:
                job["hints"] = [l.rstrip() for l in [l for l in fh.readlines() if not l.startswith("# Geant4")][-3:] if l.strip()]
    except Exception as e:  # report everything in the job record
        job["status"] = "failed"; job["error"] = str(e)
    finally:
        if not STATE.get("closing"):
            with STATE["lock"]:
                STATE["proc"] = STATE["mark"] = None; STATE["stop"] = False; job["end"] = time.strftime("%Y-%m-%d %H:%M:%S"); save_jobs()
            invalidate_cache(soft=True)
            notify_job(job)


def fluka_waiting(inp):
    return any(j.get("file") == inp and j.get("status") in ("held", "queued") for j in STATE["jobs"])


def has_results(f, subdir):
    """True when every result that the file writes is already in its output folder."""
    info = file_info(resolve(f))
    outs = info["outs"] if info else []
    od = resolve(os.path.join(os.path.dirname(f), subdir or ""))
    return bool(outs) and os.path.isdir(od) and all(has_output(dir_names(od), o) for o in outs)


def enqueue(files, binary, subdir, skip_existing, extra=None):
    """(added, skipped, refused). A TOPAS file sent to FLUKA goes in as the FLUKA input of its case; one without a case
    model is refused with the reason, and the other files of the selection still go in. extra goes into each new record."""
    added, skipped, refused = [], [], []
    for f in files:
        p = resolve(f)
        if not os.path.isfile(p): raise ValueError(f"not a file: {f}")
        source = None
        if binary == FLUKA_BINARY and not f.lower().endswith(".inp"):
            # OSError too: one unwritable folder must not fail the request after earlier files of it were queued
            try: source, f = f, fluka_input_from_topas(f)
            except (ValueError, OSError) as e: refused.append({"file": f, "reason": str(e)}); continue
            p = resolve(f)
        if f.lower().endswith(".inp") and fluka_waiting(f):
            skipped.append(f); continue     # a second copy would run the same case into the same IDD_NAME_fluka.csv
        if skip_existing and has_results(f, subdir):
            skipped.append(f); continue
        fluka = f.lower().endswith(".inp")
        size = {}
        if fluka:   # the case record gives the queue's finish time its histories
            try:
                with open(p) as fh: size["total"] = fluka_module().read_case(fh.read())["beam"]["histories"]
            except (ValueError, KeyError, IndexError, TypeError): pass   # an input from elsewhere
        with STATE["lock"]:
            STATE["jobs"].append({"id": STATE["next_id"], "file": f, "binary": FLUKA_BINARY if fluka else binary, "subdir": subdir,
                                  "status": "held" if fluka else "queued",
                                  "queued": time.strftime("%Y-%m-%d %H:%M:%S"), **size, **({"source": source} if source else {}), **(extra or {})})
            STATE["next_id"] += 1
        added.append(f)
    with STATE["lock"]: save_jobs()
    return added, skipped, refused


def enqueue_both(files, binary, subdir, skip_existing):
    """"Compute in both codes": per TOPAS file its TOPAS job and right behind it the FLUKA job of the same case, so that
    the queue gives a new comparison after every second run (case 1 TOPAS, case 1 FLUKA, case 2 TOPAS, ...). The FLUKA
    jobs enter held like every FLUKA job, the TOPAS jobs run meanwhile because the worker passes held jobs by, and
    "Start comparison" releases the group, whose list order then is the run order. A file without a FLUKA input of its
    case is refused whole: a pair with one half compares nothing. (added, skipped, refused, group)."""
    if not binary or binary == FLUKA_BINARY: raise ValueError("choose a TOPAS program for the TOPAS half of each pair")
    with _BOTH_LOCK:   # requests run in parallel: a double click must not put a case into one group twice
        return _enqueue_both(files, binary, subdir, skip_existing)


_BOTH_LOCK = threading.Lock()


def _enqueue_both(files, binary, subdir, skip_existing):
    added, skipped, refused = [], [], []
    with STATE["lock"]: group = STATE["next_id"]   # the id of the group's first job: unique, and stays after a restart
    for f in files:
        if f.lower().endswith(".inp"):
            refused.append({"file": f, "reason": "a FLUKA input has no TOPAS file to pair it with"}); continue
        try: inp = fluka_input_from_topas(f)
        except (ValueError, OSError) as e: refused.append({"file": f, "reason": str(e)}); continue
        # skipped as a pair, never by half: a half queued alone would leave its group a case without a comparison
        if fluka_waiting(inp) or (skip_existing and has_results(f, subdir) and has_results(inp, subdir)):
            skipped.append(f); continue
        for b in (binary, FLUKA_BINARY):
            a, s, r = enqueue([f], b, subdir, False, {"group": group})
            added += a; skipped += s; refused += r
    return added, skipped, refused, group


def job_groups(jobs):
    """Per group of "compute in both codes": its held FLUKA jobs, its cases and finished pairs, and the result files of
    the finished pairs only, so the comparison view changes once per pair and never shows a case with one code."""
    groups = {}
    for j in jobs:
        g = j.get("group")
        if g is None: continue
        d = groups.setdefault(g, {"held": 0, "jobs": 0, "cases": {}})
        d["jobs"] += 1; d["held"] += j["status"] == "held"
        case = j.get("source") or j["file"]   # the FLUKA job runs NAME.inp, written from the TOPAS file NAME.txt
        d["cases"].setdefault(case, []).append(j)
    out = {}
    for g, d in groups.items():
        pairs = [js for js in d["cases"].values() if len(js) == 2 and all(j["status"] == "done" for j in js)]
        outputs = [o for js in pairs for j in js for o in j.get("outputs") or [] if o.lower().endswith(".csv")]
        out[str(g)] = {"held": d["held"], "jobs": d["jobs"], "cases": len(d["cases"]), "pairs": len(pairs),
                       "active": sum(j["status"] in ("queued", "running", "held") for js in d["cases"].values() for j in js),
                       "outputs": outputs}
    return out


PROC_DIR = "/proc"
SHELLS = {"sh", "bash", "dash", "zsh"}
_EXTERNAL = {"t": 0.0, "root": None, "runs": []}


def _proc_read(pid, name, binary=False):
    with open(os.path.join(PROC_DIR, str(pid), name), "rb" if binary else "r") as fh: return fh.read()


def external_runs(max_age=3.0):
    """TOPAS processes that the queue did not start but that work in the workspace (their working folder or parameter file
    lies in it), so the Runs tab shows every run, also one started in a terminal or by an agent. Linux and WSL read /proc;
    elsewhere the list is empty. Matched by program name: topas, topas4, and the configured programs."""
    root = root_real()
    if time.time() - _EXTERNAL["t"] < max_age and _EXTERNAL["root"] == root: return _EXTERNAL["runs"]
    runs = []
    if os.path.isdir(PROC_DIR):
        names = {"topas", "topas4"} | {os.path.basename(os.path.expanduser(b.get("cmd", ""))) for b in STATE["cfg"].get("binaries", [])}
        prog_of = {os.path.basename(os.path.expanduser(b.get("cmd", ""))): b["name"] for b in STATE["cfg"].get("binaries", []) if b.get("name")}
        own = STATE["proc"]; own_pgid = own.pid if own is not None else None   # queue jobs run in their own session
        try:
            with open(os.path.join(PROC_DIR, "stat")) as fh: btime = next(int(l.split()[1]) for l in fh if l.startswith("btime"))
        except (OSError, StopIteration, ValueError, IndexError): btime = None
        tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        found = {}
        for d in os.listdir(PROC_DIR):
            if not d.isdigit(): continue
            try:
                argv = [a.decode("utf-8", "replace") for a in _proc_read(d, "cmdline", True).split(b"\0") if a]
                if not argv: continue
                if os.path.basename(argv[0]) in SHELLS and len(argv) > 1 and not argv[1].startswith("-"): argv = argv[1:]
                prog = os.path.basename(argv[0])
                if prog not in names: continue
                stat = _proc_read(d, "stat").rsplit(")", 1)[1].split()   # the command name in brackets may contain spaces
                ppid, pgid, start = int(stat[1]), int(stat[2]), int(stat[19])
                if own_pgid is not None and pgid == own_pgid: continue
                cwd = os.readlink(os.path.join(PROC_DIR, d, "cwd"))
            except (OSError, ValueError, IndexError):
                continue   # gone meanwhile, or another user's process
            param = next((a for a in argv[1:] if not a.startswith("-")), "")
            ppath = os.path.realpath(os.path.join(cwd, param)) if param else ""
            inside = lambda p: p == root or p.startswith(root + os.sep)
            if not (inside(os.path.realpath(cwd)) or (ppath and inside(ppath))): continue
            run = {"pid": int(d), "program": prog_of.get(prog, prog), "file": relp(ppath) if ppath and inside(ppath) else param,
                   "cwd": relp(os.path.realpath(cwd)) if inside(os.path.realpath(cwd)) else cwd}
            if btime is not None:
                t0 = btime + start / tick
                run["start"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)); run["elapsed"] = round(time.time() - t0)
            found[int(d)] = (ppid, run)
        # a wrapper script and the TOPAS binary it starts are one run: keep the outermost process
        runs = sorted((r for p, (pp, r) in found.items() if pp not in found), key=lambda r: r["pid"])
    _EXTERNAL.update(t=time.time(), root=root, runs=runs)
    return runs


def stop_current():
    with STATE["lock"]:
        p = STATE["proc"]
        if p is None:   # a job that prepares its start has no process yet
            if any(j["status"] == "running" for j in STATE["jobs"]): STATE["stop"] = True
        elif p.poll() is None:
            STATE["stop"] = True
            try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except ProcessLookupError: pass   # it ended just now

# ------------------------------------------------------------------ TOPAS CSV reader
BIN_RE = re.compile(r"#\s*(\w+)\s+in\s+(\d+)\s+bins?\s+of\s+([\d.eE+\-]+)\s*(\w+)")


def topas_header(lines):
    """(dims, quantity, statistics) from the '#' header lines of a TOPAS CSV; stops at the first data line."""
    dims, quantity, stats = [], "", []
    for l in lines:
        if not l.startswith("#"): break
        m = BIN_RE.match(l)
        if m: dims.append({"name": m.group(1), "n": int(m.group(2)), "width": float(m.group(3)), "unit": m.group(4)})
        m = re.match(r"#\s*(.+?)\s*:\s*(.+)$", l)
        if m and "bins" not in l and ("(" in m.group(1) or "Sum" in m.group(2) or "Mean" in m.group(2)):
            quantity, stats = m.group(1).strip(), m.group(2).split()
    return dims, quantity, stats


def read_topas_header(path, max_lines=300):
    """Header only, without reading the data rows (a 3D dose file can have millions of them)."""
    with open(path, errors="replace") as fh:
        return topas_header(fh.readline() for _ in range(max_lines))


HEAD_KV_RE = re.compile(r"^#\s*([A-Za-z][\w -]*?)\s*:\s*(.+?)\s*$")


def result_code(path):
    """{"code", "version", "histories", "seed", "parts"} of a result file, from the lines of its head that name them
    ("# TOPAS Version: 4.3", or what fluka_convert writes), or None for a file that names no code (a measurement).
    TOPAS 4 is OpenTOPAS. Histories and seed of a TOPAS result are not in its head; with_case() adds them from the
    parameter file. The folder name is never used: a folder often holds the results of several codes."""
    try:
        with open(path, errors="replace") as fh: head = [fh.readline() for _ in range(12)]
    except OSError: return None
    kv = {}
    for l in head:
        m = HEAD_KV_RE.match(l)
        if m: kv.setdefault(m.group(1).lower(), m.group(2))
    def num(k):
        try: return int(float(kv[k]))
        except (KeyError, ValueError): return None
    if "topas version" in kv:
        v = kv["topas version"]
        major = re.match(r"\d+", v)
        return {"code": "OpenTOPAS" if major and int(major.group()) >= 4 else "TOPAS", "version": v,
                "histories": None, "seed": None, "parts": None}
    if head and head[0].startswith("# FLUKA"):
        return {"code": "FLUKA", "version": kv.get("fluka version"), "histories": num("histories"), "seed": num("seed"),
                "parts": num("sub-runs")}
    return None


def with_case(code, info):
    """The code of a result with histories and seed of the parameter file that wrote it, where its head has none."""
    if code is None or not info: return code
    code = dict(code)
    if code.get("histories") is None: code["histories"] = info.get("hist")
    if code.get("seed") is None: code["seed"] = info.get("seed")
    return code


def read_topas_csv(path, stat=0, collapse=None, slice_index=None):
    with open(path, errors="replace") as fh:
        lines = fh.readlines()
    dims, quantity, stats = topas_header(lines)
    if len(dims) != 3: raise ValueError("no TOPAS 3D binning header found")
    shape = [d["n"] for d in dims]
    import array
    nstat = max(len(stats), 1)
    data = [array.array("d", bytes(8 * shape[0] * shape[1] * shape[2])) for _ in range(nstat)]
    for l in lines:
        if l.startswith("#") or not l.strip(): continue
        parts = l.replace(",", " ").split()
        i, j, k = int(parts[0]), int(parts[1]), int(parts[2])
        idx = (i * shape[1] + j) * shape[2] + k
        for s in range(min(nstat, len(parts) - 3)): data[s][idx] = float(parts[3 + s])
    vals = data[min(stat, nstat - 1)]
    varying = [a for a in range(3) if shape[a] > 1]
    def at(i, j, k): return vals[(i * shape[1] + j) * shape[2] + k]
    res = {"dims": dims, "quantity": quantity, "stats": stats or ["value"], "stat": stat}
    if len(varying) <= 1:
        a = varying[0] if varying else 2
        res["mode"] = "1d"; res["axis"] = a
        res["x"] = [(n + 0.5) * dims[a]["width"] for n in range(shape[a])]
        res["y"] = [at(*[n if q == a else 0 for q in range(3)]) for n in range(shape[a])]
        return res
    if len(varying) == 3:
        c = collapse if collapse in (0, 1, 2) else 2
        varying = [a for a in range(3) if a != c]
    else:
        c = [a for a in range(3) if a not in varying][0]
    a, b = varying
    grid = []
    for u in range(shape[a]):
        row = []
        for v in range(shape[b]):
            if shape[c] == 1: row.append(at(*[{a: u, b: v}.get(q, 0) for q in range(3)]))
            elif slice_index is not None:
                row.append(at(*[{a: u, b: v, c: min(slice_index, shape[c] - 1)}[q] for q in range(3)]))
            else:
                row.append(sum(at(*[{a: u, b: v, c: w}[q] for q in range(3)]) for w in range(shape[c])))
        grid.append(row)
    res.update(mode="2d", axes=[a, b], collapsed=c, grid=grid)
    return res

def read_measured(path, scan=0):
    """Measured or tabulated curves: PTW .mcc, IBA .asc, or two or more numeric columns (x [mm], y, ...)."""
    with open(path, errors="replace") as fh: text = fh.read()
    scans, cur, kind = [], None, ""
    if "BEGIN_SCAN" in text:  # PTW mephysto
        for l in text.splitlines():
            l = l.strip()
            if l.startswith("SCAN_CURVETYPE="): kind = l.split("=", 1)[1]
            elif l == "BEGIN_DATA": cur = []
            elif l == "END_DATA": scans.append((kind, cur)); cur = None
            elif cur is not None:
                v = l.split()
                if len(v) >= 2: cur.append((float(v[0]), float(v[1])))
    elif re.search(r"^\s*%PTS|^\s*=\s*-?[\d.]", text, re.M):  # IBA OmniPro ASCII: "= x y z value"
        for l in text.splitlines():
            l = l.strip()
            if l.startswith("%PTS") or l.startswith("$STOM"): cur = []
            m = re.match(r"=\s*(-?[\d.eE+]+)\s+(-?[\d.eE+]+)\s+(-?[\d.eE+]+)\s+(-?[\d.eE+]+)", l)
            if m:
                if cur is None: cur = []
                cur.append(tuple(float(g) for g in m.groups()))
            if (l.startswith("$ENOM") or l.startswith(":EOM")) and cur:
                xs = list(zip(*cur))
                axis = max(range(3), key=lambda a: max(xs[a]) - min(xs[a]))  # the coordinate that varies
                scans.append(("XYZ"[axis], [(c[axis], c[3]) for c in cur])); cur = None
        if cur:
            xs = list(zip(*cur)); axis = max(range(3), key=lambda a: max(xs[a]) - min(xs[a]))
            scans.append(("XYZ"[axis], [(c[axis], c[3]) for c in cur]))
    else:  # generic columns
        unit = "mm"
        rows = []
        for l in text.splitlines():
            m = re.search(r"unit\s*[:=]\s*(mm|cm|m)\b", l, re.I)
            if m and l.lstrip().startswith(("#", "%", "//")): unit = m.group(1).lower()
            l = l.strip()
            if ";" in l or "\t" in l:  # semicolon or tab separated: a comma is a decimal comma (German exports)
                v = [x.strip().replace(",", ".") for x in re.split(r"[;\t]+", l)]
            else:
                v = re.split(r"[, ]+", l)
            try: rows.append((float(v[0]), float(v[1])))
            except (ValueError, IndexError): continue
        f = {"mm": 1, "cm": 10, "m": 1000}[unit]
        scans.append(("", [(x * f, y) for x, y in rows]))
    scans = [sc for sc in scans if len(sc[1]) >= 2]
    if not scans: raise ValueError("no numeric data found")
    kind, pts = scans[min(scan, len(scans) - 1)]
    pts.sort()
    return {"mode": "1d", "axis": 0, "measured": True, "scans": len(scans), "kind": kind,
            "dims": [{"name": "Depth" if kind in ("", "PDD", "Z") else "Position", "n": len(pts), "width": 0, "unit": "mm"}],
            "quantity": os.path.basename(path), "stats": ["value"], "stat": 0,
            "x": [x for x, _ in pts], "y": [y for _, y in pts]}


def read_any(path, stat=0, collapse=None, slice_index=None, scan=0):
    try:
        return read_topas_csv(path, stat, collapse, slice_index)
    except ValueError:
        return read_measured(path, scan)

# ------------------------------------------------------------------ parameter variations
def slug(v):
    return re.sub(r"[^A-Za-z0-9]+", "", str(v).replace("-", "m").replace(".", "p")) or "v"


def make_variants(src_rel, param, values, pattern="{name}_{value}"):
    """Copies of a parameter file with one parameter set to each value. Scorer output names get the same suffix."""
    src = resolve(src_rel)
    with open(src, errors="replace") as fh: text = fh.read()
    name_re = re.compile(r"^(\s*)((?:[a-z]{1,3}):)?(" + re.escape(param.split(":", 1)[-1]) + r")(\s*=\s*)(.*?)(\s*(?:#.*)?)$", re.M)
    m = name_re.search(text)
    if not m: raise ValueError(f"parameter not found: {param}")
    typ = re.sub(r"(?<=.)c$", "", (m.group(2) or "")[:-1])   # dc: is d: that may change at run time
    old = m.group(5)
    unit = old.split()[-1] if typ in ("d", "dv") and old.split() and re.fullmatch(r"[A-Za-z/%]+\w*", old.split()[-1]) else ""
    out = []
    stem = os.path.splitext(os.path.basename(src))[0]
    for v in values:
        v = str(v).strip()
        if not v: continue
        new = v
        if typ == "s" and not (v.startswith('"') and v.endswith('"')): new = f'"{v}"'
        if typ == "d" and unit and not re.search(r"[A-Za-z]", v): new = f"{v} {unit}"
        if typ == "b" and v.lower() in ("true", "false"): new = f'"{v.capitalize()}"'
        suffix = slug(v.strip('"'))
        body = name_re.sub(lambda k: f"{k.group(1)}{k.group(2) or ''}{k.group(3)}{k.group(4)}{new}{k.group(6)}", text, count=1)
        body = re.sub(r'^(\s*sc?:Sc/[^/]+/OutputFile\s*=\s*")([^"]+)(")', lambda k: f"{k.group(1)}{k.group(2)}_{suffix}{k.group(3)}", body, flags=re.M)
        body = f"# Variation of {os.path.basename(src)}: {param} = {new}\n" + body
        fname = pattern.replace("{name}", stem).replace("{value}", suffix)
        if not re.fullmatch(r"[\w.\-]+", fname): raise ValueError("invalid file name pattern")
        out.append((relp(os.path.join(os.path.dirname(src), fname + ".txt")), body))
    if not out: raise ValueError("no values")
    return out

# ------------------------------------------------------------------ results index
DATA_EXT = (".csv", ".mcc", ".asc", ".dat", ".tsv")
IMG_EXT = (".png", ".jpg", ".jpeg", ".svg")
PARTICLE_RE = re.compile(r'^\s*s:So/[^/]+/BeamParticle\s*=\s*"([^"]+)"', re.M)
ENERGY_RE = re.compile(r"^\s*d:So/[^/]+/BeamEnergy\s*=\s*([\d.eE+\-]+)\s*(\w+)", re.M)
PARTICLE_NAMES = {"proton": ("p", 1), "alpha": ("He-4", 4), "deuteron": ("d", 2), "triton": ("t", 3), "He3": ("He-3", 3),
                  "e-": ("e-", 0), "e+": ("e+", 0), "gamma": ("gamma", 0), "neutron": ("n", 1)}
ELEMENTS = {1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne", 18: "Ar", 54: "Xe"}


def beam_info(text):
    """(particle label, energy per nucleon in MeV/u or total MeV for leptons/photons) from a parameter file."""
    m = PARTICLE_RE.search(text)
    if not m: return None, None
    part = m.group(1)
    g = re.match(r"GenericIon\((\d+),\s*(\d+)", part)
    if g:
        z, a = int(g.group(1)), int(g.group(2)); label = f"{ELEMENTS.get(z, 'Z' + str(z))}-{a}"
    else:
        label, a = PARTICLE_NAMES.get(part, (part, 0))
    e = ENERGY_RE.search(text)
    if not e: return label, None
    val = float(e.group(1)) * {"eV": 1e-6, "keV": 1e-3, "MeV": 1, "GeV": 1e3}.get(e.group(2), 1)
    return label, round(val / a, 3) if a else round(val, 3)


def file_tags(rel):
    base = os.path.splitext(os.path.basename(rel))[0]
    return [t for t in re.split(r"[_\-\s.]+", base) if t and not t.isdigit()]


def metrics_1d(x, y):
    """Peak, R80, BPW80 (same units as x) of a depth curve; None where undefined."""
    if len(y) < 5 or max(y) <= 0: return {}
    i = max(range(len(y)), key=y.__getitem__); m = y[i]
    def cross(start, step):
        k = start
        while 0 < k < len(y) - 1 if step < 0 else k < len(y) - 1:
            k2 = k + step
            if y[k] >= 0.8 * m > y[k2]:
                return x[k] + (x[k2] - x[k]) * (y[k] - 0.8 * m) / (y[k] - y[k2])
            k = k2
            if k <= 0: break
        return None
    r80, p80 = cross(i, 1), cross(i, -1)
    if r80 is None: return {"peak": round(x[i], 3)}
    out = {"peak": round(x[i], 3), "r80": round(r80, 3), "bpw80": round(r80 - p80, 3) if p80 is not None else None}
    k = i
    while k < len(y) - 1 and not (y[k] >= 0.2 * m > y[k + 1]): k += 1
    if k < len(y) - 1:
        out["dfo"] = round(x[k] + (x[k + 1] - x[k]) * (y[k] - 0.2 * m) / (y[k] - y[k + 1]) - r80, 3)
    # fragmentation tail: dose beyond the distal fall-off, at R80 + max(10 mm, 4 x (D80-D20)), relative to the maximum
    xt = r80 + max(10.0, 4 * out.get("dfo", 2.5))
    for k in range(len(x) - 1):
        if x[k] <= xt <= x[k + 1]:
            out["tail"] = round((y[k] + (y[k + 1] - y[k]) * (xt - x[k]) / ((x[k + 1] - x[k]) or 1)) / m, 5); break
    return out


def producer_of(rel):
    """Parameter file that wrote a scorer output (same folder or the folder above), with its beam."""
    base = os.path.splitext(os.path.basename(rel))[0]
    folder = os.path.dirname(rel)
    for d in (folder, os.path.dirname(folder)) if folder else ("",):
        try: dp = ws_path(d)   # rel comes from resolve(); its parent folders are inside the workspace too
        except ValueError: continue
        # parsed facts are cached per file, so plotting ten curves from a folder with 100 cases reads each case once
        for n in sorted(dir_names(dp)):
            if not n.endswith(".txt"): continue
            info = file_info(os.path.join(dp, n), max_age=5.0)
            if info and info["param"] and base in info["outs"]:
                return {"param": f"{d}/{n}" if d else n, "particle": info["part"], "energy": info["energy"],
                        "total": info["total"], "hist": info.get("hist"), "seed": info.get("seed")}
    return None


# ------------------------------------------------------------------ code comparison
PLATEAU_MM = (2.0, 6.0)   # the plateau of the code comparison of task 3358 (workspace/offen/fluka_vergleich)
SEED_TOKEN = re.compile(r"(?:s|seed)\d+", re.I)
CMP_KEYS = ("r80", "bpw80", "dfo", "peak_plateau")
CMP_MAX_FILES = 400


def code_name(code): return code["code"] + (" " + code["version"] if code.get("version") else "")


def case_key(name, code):
    """The case a result belongs to: its file name without the parts that name its code or its seed, so that
    IDD_c_s1.csv of TOPAS 3.9, of OpenTOPAS 4.3 (often in folders t39 and t43) and IDD_c_s2_fluka.csv of FLUKA all
    give IDD_c. Only tokens of the result's own code are dropped: t4 is a filter, t43 the version of OpenTOPAS 4.3.
    The code name glued to its version (topas39, fluka4) counts too; the major alone only after a full name, never
    after a bare t, because t3 and t4 name filters.
    A bare number is never dropped: it may be an energy or a thickness that the other codes keep."""
    groups = re.findall(r"\d+", code.get("version") or "")
    names = {code["code"].lower(), "topas", "opentopas"} if code["code"] != "FLUKA" else {"fluka"}
    own = set(names)
    # 4.3.0 is also written 43, FLUKA 4-5.2 also 45 or 452
    for v in {"".join(groups), "".join(groups[:2])} - {""}:
        own |= {n + v for n in names}
        if len(v) > 1: own |= {"t" + v, "ot" + v, "v" + v, "f" + v}   # a version "4" alone must not take the filter t4
    if groups: own |= {n + groups[0] for n in names}
    toks = [t for t in re.split(r"[_\-\s.]+", os.path.splitext(name)[0]) if t]
    kept = [t for t in toks if t.lower() not in own and not SEED_TOKEN.fullmatch(t)]
    return "_".join(kept or toks)


def _stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return None, None
    m = sum(xs) / len(xs)
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else None)


def _plateau(x, y):
    pl = [v for xv, v in zip(x, y) if PLATEAU_MM[0] <= xv <= PLATEAU_MM[1]] or y[:5]
    return sum(pl) / len(pl) if pl else 0.0


def _interp(xs, ys, x):
    if x < xs[0] or x > xs[-1]: return None
    k = max(1, bisect.bisect_left(xs, x)); k = min(k, len(xs) - 1)
    x0, x1 = xs[k - 1], xs[k]
    return ys[k - 1] + (ys[k] - ys[k - 1]) * ((x - x0) / (x1 - x0) if x1 != x0 else 0.0)


def _cmp_run(rel, stat):
    fp = resolve(rel)
    code = result_code(fp)
    if code is None: return None, "no code in its head"
    d = read_any(fp, stat)
    if d.get("mode") != "1d" or d.get("measured"): return None, "not a depth curve"
    code = with_case(code, producer_of(relp(fp)))
    if code.get("seed") is None:
        s = [t for t in re.split(r"[_\-\s.]+", os.path.splitext(os.path.basename(fp))[0]) if SEED_TOKEN.fullmatch(t)]
        if s: code["seed"] = int(re.sub(r"\D", "", s[-1]))
    f = {"cm": 10, "m": 1000}.get(d["dims"][d["axis"]]["unit"], 1)
    x, y = [v * f for v in d["x"]], d["y"]
    m = metrics_1d(x, y)
    if "r80" not in m: return None, "no R80"
    pl = _plateau(x, y)
    return {"path": relp(fp), "code": code, "name": code_name(code), "case": case_key(os.path.basename(fp), code),
            "x": x, "y": y, "plateau": pl, "r80": m.get("r80"), "bpw80": m.get("bpw80"), "dfo": m.get("dfo"),
            "peak_plateau": max(y) / pl if pl > 0 else None}, None


def code_compare(paths, ref=None, base_tag="rifi0", stat=0):
    """Results of the same case from different codes side by side: per case and code the seed mean and spread of R80,
    BPW80, D80-D20 and peak/plateau, their difference to the reference code, the filter shift R80(base) - R80(case)
    and broadening BPW80(case) - BPW80(base) against the case with base_tag in its name, and the difference curve to
    the reference code. Curves are scaled to their plateau, the difference is in % of the reference's maximum."""
    runs, skipped = [], []
    for rel in list(dict.fromkeys(paths))[:CMP_MAX_FILES]:
        try: r, why = _cmp_run(rel, stat)
        except (OSError, ValueError, IndexError, KeyError) as e: r, why = None, str(e)
        if r: runs.append(r)
        else: skipped.append({"path": rel, "why": why})
    groups = {}
    for r in runs: groups.setdefault(r["case"], {}).setdefault(r["name"], []).append(r)
    in_cases = {}
    for codes in groups.values():
        for n in codes: in_cases[n] = in_cases.get(n, 0) + 1
    names = sorted(in_cases, key=natkey)
    if ref not in in_cases:
        # the code found in most cases; on a tie OpenTOPAS, the code of the thesis
        ref = max(names, key=lambda n: (in_cases[n], n.startswith("OpenTOPAS")), default=None)
    rows = {}
    for case, codes in groups.items():
        for n, rs in codes.items():
            row = {"code": n, "files": [r["path"] for r in rs], "seeds": sorted(r["code"]["seed"] for r in rs if r["code"].get("seed") is not None),
                   "runs": len(rs), "histories": sorted({r["code"]["histories"] for r in rs if r["code"].get("histories")})}
            for k in CMP_KEYS: row[k], row[k + "_sd"] = _stat([r[k] for r in rs])
            # the seed mean of the curves, on the grid of the first run
            x0 = rs[0]["x"]
            # a point outside a seed's depth range is left out of the mean, not counted as dose 0
            ys = [[(lambda v: v / r["plateau"] if v is not None and r["plateau"] > 0 else None)(_interp(r["x"], r["y"], xv))
                   for xv in x0] for r in rs]
            mean = [[v for v in c if v is not None] for c in zip(*ys)]
            row["_curve"] = ([xv for xv, c in zip(x0, mean) if c], [sum(c) / len(c) for c in mean if c])
            rows[(case, n)] = row
    def base_of(case):
        toks = case.split("_")
        if base_tag in toks: return None
        best = None
        for b in groups:
            bt = b.split("_")
            if base_tag not in bt: continue
            rest, it = [t for t in bt if t != base_tag], iter(toks)
            if all(t in it for t in rest) and (best is None or len(rest) > len(best[1])): best = (b, rest)
        return best[0] if best else None
    cases = []
    for case in sorted(groups, key=natkey):
        base = base_of(case) if base_tag else None
        ref_row = rows.get((case, ref))
        out, diff = [], []
        for n in sorted(groups[case], key=lambda n: (n != ref, natkey(n))):
            row = dict(rows[(case, n)]); row.pop("_curve")
            if ref_row and n != ref:
                for k in CMP_KEYS:
                    a, b = row[k], ref_row[k]
                    row["d_" + k] = a - b if a is not None and b is not None else None
                    row["d_" + k + "_sd"] = math.hypot(row[k + "_sd"] or 0, ref_row[k + "_sd"] or 0) if row["d_" + k] is not None else None
                rx, ry = ref_row["_curve"]; cx, cy = rows[(case, n)]["_curve"]; top = max(ry) or 1.0
                pts = [(xv, _interp(cx, cy, xv)) for xv in rx]
                diff.append({"code": n, "x": [round(xv, 4) for xv, v in pts if v is not None],
                             "y": [round(100 * (v - yv) / top, 4) for (xv, v), yv in zip(pts, ry) if v is not None]})
            b = rows.get((base, n)) if base else None
            if b:
                row["shift"] = b["r80"] - row["r80"]; row["broadening"] = row["bpw80"] - b["bpw80"] if row["bpw80"] is not None and b["bpw80"] is not None else None
                row["shift_sd"] = math.hypot(b["r80_sd"] or 0, row["r80_sd"] or 0)
                row["broadening_sd"] = math.hypot(b["bpw80_sd"] or 0, row["bpw80_sd"] or 0) if row["broadening"] is not None else None
            out.append(row)
        cases.append({"case": case, "base": base, "rows": out, "diff": diff})
    return {"codes": names, "ref": ref, "base_tag": base_tag, "cases": cases, "skipped": skipped}


INDEX_READ_MAX = 64_000_000   # larger data files are listed without metrics instead of being parsed


def index_entry(fp, size):
    """Kind, mode, quantity, code and depth-curve metrics of one data file for the Overview tab."""
    extra = {}
    code = result_code(fp)
    if code: extra["code"] = code
    try:
        dims, quantity, _ = read_topas_header(fp)
        if len(dims) == 3 and sum(d["n"] > 1 for d in dims) >= 2:
            # maps get no metrics, so the data rows (millions for a 3D dose grid) are not needed for the index
            return {"kind": "data", "mode": "2d", "quantity": quantity}
        if size > INDEX_READ_MAX:
            return {"kind": "data" if len(dims) == 3 else "other"}
        d = read_any(fp)
        extra["kind"] = "measured" if d.get("measured") else "data"
        extra["mode"] = d["mode"]
        extra["quantity"] = d.get("quantity", "")
        if d["mode"] == "1d":
            f = {"cm": 10, "m": 1000}.get(d["dims"][d["axis"]]["unit"], 1)
            extra.update(metrics_1d([v * f for v in d["x"]], d["y"]))
    except (ValueError, OSError, IndexError, KeyError):
        extra["kind"] = "other"
    return extra


_INDEX = {}                     # scope -> {"t", "root", "gen", "items"}
_INDEX_LOCK = threading.Lock()


def build_index(scope=""):
    """All result files in the workspace with beam info (from the parameter file that wrote them) and depth-curve metrics.
    Metrics are cached in .workbench/index.json by path, size and modification time; the item list is kept in memory
    for WALK_TTL seconds or until something is written."""
    return _index_refresh(scope)


def index_for_request(scope=""):
    """(items, stale) for the Overview tab: an expired index is answered at once and rebuilt in the background."""
    c = _INDEX.get(scope)
    if c is not None and c["root"] == root_real() and c["gen"] == _GEN[0]:
        if time.time() - c["t"] < WALK_TTL: return c["items"], False
        _background(("index", scope), lambda: _index_refresh(scope))
        return c["items"], True
    return _index_refresh(scope), False


def _index_refresh(scope):
    with _INDEX_LOCK:
        root = root_real()
        c = _INDEX.get(scope)
        if _fresh(c, root): return c["items"]   # built by another request while this one waited
        gen = _GEN[0]
        items = _index_items(scope)
        if gen == _GEN[0]: _INDEX[scope] = {"t": time.time(), "root": root, "gen": gen, "items": items}
        return items


def _index_items(scope):
    w = _walk(scope, sync=True)
    producers = {}   # (folder of the parameter file, scorer output name) -> (parameter file, particle, energy)
    for fp, st in w["txt"]:
        info = file_info(fp, st)
        if info and info["param"]:
            rel = relp(fp)
            for o in info["outs"]:
                producers[(os.path.dirname(rel), o)] = (rel, info["part"], info["energy"], info)
    pc = _pcache(); dcache = pc["data"]
    items, seen = [], set()
    for fp in w["data"]:
        try: st = os.stat(fp)
        except OSError: continue
        rel = relp(fp); fn = os.path.basename(fp); low = fn.lower(); folder = os.path.dirname(rel)
        item = {"path": rel, "name": fn, "folder": folder, "mtime": st.st_mtime, "size": st.st_size,
                "kind": "image" if low.endswith(IMG_EXT) else "data", "tags": file_tags(rel)}
        base = os.path.splitext(fn)[0]
        prod = producers.get((folder, base)) or producers.get((os.path.dirname(folder), base))
        if prod:
            item.update(param=prod[0], particle=prod[1], energy=prod[2])
        if item["kind"] == "data":
            seen.add(rel)
            c = dcache.get(rel)
            if c is not None and c[0] == st.st_mtime_ns and c[1] == st.st_size:
                extra = c[2]
            else:
                extra = index_entry(fp, st.st_size)
                dcache[rel] = [st.st_mtime_ns, st.st_size, extra]; pc["dirty"] = True
            item.update(extra)
            if prod and item.get("code"): item["code"] = with_case(item["code"], prod[3])
        items.append(item)
    if not scope:   # a full walk knows every data file, so entries of deleted files can go
        for rel in [r for r in dcache if r not in seen]:
            del dcache[rel]; pc["dirty"] = True
    _pcache_save()
    items.sort(key=lambda i: natkey(i["path"]))
    return items


def case_outputs(rel):
    """Plottable scorer outputs of a parameter file, in its folder and in result sub folders."""
    fp = resolve(rel)
    info = file_info(fp)
    if not info or not info["outs"]: return []
    d = os.path.dirname(fp)
    here, subs = _case_folder(d, {})
    out = []
    for sub, names in [("", here)] + subs:
        for o in info["outs"]:
            for n in sorted(names, key=natkey):
                if n.startswith(o + ".") and n.lower().endswith(DATA_EXT):
                    out.append(relp(os.path.join(d, sub, n) if sub else os.path.join(d, n)))
    return out


# ------------------------------------------------------------------ beam profile view
def beam_api(what, q):
    """GET /api/beam/<what>: scan (a folder), monitor, spectrum, envelope (a folder and a case), dose (a 3D grid)."""
    mode = "cut" if q.get("mode") == "cut" else "int"
    p = resolve(q.get("p", ""))
    if what == "scan":
        if not os.path.isdir(p): raise ValueError("not a folder")
        return beamprofile.scan(p, relp(p))
    if what == "monitor": return beamprofile.monitor(p, mode)
    if what == "spectrum": return beamprofile._clean(beamprofile.read_spectrum(p))
    if what == "envelope": return beamprofile.envelope(p, relp(p), q.get("case", ""), q.get("kind", "p"), mode)
    if what == "dose": return beamprofile.dose_depth(p, int(q.get("k", 0) or 0), mode)
    raise ValueError("unknown beam request")

# ------------------------------------------------------------------ matRad machines view
def machines_dir():
    return STATE["cfg"].get("machines_dir") or machines.default_dir()


def machine_file(s):
    """A machine file the browser named: any .mat file, also outside the workspace (matRad keeps them in the user folder).
    Read only; nothing of it is copied or logged."""
    p = os.path.realpath(machines.local_path(s))
    if not p.lower().endswith(".mat") or not os.path.isfile(p): raise ValueError("not a .mat file")
    return p


def machines_api(what, q):
    """GET /api/machines/<what>: list (a folder), view, tree (meta and one data element), compare (two files)."""
    if what == "list":
        d = os.path.realpath(machines.local_path(q.get("dir") or machines_dir()))
        return {"dir": d, "default": machines.default_dir(), "files": machines.list_dir(d)}
    try:
        if what == "view": return machines.view(machine_file(q.get("p", "")))
        if what == "tree": return machines.tree(machine_file(q.get("p", "")), int(q.get("i", 0) or 0))
        if what == "compare":
            es = [float(x) for x in q.get("e", "").split(",") if x.strip()]
            return machines.compare(machine_file(q.get("a", "")), machine_file(q.get("b", "")), es,
                                    "abs" if q.get("norm") == "abs" else "max", q.get("offset", "1") != "0")
    except (OSError, ValueError, RuntimeError):
        raise
    except Exception as e:  # scipy and h5py raise many kinds on a file that is not a machine; the view shows the message
        raise ValueError(f"{type(e).__name__}: {e}")
    raise ValueError("unknown machines request")

# ------------------------------------------------------------------ generator plugins
def load_generators():
    gens = {}
    for d in (os.path.join(TOOL_DIR, "generators"), os.path.join(wb_dir(), "generators")):
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".py") or f.startswith("_"): continue
            try:
                spec = importlib.util.spec_from_file_location("wbgen_" + f[:-3], os.path.join(d, f))
                mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
                gens[f[:-3]] = mod
            except Exception as e:
                print(f"generator {f} not loaded: {e}", file=sys.stderr)
    return gens


def gen_schema():
    return [{"id": k, "name": getattr(m, "NAME", {"en": k}), "description": getattr(m, "DESCRIPTION", {}),
             "fields": getattr(m, "FIELDS", []), "fluka": hasattr(m, "generate_fluka")} for k, m in load_generators().items()]

# ------------------------------------------------------------------ RiFi designer
RIFI_DELTAS = [round(2.0 + 0.25 * i, 2) for i in range(21)]      # mm water, layer spacings of the ripple curves


def rifi_api(what, b):
    """The RiFi designer: templates, printed filters and library, live evaluation of a definition (with the scale check
    of a printed one), saving, SVG masks.

    The definitions, their kernel and the TOPAS block come from the ripple_filter generator and its _rifi.py, so the
    designer shows exactly what a generated case will contain."""
    rf = load_generators().get("ripple_filter")
    if rf is None: raise ValueError("ripple_filter generator not found")
    R = rf.R
    if what == "list":
        return {"templates": [rf.template(v, 1.5) for v in rf.TEMPLATES], "library": list(R.library(wb_dir()).values()),
                "printed": [rf.template(v, 1.5) for v in rf.PRINTED], "materials": R.MATERIALS,
                "plates": list(R.PLATES), "schema": R.SCHEMA}
    if what == "eval":
        d = R.validate(b.get("def"))
        k = R.kernel(d)
        # display bins (mm water): 0.05, or a whole multiple of the kernel's own step for a tall stack, so no bars alias
        kstep = round(k["step"] * max(1, math.ceil(0.05 / k["step"] - 1e-9)), 6)
        kt, kw = R.rebin(k["t"], k["w"], kstep)
        ref = R.reference()
        rip = R.ripple_table(k["t"], k["w"], RIFI_DELTAS)
        mat, scale = R.material_info(d), None
        if mat:                                                  # a printed filter: the scale check from its mass
            try: scale = R.scale_check(d, k["mean"], b.get("mass") or None, b.get("aperture") or None)
            except ValueError as x: scale = {"error": str(x)}
        return {"def": d, "mean": round(k["mean"], 4), "sigma": round(k["sigma"], 4), "material": mat, "scale": scale,
                "design": round(R.design_spacing(k["t"], k["w"]), 3),
                "kernel": [[round(t, 3), round(w, 6)] for t, w in zip(kt, kw)], "kernel_step": round(kstep, 3),
                "deltas": RIFI_DELTAS, "ripple": rip, "lateral": R.lateral(k["mean"]), "lateral_spread": ref["lateral_spread"],
                "hints": R.hints(d), "ridges": [{x: r[x] for x in ("name", "x", "z", "width", "pitch", "tz", "rotz", "shift", "n")} for r in R.ridges(d)],
                "topas": rf.definition_block(d)}
    if what == "save":
        d = R.save(b.get("def"), wb_dir())
        return {"ok": True, "name": d["name"], "variant": rf.LIB + d["name"]}
    if what == "delete":
        R.remove(str(b.get("name", "")), wb_dir()); return {"ok": True}
    if what == "svg":
        d = R.validate(b.get("def"))
        return {"files": [{"name": f"{d['name']}_lage{i + 1}.svg", "svg": R.svg_mask(d, i)} for i in range(len(d["layers"]))]}
    raise ValueError("unknown rifi request")


# ------------------------------------------------------------------ file manager
def fm_ls(rel):
    p = resolve(rel)
    items = []
    for f in os.listdir(p):
        if f == ".workbench": continue
        fp = os.path.join(p, f)
        try: st = os.stat(fp)
        except OSError: continue
        items.append({"name": f, "dir": os.path.isdir(fp), "size": st.st_size, "mtime": st.st_mtime})
    items.sort(key=lambda i: (not i["dir"], natkey(i["name"])))
    return {"path": relp(p), "items": items}


def fm_target(src, dst):
    s = resolve(src)
    d = resolve(dst if "/" in dst else os.path.join(os.path.dirname(relp(s)), dst))
    if os.path.isdir(d): d = os.path.join(d, os.path.basename(s))
    if os.path.exists(d): raise ValueError("target exists")
    return s, d


WALK_TTL = 15.0      # seconds; writes through the UI and finished jobs invalidate earlier
WALK_LIMIT = 20000   # files per kind; protects against a workspace pointed at a home folder
TXT_HEAD = 65536     # characters read to tell a parameter file from other text
TXT_MAX = 8_000_000  # parameter files with long value lists stay far below this
NAME_RE = re.compile(r"^\s*(" + PARAM_TYPES + r"c?:[A-Za-z0-9_/\.\-]+)\s*=", re.M)

_WALKS = {}          # scope -> {"t", "root", "gen", "txt": [(path, stat)], "data": [path], "memo": {}, "params": dict or None}
_DIRS = {}           # folder -> (mtime_ns, names, sub folder names)
_FOLDERS = {}        # (root, depth, limit, exclude) -> (time, generation, folders)
_TXT_CHECKED = {}    # path -> time of the last stat, for callers that accept a slightly older answer
_GEN = [0]           # bumped by invalidate_cache(); a walk that started before a write is not stored
_WALK_LOCK = threading.Lock()
_BG = set()          # keys of background refreshes in progress
_PC = {"root": None, "txt": {}, "data": {}, "dirty": False}   # parsed .txt facts and data metrics, kept in index.json
_PC_LOCK = threading.Lock()


DEFAULT_EXCLUDE = ["__pycache__", "node_modules", "venv", ".venv", "build", "dist", "*.egg-info", "_to_delete"]


def scan_allowed(rel_dir, name):
    """Whether a sub folder is searched for parameter files and results (Settings: include / exclude)."""
    if name.startswith(".") or name == TRASH: return False
    rel = f"{rel_dir}/{name}" if rel_dir else name
    pats = STATE["cfg"].get("exclude", DEFAULT_EXCLUDE)
    if any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel, p) for p in pats): return False
    inc = [i.strip("/") for i in STATE["cfg"].get("include", []) if i.strip("/")]
    if inc and not any(rel == i or rel.startswith(i + "/") or i.startswith(rel + "/") for i in inc): return False
    return True


def list_folders(depth=3, limit=300):
    """Workspace sub folders up to `depth` levels for the folder pickers (Runs, Overview), honoring the exclude list.
    Cached like the walks: every page load asks for it, and deep trees take hundreds of directory reads."""
    pats = STATE["cfg"].get("exclude", DEFAULT_EXCLUDE)
    key = (root_real(), depth, limit, tuple(pats))
    c = _FOLDERS.get(key)
    if c is not None and c[1] == _GEN[0] and time.time() - c[0] < WALK_TTL: return c[2]
    gen, out = _GEN[0], []
    def walk(d, rel, level):
        try:
            with os.scandir(d) as it: entries = sorted(it, key=lambda e: e.name.lower())
        except OSError: return
        for e in entries:
            if len(out) >= limit: return
            if not e.is_dir(follow_symlinks=False) or e.name.startswith(".") or e.name == TRASH: continue
            # a FLUKA case's sub-run folders hold no results of their own, and 16 of them per case would push real
            # folders past the limit, out of the pickers and out of a saved list of searched folders
            if e.name.endswith(FLUKA_RUNS_SUFFIX): continue
            r = f"{rel}/{e.name}" if rel else e.name
            if any(fnmatch.fnmatch(e.name, p) or fnmatch.fnmatch(r, p) for p in pats): continue
            out.append(r)
            if level < depth: walk(e.path, r, level + 1)
    walk(root_real(), "", 1)
    _FOLDERS[key] = (time.time(), gen, out)
    return out


def scan_root_files_allowed():
    """Files directly in the workspace root are skipped when only certain folders are included."""
    return not [i for i in STATE["cfg"].get("include", []) if i.strip("/")]


def invalidate_cache(soft=False):
    """Drop the cached walks, indexes and folder lists. soft: only mark them expired, so the next request is answered
    at once from the old state while a background walk picks up the change (used when a job finishes: rewalking a big
    workspace synchronously after every run is what made the page wait). Writes through the UI use the hard form, so a
    new file shows up in the very next answer."""
    if soft:
        for c in list(_WALKS.values()) + list(_INDEX.values()): c["t"] = 0.0
        _FOLDERS.clear()
        return
    _GEN[0] += 1
    _WALKS.clear(); _INDEX.clear(); _FOLDERS.clear(); _TXT_CHECKED.clear()


def scope_dir(scope):
    """Workspace sub folder a tab searches ('' = whole workspace)."""
    scope = (scope or "").strip("/")
    if scope and not os.path.isdir(resolve(scope)): raise ValueError(f"folder not found: {scope}")
    return scope


# ------------------------------------------------------------------ persistent cache (.workbench/index.json)
# 6: file_info holds the run plan (runs, threads, kind, silent), and hist counts every run
PC_FORMAT = 6


def _pcache():
    """Parsed .txt facts (by absolute path) and data metrics (by relative path), loaded once per workspace.
    After a restart the Runs and Overview tabs then only stat files instead of reading them again."""
    root = root_real()
    if _PC["root"] != root:
        txt, data = {}, {}
        try:
            with open(os.path.join(wb_dir(), "index.json")) as fh: raw = json.load(fh)
            if isinstance(raw, dict) and raw.get("v") == PC_FORMAT:   # older formats are rebuilt once
                data = dict(raw.get("data") or {})
                txt = {os.path.join(root, *rel.split("/")): v for rel, v in (raw.get("txt") or {}).items()}
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        _PC.update(root=root, txt=txt, data=data, dirty=False)
    return _PC


def _pcache_save():
    pc = _pcache()
    if not pc["dirty"]: return
    with _PC_LOCK:
        if not pc["dirty"]: return
        pc["dirty"] = False
        pre = pc["root"] + os.sep
        out = {"v": PC_FORMAT, "txt": {k[len(pre):].replace(os.sep, "/"): v for k, v in list(pc["txt"].items()) if k.startswith(pre)},
               "data": dict(pc["data"])}
        try:
            os.makedirs(wb_dir(), exist_ok=True)
            tmp = os.path.join(wb_dir(), "index.json.tmp")
            with open(tmp, "w") as fh: json.dump(out, fh, separators=(",", ":"))
            os.replace(tmp, os.path.join(wb_dir(), "index.json"))   # a crash mid-write must not leave broken JSON
        except OSError:
            pass


def _num(s):
    try: return float(s)
    except (TypeError, ValueError): return None


def file_info(fp, st=None, max_age=0.0):
    """Parsed facts about a .txt file, re-read only when it changed. Of other text files only the start is read, so a
    large export lying in the workspace costs one small read. With max_age, a file stat'ed less than max_age seconds
    ago is not stat'ed again."""
    pc = _pcache(); cache = pc["txt"]
    c = cache.get(fp)
    now = time.time()
    if c is not None and st is None and max_age and now - _TXT_CHECKED.get(fp, 0) < max_age: return c[2]
    try: st = st or os.stat(fp)
    except OSError: return None
    if c is not None and c[0] == st.st_mtime_ns and c[1] == st.st_size:
        _TXT_CHECKED[fp] = now
        return c[2]
    try:
        with open(fp, errors="replace") as fh:
            text = fh.read(TXT_HEAD)
            head = text[:6000]
            is_param = bool(PARAM_HINT_RE.search(head)) or "includeFile" in head
            if is_param and len(text) == TXT_HEAD: text += fh.read(TXT_MAX)
    except OSError:
        return None
    if fp.lower().endswith(".inp"):   # a FLUKA input: in the Runs list, its result is the CSV that fluka_convert writes
        try: rec = fluka_module().read_case(text)
        except (ValueError, KeyError, IndexError, TypeError): rec = None   # an input from elsewhere: no known result
        info = {"param": False, "fluka": True, "outs": [rec["score"]["name"] + "_fluka"] if rec else [], "names": [],
                "part": None, "energy": None, "total": None, "hist": rec["beam"]["histories"] if rec else None, "etot": None}
        cache[fp] = [st.st_mtime_ns, st.st_size, info]; _TXT_CHECKED[fp] = now; pc["dirty"] = True
        return info
    try: part, energy = beam_info(text) if is_param else (None, None)
    except ValueError: part, energy = None, None
    e = ENERGY_TOTAL_RE.search(text)
    etot = _num(e.group(1)) if e else None
    info = {"param": is_param, "outs": scorer_outputs(text) if is_param else [],
            "names": sorted(set(NAME_RE.findall(text))) if is_param else [],
            "part": part, "energy": energy, "total": f"{e.group(1)} {e.group(2)}" if (e and is_param) else None,
            "seed": _seed(text), "etot": etot * UNIT_MEV.get(e.group(2), 1) if etot is not None else None}
    plan = run_plan(text, os.path.dirname(fp)) if is_param else {}
    info.update(hist=plan.get("hist"), runs=plan.get("runs"), threads=plan.get("threads"), kind=plan.get("kind"), silent=bool(plan.get("silent")))
    cache[fp] = [st.st_mtime_ns, st.st_size, info]; _TXT_CHECKED[fp] = now; pc["dirty"] = True
    return info


def dir_listing(folder):
    """(names, sub folder names) of a folder, cached by the folder's modification time."""
    try: m = os.stat(folder).st_mtime_ns
    except OSError: return [], []
    c = _DIRS.get(folder)
    if c is not None and c[0] == m: return c[1], c[2]
    names, subs = [], []
    try:
        with os.scandir(folder) as it:
            for e in it:
                names.append(e.name)
                try:
                    if e.is_dir(): subs.append(e.name)   # d_type, no extra syscall except for links
                except OSError:
                    pass
    except OSError:
        pass
    _DIRS[folder] = (m, names, subs)
    return names, subs


def dir_names(folder):
    return dir_listing(folder)[0]


# ------------------------------------------------------------------ cached walks
def _fresh(c, root):
    return c is not None and c["root"] == root and c["gen"] == _GEN[0] and time.time() - c["t"] < WALK_TTL


def _background(key, fn):
    """Runs fn in a daemon thread unless the same refresh is already running."""
    if key in _BG: return
    _BG.add(key)
    def run():
        try: fn()
        except Exception as e:  # a failed refresh must not kill the server; the next request tries again
            print(f"background refresh {key} failed: {e}", file=sys.stderr)
        finally: _BG.discard(key)
    threading.Thread(target=run, daemon=True).start()


def _scope_reachable(scope):
    """True if a full walk descends into scope, so a scoped walk can be cut out of it with the same result."""
    rel = ""
    for name in scope.split("/"):
        if not scan_allowed(rel, name): return False
        rel = f"{rel}/{name}" if rel else name
    return True


def _scan(scope):
    """One pass over a folder scope: .txt files with their stat, data and image files by path (stat'ed later, only
    when the Overview needs them). Big binaries such as .mat or DICOM are never opened."""
    root = root_real()
    txt, data = [], []
    def scan(d, rel):
        try:
            with os.scandir(d) as it: entries = sorted(it, key=lambda e: natkey(e.name))
        except OSError: return
        files_ok = bool(rel) or scan_root_files_allowed()
        for e in entries:
            if len(txt) > WALK_LIMIT or len(data) > WALK_LIMIT: return
            try: is_dir = e.is_dir(follow_symlinks=False)
            except OSError: continue
            if is_dir:
                if scan_allowed(rel, e.name): scan(e.path, f"{rel}/{e.name}" if rel else e.name)
                continue
            if not files_ok: continue
            is_txt = e.name.endswith(".txt") or e.name.lower().endswith(".inp")   # .inp: FLUKA inputs for the queue
            if not is_txt and not e.name.lower().endswith(DATA_EXT + IMG_EXT): continue
            if e.is_symlink() and not inside_ws(e.path): continue   # never read through a link that leaves the workspace
            if is_txt:
                try: txt.append((e.path, e.stat()))
                except OSError: pass
            else:
                data.append(e.path)
    scan(os.path.join(root, *scope.split("/")) if scope else root, scope)
    return txt, data


def _build_walk(scope):
    """Called with _WALK_LOCK held."""
    root, gen = root_real(), _GEN[0]
    full = _WALKS.get("")
    if scope and _fresh(full, root) and _scope_reachable(scope):
        pre = os.path.join(root, *scope.split("/")) + os.sep
        w = {"t": full["t"], "root": root, "gen": gen, "txt": [x for x in full["txt"] if x[0].startswith(pre)],
             "data": [p for p in full["data"] if p.startswith(pre)], "memo": full["memo"], "params": None}
    else:
        txt, data = _scan(scope)
        w = {"t": time.time(), "root": root, "gen": gen, "txt": txt, "data": data, "memo": {}, "params": None}
    if gen == _GEN[0]: _WALKS[scope] = w
    return w


def _walk(scope="", sync=False):
    """Cached walk of a folder scope. Younger than WALK_TTL: returned as is. Older: returned at once while a background
    thread walks again (the page asks once more when the answer says it was stale), unless sync is set.
    Writes through the UI and finished jobs drop the cache, so their effect is visible right away."""
    root = root_real()
    w = _WALKS.get(scope)
    if w is not None and w["root"] == root and w["gen"] == _GEN[0]:
        if time.time() - w["t"] < WALK_TTL: return w
        if not sync:
            _background(("walk", scope), lambda: _refresh_walk(scope))
            return w
    with _WALK_LOCK:
        w = _WALKS.get(scope)
        if _fresh(w, root): return w   # built by another request while this one waited
        return _build_walk(scope)


def _refresh_walk(scope):
    with _WALK_LOCK:
        if not _fresh(_WALKS.get(scope), root_real()): _build_walk(scope)
    list_params(scope)   # parse new files and look for results now, so the next request is answered from memory


def _walk_txt(scope=""):
    return _walk(scope)["txt"]


def list_param_files(scope=""):
    out = []
    for fp, st in _walk_txt(scope):
        info = file_info(fp, st)
        if info and info["param"]: out.append(relp(fp))
        if len(out) > 5000: break
    return out


def _case_folder(d, memo):
    """Names in a case folder and in its sub folders that may hold results. Computed once per folder and walk, not
    once per case: plan folders hold a hundred cases next to each other."""
    r = memo.get(d)
    if r is None:
        names, subs = dir_listing(d)
        cands = sorted(x for x in subs if not x.startswith((".", TRASH)) and "." not in x)
        r = memo[d] = (names, [(x, dir_names(os.path.join(d, x))) for x in cands])
    return r


def existing_results(rel, outs, memo=None):
    """Subfolders (relative to the parameter file, "" = same folder) that hold all scorer outputs of the file."""
    if not outs: return []
    here, subs = _case_folder(os.path.dirname(ws_path(rel)), {} if memo is None else memo)
    found = [""] if all(has_output(here, o) for o in outs) else []
    return found + [sub for sub, names in subs if all(has_output(names, o) for o in outs)]


def workspace_names(limit=4000):
    """Parameter names (with type prefix) used anywhere in the workspace, for autocompletion."""
    names = set()
    for fp, st in _walk_txt():
        info = file_info(fp, st)
        if info: names.update(info["names"])
        if len(names) > limit: break
    return sorted(names)


def list_params(scope=""):
    w = _walk(scope)
    stale = time.time() - w["t"] >= WALK_TTL
    p = w["params"]
    if p is None:   # once per walk; afterwards only the job states below are recomputed
        files, results = [], {}
        for fp, st in w["txt"]:
            info = file_info(fp, st)
            if not info or not (info["param"] or info.get("fluka")): continue
            rel = relp(fp)
            files.append(rel)
            r = existing_results(rel, info["outs"], w["memo"])
            if r: results[rel] = r
            if len(files) > 5000: break
        p = w["params"] = {"files": files, "results": results}
        if not scope:   # a full walk knows every .txt file, so facts about deleted files can go
            pc = _pcache(); seen = {fp for fp, _ in w["txt"]}
            for k in [k for k in pc["txt"] if k not in seen]:
                del pc["txt"][k]; pc["dirty"] = True
        _pcache_save()
    last = {}
    for j in STATE["jobs"]:
        last[(j["file"], j["binary"])] = {"status": j["status"], "end": j.get("end", "")}
        if j.get("source"): last[(j["source"], j["binary"])] = last[(j["file"], j["binary"])]   # the TOPAS file it came from
    return {"files": p["files"], "results": p["results"], "last": {f"{k[0]}|{k[1]}": v for k, v in last.items()}, "stale": stale}


def prewarm():
    """Fills the caches right after start, so the first page load does not wait for a full walk."""
    try:
        list_folders(); list_params("")
        if _pcache()["data"]: build_index("")   # only with an earlier index: revalidating it means stat calls, no parsing
    except Exception as e:  # the page builds the caches on demand anyway
        print(f"prewarm failed: {e}", file=sys.stderr)


# ------------------------------------------------------------------ LETd on MRI (letd.py)
LETD_KEEP = ("status", "start", "end", "seconds", "rc", "error", "out", "out_local", "build", "synthseg", "page_local", "html", "t0")


def letd_save(form=None, last=None):
    """The form and the record of the last run in config.json, so the next visit starts from them (also in another
    browser). Only the paths the user typed and the run's state, nothing read from the data."""
    c = STATE["cfg"].setdefault("letd", {})
    if form is not None: c["form"] = {k: str(form.get(k, "") or "")[:1000] for k in letd.FIELDS}
    if last is not None: c["last"] = {k: last[k] for k in LETD_KEEP if k in last}
    save_cfg()


def letd_info():
    c = STATE["cfg"].get("letd", {})
    letd.restore(c.get("last"))
    form = dict(c.get("form") or {"rx": "", "fx": "30", "build": "1", "synthseg": "1"})
    for k, v in letd.default_out(STATE["root"]).items():
        if not form.get(k): form[k] = v
    return {"form": form, "job": letd.status(), "script": os.path.isfile(letd.SCRIPT)}


def letd_post(what, b):
    form = dict(b.get("form") or {})
    form.pop("oeffentlich", None)   # only a case marked public may write into offen, never the form
    viewer = STATE["cfg"].get("viewer_dir")
    if what == "derive": return 200, letd.derive(b.get("mrt", ""))
    if what == "check":
        bad, notes = letd.check(form, STATE["root"], viewer)
        return 200, {"problems": bad, "notes": notes}
    if what == "start":
        bad, notes = letd.check(form, STATE["root"], viewer)
        letd_save(form=form)
        if bad: return 200, {"problems": bad, "notes": notes}
        try: job = letd.start(form, on_end=lambda st: letd_save(last=st), viewer=viewer)
        except RuntimeError: return 409, {"error": "running"}
        letd_save(last=letd.JOB["state"])
        return 200, {"job": job, "notes": notes}
    if what == "stop": return 200, {"stopped": letd.stop()}
    if what == "open": return 200, {"ok": letd.open_html()}
    return 404, {"error": "not found"}


# ------------------------------------------------------------------ PET on MRI (pet_run.py), in the same tab
PET_KEEP = ("status", "start", "end", "seconds", "rc", "error", "out", "out_local", "build", "page_local", "cache_local",
            "view_local", "html", "t0")


def pet_save(form=None, last=None):
    """As letd_save: the paths typed and the run's state, nothing read from the images."""
    c = STATE["cfg"].setdefault("pet", {})
    if form is not None: c["form"] = {k: str(form.get(k, "") or "")[:1000] for k in pet_run.FIELDS}
    if last is not None: c["last"] = {k: last[k] for k in PET_KEEP if k in last}
    save_cfg()


def pet_info():
    c = STATE["cfg"].get("pet", {})
    pet_run.restore(c.get("last"))
    form = dict(c.get("form") or {"ref": "brain", "build": "1"})
    # the viewer's folders are the same as for LETd: taken from that form until the PET form has its own
    lf = STATE["cfg"].get("letd", {}).get("form") or {}
    for k in ("mrt", "cache", "view"):
        if not form.get(k) and lf.get(k): form[k] = lf[k]
    for k, v in pet_run.default_out(STATE["root"]).items():
        if not form.get(k): form[k] = v
    return {"form": form, "job": pet_run.status(), "script": os.path.isfile(pet_run.SCRIPT)}


def pet_post(what, b):
    form = dict(b.get("form") or {})
    form.pop("oeffentlich", None)   # only a case marked public may write into offen, never the form
    viewer = STATE["cfg"].get("viewer_dir")
    if what == "derive": return 200, letd.derive(b.get("mrt", ""))
    if what == "check":
        bad, notes = pet_run.check(form, STATE["root"], viewer)
        return 200, {"problems": bad, "notes": notes}
    if what == "start":
        bad, notes = pet_run.check(form, STATE["root"], viewer)
        pet_save(form=form)
        if bad: return 200, {"problems": bad, "notes": notes}
        try: job = pet_run.start(form, on_end=lambda st: pet_save(last=st), viewer=viewer)
        except RuntimeError: return 409, {"error": "running"}
        pet_save(last=pet_run.JOB["state"])
        return 200, {"job": job, "notes": notes}
    if what == "stop": return 200, {"stopped": pet_run.stop()}
    if what == "open": return 200, {"ok": pet_run.open_html()}
    return 404, {"error": "not found"}


# ------------------------------------------------------------------ cases (fall.json): set up once, then choose and start
def fall_cfg():
    return STATE["cfg"].setdefault("faelle", {"liste": [], "zuletzt": "", "cache_wurzeln": []})


def fall_base():
    """The folder that holds the private zones: the workspace root itself or its workspace/ folder."""
    root = STATE["root"]
    return root if os.path.isdir(os.path.join(root, "lokal")) else os.path.join(root, "workspace")


def fall_info():
    c, out = fall_cfg(), []
    for f in c["liste"]:
        e = {"ordner": f, "anzeige": letd.to_windows(f)}
        try: e.update(fall.summary(fall.load(f)))
        except fall.FallError as x: e["fehler"] = str(x)
        out.append(e)
    return {"faelle": out, "zuletzt": c.get("zuletzt", ""), "lokal": os.path.isdir(os.path.join(fall_base(), "lokal")),
            "letd": letd.status(), "pet": pet_run.status()}


def fall_register(folder):
    c = fall_cfg()
    if folder not in c["liste"]: c["liste"].append(folder)
    c["zuletzt"] = folder
    save_cfg()


# keys of a form from a case that the saved form of the expert view must not keep: a later start from that view is
# no start from the case and must neither write into fall.json nor pass the zone check of a public plan
CASE_ONLY = ("oeffentlich", "fall", "serie")


def fall_start(folder, want_letd, want_pet, pet_serie=None):
    """Starts the layers of a case: LETd first, PET after it, so the two never build the viewer page at once."""
    viewer = STATE["cfg"].get("viewer_dir")
    forms = {}
    if want_letd: forms["letd"] = fall_setup.letd_form(folder)
    if want_pet: forms["pet"] = fall_setup.pet_form(folder, pet_serie)
    if "pet" in forms and not forms["pet"].get("out"):    # a case saved before the assistant set the PET output
        forms["pet"]["out"] = pet_run.default_out(STATE["root"]).get("out", "")
    probs = {}
    if "letd" in forms: probs["letd"] = letd.check(forms["letd"], STATE["root"], viewer)
    if "pet" in forms: probs["pet"] = pet_run.check(forms["pet"], STATE["root"], viewer)
    bad = {k: v[0] for k, v in probs.items() if v[0]}
    if bad: return 200, {"problems": bad}
    fall_register(folder)

    def start_pet(_st=None):
        if _st is not None and _st.get("status") != "done": return
        pet_save(form={k: v for k, v in forms["pet"].items() if k not in CASE_ONLY})
        try: pet_run.start(forms["pet"], on_end=lambda st: pet_save(last=st), viewer=viewer)
        except (RuntimeError, ValueError): pass

    try:
        if "letd" in forms:
            letd_save(form={k: v for k, v in forms["letd"].items() if k not in CASE_ONLY})
            def end(st):
                letd_save(last=st)
                if "pet" in forms: start_pet(st)
            letd.start(forms["letd"], on_end=end, viewer=viewer)
            letd_save(last=letd.JOB["state"])
        elif "pet" in forms:
            start_pet()
    except RuntimeError:
        return 409, {"error": "running"}
    return 200, {"letd": letd.status(), "pet": pet_run.status(), "notes": {k: v[1] for k, v in probs.items()}}


def fall_post(what, b):
    root, c = STATE["root"], fall_cfg()
    try:
        if what == "scan":
            r = fall_setup.scan(b.get("mrt", ""), root, c.get("cache_wurzeln", []), b.get("pet") or None)
            return 200, r
        if what == "browse": return 200, fall_setup.browse(b.get("pfad", ""), root)
        if what == "plan": return 200, fall_setup.plan_rows(b.get("rtplan", ""))
        if what == "runinputs": return 200, fall_setup.input_rows(fall_setup.run_inputs(letd.to_local(b.get("lauf", ""))))
        if what == "inputs":    # the user set CT, RTSTRUCT or RTPLAN: the others are looked up beside it again
            return 200, fall_setup.input_rows({k: b.get(k) for k in fall_setup.RUN_INPUTS})
        if what == "pfad": return 200, fall_setup.check_path(str(b.get("zeile", "")), str(b.get("pfad", "")))
        if what == "cachef":    # the case's aligned volumes are gone: decode them from the viewer's page
            try: return 200, fall_setup.cachef_start(b, root)
            except ValueError as e: return 200, {"fehler": str(e)}
            except RuntimeError: return 409, {"error": "running"}
        if what in ("pruefen", "vorbereiten"):    # the start's own checks on the rows, before the case is saved
            go = fall_setup.prepare if what == "vorbereiten" else fall_setup.start_check
            return 200, go(b.get("werte") or {}, root, STATE["cfg"].get("viewer_dir"))
        if what == "cachef_status": return 200, fall_setup.cachef_status()
        if what == "cachef_stop": return 200, {"stopped": fall_setup.cachef_stop(), **fall_setup.cachef_status()}
        if what == "save":
            fid = str(b.get("fall_id", "")).strip()
            if not os.path.isdir(os.path.join(fall_base(), "lokal")): return 200, {"fehler": "kein_lokal"}
            folder = os.path.join(fall_base(), "lokal", "faelle", fid)
            if not fall._ID.match(fid): return 200, {"fehler": "fall_id"}
            d = fall_setup.save_case(folder, fid, b.get("werte") or {})
            cache = (b.get("werte") or {}).get("cache")
            if cache:   # cacheF lies outside OneDrive: its parent is where the next search looks first
                parent = os.path.dirname(letd.to_local(cache))
                if parent not in c["cache_wurzeln"]: c["cache_wurzeln"].append(parent)
            fall_register(folder)
            return 200, {"ordner": folder, "fall": fall.summary(d)}
        if what == "demo":
            folder = os.path.join(fall_base(), "offen", "faelle", "demo-tg119")
            if not os.path.exists(os.path.join(folder, fall.NAME)): fall_setup.demo(folder)
            fall_register(folder)
            return 200, {"ordner": folder}
        if what == "check":
            return 200, fall.check(b.get("ordner", ""), hashes=False)
        if what == "start":
            folder = b.get("ordner", "")
            if folder not in c["liste"]: return 404, {"error": "unknown case"}
            return fall_start(folder, bool(b.get("letd")), bool(b.get("pet")), b.get("pet_serie"))
    except fall.FallError as e:
        return 200, {"fehler": str(e)}
    return 404, {"error": "not found"}


# ------------------------------------------------------------------ HTTP
class Server(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind looks up the host name of the address (socket.getfqdn), a reverse DNS query that can
        # hang for half a minute on macOS before the workbench answers; the name is not used, so skip it
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json", headers=()):
        data = body if isinstance(body, bytes) else (json.dumps(body) if ctype == "application/json" else body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in headers: self.send_header(k, v)
        try:
            self.end_headers(); self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser closed the request (reload, tab switch); nothing to report

    def guard(self, need_token=True):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("localhost", "127.0.0.1"): self.send(403, {"error": "bad host"}); return False
        if need_token and self.headers.get("X-Token") != TOKEN and parse_qs(urlparse(self.path).query).get("token", [""])[0] != TOKEN:
            self.send(403, {"error": "bad token"}); return False
        return True

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            if not self.guard(False): return
            # the page carries the token, so it goes only to the start link, or to the browser that came by it (cookie)
            name = page_cookie(self.headers.get("Host"))
            jar = dict(c.strip().split("=", 1) for c in (self.headers.get("Cookie") or "").split(";") if "=" in c)
            if q.get("token") != TOKEN and jar.get(name) != PAGE_KEY: return self.send(403, NO_LINK_PAGE, "text/html")
            page = PAGE.replace("%TOKEN%", TOKEN).replace("%VERSION%", VERSION).replace("%LANG%", STATE["cfg"].get("lang", "en"))
            return self.send(200, page, "text/html", [("Set-Cookie", f"{name}={PAGE_KEY}; Path=/; HttpOnly; SameSite=Lax")])
        if not self.guard(): return
        try:
            if u.path == "/api/info":
                return self.send(200, {"root": STATE["root"], "cfg": STATE["cfg"], "version": VERSION, "detected": detected_binaries(),
                                       "default_exclude": DEFAULT_EXCLUDE,
                                       "fluka_dir_default": FLUKA_DIR_DEFAULT,
                                       "viewer_dir_default": letd.VIEWER_DIR_DEFAULT,
                                       "fluka_parts_auto_max": max(1, min(FLUKA_PARTS_MAX, usable_cores() - FLUKA_SPARE_CORES)),
                                       "folders": list_folders()})
            if u.path == "/api/ls": return self.send(200, fm_ls(q.get("p", "")))
            if u.path == "/api/read":
                p = resolve(q.get("p", ""))
                if os.path.splitext(p)[1].lower() not in TEXT_EXT: raise ValueError("not a text file")
                if os.path.getsize(p) > 3_000_000: raise ValueError("file too large for the editor (> 3 MB)")
                with open(p, errors="replace") as fh: txt = fh.read()
                base = os.path.dirname(p)
                return self.send(200, {"text": txt, "lint": lint(txt, base) if p.endswith(".txt") else [],
                                       "includes": includes(txt, base) if p.endswith(".txt") else []})
            if u.path == "/api/params": return self.send(200, list_params(scope_dir(q.get("scope", ""))))
            if u.path == "/api/names": return self.send(200, {"names": workspace_names()})
            if u.path == "/api/index":
                items, stale = index_for_request(scope_dir(q.get("scope", "")))
                return self.send(200, {"items": items, "stale": stale})
            if u.path == "/api/views":
                try:
                    with open(os.path.join(wb_dir(), "views.json")) as fh: return self.send(200, {"views": json.load(fh)})
                except (OSError, ValueError):
                    return self.send(200, {"views": []})
            if u.path == "/api/jobs":
                STATE["last_poll"] = time.time()
                try: hist = max(0, min(int(q.get("hist", 200)), 5000))
                except ValueError: hist = 200
                with STATE["lock"]:
                    alljobs = list(STATE["jobs"]); running = STATE["proc"] is not None; rev = STATE["rev"]
                # every waiting job is sent (a long queue must stay complete for "remove waiting"), history only up to hist
                active = [j for j in alljobs if j["status"] in ("queued", "running", "held")]
                finished = [j for j in alljobs if j["status"] not in ("queued", "running", "held")]
                keep = {id(j) for j in active} | {id(j) for j in finished[max(0, len(finished) - hist):]}
                jobs = [dict(j) for j in alljobs if id(j) in keep]
                counts = {}
                for j in alljobs: counts[j["status"]] = counts.get(j["status"], 0) + 1
                for j in jobs:
                    # from the same t0 as "seconds" of a finished job, so a run's time means the same while and after it runs;
                    # none while the job still prepares its folder, where no program runs yet
                    if j["status"] == "running" and j.get("t0"): j["elapsed"] = round(time.time() - j["t0"])
                    if j["status"] == "running" and j.get("log"):
                        lv = j["live"] = live_info(j)
                        j["done"] = lv.get("done")
                        if lv["phase"] == "output": j["progress"] = 1.0; j["eta"] = 0
                        elif lv.get("frac") is not None:   # measured from what the run reports
                            j["progress"] = lv["frac"]
                            if lv.get("eta") is not None: j["eta"] = lv["eta"]
                overview, per_job = queue_overview([dict(j) for j in finished[-200:]] + [j for j in jobs if j["status"] in ("queued", "running")])
                for j in jobs:
                    if j["id"] in per_job and j["status"] in ("queued", "running"): j["plan"] = per_job[j["id"]]
                t = overview["total"] if overview else None
                eta = {"seconds": t["left"], "unknown": t["unknown"], "finish": time.strftime("%H:%M", time.localtime(t["finish"]))} if t and t["unknown"] < sum(j["status"] != "held" for j in active) else None
                return self.send(200, {"jobs": jobs, "running": running, "awake": AWAKE.status(), "queue_eta": eta, "overview": overview, "now": round(time.time()),
                                       "counts": counts, "finished": len(finished), "rev": rev, "external": external_runs(),
                                       "groups": job_groups(alljobs)})
            if u.path == "/api/log":
                p = resolve(q.get("p", ""))
                return self.send(200, {"text": log_tail(p)})
            if u.path == "/api/physics":
                return self.send(200, physics_of(relp(resolve(q.get("p", "")))))
            if u.path == "/api/csv":
                col = q.get("collapse"); sl = q.get("slice")
                res = read_any(resolve(q.get("p", "")), int(q.get("stat", 0) or 0),
                               int(col) if col not in (None, "") else None, int(sl) if sl not in (None, "") else None,
                               int(q.get("scan", 0) or 0))
                if not res.get("measured"):
                    res["beam"] = producer_of(relp(resolve(q.get("p", ""))))
                    res["code"] = with_case(result_code(resolve(q.get("p", ""))), res["beam"])
                return self.send(200, res)
            if u.path.startswith("/api/beam/"): return self.send(200, beam_api(u.path[len("/api/beam/"):], q))
            if u.path.startswith("/api/machines/"): return self.send(200, machines_api(u.path[len("/api/machines/"):], q))
            if u.path == "/api/generators": return self.send(200, gen_schema())
            if u.path == "/api/letd": return self.send(200, letd_info())
            if u.path == "/api/fall": return self.send(200, fall_info())
            if u.path == "/api/pet": return self.send(200, pet_info())
            if u.path == "/api/letd/sheet":
                st = letd.JOB["state"] or {}
                p = "" if st.get("status") == "running" else letd.sheet_path(st.get("out_local"))
                if not p: return self.send(404, {"error": "not found"})
                with open(p, "rb") as fh: return self.send(200, fh.read(), "image/png")
            if u.path == "/api/pet/sheet":
                p = pet_run.sheet_path()
                if not p: return self.send(404, {"error": "not found"})
                with open(p, "rb") as fh: return self.send(200, fh.read(), "image/png")
            if u.path == "/file":
                p = resolve(q.get("p", ""))
                ext = os.path.splitext(p)[1].lower()
                types = {".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".csv": "text/plain", ".txt": "text/plain"}
                if ext not in types: raise ValueError("type not served")
                with open(p, "rb") as fh: data = fh.read()
                self.send_response(200); self.send_header("Content-Type", types[ext]); self.send_header("Content-Length", str(len(data)))
                if q.get("dl"): self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(p)}"')
                # with a version (the file's mtime) the URL changes when the file does, so the browser may keep it;
                # the token in the URL ties the cached copy to this session
                self.send_header("Cache-Control", "private, max-age=86400" if q.get("v") else "no-store")
                try:
                    self.end_headers(); self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self.send(404, {"error": "not found"})
        except (OSError, ValueError, RuntimeError) as e:
            self.send(400, {"error": str(e)})

    def do_POST(self):
        if not self.guard(): return
        u = urlparse(self.path)
        writes = u.path in ("/api/write", "/api/mkdir", "/api/newfile", "/api/move", "/api/copy", "/api/trash", "/api/generate", "/api/variants",
                          "/api/rifi/save", "/api/rifi/delete")
        if writes: invalidate_cache()
        try:
            b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if u.path == "/api/write":
                p = resolve(b["p"])
                if os.path.splitext(p)[1].lower() not in TEXT_EXT: raise ValueError("text files only")
                with open(p, "w", newline="") as fh: fh.write(b["text"])
                base = os.path.dirname(p)
                return self.send(200, {"ok": True, "lint": lint(b["text"], base) if p.endswith(".txt") else [],
                                       "includes": includes(b["text"], base) if p.endswith(".txt") else []})
            if u.path == "/api/lint":
                base = os.path.dirname(resolve(b["p"])) if b.get("p") else None
                return self.send(200, {"lint": lint(b.get("text", ""), base), "includes": includes(b.get("text", ""), base)})
            if u.path == "/api/mkdir":
                d = resolve(b["p"])
                if os.path.exists(d): raise ValueError("exists")
                os.makedirs(d); return self.send(200, {"ok": True})
            if u.path == "/api/newfile":
                p = resolve(b["p"])
                if os.path.exists(p): raise ValueError("exists")
                if os.path.splitext(p)[1].lower() not in TEXT_EXT: raise ValueError("text files only")
                open(p, "w").close(); return self.send(200, {"ok": True})
            if u.path == "/api/move":
                s, d = fm_target(b["src"], b["dst"]); os.rename(s, d); return self.send(200, {"ok": True})
            if u.path == "/api/copy":
                s, d = fm_target(b["src"], b["dst"]); (shutil.copytree if os.path.isdir(s) else shutil.copy2)(s, d)
                return self.send(200, {"ok": True})
            if u.path == "/api/trash":
                p = resolve(b["p"])
                if p == os.path.realpath(STATE["root"]) or os.path.basename(p) == TRASH: raise ValueError("not allowed")
                t = resolve(TRASH); os.makedirs(t, exist_ok=True)
                os.rename(p, os.path.join(t, time.strftime("%Y%m%d-%H%M%S_") + os.path.basename(p)))
                return self.send(200, {"ok": True})
            if u.path == "/api/enqueue":
                a, s, r = enqueue(b["files"], b["binary"], b.get("subdir", ""), b.get("skip", False))
                return self.send(200, {"added": a, "skipped": s, "refused": r})
            if u.path == "/api/stop": stop_current(); return self.send(200, {"ok": True})
            if u.path == "/api/enqueue_both":
                a, s, r, g = enqueue_both(b["files"], b.get("binary"), b.get("subdir", ""), b.get("skip", False))
                return self.send(200, {"added": a, "skipped": s, "refused": r, "group": g})
            if u.path == "/api/release":
                if b.get("group") is not None: return self.send(200, {"ok": True, "released": release_jobs(group=int(b["group"]))})
                return self.send(200, {"ok": True, "released": release_jobs(None if b.get("all") else set(b.get("ids", [])))})
            if u.path == "/api/views":
                os.makedirs(wb_dir(), exist_ok=True)
                with open(os.path.join(wb_dir(), "views.json"), "w") as fh: json.dump(b.get("views", [])[:200], fh, indent=1)
                return self.send(200, {"ok": True})
            if u.path == "/api/variants":
                files = make_variants(b["src"], b["param"], b.get("values", []), b.get("pattern") or "{name}_{value}")
                if b.get("preview"): return self.send(200, {"names": [n for n, _ in files], "example": files[0][1]})
                written, skipped = [], []
                for rel, body in files:
                    path = resolve(rel)
                    if os.path.exists(path) and not b.get("overwrite"): skipped.append(rel); continue
                    with open(path, "w") as fh: fh.write(body)
                    written.append(rel)
                return self.send(200, {"written": written, "skipped": skipped})
            if u.path == "/api/zip":
                buf, total = io.BytesIO(), 0
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for rel in b.get("paths", [])[:2000]:
                        path = resolve(rel)
                        if not os.path.isfile(path): continue
                        total += os.path.getsize(path)
                        if total > 500_000_000: raise ValueError("selection larger than 500 MB")
                        z.write(path, rel)
                return self.send(200, buf.getvalue(), "application/zip")
            if u.path == "/api/dequeue":
                ids, n = set(b.get("ids", [])), 0
                with STATE["lock"]:
                    for j in STATE["jobs"]:
                        if j["status"] in ("queued", "held") and (b.get("all") or j["id"] in ids): j["status"] = "removed"; n += 1
                    save_jobs()
                return self.send(200, {"ok": True, "removed": n})
            if u.path == "/api/compare":
                return self.send(200, code_compare([str(p) for p in b.get("paths", [])], b.get("ref") or None,
                                                   str(b.get("base", "rifi0") or "").strip(), int(b.get("stat", 0) or 0)))
            if u.path == "/api/outputs":
                out = {}
                for f in b.get("files", [])[:2000]:
                    try: out[f] = case_outputs(f)
                    except (OSError, ValueError): out[f] = []
                return self.send(200, {"outputs": out})
            if u.path == "/api/clearhistory":
                with STATE["lock"]:
                    STATE["jobs"] = [j for j in STATE["jobs"] if j["status"] in ("queued", "running", "held")]; save_jobs()
                return self.send(200, {"ok": True})
            if u.path == "/api/config":
                cfg = STATE["cfg"]
                if "lang" in b: cfg["lang"] = b["lang"] if b["lang"] in ("de", "en") else "en"
                if "keep_awake" in b: cfg["keep_awake"] = bool(b["keep_awake"])
                if "keep_display" in b: cfg["keep_display"] = bool(b["keep_display"])
                if "toast" in b: cfg["toast"] = bool(b["toast"])
                if "machines_dir" in b: cfg["machines_dir"] = str(b["machines_dir"] or "").strip()
                if "fluka_parts" in b:   # before the other settings change: a wrong number saves nothing
                    v = str(b["fluka_parts"] if b["fluka_parts"] is not None else "").strip() or "0"
                    if not v.isdecimal() or int(v) > FLUKA_PARTS_MAX:
                        raise ValueError(f"fluka_parts: a whole number from 1 to {FLUKA_PARTS_MAX}, or empty for automatic")
                    cfg["fluka_parts"] = int(v)
                if "fluka_dir" in b: cfg["fluka_dir"] = str(b["fluka_dir"] or "").strip()
                if "viewer_dir" in b: cfg["viewer_dir"] = str(b["viewer_dir"] or "").strip()
                if "g4_filter" in b: cfg["g4_filter"] = bool(b["g4_filter"])
                for k in ("exclude", "include"):
                    if k in b: cfg[k] = [str(x).strip() for x in b[k] if str(x).strip()][:200]; invalidate_cache()
                if "binaries" in b:
                    bins = []
                    for x in b["binaries"]:
                        if x.get("name") and x.get("cmd"):
                            bins.append({"name": str(x["name"])[:60], "cmd": str(x["cmd"]), "env": {str(k): str(v) for k, v in (x.get("env") or {}).items()},
                                         "subdir": str(x.get("subdir", ""))})
                    cfg["binaries"] = bins
                save_cfg(); return self.send(200, {"ok": True, "cfg": cfg})
            if u.path.startswith("/api/letd/"): return self.send(*letd_post(u.path[len("/api/letd/"):], b))
            if u.path.startswith("/api/fall/"): return self.send(*fall_post(u.path[len("/api/fall/"):], b))
            if u.path.startswith("/api/pet/"): return self.send(*pet_post(u.path[len("/api/pet/"):], b))
            if u.path.startswith("/api/rifi/"): return self.send(200, rifi_api(u.path[len("/api/rifi/"):], b))
            if u.path == "/api/generate":
                gens = load_generators()
                mod = gens.get(b["id"])
                if mod is None: raise ValueError("unknown generator")
                if b.get("backend", "topas") == "fluka":
                    if not hasattr(mod, "generate_fluka"): raise ValueError("this generator writes no FLUKA input yet")
                    files = mod.generate_fluka(b.get("values", {}))
                else:
                    files = mod.generate(b.get("values", {}))
                folder = b.get("folder", "")
                if b.get("preview"):
                    first = next((t for _, t in files if isinstance(t, str)), "")
                    return self.send(200, {"names": [n for n, _ in files], "example": first})
                written, skipped = [], []
                for name, content in files:
                    p = resolve(os.path.join(folder, name))
                    if os.path.exists(p) and not b.get("overwrite"): skipped.append(name); continue
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "wb" if isinstance(content, bytes) else "w") as fh: fh.write(content)
                    written.append(name)
                return self.send(200, {"written": written, "skipped": skipped})
            self.send(404, {"error": "not found"})
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as e:
            self.send(400, {"error": str(e)})
        finally:
            if writes: invalidate_cache()   # again after the change: a background walk that ran meanwhile must not stay


PAGE = open(os.path.join(TOOL_DIR, "ui.html"), encoding="utf-8").read() if os.path.exists(os.path.join(TOOL_DIR, "ui.html")) else "<p>ui.html missing</p>"


NO_LINK_PAGE = ("<!doctype html><meta charset=utf-8><title>OpenTOPAS Workbench</title><body style='font:16px sans-serif;margin:3em'>"
                "<h3>This page needs the start link</h3><p>The workbench could not show its page: this address came without "
                "the key of the running session. Open the start link that the workbench printed in its terminal (it ends in "
                "<code>?token=...</code>), or start the workbench again; it opens the page by itself.</p>"
                "<p>Diese Seite braucht den Start-Link: Die Adresse kam ohne den Schl\u00fcssel der laufenden Sitzung. "
                "\u00d6ffne den Start-Link aus dem Terminal der Workbench (er endet auf <code>?token=...</code>) oder starte "
                "die Workbench neu; sie \u00f6ffnet die Seite selbst.</p>")
OPEN_FILE = "open.html"
# the cookie holds a value derived from the token, not the token: a browser sends the cookies of localhost to every
# port, so any other local web server the user visits would be handed the key of the API
PAGE_KEY = hashlib.sha256(("page:" + TOKEN).encode()).hexdigest()


def page_cookie(host):
    """Name of the cookie that lets a browser reload the page. Cookies of localhost are shared between ports, so the
    name carries the port: two workbenches must not replace each other's."""
    port = (host or "").rstrip("/").rsplit(":", 1)[-1]
    return "wb" + (port if port.isdigit() else "")


def start_link(url, tty, token=None):
    """The address to open. It carries the token only for a terminal: the output of a workbench started in the
    background lands in .workbench/server.log, which is not kept from others."""
    return f"{url}?token={token or TOKEN}" if tty else url


def write_open_file(url, token=None):
    """A page in .workbench, readable by the owner only, that forwards to the start link. The browser is started with
    this file, since an address on its command line shows in the process list for every user of the computer."""
    os.makedirs(wb_dir(), exist_ok=True)
    path = os.path.join(wb_dir(), OPEN_FILE)
    try: os.unlink(path)
    except OSError: pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(f'<!doctype html><meta charset=utf-8><meta http-equiv="refresh" content="0;url={start_link(url, True, token)}">')
    return path


def remove_open_file():
    """Removes open.html unless a later instance on the same workspace has replaced it."""
    path = os.path.join(wb_dir(), OPEN_FILE)
    try:
        with open(path) as fh:
            if TOKEN not in fh.read(): return
        os.remove(path)
    except OSError:
        pass


def open_browser(url, token=None):
    """Open the page; under WSL the Windows browser is used. Under WSL the start link goes to the browser directly: a
    file in the Linux file system is not always reachable from Windows, and the process list of the distribution is
    seen by its one user only."""
    try:
        with open("/proc/version") as fh: wsl = "microsoft" in fh.read().lower()
    except OSError:
        wsl = False
    try:
        if wsl:
            subprocess.Popen(["cmd.exe", "/c", "start", "", start_link(url, True, token)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/mnt/c")
        else:
            webbrowser.open(pathlib.Path(write_open_file(url, token)).as_uri())   # as_uri: a folder name may hold # or %
    except Exception:
        print("open the address above in your browser")


SERVER_FILE = "server.json"


def write_server_file(url):
    """Address, token and process of this instance in .workbench/server.json, readable by the owner only.
    The MCP adapter (mcp.py) finds a running workbench through it; the token in it grants the same access as the page."""
    os.makedirs(wb_dir(), exist_ok=True)
    path = os.path.join(wb_dir(), SERVER_FILE)
    tmp = f"{path}.{os.getpid()}.tmp"   # own name per process: two starting at once must not replace each other's file
    try: os.unlink(tmp)
    except OSError: pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)   # O_EXCL: a leftover file would keep its wider mode
    with os.fdopen(fd, "w") as fh:
        json.dump({"url": url, "token": TOKEN, "pid": os.getpid(), "version": VERSION}, fh)
    os.replace(tmp, path)
    return path


def remove_server_file():
    """Removes server.json unless a later instance on the same workspace has replaced it."""
    path = os.path.join(wb_dir(), SERVER_FILE)
    try:
        with open(path) as fh:
            if json.load(fh).get("pid") != os.getpid(): return
        os.remove(path)
    except (OSError, ValueError):
        pass


def other_instance(root):
    """A workbench that already runs for this workspace: (url, token, pid), or (None, None, pid) for one that wrote no
    server.json (a version before 0.6.0), else None. A file left by a process that is gone, or whose address answers
    for another workspace, does not count."""
    from . import mcp
    found = mcp.read_server_file(root)
    if found:
        try:   # a short wait: one that is ending or stopped answers late, and /proc below finds it all the same
            req = urllib.request.Request(found[0].rstrip("/") + "/api/info", headers={"X-Token": found[1]})
            with urllib.request.urlopen(req, timeout=5) as r: info = json.loads(r.read())
        except (OSError, ValueError):
            info = None
        if isinstance(info, dict) and os.path.realpath(str(info.get("root", ""))) == root: return found
    pid = mcp.workbench_without_file(root, skip=mcp.ancestors())
    return (None, None, pid) if pid else None


def ctrl_c_ends(now):
    """Whether this Ctrl+C ends the server. While a job runs, the first one only asks for a second one within
    CTRL_C_WINDOW seconds, since an accidental Ctrl+C would cost the progress of the run. A signal from outside
    (kill, a closing terminal) and a server without a terminal end at once."""
    try: tty = sys.stdin.isatty()
    except (AttributeError, ValueError): tty = False
    if STATE.get("term") or STATE["proc"] is None or not tty: return True
    if now - STATE.get("ctrl_c", -1e9) <= CTRL_C_WINDOW: return True
    STATE["ctrl_c"] = now
    return False


def shut_down():
    """Stops the running job as the server ends. Further SIGTERM, SIGHUP and Ctrl+C are ignored meanwhile: one would
    break off end_run between SIGTERM and SIGKILL, and sub-runs that ignore SIGTERM would outlive the server."""
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name): signal.signal(getattr(signal, name), signal.SIG_IGN)
    STATE["closing"] = True   # set before the job is stopped, so run_job leaves its record untouched
    stop_current()
    p, mark = STATE["proc"], STATE.get("mark")
    if p is not None and mark: end_run(p.pid, mark)   # the worker thread ends with the server, so not left to it


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["mcp"], ["enqueue"], ["jobs"]):
        from . import mcp
        return {"mcp": mcp.main, "enqueue": mcp.cli_enqueue, "jobs": mcp.cli_jobs}[argv[0]](argv[1:])
    ap = argparse.ArgumentParser(description="OpenTOPAS Workbench. Subcommands: mcp (MCP server), enqueue, jobs; "
                                             "see 'opentopas-workbench mcp --help'")
    ap.add_argument("--workspace", default=os.getcwd(), help="folder with your parameter files (default: current folder)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    STATE["root"] = os.path.realpath(a.workspace)
    if not os.path.isdir(STATE["root"]): sys.exit(f"workspace not found: {STATE['root']}")
    try: tty = sys.stdout.isatty()
    except (AttributeError, ValueError): tty = False
    # a second workbench would read the running job of the first as the rest of a crash and run it again, into the
    # same output folder, and both would replace each other's jobs.json
    other = other_instance(STATE["root"])
    if other and other[0] is None:
        sys.exit(f"The workbench was not started: one (pid {other[2]}) already runs for {STATE['root']}, and a second one would "
                 f"run the same queue again. Its page cannot be opened from here, because .workbench/server.json does not "
                 f"name it: it is just starting or ending, does not answer, or is a version before 0.6.0. Use the address "
                 f"from its terminal, or try again once it has ended.")
    if other:
        print(f"A workbench (pid {other[2]}) already runs for {STATE['root']}; no second one is started, since it would run "
              f"the same queue again.\n  open:      {start_link(other[0], tty, other[1])}", flush=True)
        if not a.no_browser: open_browser(other[0], other[1])
        return
    os.environ["OPENTOPAS_WB_DIR"] = wb_dir()    # the ripple_filter generator reads its filter library from here
    load_cfg(); load_jobs(); save_cfg()
    threading.Thread(target=job_worker, daemon=True).start()
    threading.Thread(target=prewarm, daemon=True).start()
    srv = None
    for port in range(a.port, a.port + 20):  # the default port may be taken by an earlier instance
        try:
            srv = Server(("127.0.0.1", port), H); break
        except OSError:
            print(f"port {port} is in use, trying {port + 1}")
    if srv is None: sys.exit(f"no free port between {a.port} and {a.port + 19}")
    port = srv.server_address[1]   # the one the system picked for --port 0
    url = f"http://localhost:{port}/"
    print(f"OpenTOPAS Workbench {VERSION}\n  workspace: {STATE['root']}\n  open:      {start_link(url, tty)}\n  stop:      Ctrl+C", flush=True)
    write_server_file(url)
    # SIGTERM (kill) and SIGHUP (a closing terminal) end like Ctrl+C, so the running job is stopped and server.json goes away
    def on_term(*_): STATE["term"] = True; raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    if hasattr(signal, "SIGHUP"): signal.signal(signal.SIGHUP, on_term)
    try:
        if not a.no_browser: open_browser(url)
        while True:
            try:
                srv.serve_forever(); break
            except KeyboardInterrupt:
                if ctrl_c_ends(time.time()): raise
                print(f"A job is running. Press Ctrl+C again within {CTRL_C_WINDOW} s to stop it and end the workbench. "
                      "It runs again at the next start; waiting jobs stay in the queue.", flush=True)
    except KeyboardInterrupt:
        shut_down()
    finally:
        remove_server_file(); remove_open_file()
        AWAKE.stop()


if __name__ == "__main__":
    main()
