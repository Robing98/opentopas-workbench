import importlib.util, json, os, re, stat, struct, threading, time, urllib.request, urllib.error
from http.server import ThreadingHTTPServer

import pytest

from opentopas_workbench import server as wb

GEN_DIR = os.path.join(os.path.dirname(wb.__file__), "generators")


def load_gen(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(GEN_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def defaults(mod):
    return {f["key"]: f.get("default") for f in mod.FIELDS}


@pytest.fixture
def ws(tmp_path):
    wb.STATE["root"] = str(tmp_path)
    wb.STATE["cfg"] = {"binaries": [], "lang": "en"}
    wb.STATE["jobs"] = []
    return tmp_path


def write_csv(path, dims, rows):
    head = ["# TOPAS Version: test", "# Results for scorer: Dose"]
    head += [f"# {n} in {k} {'bin ' if k == 1 else 'bins'} of {w} cm" for n, k, w in dims]
    head.append("# DoseToMedium ( Gy ) : Sum   Mean")
    path.write_text("\n".join(head + [", ".join(map(str, r)) for r in rows]) + "\n")


# ------------------------------------------------------------------ lint
def test_lint_clean():
    txt = 's:Ge/A/Type = "TsBox"\nd:Ge/A/HLX = 1 cm\ni:Ge/A/ZBins = 10\nb:Ge/CheckForOverlaps = "False"\ndv:X/Y = 2 1 2 mm\n'
    assert wb.lint(txt) == []


@pytest.mark.parametrize("line,key", [
    ("Ge/A/HLX = 1 cm", "lint_notype"),
    ("s:Ge/A/Type = TsBox", "lint_string"),
    ("d:Ge/A/HLX = 1", "lint_unit"),
    ("i:Ge/A/ZBins = 1.5", "lint_int"),
    ("dv:X/Y = 3 1 2 mm", "lint_count"),
    ("this is not a parameter", "lint_syntax"),
])
def test_lint_finds(line, key):
    assert [i[2] for i in wb.lint(line)] == [key]


# TOPAS marks a parameter as changeable at run time with a "c" after the type, as its Qt examples do.
CHANGEABLE = ('ic:So/Demo/NumberOfHistoriesInRun = 10\ndc:Ge/Phantom/TransZ = 0 cm\nsc:Ge/Phantom/Material = "G4_WATER"\n'
              'bc:Ge/Phantom/Invisible = "True"\nuc:Ge/Phantom/Scale = 1.5\ndvc:Ge/Phantom/Edges = 2 1 2 mm\n'
              'svc:Ge/Phantom/Names = 2 "a" "b"\nic:Ts/NumberOfThreads = 4\nic:Ts/Seed = 7\n')


def test_lint_accepts_changeable_parameters():
    assert wb.lint(CHANGEABLE) == []


@pytest.mark.parametrize("line,key", [
    ("dc:Ge/A/HLX = 1", "lint_unit"),
    ("ic:Ge/A/ZBins = 1.5", "lint_int"),
    ("sc:Ge/A/Type = TsBox", "lint_string"),
    ("bc:Ge/A/Invisible = maybe", "lint_bool"),
    ("dvc:X/Y = 3 1 2 mm", "lint_count"),
    ("c:Ge/A/HLX = 1 cm", "lint_syntax"),
    ("dcc:Ge/A/HLX = 1 cm", "lint_syntax"),
])
def test_lint_checks_the_value_of_a_changeable_parameter(line, key):
    assert [i[2] for i in wb.lint(line)] == [key]


def test_changeable_parameters_count_as_parameters(ws):
    (ws / "q.txt").write_text(CHANGEABLE)
    assert wb.is_param_file(str(ws / "q.txt"))
    plan = wb.run_plan(CHANGEABLE)
    assert (plan["hist"], plan["threads"]) == (10, 4)
    assert wb._seed(CHANGEABLE) == 7
    assert wb.param_map(CHANGEABLE)["ge/phantom/transz"] == "0 cm"
    assert "dvc:Ge/Phantom/Edges" in wb.NAME_RE.findall(CHANGEABLE)
    (ws / "top.txt").write_text("includeFile = q.txt\n")   # the path of run_plan that reads the include chain
    assert wb.run_plan("includeFile = q.txt\n", str(ws))["hist"] == 10
    out = dict(wb.make_variants("q.txt", "dc:Ge/Phantom/TransZ", ["5"]))
    assert "dc:Ge/Phantom/TransZ = 5 cm" in out["q_5.txt"]
    out = dict(wb.make_variants("q.txt", "dvc:Ge/Phantom/Edges", ["2 3 4 mm"]))
    assert "dvc:Ge/Phantom/Edges = 2 3 4 mm" in out["q_234mm.txt"]


def test_scorer_outputs():
    assert wb.scorer_outputs('s:Sc/A/OutputFile = "a"\n s:Sc/B/OutputFile = "b"') == ["a", "b"]


# ------------------------------------------------------------------ CSV reader
def test_csv_1d(tmp_path):
    p = tmp_path / "d.csv"
    write_csv(p, [("X", 1, 10), ("Y", 1, 10), ("Z", 4, 0.5)], [[0, 0, k, k * 1.0, 0.1] for k in range(4)])
    r = wb.read_topas_csv(str(p))
    assert r["mode"] == "1d" and r["axis"] == 2 and r["stats"] == ["Sum", "Mean"]
    assert r["x"] == [0.25, 0.75, 1.25, 1.75] and r["y"] == [0, 1, 2, 3]
    assert wb.read_topas_csv(str(p), stat=1)["y"] == [0.1] * 4


def test_csv_2d_and_3d(tmp_path):
    p = tmp_path / "m.csv"
    write_csv(p, [("X", 2, 1), ("Y", 1, 10), ("Z", 3, 1)], [[i, 0, k, i * 10 + k] for i in range(2) for k in range(3)])
    r = wb.read_topas_csv(str(p))
    assert r["mode"] == "2d" and r["axes"] == [0, 2] and r["grid"] == [[0, 1, 2], [10, 11, 12]]
    q = tmp_path / "v.csv"
    write_csv(q, [("X", 2, 1), ("Y", 2, 1), ("Z", 2, 1)], [[i, j, k, 1] for i in range(2) for j in range(2) for k in range(2)])
    r = wb.read_topas_csv(str(q), collapse=1)
    assert r["axes"] == [0, 2] and r["grid"] == [[2, 2], [2, 2]]


def test_csv_without_header(tmp_path):
    p = tmp_path / "x.csv"; p.write_text("1,2,3\n")
    with pytest.raises(ValueError):
        wb.read_topas_csv(str(p))


# ------------------------------------------------------------------ paths
def test_resolve_stays_in_workspace(ws):
    assert wb.resolve("a/b") == os.path.join(os.path.realpath(ws), "a", "b")
    for bad in ("..", "../x", "/etc/passwd", "a/../../x"):
        with pytest.raises(ValueError):
            wb.resolve(bad)


def test_resolve_blocks_symlink_escape(ws, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    os.symlink(outside, ws / "link")
    with pytest.raises(ValueError):
        wb.resolve("link/file.txt")


# ------------------------------------------------------------------ generators
@pytest.mark.parametrize("name", ["pencil_beam", "ripple_filter", "nozzle"])
def test_generators_produce_clean_files(name):
    mod = load_gen(name)
    assert {"NAME", "DESCRIPTION", "FIELDS", "generate"} <= set(dir(mod))
    files = mod.generate(defaults(mod))
    texts = [(n, t) for n, t in files if isinstance(t, str)]
    assert texts
    for n, t in texts:
        assert n.endswith(".txt")
        assert [i for i in wb.lint(t) if i[1] == "error"] == [], n
        assert wb.scorer_outputs(t)


def test_alpha_gets_em_range():
    mod = load_gen("pencil_beam")
    v = defaults(mod); v.update(particles=["a", "c"], energies="200")
    out = dict(mod.generate(v))
    assert "EMRangeMax" in out["pb_a200.txt"] and "EMRangeMax" not in out["pb_c200.txt"]


def test_pin_stl_is_watertight():
    stl = load_gen("ripple_filter").pins_stl(4.0, half=3.0)
    n = struct.unpack("<I", stl[80:84])[0]
    assert len(stl) == 84 + 50 * n
    key = lambda p: tuple(round(c, 4) for c in p)
    edges = {}
    for k in range(n):
        v = struct.unpack("<9f", stl[84 + 50 * k + 12: 84 + 50 * k + 48])
        tri = [key(v[0:3]), key(v[3:6]), key(v[6:9])]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges[(tri[a], tri[b])] = edges.get((tri[a], tri[b]), 0) + 1
    assert all(c == 1 and edges.get((b, a)) == 1 for (a, b), c in edges.items())


# ------------------------------------------------------------------ HTTP
@pytest.fixture
def srv(ws):
    s = wb.Server(("127.0.0.1", 0), wb.H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


def call(url, body=None, token=wb.TOKEN, host=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None)
    if token: req.add_header("X-Token", token)
    if host: req.add_header("Host", host)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_requires_token_and_local_host(srv):
    assert call(srv + "/api/ls", token=None)[0] == 403
    assert call(srv + "/api/ls", token="wrong")[0] == 403
    assert call(srv + "/api/ls", host="evil.example")[0] == 403
    assert call(srv + "/api/ls")[0] == 200


def page(url, cookie=None, host=None):
    req = urllib.request.Request(url)
    if cookie: req.add_header("Cookie", cookie)
    if host: req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req) as r: return r.status, r.read().decode(), r.headers.get("Set-Cookie") or ""
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), ""


def test_page_with_the_token_needs_the_start_link(srv):
    """The page carries the token of the API, so it is served only to the start link or to a browser that came by it:
    any other local process or user could read the token from it otherwise."""
    code, text, _ = page(srv + "/")
    assert code == 403 and wb.TOKEN not in text and "start link" in text
    assert page(srv + "/?token=wrong")[0] == 403
    assert page(srv + "/", cookie=f"{wb.page_cookie(srv)}=wrong")[0] == 403
    code, text, cookie = page(srv + "/?token=" + wb.TOKEN)
    assert code == 200 and f'const TOKEN="{wb.TOKEN}"' in text
    name, value = cookie.split(";")[0].split("=", 1)
    assert value != wb.TOKEN and "HttpOnly" in cookie   # localhost cookies reach every port: never the key of the API and "SameSite=Lax" in cookie
    assert name == wb.page_cookie(srv) and name.endswith(srv.rsplit(":", 1)[1])   # cookies ignore the port, the name does not
    code, text, _ = page(srv + "/", cookie=cookie.split(";")[0])   # a reload, without the token in the address
    assert code == 200 and wb.TOKEN in text
    assert page(srv + "/?token=" + wb.TOKEN, host="evil.example")[0] == 403


def test_start_link_is_printed_only_to_a_terminal(ws):
    """A workbench started in the background writes its output to .workbench/server.log, which others may read."""
    assert wb.start_link("http://localhost:1/", tty=True) == "http://localhost:1/?token=" + wb.TOKEN
    assert wb.TOKEN not in wb.start_link("http://localhost:1/", tty=False)
    path = wb.write_open_file("http://localhost:1/")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600 and ("http://localhost:1/?token=" + wb.TOKEN) in open(path).read()
    wb.remove_open_file()
    assert not os.path.exists(path)


def test_http_generate_list_and_trash(srv, ws):
    v = defaults(load_gen("pencil_beam")); v["energies"] = "100"
    code, r = call(srv + "/api/generate", {"id": "pencil_beam", "values": v, "folder": "cases"})
    assert code == 200 and r["written"] == ["pb_p100.txt"]
    code, r = call(srv + "/api/generate", {"id": "pencil_beam", "values": v, "folder": "cases"})
    assert r["skipped"] == ["pb_p100.txt"]
    assert call(srv + "/api/params")[1]["files"] == ["cases/pb_p100.txt"]
    assert call(srv + "/api/trash", {"p": "cases/pb_p100.txt"})[0] == 200
    assert not (ws / "cases" / "pb_p100.txt").exists() and len(os.listdir(ws / "_trash")) == 1
    assert call(srv + "/api/write", {"p": "../evil.txt", "text": "x"})[0] == 400


# ------------------------------------------------------------------ 0.4 features
def test_includes_and_missing_include_lint(ws):
    (ws / "a").mkdir(); (ws / "common.txt").write_text("i:Ts/NumberOfThreads = 0\n")
    txt = "includeFile = ../common.txt nothere.txt\n"
    inc = wb.includes(txt, str(ws / "a"))
    assert inc == [[1, "../common.txt", "common.txt"], [1, "nothere.txt", None]]
    assert [i[2] for i in wb.lint(txt, str(ws / "a"))] == ["lint_include"]
    assert wb.lint(txt) == []  # without a base folder includes are not checked


def test_existing_results_finds_subfolders(ws):
    (ws / "c").mkdir(); (ws / "c" / "opentopas").mkdir(); (ws / "c" / "old").mkdir()
    txt = 's:Sc/A/OutputFile = "out_a"\ns:Sc/B/OutputFile = "out_b"\ni:So/Demo/NumberOfHistoriesInRun = 5\ns:Ge/X/Type = "TsBox"\n'
    (ws / "c" / "case.txt").write_text(txt)
    for n in ("out_a.csv", "out_b.csv"): (ws / "c" / "opentopas" / n).write_text("x")
    (ws / "c" / "old" / "out_a.csv").write_text("x")  # incomplete
    (ws / "c" / "out_a.txt").write_text("x")  # not an output type
    assert wb.list_params()["results"] == {"c/case.txt": ["opentopas"]}


def test_progress_and_hints(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("G4WT1 > Begin processing for Run: 0, History: 1000\nG4WT0 > Begin processing for Run: 0, History: 3000\n"
                   "This is not necessarily an error.\nTopas is exiting due to a serious error.\n")
    sig = wb.log_signal(str(log))
    assert (sig["run"], sig["hist"], sig["started"], sig["complete"]) == (0, 3000, True, False)
    assert wb.log_hints(str(log)) == ["Topas is exiting due to a serious error."]
    assert wb.total_histories("i:So/A/NumberOfHistoriesInRun = 10\ni:So/B/NumberOfHistoriesInRun = 5\n") == 10   # a run takes the largest count of its sources


RUN10035 = ("-------- WWWW ------- G4Exception-START -------- WWWW -------\n*** G4Exception : Run10035\n"
            "      issued by : G4MTRunManager::InitializeEventLoop()\nNumber of threads 18 is more than number of events 10.\n"
            "*** This is just a warning message. ***\n-------- WWWW -------- G4Exception-END --------- WWWW -------\n")


@pytest.mark.parametrize("n, tip", [(1, False), (100, False), (101, True), (3861, True)])
def test_run10035_tip_from_the_whole_log(tmp_path, n, tip):
    log = tmp_path / "job.log"
    log.write_text("History: 1\n" * 4000 + RUN10035 * n + "Topas is exiting due to a serious error.\n")   # counted past the last 3000 lines
    tips = wb.log_tips(str(log))
    assert [(x["code"], x["count"]) for x in tips] == ([("run10035", n)] if tip else [])
    # the warning blocks say G4Exception but are no error: they must not crowd out a real one
    assert wb.log_hints(str(log)) == ["Topas is exiting due to a serious error."]


@pytest.mark.parametrize("line", ["# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 2624 times",
                                  "# Geant4-Warnung Run10035 (Event modulo reduced to 1) 2624-mal ausgeblendet"])
def test_run10035_tip_from_a_log_that_hides_the_blocks(tmp_path, line):
    log = tmp_path / "job.log"
    log.write_text("History: 10\n" + line + "\n")
    assert [(x["code"], x["count"]) for x in wb.log_tips(str(log))] == [("run10035", 2624)]


def test_drop_run10035_keeps_other_blocks_and_drops_cut_ones():
    lines = RUN10035.splitlines(True)
    other = ["-------- EEEE ------- G4Exception-START -------- EEEE -------\n", "*** G4Exception : Mat001\n",
             "      issued by : G4Material\n", "-------- EEEE -------- G4Exception-END --------- EEEE -------\n"]
    assert wb.drop_run10035(lines + other + lines) == other   # a real error block stays
    assert wb.drop_run10035(lines[2:] + other) == other         # cut at the top below its code line
    assert wb.drop_run10035(other + lines[:3]) == other         # no end: the run stopped while it was written
    assert wb.drop_run10035(other[2:] + lines) == other[2:]     # the cut tail of another block stays


def test_done_run_with_many_run10035_carries_the_tip(srv, ws):
    fake = ws / "topas.sh"
    fake.write_text("#!/bin/sh\nfor i in $(seq 150); do cat <<'X'\n" + RUN10035 + "X\ndone\n"); os.chmod(fake, 0o755)
    (ws / "a.txt").write_text("i:Run/NumberOfHistoriesInRun = 10\n")
    wb.STATE["cfg"]["binaries"] = [{"name": "t", "cmd": str(fake)}]
    for key in ("stop", "closing"): wb.STATE[key] = False
    job = {"id": 1, "file": "a.txt", "binary": "t", "status": "running", "start": "2026-12-10 10:00:00"}
    wb.STATE["jobs"] = [job]
    wb.run_job(job)
    assert job["status"] == "done" and job["hints"] == []
    shown = call(srv + "/api/jobs")[1]["jobs"][0]
    assert shown["tips"][0]["code"] == "run10035" and shown["tips"][0]["count"] == 150
    assert "fewer threads" in shown["tips"][0]["text"]


def test_read_measured_formats(tmp_path):
    mcc = tmp_path / "m.mcc"
    mcc.write_text("BEGIN_SCAN_DATA\nBEGIN_SCAN 1\nSCAN_CURVETYPE=PDD\nBEGIN_DATA\n0.0 50\n1.0 60\n2.0 100\nEND_DATA\nEND_SCAN 1\n"
                   "BEGIN_SCAN 2\nSCAN_CURVETYPE=CROSSPLANE_PROFILE\nBEGIN_DATA\n-1 5\n1 5\nEND_DATA\nEND_SCAN 2\nEND_SCAN_DATA\n")
    r = wb.read_measured(str(mcc))
    assert r["scans"] == 2 and r["x"] == [0.0, 1.0, 2.0] and r["y"] == [50, 60, 100] and r["dims"][0]["name"] == "Depth"
    assert wb.read_measured(str(mcc), scan=1)["dims"][0]["name"] == "Position"
    asc = tmp_path / "i.asc"
    asc.write_text("$STOM\n%PTS 3\n= 0.0 0.0 0.0 10\n= 0.0 0.0 5.0 20\n= 0.0 0.0 10.0 15\n$ENOM\n")
    r = wb.read_measured(str(asc))
    assert r["x"] == [0.0, 5.0, 10.0] and r["y"] == [10, 20, 15]
    col = tmp_path / "c.dat"
    col.write_text("# unit: cm\ndepth;dose\n0,1;2\n0,2;3\n1.5\t4\n")
    r = wb.read_measured(str(col))
    assert r["x"] == [1.0, 2.0, 15.0] and r["y"] == [2.0, 3.0, 4.0]  # decimal commas in ; or tab separated files
    p = tmp_path / "topas.csv"
    write_csv(p, [("X", 1, 1), ("Y", 1, 1), ("Z", 2, 1)], [[0, 0, 0, 1], [0, 0, 1, 2]])
    assert not wb.read_any(str(p)).get("measured") and wb.read_any(str(col))["measured"]


def test_workspace_names(ws):
    (ws / "a.txt").write_text('s:Ge/Box/Type = "TsBox"\nd:Ge/Box/HLX = 1 cm\n')
    assert wb.workspace_names() == ["d:Ge/Box/HLX", "s:Ge/Box/Type"]


def test_beam_info():
    assert wb.beam_info('s:So/D/BeamParticle = "proton"\nd:So/D/BeamEnergy = 150 MeV\n') == ("p", 150.0)
    assert wb.beam_info('s:So/D/BeamParticle = "GenericIon(6,12)"\nd:So/D/BeamEnergy = 4800 MeV\n') == ("C-12", 400.0)
    assert wb.beam_info('s:So/D/BeamParticle = "alpha"\nd:So/D/BeamEnergy = 0.6 GeV\n') == ("He-4", 150.0)


def test_build_index_links_outputs_to_parameter_file(ws):
    (ws / "c" / "out").mkdir(parents=True)
    (ws / "c" / "case_rifi0.txt").write_text('s:So/D/BeamParticle = "proton"\nd:So/D/BeamEnergy = 100 MeV\ns:Sc/A/OutputFile = "IDD_case"\n')
    rows = [[0, 0, k, v] for k, v in enumerate([1, 1, 1.2, 1.5, 3, 4, 2, 0.2, 0, 0])]
    write_csv(ws / "c" / "out" / "IDD_case.csv", [("X", 1, 1), ("Y", 1, 1), ("Z", 10, 0.1)], rows)
    (ws / "c" / "out" / "plot.png").write_bytes(b"\x89PNG")
    items = {i["name"]: i for i in wb.build_index()}
    d = items["IDD_case.csv"]
    assert d["particle"] == "p" and d["energy"] == 100.0 and d["param"] == "c/case_rifi0.txt" and d["kind"] == "data"
    assert abs(d["r80"] - 5.9) < 1e-6 and d["peak"] == 5.5 and items["plot.png"]["kind"] == "image"
    assert (ws / ".workbench" / "index.json").exists()


def test_keep_awake_linux(ws, tmp_path, monkeypatch):
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "systemd-inhibit").write_text("#!/bin/sh\nexec sleep 30\n"); os.chmod(fake / "systemd-inhibit", 0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.setattr(wb.KeepAwake, "platform", staticmethod(lambda: "linux"))
    k = wb.KeepAwake(); k.start()
    assert k.active() and k.status()["method"] == "systemd-inhibit"
    k.stop()
    assert not k.active()


def test_keep_awake_wsl_command(ws, monkeypatch):
    calls = []
    class P:
        def __init__(self, args, **kw): calls.append(args)
        def poll(self): return None
        def terminate(self): pass
    monkeypatch.setattr(wb.KeepAwake, "platform", staticmethod(lambda: "wsl"))
    monkeypatch.setattr(wb.subprocess, "Popen", P)
    monkeypatch.setattr(wb.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "C:\\\\ws\\\\.workbench\\\\keepawake.flag"})())
    k = wb.KeepAwake(); k.start()
    import base64
    script = base64.b64decode(calls[0][-1]).decode("utf-16-le")
    assert calls[0][0] == "powershell.exe" and "SetThreadExecutionState(0x80000001)" in script and "keepawake.flag" in script
    assert "PowerCreateRequest" in script and "foreach($t in 1,3)" in script
    assert (ws / ".workbench" / "keepawake.flag").exists()
    k.start(display=True)   # switching the option restarts the helper with the display request
    script = base64.b64decode(calls[-1][-1]).decode("utf-16-le")
    assert len(calls) == 2 and "foreach($t in 0,1,3)" in script and "SetThreadExecutionState(0x80000003)" in script
    assert k.status()["method"] == "Windows power request, display on"
    k.stop()
    assert not (ws / ".workbench" / "keepawake.flag").exists()


def test_make_variants(ws):
    (ws / "c").mkdir()
    (ws / "c" / "base.txt").write_text('d:So/D/BeamEnergy = 100 MeV # energy\ns:Ge/P/Material = "G4_WATER"\n'
                                       's:Sc/A/OutputFile = "dose"\ni:So/D/NumberOfHistoriesInRun = 10\n')
    out = dict(wb.make_variants("c/base.txt", "d:So/D/BeamEnergy", ["70", "150.5 MeV"]))
    assert list(out) == ["c/base_70.txt", "c/base_150p5MeV.txt"]
    assert "d:So/D/BeamEnergy = 70 MeV # energy" in out["c/base_70.txt"] and 'OutputFile = "dose_70"' in out["c/base_70.txt"]
    assert "= 150.5 MeV" in out["c/base_150p5MeV.txt"]
    m = dict(wb.make_variants("c/base.txt", "Ge/P/Material", ["G4_PLEXIGLASS"], "{name}-{value}"))
    assert 's:Ge/P/Material = "G4_PLEXIGLASS"' in m["c/base-G4PLEXIGLASS.txt"]
    with pytest.raises(ValueError):
        wb.make_variants("c/base.txt", "So/D/Nope", ["1"])


def test_http_views_zip_variants(srv, ws):
    assert call(srv + "/api/views")[1] == {"views": []}
    assert call(srv + "/api/views", {"views": [{"name": "a", "pick": ["x.csv"]}]})[0] == 200
    assert call(srv + "/api/views")[1]["views"][0]["name"] == "a"
    (ws / "f.txt").write_text('d:So/D/BeamEnergy = 1 MeV\ns:Sc/A/OutputFile = "o"\n')
    code, r = call(srv + "/api/variants", {"src": "f.txt", "param": "So/D/BeamEnergy", "values": ["2", "3"]})
    assert code == 200 and r["written"] == ["f_2.txt", "f_3.txt"]
    import zipfile, io
    req = urllib.request.Request(srv + "/api/zip", data=json.dumps({"paths": ["f_2.txt", "f_3.txt"]}).encode(),
                                 headers={"X-Token": wb.TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        assert sorted(zipfile.ZipFile(io.BytesIO(resp.read())).namelist()) == ["f_2.txt", "f_3.txt"]


def test_queue_estimate(ws):
    for name, e in (("a.txt", 100), ("b.txt", 200), ("c.txt", 100)):
        (ws / name).write_text(f"d:So/D/BeamEnergy = {e} MeV\ni:So/D/NumberOfHistoriesInRun = 1000\n")
    jobs = [{"id": 1, "file": "a.txt", "binary": "t", "status": "done", "seconds": 100, "total": 1000, "energy": 100.0},
            {"id": 2, "file": "b.txt", "binary": "t", "status": "queued"},
            {"id": 3, "file": "c.txt", "binary": "t", "status": "queued"}]
    est = wb.queue_estimate(jobs)
    assert est["seconds"] == 300 and est["unknown"] == 0   # 200 MeV takes twice as long as 100 MeV
    assert wb.queue_estimate([{"id": 2, "file": "b.txt", "binary": "t", "status": "queued"}]) is None


def test_scan_include_exclude(ws):
    for d in ("a", "b", "b/old", "tools"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    for d in ("a", "b", "b/old", "tools", ""):
        (ws / d / "case.txt").write_text('s:Ge/X/Type = "TsBox"\n')
    wb.invalidate_cache()
    assert len(wb.list_param_files()) == 5
    wb.STATE["cfg"]["exclude"] = ["tools", "*/old"]; wb.invalidate_cache()
    assert sorted(wb.list_param_files()) == ["a/case.txt", "b/case.txt", "case.txt"]
    wb.STATE["cfg"]["include"] = ["b"]; wb.invalidate_cache()
    assert wb.list_param_files() == ["b/case.txt"]


def test_scope_per_tab(ws):
    for d in ("a", "b/sub"):
        (ws / d).mkdir(parents=True, exist_ok=True)
        (ws / d / "case.txt").write_text('s:Ge/X/Type = "TsBox"\n')
    (ws / "top.txt").write_text('s:Ge/X/Type = "TsBox"\n')
    wb.invalidate_cache()
    assert wb.list_param_files("b") == ["b/sub/case.txt"]
    assert len(wb.list_param_files("")) == 3
    assert wb.list_params("a")["files"] == ["a/case.txt"]
    assert wb.build_index("a") == [] or all(i["path"].startswith("a/") for i in wb.build_index("a"))
    with pytest.raises(ValueError):
        wb.scope_dir("missing")
    with pytest.raises(Exception):
        wb.scope_dir("../x")


def test_list_folders_nested(ws):
    for d in ("workspace/plan_peaks/spot_dist", "workspace/ba_rifi", "_to_delete/x", ".hidden"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    f = wb.list_folders()
    assert "workspace/plan_peaks" in f and "workspace/plan_peaks/spot_dist" in f
    assert not any(x.startswith("_to_delete") or x.startswith(".") for x in f)
    assert wb.list_param_files("workspace/plan_peaks") == []


# ------------------------------------------------------------------ caching and responsiveness
PARAM = 's:Ge/X/Type = "TsBox"\n'


class ReadCounter:
    """Wraps a file object and counts the characters handed out by read()."""
    total = 0
    def __init__(self, fh): self.fh = fh
    def read(self, *a):
        s = self.fh.read(*a); ReadCounter.total += len(s); return s
    def __enter__(self): return self
    def __exit__(self, *a): self.fh.close()
    def __getattr__(self, k): return getattr(self.fh, k)


def test_file_info_reads_only_the_start_of_other_text(ws, monkeypatch):
    (ws / "dump.txt").write_text("0.1 0.2 0.3\n" * 200000)   # a 2.4 MB text export, not a parameter file
    (ws / "case.txt").write_text(PARAM + "# padding\n" * 20000 + 's:Sc/A/OutputFile = "late"\n')
    ReadCounter.total = 0
    monkeypatch.setattr(wb, "open", lambda *a, **k: ReadCounter(open(*a, **k)), raising=False)
    assert wb.file_info(str(ws / "dump.txt"))["param"] is False
    assert ReadCounter.total <= wb.TXT_HEAD
    assert wb.file_info(str(ws / "case.txt"))["outs"] == ["late"]   # parameter files are still read to the end


def test_parsed_facts_survive_a_restart(ws, monkeypatch):
    (ws / "c").mkdir()
    for k in range(3): (ws / "c" / f"case{k}.txt").write_text(PARAM + f's:Sc/A/OutputFile = "o{k}"\n')
    assert len(wb.list_params()["files"]) == 3
    with open(ws / ".workbench" / "index.json") as fh: assert json.load(fh)["v"] == wb.PC_FORMAT
    wb._PC["root"] = None; wb.invalidate_cache()   # what a new process sees
    opened = []
    monkeypatch.setattr(wb, "open", lambda f, *a, **k: (opened.append(str(f)), open(f, *a, **k))[1], raising=False)
    assert len(wb.list_params()["files"]) == 3
    assert [f for f in opened if f.endswith(".txt")] == []


def test_soft_invalidation_answers_from_the_old_walk_and_refreshes(ws):
    (ws / "a.txt").write_text(PARAM); wb.invalidate_cache()
    assert wb.list_params()["files"] == ["a.txt"]
    (ws / "b.txt").write_text(PARAM)               # e.g. written by a run
    wb.invalidate_cache(soft=True)                 # what a finished job does
    r = wb.list_params()
    assert r["stale"] and r["files"] == ["a.txt"]  # answered at once
    deadline = time.time() + 5
    while wb._BG and time.time() < deadline: time.sleep(0.01)
    r = wb.list_params()
    assert r["files"] == ["a.txt", "b.txt"] and not r["stale"]


def test_soft_invalidation_of_the_index(ws):
    (ws / "a.png").write_bytes(b"x")
    assert [i["name"] for i in wb.index_for_request("")[0]] == ["a.png"]
    (ws / "b.png").write_bytes(b"x")
    wb.invalidate_cache(soft=True)
    items, stale = wb.index_for_request("")
    assert stale and [i["name"] for i in items] == ["a.png"]
    deadline = time.time() + 5
    while wb._BG and time.time() < deadline: time.sleep(0.01)
    items, stale = wb.index_for_request("")
    assert not stale and [i["name"] for i in items] == ["a.png", "b.png"]


def test_scoped_walk_cut_from_the_full_walk_matches_its_own_walk(ws):
    for d in ("a/x", "a/y", "b"):
        (ws / d).mkdir(parents=True); (ws / d / "c.txt").write_text(PARAM)
    (ws / "a" / "top.txt").write_text(PARAM)
    wb.STATE["cfg"]["exclude"] = ["y"]
    wb.invalidate_cache(); own = wb.list_param_files("a")
    wb.invalidate_cache(); wb.list_param_files(""); cut = wb.list_param_files("a")
    assert own == cut == ["a/top.txt", "a/x/c.txt"]


def test_walk_skips_links_that_leave_the_workspace(ws, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.txt").write_text(PARAM + 's:Sc/A/OutputFile = "x"\n')
    os.symlink(outside / "secret.txt", ws / "link.txt")
    (ws / "real.txt").write_text(PARAM)
    os.symlink(ws / "real.txt", ws / "inner.txt")
    wb.invalidate_cache()
    assert wb.list_param_files() == ["inner.txt", "real.txt"]


def test_index_classifies_maps_from_the_header_alone(ws):
    (ws / "m").mkdir()
    head = "# X in 2 bins of 1 cm\n# Y in 2 bins of 1 cm\n# Z in 2 bins  of 1 cm\n# DoseToMedium ( Gy ) : Sum\n"
    (ws / "m" / "d3.csv").write_text(head + "rows of a 3D grid are not needed for the index\n")
    item = wb.build_index()[0]
    assert item["kind"] == "data" and item["mode"] == "2d" and item["quantity"] == "DoseToMedium ( Gy )"


def test_ws_path_is_lexical_but_confined(ws):
    assert wb.ws_path("a/b.txt") == os.path.join(os.path.realpath(ws), "a", "b.txt")
    for bad in ("..", "../x", "a/../../x", "/etc/passwd"):
        with pytest.raises(ValueError):
            wb.ws_path(bad)


def test_prewarm_fills_the_caches(ws):
    (ws / "a.txt").write_text(PARAM); wb.invalidate_cache()
    wb.prewarm()
    assert wb._WALKS[""]["params"]["files"] == ["a.txt"] and wb.list_folders() == []


def test_http_write_is_visible_in_the_next_answer(srv, ws):
    (ws / "a.txt").write_text(PARAM)
    assert call(srv + "/api/params")[1]["files"] == ["a.txt"]
    assert call(srv + "/api/write", {"p": "b.txt", "text": PARAM})[0] == 200
    r = call(srv + "/api/params")[1]
    assert r["files"] == ["a.txt", "b.txt"] and not r["stale"]


def test_http_jobs_history_window_and_dequeue_all(srv, ws):
    wb.STATE["jobs"] = ([{"id": i, "file": "a.txt", "binary": "t", "status": "done"} for i in range(1, 51)] +
                        [{"id": i, "file": "a.txt", "binary": "t", "status": "queued"} for i in range(51, 301)])
    code, r = call(srv + "/api/jobs?hist=5")
    assert code == 200 and len(r["jobs"]) == 255 and r["finished"] == 50
    assert r["counts"] == {"done": 50, "queued": 250} and [j["id"] for j in r["jobs"][:6]] == [46, 47, 48, 49, 50, 51]
    rev = r["rev"]
    assert call(srv + "/api/dequeue", {"all": True})[1]["removed"] == 250
    r = call(srv + "/api/jobs?hist=0")[1]
    assert r["jobs"] == [] and r["counts"] == {"done": 50, "removed": 250} and r["rev"] > rev


def test_http_jobs_elapsed_of_the_running_job(srv, ws, monkeypatch):
    class Frozen(Clock):
        def localtime(self, t=None): return time.localtime(self.now if t is None else t)
        def strftime(self, fmt, t=None): return time.strftime(fmt, t or time.localtime(self.now))
    clock = Frozen(); monkeypatch.setattr(wb, "time", clock)
    wb.STATE["jobs"] = [{"id": 1, "file": "a.txt", "binary": "t", "status": "done", "start": "2026-01-01 09:00:00",
                         "end": "2026-01-01 10:05:06", "seconds": 3906, "t0": clock.now - 9000},
                        {"id": 2, "file": "a.txt", "binary": "t", "status": "running", "start": "2026-01-01 10:05:07",
                         "t0": clock.now - 754},
                        {"id": 3, "file": "b.txt", "binary": "t", "status": "queued", "queued": "2026-01-01 08:00:00"}]
    jobs = {j["id"]: j for j in call(srv + "/api/jobs")[1]["jobs"]}
    # the running job's time counts from t0 like "seconds" of a finished one; only the running job gets it
    assert jobs[2]["elapsed"] == 754 and jobs[2]["start"] == "2026-01-01 10:05:07"
    assert "elapsed" not in jobs[1] and jobs[1]["seconds"] == 3906 and "elapsed" not in jobs[3]
    wb.STATE["jobs"][1].pop("t0")   # still preparing its folder: no program runs, so no time yet
    assert "elapsed" not in call(srv + "/api/jobs")[1]["jobs"][1]


def test_http_outputs_of_a_case(srv, ws):
    (ws / "c" / "out").mkdir(parents=True)
    (ws / "c" / "case.txt").write_text(PARAM + 's:Sc/A/OutputFile = "IDD"\n')
    for f in ("out/IDD.csv", "IDD.csv", "out/IDD.bin", "out/other.csv"): (ws / "c" / f).write_text("x")
    r = call(srv + "/api/outputs", {"files": ["c/case.txt", "../x.txt"]})[1]["outputs"]
    assert r == {"c/case.txt": ["c/IDD.csv", "c/out/IDD.csv"], "../x.txt": []}


def test_http_file_cache_header(srv, ws):
    (ws / "a.png").write_bytes(b"\x89PNG")
    def cache_control(q):
        with urllib.request.urlopen(srv + "/file?p=a.png&token=" + wb.TOKEN + q) as r: return r.headers["Cache-Control"]
    assert cache_control("") == "no-store" and cache_control("&v=1730000000.5").startswith("private")


# ------------------------------------------------------------------ keep-awake during runs, restart, Ctrl+C
class Clock:
    """Stands in for the time module in the server, so a run of minutes takes no real time."""
    def __init__(self): self.now = 1_000_000.0
    def time(self): return self.now
    def sleep(self, s): self.now += s
    def strftime(self, fmt): return "2026-01-01 00:00:00"


@pytest.fixture
def fake_runs(ws, monkeypatch):
    """A WSL workbench whose TOPAS runs and keep-awake helper are fakes on a fake clock. Every run lasts 8 minutes."""
    clock = Clock(); flag = ws / ".workbench" / "keepawake.flag"
    seen = type("Seen", (), {"helpers": [], "runs": [], "ages": [], "clock": clock, "flag": flag})()
    class P:
        def __init__(self, args, **kw):
            self.args, self.pid, self.ended = args, 4242, False
            self.end = clock.now + 480
            (seen.helpers if args[0] == "powershell.exe" else seen.runs).append(self)
        def poll(self): return 0 if self.ended else None
        def terminate(self): self.ended = True
        def wait(self, timeout=None):
            # the real helper ends once the heartbeat file is older than 120 s; record its age whenever the run is looked at
            while True:
                seen.ages.append(clock.now - float(flag.read_text()) if flag.exists() else float("inf"))
                if clock.now >= self.end: return 0
                step = self.end - clock.now if timeout is None else timeout
                clock.now += step
                if timeout is not None: raise wb.subprocess.TimeoutExpired(self.args, timeout)
    monkeypatch.setattr(wb, "time", clock)
    monkeypatch.setattr(wb, "AWAKE", wb.KeepAwake())
    monkeypatch.setattr(wb.KeepAwake, "platform", staticmethod(lambda: "wsl"))
    monkeypatch.setattr(wb.subprocess, "Popen", P)
    monkeypatch.setattr(wb.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "C:\\ws\\.workbench\\keepawake.flag"})())
    for key in ("proc", "stop", "closing"): monkeypatch.setitem(wb.STATE, key, None if key == "proc" else False)
    wb.STATE["cfg"] = {"binaries": [{"name": "fake", "cmd": "/bin/true"}], "lang": "en", "toast": False}
    (ws / "a.txt").write_text("i:Run/NumberOfHistoriesInRun = 10\n")
    return seen


def queued(n):
    return [{"id": i, "file": "a.txt", "binary": "fake", "status": "queued"} for i in range(1, n + 1)]


def test_keep_awake_heartbeat_stays_fresh_during_a_long_run(fake_runs):
    wb.STATE["jobs"] = queued(1)
    wb.worker_step()
    assert wb.STATE["jobs"][0]["status"] == "done" and wb.STATE["jobs"][0]["seconds"] == 480
    # the helper looks every 15 s and ends at 120 s, so the file must never get near that age
    assert len(fake_runs.ages) > 10 and max(fake_runs.ages) < 60
    assert len(fake_runs.helpers) == 1 and wb.AWAKE.active()


def test_second_study_with_another_period_runs_on_its_own_pins(srv, ws, fake_runs):
    # study A (period 1.5 mm) is generated and run in the subfolder t43, then study B (2.0 mm) goes into the same folder
    rf = load_gen("ripple_filter")
    v = defaults(rf); v.update(energies="100", ions=["p"], variants=["pin4"])
    def study(lam, **kw):
        return call(srv + "/api/generate", {"id": "ripple_filter", "values": dict(v, period=lam), "folder": "cases", **kw})[1]
    def run():
        wb.STATE["jobs"] = [{"id": 1, "file": "cases/mess_p100_pin4.txt", "binary": "fake", "status": "queued", "subdir": "t43"}]
        wb.worker_step()
        assert wb.STATE["jobs"][0]["status"] == "done"
        name = re.search(r'InputFile\s*=\s*"(.+?)"', (ws / "cases" / "mess_p100_pin4.txt").read_text()).group(1) + ".stl"
        return name, (ws / "cases" / "t43" / name).read_bytes()
    a, b = rf.pins_stl(4.0, 1.5), rf.pins_stl(4.0, 2.0)
    assert a != b
    study(1.5)
    assert run()[1] == a
    r = study(2.0)                                      # without overwrite: the case stays, and so does the mesh it names
    assert r["skipped"] == ["mess_p100_pin4.txt"] and [n for n in r["written"] if n.endswith(".stl")]
    assert run()[1] == a
    study(2.0, overwrite=True)                          # with overwrite: the new case runs on the mesh of its period
    name, mesh = run()
    assert mesh == b and (ws / "cases" / name).read_bytes() == b


def test_run_renews_a_stale_copy_of_a_geometry_file(ws, fake_runs):
    (ws / "a.txt").write_text('i:Run/NumberOfHistoriesInRun = 10\ns:Ge/Pins/InputFile = "part"\n')
    (ws / "folder.stl").mkdir(); (ws / "t43" / "folder.stl").mkdir(parents=True)   # not a mesh: left alone
    for mesh in (b"old mesh", b"new mesh, written again under the same name", b"a third one"):
        if (ws / "part.stl").exists(): os.chmod(ws / "part.stl", 0o644)
        (ws / "part.stl").write_bytes(mesh)
        os.chmod(ws / "part.stl", 0o444)                # a read-only mesh gives a read-only copy, renewed all the same
        wb.STATE["jobs"] = [dict(queued(1)[0], subdir="t43")]
        wb.worker_step()
        assert wb.STATE["jobs"][0]["status"] == "done" and (ws / "t43" / "part.stl").read_bytes() == mesh


@pytest.mark.parametrize("n", [1, 3])
def test_keep_awake_holds_for_the_whole_queue_and_stops_when_it_is_empty(fake_runs, n):
    wb.STATE["jobs"] = queued(n)
    for _ in range(n):
        wb.worker_step()
        fake_runs.clock.sleep(0.5)
    assert [j["status"] for j in wb.STATE["jobs"]] == ["done"] * n and len(fake_runs.runs) == n
    assert len(fake_runs.helpers) == 1 and wb.AWAKE.active() and max(fake_runs.ages) < 60   # one helper for the busy period
    wb.worker_step()   # the queue is empty now
    assert not wb.AWAKE.active() and fake_runs.helpers[0].ended and not fake_runs.flag.exists()
    wb.worker_step()   # still empty: nothing more happens
    assert len(fake_runs.helpers) == 1
    assert (fake_runs.flag.parent / "keepawake.log").read_text().splitlines() == ["2026-01-01 00:00:00 stopped by the workbench"]


def test_keep_awake_switched_off_during_a_run_releases_the_helper(fake_runs, monkeypatch):
    wb.STATE["jobs"] = queued(1)
    real = wb.tend_awake; calls = []
    def tend():
        calls.append(1)
        if len(calls) == 3: wb.STATE["cfg"]["keep_awake"] = False
        real()
    monkeypatch.setattr(wb, "tend_awake", tend)
    wb.worker_step()
    assert fake_runs.helpers[0].ended and not fake_runs.flag.exists()


def write_jobs(ws, jobs):
    (ws / ".workbench").mkdir(exist_ok=True)
    (ws / ".workbench" / "jobs.json").write_text(json.dumps(jobs))


def stored_jobs(ws):
    return json.loads((ws / ".workbench" / "jobs.json").read_text())


@pytest.mark.parametrize("n", [1, 3])
def test_restart_keeps_waiting_jobs_waiting(ws, n):
    write_jobs(ws, [{"id": 1, "file": "a.txt", "binary": "t", "status": "done"}] +
                   [{"id": i, "file": "a.txt", "binary": "t", "status": "queued"} for i in range(2, 2 + n)])
    wb.load_jobs()
    assert [j["status"] for j in wb.STATE["jobs"]] == ["done"] + ["queued"] * n
    assert all("note" not in j and "restarts" not in j for j in wb.STATE["jobs"]) and wb.STATE["next_id"] == n + 2


def test_restart_requeues_the_running_job_once(ws):
    write_jobs(ws, [{"id": 7, "file": "a.txt", "binary": "t", "status": "running", "start": "2026-01-01 10:00:00", "t0": 1.0},
                    {"id": 8, "file": "b.txt", "binary": "t", "status": "queued"}])
    wb.load_jobs()
    first, second = wb.STATE["jobs"]
    assert first["status"] == "queued" and first["restarts"] == 1 and first["note"] == "re-queued after server restart"
    assert "start" not in first and second == {"id": 8, "file": "b.txt", "binary": "t", "status": "queued"}
    # on disk at once: a server that ends again before the next save must still find the count
    assert stored_jobs(ws)[0]["restarts"] == 1 and stored_jobs(ws)[0]["status"] == "queued"


def test_restart_gives_up_a_job_that_was_requeued_before(ws):
    write_jobs(ws, [{"id": 7, "file": "a.txt", "binary": "t", "status": "running"}, {"id": 8, "file": "b.txt", "binary": "t", "status": "queued"}])
    wb.load_jobs()
    wb.STATE["jobs"][0]["status"] = "running"; wb.save_jobs()   # the second attempt starts, then the server ends again
    wb.load_jobs()
    first, second = wb.STATE["jobs"]
    assert first["status"] == "aborted" and first["restarts"] == 1 and first["note"].startswith("aborted: the server ended twice")
    assert second["status"] == "queued" and stored_jobs(ws)[0]["status"] == "aborted"
    wb.load_jobs()
    assert wb.STATE["jobs"][0]["status"] == "aborted"   # and it stays so


def job_rows(ids, status):
    return [{"id": i, "file": "a.txt", "binary": "t", "status": status} for i in ids]


def test_restart_keeps_waiting_jobs_ahead_of_a_long_queue(ws):
    # 600 cases queued, 10 of them ran, then the server ends: the jobs 11 to 100 wait ahead of 500 later entries
    wb.STATE["jobs"] = job_rows(range(1, 11), "done") + job_rows(range(11, 601), "queued")
    wb.save_jobs(); wb.load_jobs()
    waiting = [j["id"] for j in wb.STATE["jobs"] if j["status"] == "queued"]
    assert waiting == list(range(11, 601)) and wb.STATE["next_id"] == 601


@pytest.mark.parametrize("n", [1, 3])
def test_saved_queue_keeps_active_jobs_and_shortens_only_the_history(ws, n):
    early = job_rows(range(1, n + 1), "held") + [{"id": n + 1, "file": "a.txt", "binary": "t", "status": "running"}]
    wb.STATE["jobs"] = early + job_rows(range(n + 2, n + 602), "done") + job_rows([n + 602], "queued")
    wb.save_jobs()
    saved = stored_jobs(ws)
    assert [j["id"] for j in saved if j["status"] != "done"] == list(range(1, n + 2)) + [n + 602]
    # the newest 500 finished jobs stay, in their old order, between the active ones
    assert [j["id"] for j in saved] == list(range(1, n + 2)) + list(range(n + 102, n + 603))
    assert len(wb.STATE["jobs"]) == n + 602   # the list in memory is not cut by a save


def test_a_save_that_fails_midway_leaves_the_old_queue_on_disk(ws, monkeypatch):
    wb.STATE["jobs"] = job_rows([1, 2], "queued")
    wb.save_jobs()
    wb.STATE["jobs"].append(job_rows([3], "queued")[0])
    def dump(obj, fh, **kw):
        fh.write('[{"id": 1, "fi')   # the server is killed while it writes
        raise KeyboardInterrupt
    monkeypatch.setattr(wb.json, "dump", dump)
    with pytest.raises(KeyboardInterrupt): wb.save_jobs()
    monkeypatch.undo()
    assert [j["id"] for j in stored_jobs(ws)] == [1, 2]
    wb.load_jobs()
    assert [j["status"] for j in wb.STATE["jobs"]] == ["queued", "queued"]


def test_save_still_writes_the_queue_when_the_file_cannot_be_moved_into_place(ws, monkeypatch):
    wb.STATE["jobs"] = job_rows([1], "queued")
    wb.save_jobs()
    def refuse(src, dst): raise PermissionError(13, "The process cannot access the file because it is being used by another process")
    monkeypatch.setattr(wb.os, "replace", refuse)   # Windows, while a reader holds jobs.json open
    wb.STATE["jobs"] = job_rows([1, 2], "queued")
    wb.save_jobs()
    assert [j["id"] for j in stored_jobs(ws)] == [1, 2]


@pytest.mark.parametrize("text", ['[{"id": 1, "fi', '{"id": 1}', ""])
def test_unreadable_queue_file_is_set_aside_and_named(ws, capsys, text):
    (ws / ".workbench").mkdir()
    (ws / ".workbench" / "jobs.json").write_text(text)
    wb.load_jobs()
    assert wb.STATE["jobs"] == [] and wb.STATE["next_id"] == 1
    err = capsys.readouterr().err
    assert "jobs.json" in err and "jobs.broken.json" in err and "starts empty" in err
    wb.STATE["jobs"] = job_rows([1], "queued"); wb.save_jobs()   # the next save must not write over the kept copy
    assert (ws / ".workbench" / "jobs.broken.json").read_text() == text


def test_missing_queue_file_starts_empty_without_a_message(ws, capsys):
    wb.load_jobs()
    assert wb.STATE["jobs"] == [] and capsys.readouterr().err == "" and not (ws / ".workbench" / "jobs.broken.json").exists()


def test_restart_note_reaches_the_api_and_the_mcp_record(srv, ws):
    from opentopas_workbench import mcp
    write_jobs(ws, [{"id": 7, "file": "a.txt", "binary": "t", "status": "running"}])
    wb.load_jobs()
    job = call(srv + "/api/jobs")[1]["jobs"][0]
    assert job["status"] == "queued" and job["restarts"] == 1 and job["note"] == "re-queued after server restart"
    assert mcp.job_brief(job)["note"] == "re-queued after server restart" and mcp.job_brief(job)["restarts"] == 1


def test_server_end_leaves_the_running_job_for_the_next_start(fake_runs, ws):
    wb.STATE["jobs"] = queued(2)
    wb.STATE["closing"] = True   # main() sets this before it stops the run
    wb.worker_step()
    assert [j["status"] for j in wb.STATE["jobs"]] == ["running", "queued"] and "end" not in wb.STATE["jobs"][0]
    wb.STATE["closing"] = False; wb.STATE["proc"] = None
    wb.load_jobs()
    assert [j["status"] for j in wb.STATE["jobs"]] == ["queued", "queued"] and wb.STATE["jobs"][0]["restarts"] == 1


def test_first_ctrl_c_during_a_run_only_warns(ws, monkeypatch):
    monkeypatch.setattr(wb.sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    for key in ("ctrl_c", "term"): monkeypatch.delitem(wb.STATE, key, raising=False)
    monkeypatch.setitem(wb.STATE, "proc", None)
    assert wb.ctrl_c_ends(100.0)                 # nothing runs: end at once
    wb.STATE["proc"] = object()
    assert not wb.ctrl_c_ends(200.0)             # a run would be lost: ask for a second one
    assert wb.ctrl_c_ends(202.5)                 # second one in time
    wb.STATE.pop("ctrl_c")
    assert not wb.ctrl_c_ends(300.0) and not wb.ctrl_c_ends(310.0)   # too late counts as a first one again
    wb.STATE["term"] = True
    assert wb.ctrl_c_ends(400.0)                 # kill or a closing terminal never waits
    wb.STATE["term"] = False; wb.STATE.pop("ctrl_c")
    monkeypatch.setattr(wb.sys, "stdin", type("Pipe", (), {"isatty": lambda self: False})())
    assert wb.ctrl_c_ends(500.0)                 # no terminal, nobody to ask


# ------------------------------------------------------------------ code comparison (task 3375, step 3)
def bragg_csv(path, peak_mm, head, plateau=1.0):
    """A depth curve with a plateau of `plateau`, a peak of 5 x plateau at peak_mm and a Gaussian fall-off of 1 mm,
    so that R80 = peak_mm + sqrt(ln 1.25) mm. 1000 bins of 0.05 mm."""
    import math
    rows = []
    for k in range(1000):
        z = (k + 0.5) * 0.05
        y = plateau * (1 + 4 * math.exp(-((z - peak_mm) / 1.5) ** 2)) if z <= peak_mm else 5 * plateau * math.exp(-((z - peak_mm) / 1.0) ** 2)
        rows.append(f"0, 0, {k}, {y:.8g}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head + ["# X in 1 bin of 20 cm", "# Y in 1 bin of 20 cm", "# Z in 1000 bins of 0.005 cm",
                                      "# DoseToMedium ( Gy ) : Sum"] + rows) + "\n")


def topas_head(v): return [f"# TOPAS Version: {v}", "# Results for scorer: IDD"]


def fluka_head(seed): return ["# FLUKA (converter), case c", "# FLUKA Version: 4-5.2", "# Histories: 1000", f"# Seed: {seed}",
                              "# Results for scorer: IDD"]


R80_OFF = 0.4724   # sqrt(ln 1.25)


@pytest.fixture
def cmp_ws(ws):
    # OpenTOPAS 4.3 in t43, TOPAS 3.9 named topas39, FLUKA named fluka; two seeds each, a case without and with a filter
    for case, p in (("rifi0", 30.0), ("t4", 27.0)):
        for s, d in ((1, 0.0), (2, 0.02)):
            bragg_csv(ws / "t43" / f"IDD_p63_{case}_s{s}.csv", p + d, topas_head("4.3"))
            bragg_csv(ws / "fl" / f"IDD_p63_{case}_s{s}_fluka.csv", p - 0.05 + d, fluka_head(100 + s))
        bragg_csv(ws / "t39" / f"IDD_p63_{case}_topas39.csv", p + (0.1 if case == "t4" else 0.0), topas_head("3.9"))
    return ws


def cmp_paths(ws): return sorted(str(p.relative_to(ws)).replace(os.sep, "/") for p in ws.rglob("*.csv"))


def test_case_key_drops_only_the_own_code_and_seed():
    ot, t39, fl = {"code": "OpenTOPAS", "version": "4.3"}, {"code": "TOPAS", "version": "3.9"}, {"code": "FLUKA", "version": "4-5.2"}
    assert wb.case_key("IDD_c_s1.csv", ot) == wb.case_key("IDD_c_s2_fluka.csv", fl) == wb.case_key("IDD_c_topas39.csv", t39) == "IDD_c"
    assert wb.case_key("IDD_c088_t4_t43_seed3.csv", ot) == "IDD_c088_t4"   # t4 is a filter, t43 the version
    assert wb.case_key("IDD_c088_t3_fluka4.csv", fl) == "IDD_c088_t3"
    assert wb.case_key("IDD_c_fluka.csv", ot) == "IDD_c_fluka"              # a FLUKA token in a TOPAS result is no code of its own
    assert wb.case_key("fluka.csv", fl) == "fluka"                            # never an empty case
    # a patch part in the version, and a bare number that is a case token, not a code (review of step 3)
    assert wb.case_key("IDD_c_t39.csv", {"code": "TOPAS", "version": "3.9.1"}) == "IDD_c"
    assert wb.case_key("IDD_c_t43.csv", {"code": "OpenTOPAS", "version": "4.3.0"}) == "IDD_c"
    assert wb.case_key("IDD_c_fluka45.csv", fl) == wb.case_key("IDD_c_f45.csv", fl) == "IDD_c"
    assert wb.case_key("IDD_E_39.csv", t39) == wb.case_key("IDD_E_39.csv", ot) == "IDD_E_39"
    assert wb.case_key("IDD_c_t4.csv", {"code": "OpenTOPAS", "version": "4"}) == "IDD_c_t4"


def test_code_compare_groups_cases_and_gives_deltas_against_the_reference(cmp_ws):
    r = wb.code_compare(cmp_paths(cmp_ws), base_tag="rifi0")
    assert r["codes"] == ["FLUKA 4-5.2", "OpenTOPAS 4.3", "TOPAS 3.9"] and r["ref"] == "OpenTOPAS 4.3" and not r["skipped"]
    cases = {c["case"]: c for c in r["cases"]}
    assert set(cases) == {"IDD_p63_rifi0", "IDD_p63_t4"} and cases["IDD_p63_t4"]["base"] == "IDD_p63_rifi0"
    rows = {w["code"]: w for w in cases["IDD_p63_t4"]["rows"]}
    assert [w["code"] for w in cases["IDD_p63_t4"]["rows"]][0] == "OpenTOPAS 4.3"   # the reference first
    ot, fl, t39 = rows["OpenTOPAS 4.3"], rows["FLUKA 4-5.2"], rows["TOPAS 3.9"]
    assert ot["runs"] == 2 and fl["seeds"] == [101, 102] and t39["runs"] == 1 and t39["r80_sd"] is None
    assert ot["r80"] == pytest.approx(27.01 + R80_OFF, abs=0.01) and ot["r80_sd"] == pytest.approx(0.02 / 2 ** 0.5, abs=0.003)
    assert fl["d_r80"] == pytest.approx(-0.05, abs=0.005) and t39["d_r80"] == pytest.approx(0.09, abs=0.005)
    assert abs(fl["d_bpw80"]) < 0.005 and abs(fl["d_peak_plateau"]) < 0.01 and "d_r80" not in ot
    # filter shift R80(rifi0) - R80(t4) per code: 3 mm, TOPAS 3.9 0.1 mm less
    assert ot["shift"] == pytest.approx(3.0, abs=0.005) and fl["shift"] == pytest.approx(3.0, abs=0.005)
    assert t39["shift"] == pytest.approx(2.9, abs=0.005) and abs(ot["broadening"]) < 0.005
    assert "shift" not in {w["code"]: w for w in cases["IDD_p63_rifi0"]["rows"]}["FLUKA 4-5.2"]
    # the difference curve: FLUKA 0.05 mm short, so below the reference on the distal edge, zero on the plateau
    d = {c["code"]: c for c in cases["IDD_p63_t4"]["diff"]}
    assert set(d) == {"FLUKA 4-5.2", "TOPAS 3.9"}
    fx, fy = d["FLUKA 4-5.2"]["x"], d["FLUKA 4-5.2"]["y"]
    at = lambda z: fy[min(range(len(fx)), key=lambda i: abs(fx[i] - z))]
    assert abs(at(4.0)) < 0.1 and at(27.0 + R80_OFF) < -2


def test_code_compare_takes_the_chosen_reference_and_skips_what_it_cannot_compare(cmp_ws):
    (cmp_ws / "mess.csv").write_text("0 1\n1 2\n2 1\n")                      # a measurement names no code
    r = wb.code_compare(cmp_paths(cmp_ws) + ["../outside.csv", "nope.csv"], ref="FLUKA 4-5.2", base_tag="")
    assert r["ref"] == "FLUKA 4-5.2" and all(c["base"] is None for c in r["cases"])
    assert {s["path"] for s in r["skipped"]} == {"mess.csv", "../outside.csv", "nope.csv"}
    rows = {w["code"]: w for w in r["cases"][0]["rows"]}
    assert rows["OpenTOPAS 4.3"]["d_r80"] == pytest.approx(0.05, abs=0.005) and "shift" not in rows["FLUKA 4-5.2"]
    assert wb.code_compare([])["cases"] == [] and wb.code_compare([])["ref"] is None


def test_seed_mean_curve_leaves_out_depths_a_seed_does_not_cover(cmp_ws):
    # every t4 curve gets a flat background of 1, so there is dose behind the peak; the second OpenTOPAS seed ends at
    # 35 mm. Beyond it the OpenTOPAS mean is seed 1 alone; counting the missing depths as 0 would halve it there.
    for p in cmp_ws.rglob("IDD_p63_t4*.csv"):
        out = []
        for l in p.read_text().splitlines():
            if l.startswith("#"): out.append(l); continue
            i, j, k, v = l.split(", ")
            if p.name == "IDD_p63_t4_s2.csv" and int(k) >= 700: continue
            out.append(f"{i}, {j}, {k}, {float(v) + 1:.8g}")
        if p.name == "IDD_p63_t4_s2.csv": out = [l.replace("1000 bins", "700 bins") for l in out]
        p.write_text("\n".join(out) + "\n")
    r = wb.code_compare(cmp_paths(cmp_ws), base_tag="")
    case = next(c for c in r["cases"] if c["case"] == "IDD_p63_t4")
    assert {w["code"]: w for w in case["rows"]}["OpenTOPAS 4.3"]["runs"] == 2
    d = {c["code"]: c for c in case["diff"]}["FLUKA 4-5.2"]
    far = [v for x, v in zip(d["x"], d["y"]) if x > 36]
    assert far and all(abs(v) < 1 for v in far)


def test_http_compare(srv, cmp_ws):
    code, r = call(srv + "/api/compare", {"paths": cmp_paths(cmp_ws), "ref": "TOPAS 3.9", "base": "rifi0"})
    assert code == 200 and r["ref"] == "TOPAS 3.9" and len(r["cases"]) == 2
    code, r = call(srv + "/api/compare", {"paths": cmp_paths(cmp_ws), "base": None})
    assert code == 200 and r["base_tag"] == "" and all(c["base"] is None for c in r["cases"])


def _media_block(css, query):
    """Body of the first @media rule with this query, matched by braces (the rules inside have braces of their own)."""
    i = css.index("@media " + query + "{") + len("@media " + query + "{"); depth = 1; j = i
    while depth:
        depth += {"{": 1, "}": -1}.get(css[j], 0); j += 1
    return css[i:j - 1]


def test_runs_tab_fits_a_phone_screen():
    # Task 2717: at 420 px the Runs tab must not scroll sideways and queue paths must not break per letter. The layout is
    # proven by screenshots; this pins the rules that carry it, so a later edit that drops one fails here.
    import re
    css = wb.PAGE.split("<style>", 1)[1].split("</style>", 1)[0]
    split = re.search(r"^\.split\{([^}]*)\}", css, re.M).group(1)
    assert "min-width:0" in split   # a grid item defaults to min-width:auto, which lets a wide table widen the page
    assert ".split{grid-template-columns:minmax(0,1fr)}" in _media_block(css, "(max-width:980px)")
    narrow = _media_block(css, "(max-width:720px)")
    tdf = re.search(r"td\.f\{([^}]*)\}", narrow).group(1)
    assert "overflow-wrap:normal" in tdf and "word-break:normal" in tdf and "max-width:none" in tdf
    assert "break-word" not in tdf and "anywhere" not in tdf and "break-all" not in tdf
    # the only break points those cells get: <wbr> after each /, every name in a span that does not wrap
    assert '.split("/").map(s=>`<span class="pseg">${esc(s)}</span>`).join("/<wbr>")' in wb.PAGE
    assert re.search(r"^\.pseg\{white-space:nowrap\}", css, re.M)


# ------------------------------------------------------------------ Geant4 warnings
def g4_block(code="Run10035", origin="G4MTRunManager::InitializeEventLoop()", text="Event modulo is reduced to 1 to distribute events to all threads.",
             end="*** This is just a warning message. ***", mark="WWWW"):
    return (f"\n-------- {mark} ------- G4Exception-START -------- {mark} -------\n*** G4Exception : {code}\n      issued by : {origin}\n"
            f"{text}\n{end}\n-------- {mark} -------- G4Exception-END --------- {mark} -------\n\n")


G4_KEPT = [
    g4_block(code="GeomNav1002", origin="G4Navigator::ComputeStep()", text="Track stuck or not moving."),          # another warning
    g4_block(code="Run0035", origin="G4RunManager::Initialize()", text="Geometry is not set.",
             end="*** Fatal Exception *** core dump ***", mark="EEEE"),                                              # an error
    g4_block(end="*** Fatal Exception *** core dump ***", mark="EEEE"),                                             # the code, but not as a warning
    g4_block(end="*** Event Must Be Aborted ***"),                                                                  # the code, another severity
    g4_block(origin="TsSequenceManager::Run()"),                                                                    # the code, another origin
    g4_block(text="Event modulo is reduced to 1 to distribute events to all threads.\nG4WT3 > a line of a worker"),  # foreign line inside
]


def g4_filtered(text, chunk=None):
    f = wb.G4Filter(); data = text.encode()
    parts = [data] if chunk is None else [data[i:i + chunk] for i in range(0, len(data), chunk)]
    return (b"".join(f.feed(p) for p in parts) + f.finish()).decode(), f.counts


def test_g4_filter_drops_only_the_known_warning():
    text = "head\n" + g4_block() + "Run 1 done\n" + "".join(k + f"line {i}\n" for i, k in enumerate(G4_KEPT)) + g4_block() + g4_block() + "tail\n"
    out, counts = g4_filtered(text)
    assert counts == {"Run10035": 3}
    assert out == "head\nRun 1 done\n" + "".join(k + f"line {i}\n" for i, k in enumerate(G4_KEPT)) + "tail\n"
    assert "Fatal Exception" in out and "GeomNav1002" in out


@pytest.mark.parametrize("n", [1, 3])
def test_g4_filter_counts(n):
    out, counts = g4_filtered("a\n" + g4_block() * n + "b\n")
    assert out == "a\nb\n" and counts == {"Run10035": n}


def test_g4_filter_leaves_a_log_without_blocks_alone():
    text = "a\n\n\nb\r\n\nno line end"
    assert g4_filtered(text) == (text, {})


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 64, 100, 257])
def test_g4_filter_block_split_across_chunks(chunk):
    text = "head\n" + g4_block() + "mid\n" + G4_KEPT[0] + G4_KEPT[5] + g4_block() + "tail"
    assert g4_filtered(text, chunk) == g4_filtered(text)
    assert g4_filtered(text, chunk)[1] == {"Run10035": 2}


def test_g4_filter_keeps_an_unfinished_block():
    cut = g4_block().split("*** This is just")[0]
    assert g4_filtered("a\n" + cut) == ("a\n" + cut, {})                     # the stream ended inside the block
    out, counts = g4_filtered("a\n" + cut + g4_block() + "b\n")              # a new block starts before the first one ended
    assert out == "a\n" + cut + "\nb\n" and counts == {"Run10035": 1}   # the empty line before it was already taken for the open block
    long = g4_block(text="\n".join(f"Event modulo is reduced to {i} to distribute events to all threads." for i in range(40)))
    assert g4_filtered(long) == (long, {})                                   # too long to be the known warning


def test_g4_filter_passes_a_long_line_without_end(monkeypatch):
    monkeypatch.setattr(wb, "G4_LINE_MAX", 100)
    f = wb.G4Filter()
    assert f.feed(b"x" * 101) == b"x" * 101 and f.finish() == b""


def test_g4_summary_names_code_and_count():
    assert wb.g4_summary({}) == ""
    assert wb.g4_summary({"Run10035": 2624}) == "# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 2624 times\n"
    assert wb.g4_summary({"Run10035": 2624}, "de") == "# Geant4-Warnung Run10035 (Event modulo reduced to 1) 2624-mal ausgeblendet\n"


@pytest.fixture
def topas_stub(ws, monkeypatch):
    """A program that prints what a TOPAS run with three short runs prints, and one queued job for it."""
    body = "Run 0 starts\n" + g4_block() * 3 + G4_KEPT[0] + "History: 10\nExecution done\n"
    (ws / "out.txt").write_text(body)
    stub = ws / "stub.sh"; stub.write_text(f'#!/bin/sh\ncat "{ws / "out.txt"}"\n'); stub.chmod(0o755)
    (ws / "a.txt").write_text("i:Run/NumberOfHistoriesInRun = 10\n")
    for key in ("proc", "stop", "closing"): monkeypatch.setitem(wb.STATE, key, None if key == "proc" else False)
    monkeypatch.setattr(wb, "AWAKE", wb.KeepAwake())
    wb.STATE["cfg"] = {"binaries": [{"name": "stub", "cmd": str(stub)}], "lang": "en", "toast": False, "keep_awake": False}
    wb.STATE["jobs"] = [{"id": 1, "file": "a.txt", "binary": "stub", "status": "queued"}]
    return body


def test_run_writes_a_filtered_log_with_summary_and_count(topas_stub, ws, srv):
    wb.worker_step()
    job = wb.STATE["jobs"][0]
    log = (ws / ".workbench" / "logs" / "job00001.log").read_text()
    head, _, rest = log.partition("# cwd: " + str(ws) + "\n")
    assert rest == "Run 0 starts\n" + G4_KEPT[0] + "History: 10\nExecution done\n# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 3 times\n"
    assert job["status"] == "done" and job["g4_hidden"] == {"Run10035": 3}
    assert not any("Run10035" in h for h in job["hints"])
    from opentopas_workbench import mcp
    shown = call(srv + "/api/jobs")[1]["jobs"][0]
    assert shown["g4_hidden"] == {"Run10035": 3} and mcp.job_brief(shown, full=True)["g4_hidden"] == {"Run10035": 3}
    assert call(srv + "/api/log?p=.workbench/logs/job00001.log")[1]["text"].endswith("hidden 3 times\n")


def test_run_with_the_filter_off_writes_the_raw_log(topas_stub, ws, srv):
    assert call(srv + "/api/config", {"g4_filter": False})[1]["cfg"]["g4_filter"] is False
    wb.STATE["jobs"][0]["g4_hidden"] = {"Run10035": 9}   # left from an earlier, filtered attempt of the same job
    wb.worker_step()
    job = wb.STATE["jobs"][0]
    log = (ws / ".workbench" / "logs" / "job00001.log").read_text()
    assert log.endswith(topas_stub) and log.count("Run10035") == 3 and job["status"] == "done" and "g4_hidden" not in job
    assert call(srv + "/api/log?p=.workbench/logs/job00001.log")[1]["text"].count("Run10035") == 3
    assert call(srv + "/api/config", {"g4_filter": True})[1]["cfg"]["g4_filter"] is True
    shown = call(srv + "/api/log?p=.workbench/logs/job00001.log")[1]["text"]                         # an older raw log, shown filtered
    assert "G4Exception : Run10035" not in shown and "GeomNav1002" in shown and shown.endswith("hidden 3 times\n")


def test_filter_setting_defaults_to_on_and_is_stored(ws):
    wb.load_cfg()
    assert wb.STATE["cfg"]["g4_filter"] is True and wb.g4_enabled()
    wb.STATE["cfg"]["g4_filter"] = False; wb.save_cfg(); wb.load_cfg()
    assert wb.STATE["cfg"]["g4_filter"] is False and not wb.g4_enabled()


def test_log_tail_of_an_old_log_reaches_past_the_warnings(ws):
    log = ws / "old.log"
    log.write_text("# head\nRun 0 starts\n" + g4_block() * 400 + "Execution done\n")   # about 120 kB of warnings
    assert wb.log_tail(str(log)) == "# head\nRun 0 starts\nExecution done\n# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 400 times\n"
    wb.STATE["cfg"]["g4_filter"] = False
    assert len(wb.log_tail(str(log))) == wb.LOG_TAIL and "Run 0 starts" not in wb.log_tail(str(log))


def test_g4_filter_keeps_every_other_byte():
    assert g4_filtered(g4_block().replace("\n", "\r\n") + "b\r\n") == ("b\r\n", {"Run10035": 1})       # Windows line ends
    assert g4_filtered("a\n  \t\n" + g4_block().strip("\n") + "\n   \nb\n")[0] == "a\n  \t\n   \nb\n"   # only empty lines go with a block
    task = g4_block(origin="G4TaskRunManager::InitializeEventLoop()", text="Event modulo is reduced to 1 (was 3) to distribute events to all threads.")
    assert g4_filtered("a\n" + task + "b\n") == ("a\nb\n", {"Run10035": 1})                             # the wording of the task run manager


@pytest.mark.parametrize("chunk", [None, 1, 37, 150, 4096])
def test_g4_filter_long_line_before_a_block(chunk, monkeypatch):
    monkeypatch.setattr(wb, "G4_LINE_MAX", 100)
    text = "x" * 150 + g4_block() + "next\n" + "y" * 300 + "\n" + G4_KEPT[0] + "-------- WWWW ------- G4Exception-START -------- WWWW -------\n" + "z" * 300 + "\nend"
    out, counts = g4_filtered(text, chunk)
    assert out == text.replace(g4_block(), "\n") and counts == {"Run10035": 1}   # the line end of the long line stays


def test_log_pump_reads_on_when_the_log_cannot_be_written(topas_stub, ws, monkeypatch):
    """A log that cannot be written must not end the run: the program still gets rid of all its output and ends by itself."""
    stub = ws / "stub.sh"
    stub.write_text(f'#!/bin/sh\ni=0\nwhile [ $i -lt 300 ]; do cat "{ws / "out.txt"}"; i=$((i+1)); done\necho finished > "{ws / "finished"}"\n')
    class Full:
        def __init__(self, fh): self.fh = fh
        def write(self, data):
            if b"Run 0" in data: raise OSError(28, "No space left on device")
            return self.fh.write(data)
        def __getattr__(self, k): return getattr(self.fh, k)
        def __enter__(self): return self
        def __exit__(self, *a): self.fh.close()
    real = open
    monkeypatch.setattr(wb, "open", lambda p, *a, **k: Full(real(p, *a, **k)) if str(p).endswith("job00001.log") and "wb" in a else real(p, *a, **k), raising=False)
    wb.worker_step()
    job = wb.STATE["jobs"][0]
    assert (ws / "finished").exists() and job["status"] == "done" and job["rc"] == 0   # about 220 kB of output, more than a pipe holds
    assert "No space left" in job["log_error"]


def test_log_keeps_the_output_when_the_filter_fails(topas_stub, ws, monkeypatch):
    (ws / "out.txt").write_text("first\n" + g4_block() + "second\n")
    def broken(self, data): raise RuntimeError("boom")
    monkeypatch.setattr(wb.G4Filter, "feed", broken)
    wb.worker_step()
    job = wb.STATE["jobs"][0]
    log = (ws / ".workbench" / "logs" / "job00001.log").read_text()
    assert "first\n" + g4_block() + "second\n" in log and job["status"] == "done"
    assert job["log_error"] == "filter: boom" and "g4_hidden" not in job


def test_log_pump_counts_nothing_after_the_summary(ws):
    """Output that arrives after the queue went on is thrown away, so the job field cannot differ from the line in the log."""
    r, w = os.pipe(); job = {}
    with open(ws / "pump.log", "wb") as log:
        pump = wb.LogPump(os.fdopen(r, "rb", 0), log, wb.G4Filter(), job)
        pump.end()
        os.write(w, g4_block().encode() + b"late\n"); os.close(w)
        pump.start(); pump.join(10)
    assert not pump.is_alive() and job == {} and (ws / "pump.log").read_bytes() == b""


def test_summary_starts_on_its_own_line(topas_stub, ws):
    (ws / "out.txt").write_text(g4_block() + "no line end")
    wb.worker_step()
    log = (ws / ".workbench" / "logs" / "job00001.log").read_text()
    assert log.endswith("no line end\n# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 1 times\n")


def test_log_tail_that_begins_inside_a_block(ws):
    log = ws / "old.log"
    log.write_text("# head\n" + g4_block() * 3000 + "Execution done\n")   # more warnings than the window reads
    assert log.stat().st_size > wb.LOG_WINDOW and wb.log_tail(str(log)).startswith("Execution done\n# Geant4 warning Run10035 (Event modulo reduced to 1) hidden 1")


# ------------------------------------------------------------------ run plan, live progress, runtime model, queue overview
T0 = 1_800_000_000.0   # the frozen clock of these tests


@pytest.fixture
def clock(monkeypatch):
    c = {"t": T0}
    monkeypatch.setattr(wb.time, "time", lambda: c["t"])
    wb.LIVE.clear(); wb._MODEL.update(key=None, fits={})
    yield c
    wb.LIVE.clear(); wb._MODEL.update(key=None, fits={})


def stamp(t): return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def steps_input(values, extra=""):
    n = len(values)
    return (f"i:Tf/NumberOfSequentialTimes = {n}\nd:Tf/TimelineEnd = {n} ms\ns:Tf/Spot/Function = \"Step\"\n"
            f"dv:Tf/Spot/Times = {n} {' '.join(str(k + 1) for k in range(n))} ms\n"
            f"iv:Tf/Spot/Values = {n} {' '.join(map(str, values))}\n"
            "i:So/Beam/NumberOfHistoriesInRun = Tf/Spot/Value\n" + extra)


@pytest.mark.parametrize("values,kind", [([500], "plain"), ([100, 200, 300], "steps")])
def test_run_plan_adds_up_the_spots_of_a_time_feature(values, kind):
    plan = wb.run_plan(steps_input(values, "i:Ts/NumberOfThreads = 4\ni:Ts/ShowHistoryCountAtInterval = 0\n"), per_run=True)
    assert (plan["hist"], plan["runs"], plan["kind"]) == (sum(values), len(values), kind)
    assert plan["per_run"] == values and plan["threads"] == 4 and plan["silent"] is True


def test_run_plan_samples_the_timeline_as_topas_does():
    # TOPAS sets Tf/TimelineEnd to Tf/TimelineStart when an input leaves it unset, so every run happens at the start
    no_end = steps_input([100, 200, 300]).replace("d:Tf/TimelineEnd = 3 ms\n", "")
    assert "TimelineEnd" not in no_end
    plan = wb.run_plan(no_end, per_run=True)
    assert (plan["hist"], plan["runs"], plan["kind"], plan["per_run"]) == (300, 3, "steps", [100, 100, 100])
    plan = wb.run_plan(steps_input([100, 200, 300]), per_run=True)   # runs at 0, 1 and 2 ms
    assert (plan["hist"], plan["per_run"]) == (600, [100, 200, 300])
    plan = wb.run_plan("d:Tf/TimelineStart = 1.5 ms\n" + no_end, per_run=True)
    assert (plan["hist"], plan["per_run"]) == (600, [200, 200, 200])


def test_run_plan_wraps_an_integer_step_at_its_last_time_as_topas_does():
    # TOPAS wraps the time of an integer step at its last Times entry and ignores RepetitionInterval there
    # (parameter/TsIntegerFromTimeFeatureStep.cc, GetIntegerValue)
    no_end = steps_input([100, 200, 300]).replace("d:Tf/TimelineEnd = 3 ms\n", "")
    plan = wb.run_plan("d:Tf/TimelineStart = 3 ms\n" + no_end, per_run=True)   # at the last time: back to the first
    assert (plan["hist"], plan["per_run"]) == (300, [100, 100, 100])
    plan = wb.run_plan("d:Tf/TimelineStart = 4.5 ms\n" + no_end, per_run=True)   # past it: 4.5 ms wraps to 1.5 ms
    assert (plan["hist"], plan["per_run"]) == (600, [200, 200, 200])
    four = steps_input([100, 200, 300]).replace("NumberOfSequentialTimes = 3", "NumberOfSequentialTimes = 4") \
        .replace("TimelineEnd = 3 ms", "TimelineEnd = 4 ms")   # runs at 0, 1, 2 and 3 ms
    plan = wb.run_plan(four, per_run=True)
    assert (plan["hist"], plan["runs"], plan["per_run"]) == (700, 4, [100, 200, 300, 100])
    plan = wb.run_plan(steps_input([100, 200, 300], "d:Tf/Spot/RepetitionInterval = 2 ms\n"), per_run=True)
    assert (plan["hist"], plan["per_run"]) == (600, [100, 200, 300])
    zero = steps_input([100]).replace("dv:Tf/Spot/Times = 1 1 ms", "dv:Tf/Spot/Times = 1 0 ms")
    assert wb.run_plan(zero, per_run=True)["hist"] is None   # TOPAS would never leave its wrap loop


def test_run_plan_of_a_plain_input_and_of_several_sources():
    plan = wb.run_plan("i:So/A/NumberOfHistoriesInRun = 10\ni:So/B/NumberOfHistoriesInRun = 5\ni:Ts/ShowHistoryCountAtInterval = 100\n")
    assert plan == {"hist": 10, "runs": 1, "kind": "plain", "threads": 1, "silent": False}
    assert wb.run_plan('s:Ge/X/Type = "TsBox"\n')["hist"] is None


def test_run_plan_follows_an_include_chain(ws):
    (ws / "sub").mkdir()
    (ws / "sub" / "base.txt").write_text("i:So/Beam/NumberOfHistoriesInRun = 7\ni:Ts/NumberOfThreads = 8\n")
    (ws / "sub" / "mid.txt").write_text("includeFile = base.txt\ni:So/Beam/NumberOfHistoriesInRun = 70\n")
    top = "includeFile = sub/mid.txt\ni:Ts/NumberOfThreads = 2\n"
    plan = wb.run_plan(top, str(ws))
    assert (plan["hist"], plan["threads"], plan["kind"]) == (70, 2, "plain")   # the including file wins
    assert wb.run_plan("includeFile = sub/gone.txt\n", str(ws))["hist"] is None


def test_run_plan_reads_the_phase_space_header(ws):
    (ws / "beam.header").write_text("TOPAS ASCII Phase Space\n\nNumber of Original Histories: 1000\n"
                                    "Number of Original Histories that Reached Phase Space: 800\nNumber of Scored Particles: 900\n")
    src = 's:So/P/Type = "PhaseSpace"\ns:So/P/PhaseSpaceFileName = "beam"\n'
    assert wb.run_plan(src, str(ws))["hist"] == 800 and wb.run_plan(src, str(ws))["kind"] == "phsp"
    assert wb.run_plan(src + "i:So/P/PhaseSpaceMultipleUse = 3\n", str(ws))["hist"] == 2400
    assert wb.run_plan(src + 'b:So/P/PhaseSpaceIncludeEmptyHistories = "True"\n', str(ws))["hist"] == 1000
    assert wb.run_plan(src.replace("beam", "missing"), str(ws))["hist"] is None   # no header: unknown, not zero


def test_run_plan_random_time_mode():
    plan = wb.run_plan(steps_input([100, 200, 300], 'b:Tf/RandomizeTimeDistribution = "True"\ni:So/Beam/NumberOfHistoriesInRandomJob = 5000\n'))
    assert (plan["kind"], plan["hist"], plan["runs"]) == ("random", 5000, 5000)


def test_log_signal(tmp_path):
    log = tmp_path / "job.log"
    assert wb.log_signal(str(log)) == {"run": None, "hist": None, "started": False, "complete": False, "last": ""}
    log.write_text("# header\nPhysics tables built\n")
    sig = wb.log_signal(str(log))
    assert sig["started"] is False and sig["last"] == "Physics tables built"
    log.write_text("G4WT0 > Begin processing for Run: 0, History: 0\nG4WT1 > Begin processing for Run: 2, History: 0\n"
                   "G4WT0 > Begin processing for Run: 1, History: 40\n")
    sig = wb.log_signal(str(log))
    assert (sig["run"], sig["hist"], sig["started"], sig["complete"]) == (2, 0, True, False)
    log.write_text("Physics tables built\nTOPAS run sequence complete.\n")   # a silent run: only its end shows
    sig = wb.log_signal(str(log))
    assert sig["run"] is None and sig["started"] and sig["complete"]


def step_job(ws, values, warned=None, log_text="Physics tables built\n"):
    (ws / "steps.txt").write_text(steps_input(values, "i:Ts/ShowHistoryCountAtInterval = 0\n"))
    (ws / "job.log").write_text(log_text)
    job = {"id": 7, "file": "steps.txt", "binary": "t", "status": "running", "log": "job.log", "t0": T0 - 60,
           "total": sum(values), "runs": len(values), "kind": "steps", "silent": True}
    if warned: job["g4_hidden"] = {"Run10035": warned}
    return job


def test_live_info_counts_steps_from_the_run_warnings(ws, clock):
    job = step_job(ws, [100, 200, 300])
    lv = wb.live_info(job)
    assert lv["phase"] == "init" and "frac" not in lv and "eta" not in lv and lv["runs"] == 3 and lv["silent"] is True
    clock["t"] += 10; job["g4_hidden"] = {"Run10035": 2}   # the second run has begun: the first 100 histories are done
    lv = wb.live_info(job)
    assert lv["phase"] == "run" and lv["step"] == 2 and lv["done"] == 100 and lv["frac"] == pytest.approx(1 / 6)
    assert "eta" not in lv   # the first sign at the moment it shows gives no rate yet, and never an end "now"
    clock["t"] += 20; job["g4_hidden"] = {"Run10035": 3}
    lv = wb.live_info(job)
    assert lv["step"] == 3 and lv["done"] == 300 and lv["frac"] == pytest.approx(0.5)
    assert lv["eta"] == 30 and lv["rate"] == pytest.approx(10.0)   # 200 histories in 20 s, 300 left
    clock["t"] += 1000   # no further sign: the share stays below 1 and the end stays ahead
    lv = wb.live_info(job)
    assert lv["frac"] == wb.LIVE_CAP and lv["eta"] >= 0 and lv["phase"] == "run"


def test_live_info_with_one_step_and_with_run_numbers_in_the_log(ws, clock):
    job = step_job(ws, [500], log_text="G4WT0 > Begin processing for Run: 0, History: 250\n")
    lv = wb.live_info(job)   # first poll finds the run under way: the whole time of the job counts
    assert lv["phase"] == "run" and "step" not in lv and lv["done"] == 250 and lv["eta"] == 60
    wb.LIVE.clear()
    job = step_job(ws, [100, 200, 300], log_text="G4WT0 > Begin processing for Run: 0, History: 0\nG4WT0 > Begin processing for Run: 1, History: 0\n")
    lv = wb.live_info(job)
    assert lv["step"] == 2 and lv["done"] == 100
    (ws / "job.log").write_text("TOPAS run sequence complete.\n")
    assert wb.live_info(job)["phase"] == "output"


def test_fit_runtime():
    assert wb.fit_runtime([]) is None
    a, b, c = wb.fit_runtime([(100, 1, 1000)])   # one job: the rule of three on the weight
    assert (a, b) == (0, 0) and c == pytest.approx(0.1)
    rows = [(30 + 2 * r + 0.01 * w, r, w) for r, w in ((1, 1000), (10, 1000), (50, 8000), (200, 3000), (400, 20000), (5, 500))]
    a, b, c = wb.fit_runtime(rows)
    assert (a, b, c) == pytest.approx((30, 2, 0.01), rel=1e-6)
    a, b, c = wb.fit_runtime([(10 + 3 * r, r, 0) for r in (1, 5, 20, 80)])   # no histories known: time from the runs alone
    assert c == 0 and (a, b) == pytest.approx((10, 3), rel=1e-6)
    assert min(wb.fit_runtime([(100, 1, 1000), (90, 5, 1000), (40, 9, 1000)])) >= 0   # no term may shorten a run


def queue_jobs(ws, n_wait):
    """One finished and one running job in arc/, n_wait waiting ones in pdd/, all of the same size; a finished job of
    an earlier queue that must not count."""
    for d in ("arc", "pdd"): (ws / d).mkdir(exist_ok=True)
    names = ["arc/a.txt", "arc/b.txt"] + [f"pdd/w{k}.txt" for k in range(n_wait)] + ["arc/old.txt"]
    for name in names: (ws / name).write_text("d:So/D/BeamEnergy = 100 MeV\ni:So/D/NumberOfHistoriesInRun = 1000\n")
    size = {"binary": "t", "total": 1000, "energy": 100.0, "runs": 1, "threads": 1}
    jobs = [dict(size, id=1, file="arc/old.txt", status="done", seconds=100, queued=stamp(T0 - 9000), end=stamp(T0 - 8000)),
            dict(size, id=2, file="arc/a.txt", status="done", seconds=100, queued=stamp(T0 - 500), end=stamp(T0 - 250)),
            dict(size, id=3, file="arc/b.txt", status="running", queued=stamp(T0 - 500), t0=T0 - 40)]
    return jobs + [{"id": 4 + k, "file": f"pdd/w{k}.txt", "binary": "t", "status": "queued", "queued": stamp(T0 - 400)} for k in range(n_wait)]


@pytest.mark.parametrize("n_wait", [1, 3])
def test_queue_overview_per_folder(ws, clock, n_wait):
    ov, per = wb.queue_overview(queue_jobs(ws, n_wait))
    tot = ov["total"]
    assert (tot["n"], tot["done"], tot["failed"], tot["unknown"]) == (2 + n_wait, 1, 0, 0)   # the old queue's job is left out
    assert tot["left"] == 60 + 100 * n_wait and tot["finish"] == T0 + tot["left"] and tot["overdue"] == 0
    arc, pdd = ov["groups"]   # the folder that ends first comes first
    assert (arc["name"], arc["n"], arc["done"], arc["running"], arc["finish"]) == ("arc", 2, 1, 1, T0 + 60)
    assert (pdd["name"], pdd["n"], pdd["done"], pdd["finish"]) == ("pdd", n_wait, 0, T0 + 60 + 100 * n_wait)
    assert arc["share"] == pytest.approx(0.7) and pdd["share"] == 0
    assert per[3] == {"est": 100, "left": 60, "share": 0.4, "estimated": True}
    assert all(per[4 + k] == {"est": 100, "estimated": True} for k in range(n_wait))


def test_queue_overview_overdue_and_measured(ws, clock):
    jobs = queue_jobs(ws, 1)
    jobs[2]["t0"] = T0 - 130   # past its estimate of 100 s
    ov, per = wb.queue_overview(jobs)
    assert per[3]["overdue"] == 30 and per[3]["left"] == 0 and ov["total"]["overdue"] == 30
    assert ov["total"]["finish"] == T0 + 100 and all(g["finish"] >= T0 for g in ov["groups"])   # never before now
    jobs[2].update(eta=15, progress=0.9)   # the run reports progress: measured, not estimated
    ov, per = wb.queue_overview(jobs)
    assert "overdue" not in per[3] and "estimated" not in per[3] and ov["total"]["left"] == 115 and ov["total"]["estimated"] == 1
    for j in jobs[3:]: j["status"] = "done"; j["seconds"] = 90; j["end"] = stamp(T0 - 10)
    jobs[2]["t0"] = T0 - 500; del jobs[2]["eta"]
    ov, per = wb.queue_overview(jobs)   # only the overdue job is left: the end is now, and the overdue time is named
    assert ov["total"]["finish"] == T0 and ov["total"]["overdue"] > 0
    done = [g for g in ov["groups"] if g["name"] == "pdd"][0]
    assert done["finish"] is None and ov["groups"][-1] is done
    assert wb.queue_overview([j for j in jobs if j["status"] == "done"]) == (None, {})


def test_queue_overview_without_a_finished_job(ws, clock):
    jobs = [j for j in queue_jobs(ws, 3) if j["status"] != "done"]
    ov, per = wb.queue_overview(jobs)
    assert ov["total"]["unknown"] == 4 and ov["total"]["left"] == 0 and per == {}


def test_http_jobs_sends_plan_overview_and_live_status(srv, ws, clock):
    jobs = queue_jobs(ws, 3)
    (ws / "job.log").write_text("Physics tables built\n"); jobs[2]["log"] = "job.log"
    wb.STATE["jobs"] = jobs
    r = call(srv + "/api/jobs")[1]
    assert r["now"] == T0 and r["overview"]["total"]["finish"] == T0 + 360
    assert [(g["name"], g["n"], g["done"]) for g in r["overview"]["groups"]] == [("arc", 2, 1), ("pdd", 3, 0)]
    by = {j["id"]: j for j in r["jobs"]}
    assert by[3]["plan"] == {"est": 100, "left": 60, "share": 0.4, "estimated": True} and by[4]["plan"]["est"] == 100
    assert by[3]["live"]["phase"] == "init" and by[3]["live"]["runs"] == 1 and "plan" not in by[2]
    assert r["queue_eta"]["seconds"] == 360 and r["queue_eta"]["finish"] == time.strftime("%H:%M", time.localtime(T0 + 360))


def test_mcp_overview_brief(ws, clock):
    from opentopas_workbench import mcp
    assert mcp.overview_brief(None) is None
    ov, _ = wb.queue_overview(queue_jobs(ws, 3))
    b = mcp.overview_brief(ov)
    assert [g["folder"] for g in b["folders"]] == ["arc", "pdd"] and "folder" not in b["total"]
    assert b["total"]["n"] == 5 and b["total"]["left"] == 360 and b["total"]["estimated_jobs"] == 4
    assert b["total"]["finish"] == time.strftime("%Y-%m-%d %H:%M", time.localtime(T0 + 360))
    assert json.dumps(b)   # plain JSON for the MCP client


@pytest.mark.parametrize("log_text,counts", [("Physics tables built\n", (9, 12)),
                                             ("G4WT0 > Begin processing for Run: 7, History: 0\n", (0, 0))])
def test_live_info_never_past_the_end_when_signs_outrun_the_plan(ws, clock, log_text, counts):
    # more Run10035 warnings, or a higher run number, than the plan has runs: the plan is wrong, the job is not done
    job = step_job(ws, [100, 100, 100, 100], log_text=log_text)
    for c in counts:
        if c: job["g4_hidden"] = {"Run10035": c}
        clock["t"] += 10
        lv = wb.live_info(job)
        assert 0 <= lv["frac"] < 1 and lv["step"] == 4 and lv.get("eta", 0) >= 0


def test_jobs_folder_line():
    from opentopas_workbench import mcp
    g = {"folder": "a", "n": 1, "done": 0, "failed": 0, "left": 0, "unknown": 1, "finish": "2026-11-12 20:00"}
    assert mcp.folder_line(g) == "folder   a: 0 of 1, 1 without estimate"   # no end time "now" for an unknown job
    g.update(unknown=0, left=600, finish="2026-11-12 20:10")
    assert mcp.folder_line(g) == "folder   a: 0 of 1, ends about 20:10"
    g.update(overdue=125, folder="")
    assert mcp.folder_line(g) == "folder   .: 0 of 1, overdue by 2 min"


# ------------------------------------------------------------------ review findings of the merge (task 4509)
def test_a_cache_of_the_format_before_the_run_plan_is_read_again(ws):
    """index.json of format 5 has no runs, threads, or kind and counts the histories of a step input once."""
    p = ws / "steps.txt"; p.write_text(steps_input([100, 200, 300], "i:Ts/NumberOfThreads = 4\n"))
    st = p.stat()
    (ws / ".workbench").mkdir(exist_ok=True)
    old = {"param": True, "outs": [], "names": [], "part": None, "energy": None, "total": None, "hist": 100, "seed": None, "etot": None}
    (ws / ".workbench" / "index.json").write_text(json.dumps({"v": 5, "txt": {"steps.txt": [st.st_mtime_ns, st.st_size, old]}, "data": {}}))
    wb._PC["root"] = None; wb.invalidate_cache()   # what a new process sees
    info = wb.file_info(str(p))
    assert (info["hist"], info["runs"], info["threads"], info["kind"]) == (600, 3, 4, "steps")


def test_http_queue_end_waits_beside_a_held_job(srv, ws):
    """A held job is not in the overview: with the only running job unknown, the queue has no end time yet."""
    (ws / "a.txt").write_text(PARAM)
    wb.STATE["jobs"] = [{"id": 1, "file": "a.txt", "binary": "t", "status": "running", "start": stamp(time.time()), "t0": time.time()},
                        {"id": 2, "file": "a.txt", "binary": "t", "status": "held"}]
    r = call(srv + "/api/jobs")[1]
    assert r["overview"]["total"]["unknown"] == 1 and r["queue_eta"] is None
