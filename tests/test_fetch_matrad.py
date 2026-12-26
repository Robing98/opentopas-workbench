"""tools/fetch_matrad.py, the CI download of the public matRad machines, against a local HTTP server.

CI once failed with a bare curl exit 22 that named neither the file nor the HTTP status (run 51773084553):
the download must say both, retry a short throttle, and keep a file that the cache restored.
"""
import http.server, importlib.util, os, sys, threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fetch_matrad", os.path.join(HERE, "..", "tools", "fetch_matrad.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


@pytest.fixture
def server():
    """Serves a script of answers per path: each request takes the next one, the last one repeats."""
    plan, hits = {}, []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            answers = plan.get(self.path, [404])
            code = answers.pop(0) if len(answers) > 1 else answers[0]
            body = b"MATLAB 5.0 MAT-file" if code == 200 else b"no"
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", plan, hits
    srv.shutdown()


def run(base, dest, names, capsys):
    rc = F.main(["--base", base, "--dest", str(dest), "--delay", "0", *names])
    return rc, capsys.readouterr().out


def test_missing_file_names_the_file_and_the_status(server, tmp_path, capsys):
    base, plan, _ = server
    plan["/protons_Generic.mat"] = [200]
    rc, out = run(base, tmp_path, ["protons_Generic", "carbon_Generic"], capsys)
    assert rc == 1
    assert "carbon_Generic.mat" in out and "HTTP 404" in out and f"{base}/carbon_Generic.mat" in out
    assert (tmp_path / "protons_Generic.mat").is_file()
    assert not (tmp_path / "carbon_Generic.mat").exists(), "a failed download must leave no file for the cache to keep"


def test_a_short_throttle_is_retried(server, tmp_path, capsys):
    base, plan, hits = server
    plan["/protons_Generic.mat"] = [429, 503, 200]
    rc, out = run(base, tmp_path, ["protons_Generic"], capsys)
    assert rc == 0, out
    assert hits.count("/protons_Generic.mat") == 3
    assert "HTTP 429" in out and "HTTP 503" in out and "HTTP 200" in out


def test_a_lasting_throttle_fails_after_the_retries(server, tmp_path, capsys):
    base, plan, hits = server
    plan["/protons_Generic.mat"] = [503]
    rc, out = run(base, tmp_path, ["protons_Generic"], capsys)
    assert rc == 1 and "HTTP 503" in out
    assert hits.count("/protons_Generic.mat") == F.TRIES


def test_a_404_is_not_retried(server, tmp_path, capsys):
    base, _, hits = server
    rc, _ = run(base, tmp_path, ["protons_Generic"], capsys)
    assert rc == 1 and hits == ["/protons_Generic.mat"]


def test_a_file_restored_by_the_cache_is_not_downloaded(server, tmp_path, capsys):
    base, _, hits = server
    (tmp_path / "protons_Generic.mat").write_bytes(b"MATLAB 5.0 MAT-file")
    rc, out = run(base, tmp_path, ["protons_Generic"], capsys)
    assert rc == 0 and hits == [] and "cached" in out


def test_ci_uses_the_pinned_commit_and_both_machines():
    ci = open(os.path.join(HERE, "..", ".github", "workflows", "ci.yml"), encoding="utf-8").read()
    assert F.COMMIT in F.BASE and "tools/fetch_matrad.py" in ci
    assert f"matrad-{F.COMMIT[:8]}" in ci, "the cache key must change with the matRad commit"
    assert F.NAMES == ("protons_Generic", "carbon_Generic")
