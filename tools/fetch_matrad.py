#!/usr/bin/env python3
"""Download the public matRad machines (GPL, not kept in this repository) that tests/test_machines.py reads.

CI runs it with MATRAD_BASEDATA as the destination. It prints every URL with its HTTP status, so a red run
names the file and the cause, and it retries what a short throttle or outage answers (429, 5xx, no connection).
A file already present (restored by the CI cache) is kept, so a cache hit downloads nothing.

    python tools/fetch_matrad.py --dest DIR [NAME ...]
"""
import argparse, os, sys, time, urllib.error, urllib.request

# matRad at a fixed commit: a moving branch could change the machines under the tests
COMMIT = "008bfd7c2e8d5101912262a33adea5ef867d7f25"
BASE = f"https://raw.githubusercontent.com/e0404/matRad/{COMMIT}/matRad/basedata"
NAMES = ("protons_Generic", "carbon_Generic")
TRIES = 4
RETRY = {408, 429, 500, 502, 503, 504}


def fetch(url, path, delay):
    """Download url to path; returns None on success, else the cause of the last try."""
    for n in range(1, TRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            print(f"  try {n}: HTTP {r.status}, {len(data)} bytes", flush=True)
            # write beside, then rename: a broken download must leave no file for the cache to keep
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return None
        except urllib.error.HTTPError as e:
            cause, again = f"HTTP {e.code} {e.reason}", e.code in RETRY
        except (urllib.error.URLError, OSError) as e:
            cause, again = f"no answer ({getattr(e, 'reason', e)})", True
        print(f"  try {n}: {cause}", flush=True)
        if not again or n == TRIES:
            return cause
        time.sleep(delay * 2 ** (n - 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", required=True, help="folder for the .mat files (MATRAD_BASEDATA)")
    ap.add_argument("--base", default=BASE, help="base URL (a local server in the tests)")
    ap.add_argument("--delay", type=float, default=5, help="seconds before the first retry, doubled after each")
    ap.add_argument("names", nargs="*", default=list(NAMES))
    a = ap.parse_args(argv)
    os.makedirs(a.dest, exist_ok=True)
    failed = []
    for name in a.names:
        path, url = os.path.join(a.dest, f"{name}.mat"), f"{a.base}/{name}.mat"
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            print(f"{name}.mat: cached, {os.path.getsize(path)} bytes", flush=True)
            continue
        print(f"{name}.mat: {url}", flush=True)
        cause = fetch(url, path, a.delay)
        if cause:
            failed.append(f"{name}.mat ({cause}) from {url}")
    for f in failed:
        print(f"FAILED: {f}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
