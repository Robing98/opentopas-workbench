"""`pytest --no-skips`: a run in which a test was skipped fails and names each skip.

A test that needs a package or a file skips itself where that is missing, and `pytest -q` shows only an `s`.
CI runs with this option, so a package that the workflow forgot to install turns the job red.
"""
import pytest

SKIPS = []


def pytest_addoption(parser):
    parser.addoption("--no-skips", action="store_true", help="fail the run when a test or a test module was skipped")


def _note(report):
    # an expected failure (xfail) is reported as skipped too, and is none
    if report.skipped and not hasattr(report, "wasxfail"):
        why = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        SKIPS.append(f"{report.nodeid}: {why}")


def pytest_collectreport(report): _note(report)


def pytest_runtest_logreport(report): _note(report)


def pytest_sessionfinish(session, exitstatus):
    if session.config.getoption("--no-skips") and SKIPS and exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, config):
    if config.getoption("--no-skips") and SKIPS:
        terminalreporter.section(f"{len(SKIPS)} skipped, none allowed (--no-skips)", red=True)
        for line in SKIPS: terminalreporter.line(line)
