import pytest


def pytest_addoption(parser):
    parser.addoption("--require-all", action="store_true", help="Fail on skipped tests, including during collection.")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if session.config.getoption("--require-all") and reporter and reporter.stats.get("skipped"):
        reporter.write_line("A required test was skipped.")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
