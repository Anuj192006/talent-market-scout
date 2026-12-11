"""Test setup: no test may reach the network or use real API quota."""

import os
import tempfile

# Must run before `scout` is imported: settings are read at import time.
os.environ["SCOUT_CACHE_DIR"] = tempfile.mkdtemp(prefix="scout-test-")
os.environ["SCOUT_LLM_CACHE"] = "false"
os.environ["SCOUT_ADZUNA_MIN_INTERVAL"] = "0"
os.environ.setdefault("ADZUNA_APP_ID", "test")
os.environ.setdefault("ADZUNA_APP_KEY", "test")

import httpx  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Tests must not call the network")

    monkeypatch.setattr(httpx, "get", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)
