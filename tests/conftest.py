"""Fixtures for the browser tests: a live API server and a headless Chromium page (see tests/web_helpers.py)."""
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    import uvicorn
    from diasense.api import app
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started:
        assert time.time() < deadline, "uvicorn did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def page(server_url):
    from tests.web_helpers import CDP, CHROME
    profile = tempfile.mkdtemp(prefix="diasense-chrome-")
    proc = subprocess.Popen([CHROME, "--headless", "--remote-debugging-port=0", f"--user-data-dir={profile}",
                             "--no-first-run", "--no-default-browser-check", "--disable-gpu", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port_file = Path(profile) / "DevToolsActivePort"
        deadline = time.time() + 20
        while not (port_file.exists() and len(port_file.read_text().splitlines()) >= 2):
            assert proc.poll() is None and time.time() < deadline, "Chromium did not start"
            time.sleep(0.05)
        port, path = port_file.read_text().splitlines()[:2]
        from websockets.sync.client import connect
        with connect(f"ws://127.0.0.1:{port}{path}", max_size=None) as ws:
            cdp = CDP(ws)
            target = cdp.send("Target.createTarget", {"url": "about:blank"})["targetId"]
            cdp.session = cdp.send("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
            cdp.send("Network.enable")
            # Keep the test hermetic: the page degrades gracefully without Chart.js / web fonts.
            cdp.send("Network.setBlockedURLs",
                     {"urls": ["*fonts.googleapis.com*", "*fonts.gstatic.com*", "*cdnjs.cloudflare.com*"]})
            cdp.base_url = server_url
            yield cdp
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)
