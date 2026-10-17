"""Browser regression tests for the What-if tab.

Range sliders clamp and snap their value to min/max/step, so a slider that cannot hold the assessed
input (e.g. BMI 55 on a 15-50 slider, age 52.5 on a step-1 slider) used to report a scenario change
the user never made. These tests run the real dashboard in headless Chromium against the real API.

Chromium is found via $DIASENSE_CHROME, PATH, or the Playwright browser cache; the tests are skipped
if none of them launches (e.g. missing libnss3 — `sudo apt install libnss3 libasound2t64`). The browser is driven over the Chrome DevTools Protocol with `websockets`
(installed by uvicorn[standard]), so no extra test dependency is needed.
"""
import glob
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

from diasense import config as C


def _runs(binary) -> bool:
    try:
        return subprocess.run([binary, "--version"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _find_chrome():
    """First Chromium that actually launches (a binary with missing shared libraries is skipped)."""
    candidates = [os.environ.get("DIASENSE_CHROME")]
    candidates += [shutil.which(n) for n in ("chrome-headless-shell", "chromium", "chromium-browser", "google-chrome")]
    cache = Path.home() / ".cache" / "ms-playwright"
    for pattern in ("chromium_headless_shell-*/*/chrome-headless-shell", "chromium-*/chrome-linux*/chrome"):
        candidates += sorted(glob.glob(str(cache / pattern)), reverse=True)
    return next((c for c in candidates if c and _runs(c)), None)


CHROME = _find_chrome()
pytestmark = [
    pytest.mark.skipif(not (C.ARTIFACTS / "deployment.json").exists(), reason="model artifacts not trained"),
    pytest.mark.skipif(CHROME is None, reason="no runnable Chromium found (set DIASENSE_CHROME)"),
]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CDP:
    """Minimal Chrome DevTools Protocol client for one page session."""

    def __init__(self, ws):
        self.ws = ws
        self.next_id = 0
        self.session = None

    def send(self, method, params=None, timeout=30):
        self.next_id += 1
        msg = {"id": self.next_id, "method": method, "params": params or {}}
        if self.session:
            msg["sessionId"] = self.session
        self.ws.send(json.dumps(msg))
        deadline = time.time() + timeout
        while True:
            reply = json.loads(self.ws.recv(timeout=max(deadline - time.time(), 0.1)))
            if reply.get("id") == self.next_id:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]

    def js(self, expression):
        res = self.send("Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in res:
            raise AssertionError(res["exceptionDetails"].get("exception", {}).get("description") or res["exceptionDetails"])
        return res["result"].get("value")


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


WAIT = """const wait = async (cond, ms = 15000) => { const t = Date.now();
  while (!cond()) { if (Date.now() - t > ms) throw new Error("timed out waiting for " + cond); await new Promise(r => setTimeout(r, 25)); } };"""

BASE = {"age": 52, "gender": "Female", "bmi": 31.5, "hypertension": 0, "heart_disease": 0,
        "smoking_history": "never", "HbA1c_level": 6.1, "blood_glucose_level": 145}
SLIDERS = {"bmi": ("#wi_bmi", "#o_bmi"), "age": ("#wi_age", "#o_age"),
           "HbA1c_level": ("#wi_hba", "#o_hba"), "blood_glucose_level": ("#wi_glu", "#o_glu")}


def assess_and_open_whatif(page, inputs):
    """Load the dashboard, assess `inputs` through the form, open the What-if tab, and return its state."""
    page.send("Page.navigate", {"url": page.base_url + "/"})
    return page.js(f"""(async () => {{ {WAIT}
      await wait(() => document.readyState === "complete" && document.getElementById("health").classList.contains("ok"));
      const inputs = {json.dumps(inputs)}, f = document.getElementById("assessForm");
      for (const [k, v] of Object.entries(inputs)) {{
        const el = f.elements[k];
        if (el.type === "checkbox") el.checked = !!v; else el.value = v;
      }}
      document.getElementById("assessBtn").click();
      await wait(() => state.result || !document.getElementById("formError").hidden);
      if (!state.result) throw new Error("assess failed: " + document.getElementById("formError").textContent);
      showTab("whatif");
      await wait(() => state.wiScenario);
      const sliders = {json.dumps(SLIDERS)}, out = {{}};
      for (const [k, [s, o]] of Object.entries(sliders))
        out[k] = {{ slider: +document.querySelector(s).value, output: document.querySelector(o).textContent }};
      const cells = [...document.querySelectorAll("#wiCompare .v")].map(e => e.textContent);
      return {{ inputs: state.inputs, changes: scenarioChanges(), scenario: state.wiScenario, sliders: out, cells }};
    }})()""")


@pytest.mark.parametrize("field,value", [
    ("bmi", 55),                     # above the old 15-50 slider range
    ("age", 52.5),                   # off the old step-1 grid
    ("age", 0.5),                    # below the old slider minimum of 1
    ("blood_glucose_level", 142),    # off the old step-5 grid
], ids=["bmi-55", "age-52.5", "age-0.5", "glucose-142"])
def test_whatif_preserves_assessed_value(page, field, value):
    r = assess_and_open_whatif(page, {**BASE, field: value})
    assert r["inputs"][field] == value
    assert r["sliders"][field]["slider"] == value, "slider clamped/snapped the assessed value"
    assert float(r["sliders"][field]["output"]) == value, "slider label does not show the assessed value"
    assert r["changes"] == {}, f"untouched sliders produced scenario changes: {r['changes']}"
    assert r["scenario"][field] == value
    assert {k: r["scenario"][k] for k in r["inputs"]} == r["inputs"]
    original, scenario, change = r["cells"]
    assert original == scenario and change in ("+0.0 pp", "−0.0 pp")


def test_whatif_slider_move_is_still_a_change(page):
    """Positive control: a real user move must still be sent as a scenario change."""
    assess_and_open_whatif(page, {**BASE, "bmi": 55, "age": 52.5, "blood_glucose_level": 142})
    r = page.js(f"""(async () => {{ {WAIT}
      const s = document.getElementById("wi_bmi");
      s.value = 40; s.dispatchEvent(new Event("input", {{ bubbles: true }}));
      await wait(() => state.wiScenario && state.wiScenario.bmi === 40);
      return {{ changes: scenarioChanges(), scenario: state.wiScenario,
                cells: [...document.querySelectorAll("#wiCompare .v")].map(e => e.textContent) }};
    }})()""")
    assert r["changes"] == {"bmi": 40}
    assert r["scenario"]["age"] == 52.5 and r["scenario"]["blood_glucose_level"] == 142
    assert r["cells"][0] != r["cells"][1]
