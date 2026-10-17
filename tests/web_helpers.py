"""Shared helpers for the browser tests: find Chromium, drive it over the Chrome DevTools Protocol.

Chromium is found via $DIASENSE_CHROME, PATH, or the Playwright browser cache; browser tests are skipped
if none of them launches (e.g. missing libnss3 — `sudo apt install libnss3 libasound2t64`). The browser is
driven with `websockets` (installed by uvicorn[standard]), so no extra test dependency is needed.
"""
import glob
import json
import os
import shutil
import subprocess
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
BROWSER_MARKS = [
    pytest.mark.skipif(not (C.ARTIFACTS / "deployment.json").exists(), reason="model artifacts not trained"),
    pytest.mark.skipif(CHROME is None, reason="no runnable Chromium found (set DIASENSE_CHROME)"),
]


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


WAIT = """const wait = async (cond, ms = 15000) => { const t = Date.now();
  while (!cond()) { if (Date.now() - t > ms) throw new Error("timed out waiting for " + cond); await new Promise(r => setTimeout(r, 25)); } };"""

BASE = {"age": 52, "gender": "Female", "bmi": 31.5, "hypertension": 0, "heart_disease": 0,
        "smoking_history": "never", "HbA1c_level": 6.1, "blood_glucose_level": 145}
SLIDERS = {"bmi": ("#wi_bmi", "#o_bmi"), "age": ("#wi_age", "#o_age"),
           "HbA1c_level": ("#wi_hba", "#o_hba"), "blood_glucose_level": ("#wi_glu", "#o_glu")}
LABS = ("HbA1c_level", "blood_glucose_level")


def fresh(page, hash_=""):
    """Load the app with an empty session (this tab's sessionStorage cleared)."""
    page.send("Page.navigate", {"url": page.base_url + "/"})
    page.js(f"(async () => {{ {WAIT} await wait(() => document.readyState === 'complete' && typeof route === 'function'); }})()")
    page.js("sessionStorage.clear(); window.__old = 1;")
    page.send("Page.navigate", {"url": page.base_url + "/?fresh=" + str(time.time()) + hash_})
    page.js(f"""(async () => {{ {WAIT}
      await wait(() => window.__old === undefined && document.readyState === "complete" && typeof route === "function"); }})()""")


def enter_as_guest(page):
    fresh(page)
    page.js(f"""(async () => {{ {WAIT}
      document.getElementById("enterBtn").click(); await wait(() => !document.getElementById("view-login").hidden);
      document.getElementById("guestBtn").click(); await wait(() => !document.getElementById("view-app").hidden && state.step === "patient");
    }})()""")


def assess(page, inputs):
    """Patient information (and, if lab values are given, the exploratory lab-value model) through the forms."""
    stage1 = {k: v for k, v in inputs.items() if k not in LABS}
    labs = {k: inputs[k] for k in LABS if k in inputs}
    page.js(f"""(async () => {{ {WAIT}
      const fill = (f, vals) => {{ for (const [k, v] of Object.entries(vals)) {{ const el = f.elements[k];
        if (el.type === "checkbox") el.checked = !!v; else el.value = v; }} }};
      go("patient"); await wait(() => state.step === "patient");
      fill(document.getElementById("patientForm"), {json.dumps(stage1)});
      document.getElementById("assessBtn").click();
      await wait(() => (state.result && state.step === "stage1") || !document.getElementById("formError").hidden);
      if (state.step !== "stage1") throw new Error("assess failed: " + document.getElementById("formError").textContent);
      const labs = {json.dumps(labs)};
      if (Object.keys(labs).length) {{
        go("stage2"); await wait(() => state.step === "stage2");
        fill(document.getElementById("labForm"), labs);
        document.getElementById("labBtn").click();
        await wait(() => (state.result.stage2 && state.inputs.HbA1c_level === labs.HbA1c_level) || !document.getElementById("labError").hidden);
        if (!state.result.stage2) throw new Error("lab model failed: " + document.getElementById("labError").textContent);
      }}
    }})()""")


def assess_and_open_whatif(page, inputs):
    """Guest entry, assess `inputs`, open What-if (lab-value model if lab values were given); return its state."""
    enter_as_guest(page)
    assess(page, inputs)
    stage = 2 if any(k in inputs for k in LABS) else 1
    return page.js(f"""(async () => {{ {WAIT}
      go("whatif"); await wait(() => state.wiScenario);
      if ({stage} === 2) {{
        document.querySelector('#wiStage button[data-stage="2"]').click();
        await wait(() => state.wiScenario && "HbA1c_level" in state.wiScenario);
      }}
      const sliders = {json.dumps(SLIDERS)}, out = {{}};
      for (const [k, [s, o]] of Object.entries(sliders))
        out[k] = {{ slider: +document.querySelector(s).value, output: document.querySelector(o).textContent }};
      const cells = [...document.querySelectorAll("#wiCompare .v")].map(e => e.textContent);
      return {{ inputs: state.inputs, changes: scenarioChanges(), scenario: state.wiScenario, sliders: out, cells }};
    }})()""")
