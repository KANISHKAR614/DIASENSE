"""Browser tests for the guided flow: Welcome → demo sign-in / guest → six application steps."""
import json

import pytest

from diasense import config as C
from tests.web_helpers import BROWSER_MARKS, WAIT, assess, enter_as_guest, fresh

pytestmark = BROWSER_MARKS

PATIENT = {"age": 61, "gender": "Male", "bmi": 33.3, "hypertension": 1, "heart_disease": 0, "smoking_history": "former"}


def visible(page, sel):
    return page.js(f"(() => {{ const e = document.querySelector({json.dumps(sel)}); return !!e && !e.closest('[hidden]'); }})()")


SPY = """window.__sent = [];
  const f0 = window.fetch;
  window.fetch = (u, o = {}) => { window.__sent.push(String(u) + " " + (o.body || "")); return f0(u, o); };
  const x0 = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (b) { window.__sent.push("xhr " + (b || "")); return x0.call(this, b); };"""


def test_welcome_page_content(page):
    fresh(page)
    w = page.js("""({ title: document.getElementById("welcomeTitle").textContent,
                      text: document.getElementById("view-welcome").textContent, appHidden: document.getElementById("view-app").hidden })""")
    assert w["title"] == "DiaSense" and w["appHidden"]
    for phrase in ("Personalized Multi-Level Diabetes Risk Assessment and Explainable Prediction Framework",
                   "two-stage, explainable diabetes-risk assessment", "machine learning", "How it works",
                   "age, gender, BMI, hypertension, heart disease and smoking history", "HbA1c and blood glucose",
                   "SHAP explanations", "What-if simulation", "Model comparison", "not medical diagnoses",
                   "no independent clinical validation", "target leakage"):
        assert phrase in w["text"], phrase


def test_sign_in_validation_name_in_header_and_credentials_never_sent_or_stored(page):
    fresh(page)
    r = page.js(f"""(async () => {{ {WAIT} {SPY}
      document.getElementById("enterBtn").click(); await wait(() => !document.getElementById("view-login").hidden);
      const f = document.getElementById("loginForm"), name = f.elements.name, email = f.elements.email, pw = f.elements.password;
      const submit = () => f.requestSubmit();
      const msg = id => (document.getElementById(id).hidden ? "" : document.getElementById(id).textContent);
      const err = () => ({{ name: msg("nameErr"), email: msg("emailErr"), pw: msg("passwordErr"), focused: document.activeElement.id,
                           inLogin: !document.getElementById("view-login").hidden }});
      const page0 = {{ notice: !!document.getElementById("authNotice"), button: document.getElementById("signInBtn").textContent,
                      labels: [...f.querySelectorAll("label")].map(l => l.firstChild.textContent.trim()),
                      guest: document.getElementById("guestBtn").textContent }};
      submit(); const empty = err();
      name.value = "  "; email.value = "student@gmail.com"; pw.value = "x"; submit(); const noName = err();
      name.value = "Asha"; email.value = "not-an-email"; submit(); const bad = err();
      email.value = "student@gmail.com"; pw.value = ""; submit(); const noPw = err();
      const toggle = document.getElementById("pwToggle"); pw.value = "Dummy-Pass#123"; toggle.click();
      const shown = {{ type: pw.type, pressed: toggle.getAttribute("aria-pressed") }};
      name.value = "Asha Kumar"; submit();
      await wait(() => !document.getElementById("view-app").hidden);
      await new Promise(r => setTimeout(r, 300));
      const after = {{ hash: location.hash, user: document.getElementById("userPill").textContent,
                      pw: pw.value, email: email.value, name: name.value, type: pw.type }};
      const seen = [];
      for (const s of ["stage1", "whatif", "performance", "data", "patient"]) {{
        go(s); await wait(() => state.step === s); seen.push(document.getElementById("userPill").textContent);
      }}
      return {{ page0, empty, noName, bad, noPw, shown, after, seen, session: sessionStorage.getItem("diasense-session"),
               storage: JSON.stringify({{ ...sessionStorage }}) + JSON.stringify({{ ...localStorage }}) + document.cookie,
               sent: window.__sent }}; }})()""")
    assert r["page0"] == {"notice": False, "button": "Sign in", "labels": ["Name", "Email", "Password"],
                          "guest": "Continue as guest (demo mode)"}
    assert r["empty"] == {"name": "Enter your name.", "email": "Enter your email address.", "pw": "Enter your password.",
                          "focused": "name", "inLogin": True}
    assert r["noName"] == {"name": "Enter your name.", "email": "", "pw": "", "focused": "name", "inLogin": True}
    assert r["bad"]["email"].startswith("Enter a valid email address") and r["bad"]["name"] == "" and r["bad"]["inLogin"]
    assert r["noPw"] == {"name": "", "email": "", "pw": "Enter your password.", "focused": "password", "inLogin": True}
    assert r["shown"] == {"type": "text", "pressed": "true"}
    assert r["after"] == {"hash": "#/app/patient", "user": "Asha Kumar", "pw": "", "email": "", "name": "", "type": "password"}
    assert r["seen"] == ["Asha Kumar"] * 5
    assert json.loads(r["session"]) == {"mode": "demo-signin", "name": "Asha Kumar"}
    for secret in ("Dummy-Pass#123", "student@gmail.com"):
        assert secret not in r["storage"], "credentials persisted"
        assert not any(secret in s for s in r["sent"]), f"credentials transmitted: {r['sent']}"
    assert not any("Asha" in s for s in r["sent"]), "name transmitted"
    # The name survives a reload of the same tab; Exit forgets it
    page.js("window.__old = 1;")
    page.send("Page.reload")
    r2 = page.js(f"""(async () => {{ {WAIT}
      await wait(() => window.__old === undefined && typeof state !== "undefined" && !document.getElementById("view-app").hidden);
      const kept = document.getElementById("userPill").textContent;
      document.getElementById("exitBtn").click(); await wait(() => !document.getElementById("view-welcome").hidden);
      return {{ kept, session: sessionStorage.getItem("diasense-session") }}; }})()""")
    assert r2 == {"kept": "Asha Kumar", "session": None}


def test_full_journey_with_back_continue_and_retained_inputs(page):
    rep = json.loads((C.REPORTS / "metrics.json").read_text())
    leak = json.loads((C.REPORTS / "leakage_evaluation.json").read_text())
    enter_as_guest(page)
    assess(page, PATIENT)
    s1 = page.js(f"""(async () => {{ {WAIT}
      await wait(() => document.getElementById("s1Interp").textContent.includes("How reliable"));
      return {{ step: state.step, gauge: document.getElementById("s1Gauge").textContent,
               interp: document.getElementById("s1Interp").textContent, bars: document.querySelectorAll("#shapBars1 .shap-row").length,
               p: state.result.stage1.probability }}; }})()""")
    assert s1["step"] == "stage1" and "primary" in s1["gauge"] and s1["bars"] == 6
    assert "probability that a record with these six characteristics is labelled" in s1["interp"]
    assert "display band, not a clinical category" in s1["interp"]
    u = json.loads((C.REPORTS / "uncertainty_evaluation.json").read_text())
    band = next(b for b in u["stages"]["1"]["by_display_band"] if b["from"] <= s1["p"] < b["to"])
    assert "How reliable is it?" in s1["interp"] and f"put {band['records']:,} in this band" in " ".join(s1["interp"].split())

    # Continue through the optional lab-value model, What-if, Model performance, Data & method
    s2 = page.js(f"""(async () => {{ {WAIT}
      document.querySelector('#step-stage1 [data-go="stage2"]').click(); await wait(() => state.step === "stage2");
      const caution = document.querySelector("#step-stage2 .card.caution").textContent;
      document.getElementById("labBtn").click(); await wait(() => state.result.stage2);
      return {{ caution, title: document.getElementById("h-stage2").textContent, g2: document.getElementById("g2").textContent,
               delta: document.getElementById("deltaText").textContent }}; }})()""")
    assert "target leakage" in s2["caution"] and "not a clinical refinement" in s2["caution"]
    assert "Lab-value model" in s2["title"] and "exploratory" in s2["title"] and "Clinical refinement" not in s2["title"]
    assert "not a validated clinical refinement" in s2["delta"]

    steps = page.js(f"""(async () => {{ {WAIT}
      const seen = [];
      for (const target of ["whatif", "performance", "data"]) {{
        document.querySelector(`#step-${{state.step}} .step-nav [data-go="${{target}}"]`).click();
        await wait(() => state.step === target); seen.push(location.hash);
      }}
      await wait(() => document.querySelector("#compareSimple table") && !document.getElementById("dmEval").textContent.includes("Loading"));
      return {{ seen, tiles: document.getElementById("s1Tiles").textContent, simple: document.getElementById("compareSimple").textContent,
               dataset: document.getElementById("dmDataset").textContent, evalText: document.getElementById("dmEval").textContent,
               sections: [...document.querySelectorAll("#step-data > .grid > .card h2")].map(h => h.textContent.trim()) }}; }})()""")
    assert steps["seen"] == ["#/app/whatif", "#/app/performance", "#/app/data"]
    t1 = rep["models"][rep["selected"]["1"]]["test_at_cv_threshold"]
    c = t1["confusion_matrix"]
    assert f"Of the {c['tp'] + c['fn']:,} diabetic records, it flags {c['tp']:,}" in steps["tiles"]
    ev = leak["test_evaluation"]
    assert f"{ev['shared_range']['Stage 1 model (primary)']['roc_auc']:.3f}" in steps["simple"]
    assert f"{ev['shared_range']['Stage 2 model (exploratory)']['roc_auc']:.3f}" in steps["simple"]
    assert f"{ev['all_test']['Data-derived rule (diabetic-only lab value present)']['f1']:.4f}" in steps["simple"]
    assert "100,000" in steps["dataset"] and "96,146" in steps["dataset"]
    n = leak["counts"]
    for k in ("raw", "deduplicated", "test"):
        assert f"{n[k]['diabetic_only']['records']:,}" in steps["evalText"]
    assert [s.split(" ", 1)[1] for s in steps["sections"]] == [
        "Dataset and source", "Data preparation", "Prediction methodology", "Evaluation and limitations"]

    # Back navigation, then the stepper straight to step 1: inputs are retained
    back = page.js(f"""(async () => {{ {WAIT}
      document.querySelector('#step-data .step-nav [data-go="performance"]').click(); await wait(() => state.step === "performance");
      history.back(); await wait(() => state.step === "data");
      document.querySelector('.stepper button[data-step="patient"]').click(); await wait(() => state.step === "patient");
      const f = document.getElementById("patientForm");
      return {{ age: f.elements.age.value, bmi: f.elements.bmi.value, htn: f.elements.hypertension.checked, smoke: f.elements.smoking_history.value,
               hba: document.getElementById("labForm").elements.HbA1c_level.value }}; }})()""")
    assert back == {"age": "61", "bmi": "33.3", "htn": True, "smoke": "former", "hba": "6.1"}

    # A reload keeps the guest session and re-runs the stored inputs
    page.js("window.__old = 1;")
    page.send("Page.reload")
    after = page.js(f"""(async () => {{ {WAIT}
      await wait(() => window.__old === undefined && typeof state !== "undefined" && state.result);
      return {{ view: !document.getElementById("view-app").hidden, p: state.result.stage1.probability, s2: !!state.result.stage2 }}; }})()""")
    assert after == {"view": True, "p": s1["p"], "s2": True}


def test_steps_need_inputs_and_direct_links_need_a_session(page):
    fresh(page, "#/app/whatif")
    assert page.js("location.hash") == "#/login" and visible(page, "#loginForm")
    enter_as_guest(page)
    r = page.js(f"""(async () => {{ {WAIT}
      const out = {{}};
      for (const s of ["stage1", "stage2", "whatif"]) {{
        go(s); await wait(() => state.step === s);
        const p = document.getElementById("step-" + s);
        out[s] = {{ empty: !p.querySelector(".needs-result").hidden, content: !p.querySelector(".has-result").hidden }};
      }}
      out.caution = !document.querySelector("#step-stage2 .card.caution").hidden;
      document.getElementById("exitBtn").click(); await wait(() => !document.getElementById("view-welcome").hidden);
      out.afterExit = {{ hash: location.hash, session: sessionStorage.getItem("diasense-session") }};
      return out; }})()""")
    for s in ("stage1", "stage2", "whatif"):
        assert r[s] == {"empty": True, "content": False}, s
    assert r["caution"]
    assert r["afterExit"] == {"hash": "#/welcome", "session": None}


def test_patient_validation_errors(page):
    enter_as_guest(page)
    r = page.js(f"""(async () => {{ {WAIT}
      const f = document.getElementById("patientForm"), e = document.getElementById("formError");
      f.elements.age.value = ""; document.getElementById("assessBtn").click();
      await wait(() => !e.hidden); const age = {{ msg: e.textContent, invalid: f.elements.age.getAttribute("aria-invalid") }};
      f.elements.age.value = 40; f.elements.bmi.value = 5; document.getElementById("assessBtn").click();
      await wait(() => e.textContent.startsWith("BMI")); const bmi = e.textContent;
      return {{ age, bmi, step: state.step, result: !!state.result }}; }})()""")
    assert r["age"] == {"msg": "Age (years): enter a value between 0.08 and 80.", "invalid": "true"}
    assert r["bmi"] == "BMI (kg/m²): enter a value between 10 and 96."
    assert r["step"] == "patient" and r["result"] is False


def test_long_signed_in_name_does_not_overflow_phone_header(page):
    page.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
    try:
        fresh(page, "#/login")
        r = page.js(f"""(async () => {{ {WAIT} const f = document.getElementById("loginForm"); f.elements.name.value = "W".repeat(60);
          f.elements.email.value = "a@gmail.com"; f.elements.password.value = "x"; f.requestSubmit();
          await wait(() => !document.getElementById("view-app").hidden); await new Promise(r => setTimeout(r, 300));
          return {{ width: document.documentElement.scrollWidth, title: document.getElementById("userPill").title }}; }})()""")
        assert r == {"width": 390, "title": "W" * 60}
    finally:
        page.send("Emulation.clearDeviceMetricsOverride")


@pytest.mark.parametrize("hash_", ["", "#/login", "#/app/patient", "#/app/stage2", "#/app/performance", "#/app/data", "about"])
def test_no_horizontal_overflow_at_phone_width(page, hash_):
    page.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
    try:
        if hash_ == "about":
            enter_as_guest(page)
            page.js(f"(async () => {{ {WAIT} document.getElementById('aboutBtn').click(); await wait(() => document.getElementById('aboutDialog').open); }})()")
            box = page.js("(() => { const r = document.getElementById('aboutDialog').getBoundingClientRect(); return [r.left, r.right]; })()")
            assert box[0] >= 0 and box[1] <= 390, box
            page.js("document.getElementById('aboutDialog').close()")
        elif hash_.startswith("#/app"):
            enter_as_guest(page)
            assess(page, PATIENT)
            page.js(f"(async () => {{ {WAIT} location.hash = {json.dumps(hash_)}; await wait(() => location.hash === {json.dumps(hash_)}); }})()")
            page.js(f"(async () => {{ {WAIT} await new Promise(r => setTimeout(r, 300)); }})()")
        else:
            fresh(page, hash_)
        width = page.js("document.documentElement.scrollWidth")
        assert width <= 390, f"{hash_ or 'welcome'} overflows: {width}px"
    finally:
        page.send("Emulation.clearDeviceMetricsOverride")


DISCLAIMER = ("Educational estimate only. Predictions come from models trained on the public Kaggle "
              "iammustafatz/diabetes-prediction-dataset. They are not medical diagnoses and have no independent "
              "clinical validation — consult a qualified clinician.")


def test_disclaimer_only_in_header_dialog_and_closing_keeps_page_inputs_and_results(page):
    enter_as_guest(page)
    assess(page, {**PATIENT, "HbA1c_level": 6.6, "blood_glucose_level": 158})
    r = page.js(f"""(async () => {{ {WAIT}
      const dlg = document.getElementById("aboutDialog"), btn = document.getElementById("aboutBtn");
      const inApp = [...document.querySelectorAll("#view-app .disclaimer")].filter(d => !d.closest("dialog")).length;
      const boxes = {{}};
      for (const s of STEPS) {{
        go(s); await wait(() => state.step === s);
        boxes[s] = [...document.querySelectorAll(".disclaimer")].filter(d => d.offsetParent !== null).length;
      }}
      go("stage2"); await wait(() => state.step === "stage2");
      const before = {{ hash: location.hash, p: state.result.stage1.probability, p2: state.result.stage2.probability,
                       inputs: JSON.stringify(state.inputs), warn: document.getElementById("labWarn").textContent,
                       age: document.getElementById("patientForm").elements.age.value }};
      const header = [...document.querySelectorAll(".top-actions > *")].map(e => e.id || e.className);
      btn.click(); await wait(() => dlg.open);
      const shown = {{ open: dlg.open, modal: dlg.matches(":modal"), text: dlg.querySelector(".disclaimer").textContent,
                      title: document.getElementById("aboutTitle").textContent }};
      document.getElementById("aboutClose").click(); await wait(() => !dlg.open);
      btn.click(); await wait(() => dlg.open);
      dlg.dispatchEvent(new KeyboardEvent("keydown", {{ key: "Escape" }})); dlg.close();   // Esc maps to close() natively
      await wait(() => !dlg.open);
      btn.focus(); btn.click(); await wait(() => dlg.open);
      const inner = dlg.querySelector("h2").getBoundingClientRect();
      dlg.dispatchEvent(new MouseEvent("click", {{ bubbles: true, clientX: inner.left + 2, clientY: inner.top + 2 }}));
      const stillOpen = dlg.open;
      dlg.dispatchEvent(new MouseEvent("click", {{ bubbles: true, clientX: 2, clientY: 2 }}));
      await wait(() => !dlg.open);
      const after = {{ hash: location.hash, p: state.result.stage1.probability, p2: state.result.stage2.probability,
                      inputs: JSON.stringify(state.inputs), warn: document.getElementById("labWarn").textContent,
                      age: document.getElementById("patientForm").elements.age.value }};
      return {{ inApp, boxes, header, shown, stillOpen, before, after, focus: document.activeElement.id }}; }})()""")
    assert r["inApp"] == 0 and set(r["boxes"].values()) == {0}, r["boxes"]
    assert r["header"] == ["health", "userPill", "aboutBtn", "exitBtn", "icon-btn theme-toggle"]
    assert r["shown"]["open"] and r["shown"]["modal"] and r["shown"]["title"] == "About & Disclaimer"
    assert " ".join(r["shown"]["text"].split()) == DISCLAIMER
    assert r["stillOpen"], "a click inside the dialog must not close it"
    assert r["after"] == r["before"] and r["after"]["hash"] == "#/app/stage2"
    assert "No training record with glucose 158 mg/dL is labelled diabetic" in r["after"]["warn"]   # leakage warning kept
    assert r["focus"] == "aboutBtn"
