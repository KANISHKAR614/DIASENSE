"""Browser regression tests for the What-if step and the exploratory lab-value model.

Range sliders clamp and snap their value to min/max/step, so a slider that cannot hold the assessed
input (e.g. BMI 55 on a 15-50 slider, age 52.5 on a step-1 slider) used to report a scenario change
the user never made. These tests run the real dashboard in headless Chromium against the real API
(see tests/web_helpers.py and tests/conftest.py).
"""
import pytest

from tests.web_helpers import BASE, BROWSER_MARKS, WAIT, assess_and_open_whatif

pytestmark = BROWSER_MARKS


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


def test_stage2_is_labelled_exploratory_with_lab_warnings(page):
    """Lab-value model: exploratory note and labels; unseen / single-label lab values are warned about."""
    r = assess_and_open_whatif(page, {**BASE, "HbA1c_level": 6.7, "blood_glucose_level": 158})
    ui = page.js(f"""(async () => {{ {WAIT}
      const s = document.getElementById("wi_hba");      // What-if: move HbA1c onto another unseen value
      s.value = 5.3; s.dispatchEvent(new Event("input", {{ bubbles: true }}));
      await wait(() => state.wiScenario && state.wiScenario.HbA1c_level === 5.3);
      const items = sel => [...document.querySelectorAll(sel + " li")].map(li => li.textContent);
      return {{ note: !document.getElementById("stage2Note").hidden, g2: document.getElementById("g2").textContent,
                g1: document.getElementById("g1").textContent, assess: items("#labWarn"), whatif: items("#wiWarn") }};
    }})()""")
    assert r["changes"] == {}
    assert ui["note"] and "exploratory" in ui["g2"] and "primary" in ui["g1"]
    assert "> 99.9%" in ui["g2"] and "100.0%" not in ui["g2"]      # Stage 2 gives 0.9997 here; never shown as certain
    assert len(ui["assess"]) == 2
    assert "HbA1c 6.7 % never occurs in the training data" in ui["assess"][0]
    assert "No training record with glucose 158 mg/dL is labelled diabetic" in ui["assess"][1]
    assert any("HbA1c 5.3 % never occurs" in w for w in ui["whatif"])


def test_models_and_data_steps_show_leakage_evaluation(page):
    assess_and_open_whatif(page, {k: v for k, v in BASE.items() if k not in ("HbA1c_level", "blood_glucose_level")})
    ui = page.js(f"""(async () => {{ {WAIT}
      go("performance"); await wait(() => document.querySelector("#leakTable tbody") && document.querySelector("#compareSimple table"));
      const t = s => document.querySelector(s).textContent;       // collapsed <details> content has no innerText
      const r = {{ tiles: t("#s1Tiles"), simple: t("#compareSimple"), leak: t("#leakTable"), compare: t("#stageCompare"), unc: t("#uncBody") }};
      go("data"); await wait(() => document.querySelector("#leakage li"));
      return {{ ...r, leakage: t("#leakage"), fe: t("#feExp"), eval: t("#dmEval") }}; }})()""")
    assert "Recall" in ui["tiles"] and "Specificity" in ui["tiles"]
    assert "Stage 1 (primary)" in ui["simple"] and "Lab-value model (exploratory)" in ui["simple"]
    assert "Data-derived rule" in ui["leak"] and "shared-range records" in ui["leak"]
    assert "Data-derived rule" in ui["compare"] and "weak baseline" in ui["compare"]
    assert "only on diabetic records" in ui["leakage"] and "only on non-diabetic records" in ui["leakage"]
    assert "158" in ui["leakage"] and "5,687" in ui["leakage"] and "5,671" in ui["leakage"]
    assert "Nadeau–Bengio" in ui["fe"] and "no evidence of a difference" in ui["fe"] and "drop-one ablation" in ui["fe"]
    assert ui["tiles"].count("95% CI") == 4
    assert "reproduce every reported test metric and confusion matrix: yes" in " ".join(ui["unc"].split())
    assert "Observed diabetes rate by display band" in ui["unc"]
    assert "5,687" in ui["eval"] and "5,671" in ui["eval"] and "1,150" in ui["eval"]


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
