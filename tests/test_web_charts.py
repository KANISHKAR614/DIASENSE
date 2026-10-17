"""Browser tests for chart interactivity: every number shown must come from the real API / generated reports."""
import json

import pytest

from diasense import config as C
from tests.web_helpers import BROWSER_MARKS, WAIT, assess, enter_as_guest, fresh

pytestmark = BROWSER_MARKS


@pytest.fixture
def chart_page(page):
    """The page with Chart.js allowed from its CDN (the default fixture blocks it to stay hermetic).

    Skips, rather than passes, when the CDN cannot be reached, so a missing network is never reported as success."""
    page.send("Network.setBlockedURLs", {"urls": ["*fonts.googleapis.com*", "*fonts.gstatic.com*"]})
    page.send("Network.setCacheDisabled", {"cacheDisabled": False})
    fresh(page)
    if not page.js(f"(async () => {{ {WAIT} try {{ await wait(() => window.Chart, 8000); return true; }} catch {{ return false; }} }})()"):
        pytest.skip("Chart.js could not be loaded from cdnjs.cloudflare.com (no network)")
    return page

P1 = {"age": 61, "gender": "Male", "bmi": 33.3, "hypertension": 1, "heart_disease": 0, "smoking_history": "former"}
P2 = {"age": 24, "gender": "Female", "bmi": 21.0, "hypertension": 0, "heart_disease": 0, "smoking_history": "never"}

# Tooltip lines of a Chart.js chart for one point (uses Chart.js's own tooltip, not our formatting code)
TOOLTIP = """const tip = (ch, ds, i) => { ch.tooltip.setActiveElements([{ datasetIndex: ds, index: i }], { x: 0, y: 0 }); ch.update();
  return [...(ch.tooltip.title || []), ...ch.tooltip.body.flatMap(b => b.lines)]; };"""


def ui_result(page):
    return page.js(f"""(async () => {{ {WAIT}
      const bars = sel => Object.fromEntries([...document.querySelectorAll(sel + " .shap-row")].map(r =>
        [r.title.split(":")[0], parseFloat(r.title.split(":")[1])]));
      const api = await (await fetch("/api/assess", {{ method: "POST", headers: {{ "content-type": "application/json" }},
                                                      body: JSON.stringify(state.inputs) }})).json();
      return {{ api, state: state.result, gauge: document.getElementById("s1Gauge").textContent, bars1: bars("#shapBars1"),
               bars2: bars("#shapBars2"), warn: [...document.querySelectorAll("#labWarn li")].map(l => l.textContent) }}; }})()""")


def test_stage1_stage2_predictions_and_shap_follow_the_patient(page):
    enter_as_guest(page)
    out = []
    for p in (P1, P2):
        assess(page, {**p, "HbA1c_level": 6.6, "blood_glucose_level": 158})
        out.append(ui_result(page))
    for r in out:
        for s, bars in (("stage1", "bars1"), ("stage2", "bars2")):
            assert r["state"][s]["probability"] == r["api"][s]["probability"]
            contrib = r["api"][s]["explanation"]["contributions"]
            assert len(r[bars]) == len(contrib)
            # bar titles show contributions to 2 decimals of a percentage point
            assert sorted(round(v, 2) for v in r[bars].values()) == sorted(round(v * 100, 2) for v in contrib.values())
        assert any("No training record with glucose 158 mg/dL is labelled diabetic" in w for w in r["warn"])
    assert out[0]["api"]["stage1"]["probability"] != out[1]["api"]["stage1"]["probability"]
    assert out[0]["gauge"] != out[1]["gauge"]


@pytest.mark.parametrize("stage,inputs,slider,value", [
    (1, P1, "#wi_bmi", 20.1),                                                    # marker used the nearest grid value (25.5 % vs 21.1 %)
    (2, {**P1, "HbA1c_level": 6.6, "blood_glucose_level": 145}, "#wi_glu", 158),  # 32.3 % vs 4.5 %
])
def test_whatif_recalculates_prediction_explanation_and_sweep_marker(chart_page, stage, inputs, slider, value):
    page = chart_page
    enter_as_guest(page)
    assess(page, inputs)
    r = page.js(f"""(async () => {{ {WAIT}
      go("whatif"); await wait(() => state.step === "whatif" && state.wiScenario);
      if ({stage} === 2) {{ document.querySelector('#wiStage button[data-stage="2"]').click(); await wait(() => state.wiStage === 2); }}
      const sf = document.getElementById("sweepFeature");     // sweep the feature being changed
      sf.value = {json.dumps("bmi" if slider == "#wi_bmi" else "blood_glucose_level")}; sf.dispatchEvent(new Event("change"));
      const s = document.querySelector("{slider}");
      s.value = {value}; s.dispatchEvent(new Event("input", {{ bubbles: true }}));
      const key = {json.dumps("bmi" if slider == "#wi_bmi" else "blood_glucose_level")};
      await wait(() => state.wiScenario && state.wiScenario[key] === {value} && state.sweep && state.sweep.feature === key
        && state.charts.sweepChart && state.charts.sweepChart.data.datasets.find(d => d.label === "Scenario").data[0]?.x === {value});
      await new Promise(r => setTimeout(r, 300));
      const rec = state.wiScenario, inputs = {{ ...rec }};
      const pred = await (await fetch("/api/predict", {{ method: "POST", headers: {{ "content-type": "application/json" }},
        body: JSON.stringify({{ stage: {stage}, inputs, explain: true }}) }})).json();
      const ch = state.charts.sweepChart, marker = ch.data.datasets.find(d => d.label === "Scenario").data[0];
      const shap = Object.fromEntries([...document.querySelectorAll("#wiShap .shap-row")].map(r =>
        [r.title.split(":")[0], parseFloat(r.title.split(":")[1])]));
      return {{ pred, marker, shap, cells: [...document.querySelectorAll("#wiCompare .v")].map(e => e.textContent),
               title: document.querySelector("#wiShap .shap-row").title, key, swept: rec[state.sweep.feature] }}; }})()""")
    p = r["pred"]["probability"]
    assert r["marker"]["x"] == r["swept"] == value and r["marker"]["y"] == pytest.approx(p, abs=1e-12)
    assert r["cells"][1] == f"{p * 100:.1f}%"
    contrib = r["pred"]["explanation"]["contributions"]
    assert sorted(round(v, 2) for v in r["shap"].values()) == sorted(round(v * 100, 2) for v in contrib.values())
    assert "original record" in r["title"] and "change" in r["title"]


def test_performance_curves_stage_toggle_and_operating_point_tooltips(chart_page):
    page = chart_page
    m = json.loads((C.REPORTS / "metrics.json").read_text())
    enter_as_guest(page)
    r = page.js(f"""(async () => {{ {WAIT} {TOOLTIP}
      go("performance"); await wait(() => state.metrics);
      document.getElementById("dCurves").open = true; await wait(() => state.charts.rocChart);
      const roc = state.charts.rocChart, op = roc.data.datasets.findIndex(d => d.label.startsWith("Operating point"));
      const s1 = {{ labels: roc.data.datasets.map(d => d.label), op: roc.data.datasets[op].data, tip: tip(roc, op, 3) }};
      document.querySelector('#curveStage button[data-stage="2"]').click(); await wait(() => state.curveStage === 2);
      const roc2 = state.charts.rocChart;
      return {{ s1, s2labels: roc2.data.datasets.map(d => d.label),
               calTip: tip(state.charts.calChart, 0, 2), prTip: tip(state.charts.prChart, 0, 5) }}; }})()""")
    s1 = {k: v for k, v in m["models"].items() if v["stage"] == 1}
    assert len(r["s1"]["op"]) == 5 and "Gradient Boosting (selected)" in r["s1"]["labels"]
    for pt, (k, v) in zip(r["s1"]["op"], s1.items()):
        t = v["test_at_cv_threshold"]
        assert pt["model"] == v["model"] and pt["x"] == pytest.approx(1 - t["specificity"]) and pt["y"] == t["recall"]
    gb = m["models"]["stage1|Gradient Boosting"]["test_at_cv_threshold"]
    assert any(f"Gradient Boosting at threshold {gb['threshold']:.3f}" in line and f"TPR (recall) {gb['recall'] * 100:.1f}%" in line
               for line in r["s1"]["tip"])
    assert all("(selected)" not in l or l.startswith("Gradient Boosting") for l in r["s2labels"])
    assert sum("Operating point" in l for l in r["s2labels"]) == 1 and len(r["s2labels"]) == 7
    assert any("observed" in l and "mean predicted" in l for l in r["calTip"])
    assert any("precision" in l and "recall" in l for l in r["prTip"])


def test_eda_charts_show_training_data_with_tooltips_and_ignore_patient(chart_page):
    page = chart_page
    E = json.loads((C.REPORTS / "eda_charts.json").read_text())
    enter_as_guest(page)
    js = f"""(async () => {{ {WAIT} {TOOLTIP}
      go("data"); await wait(() => state.metrics && state.eda);
      document.getElementById("dFigs").open = true; await wait(() => state.charts.edaChart);
      const out = {{}}, sel = document.getElementById("edaView");
      for (const v of [...sel.options].map(o => o.value)) {{
        sel.value = v; sel.dispatchEvent(new Event("change"));
        const ch = state.charts.edaChart;
        out[v] = {{ data: ch.data.datasets.map(d => d.data), labels: ch.data.labels, tip: tip(ch, ch.data.datasets.length - 1, 1) }};
      }}
      out.figs = document.querySelectorAll("#figs img").length;
      return out; }})()"""
    before = page.js(js)
    for g, rows in E["rates"].items():
        got = before[f"rate:{g}"]
        assert got["labels"] == [r["label"] for r in rows] and got["data"] == [[r["rate"] for r in rows]]
        row = rows[1]
        assert f"{row['positives']:,} of {row['records']:,} records" in got["tip"]
        assert any(f"95% CI {row['ci95'][0] * 100:.2f}%" in l for l in got["tip"])
    for c, d in E["distributions"].items():
        got = before[f"dist:{c}"]
        assert got["labels"] == d["labels"]
        n1 = d["class_records"]["1"]
        assert got["data"][1] == [v / n1 for v in d["counts"]["1"]]
        assert any(f"diabetic (1): {d['counts']['1'][1]:,} records" in l for l in got["tip"])
    assert before["figs"] == 9                                   # the PNG figures are still shown
    # Dataset-level charts do not depend on the patient
    assess(page, {**P1, "HbA1c_level": 7.0, "blood_glucose_level": 220})
    after = page.js(js)
    assert {k: v["data"] for k, v in after.items() if k != "figs"} == {k: v["data"] for k, v in before.items() if k != "figs"}
