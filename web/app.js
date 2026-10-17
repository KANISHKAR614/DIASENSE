/* DiaSense dashboard — every number shown comes from the FastAPI backend. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const pct = (p, d = 1) => `${(p * 100).toFixed(d)}%`;
const fmt = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : v);
const LABELS = {
  age: "Age", gender: "Gender", bmi: "BMI", hypertension: "Hypertension", heart_disease: "Heart disease",
  smoking_history: "Smoking", HbA1c_level: "HbA1c", blood_glucose_level: "Glucose",
};
const state = { inputs: null, result: null, explainStage: 1, wiStage: 2, wiTouched: new Set(), metrics: null, charts: {} };

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    const msg = Array.isArray(d) ? d.map(e => `${(e.loc || []).slice(-1)[0] ?? ""}: ${e.msg}`).join("; ") : (d || res.statusText);
    throw new Error(msg);
  }
  return data;
}

/* ---------------- theme & tabs ---------------- */
function store(k, v) { try { v === undefined ? localStorage.getItem(k) : localStorage.setItem(k, v); } catch { /* ignore */ } }
function load(k) { try { return localStorage.getItem(k); } catch { return null; } }
function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}
const savedTheme = load("diasense-theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("#themeToggle").addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store("diasense-theme", next);
  redrawCharts();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawCharts);

function showTab(name) {
  $$(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === name));
  $$(".tab-panel").forEach(p => { p.hidden = p.id !== `tab-${name}`; });
  if (name === "models" || name === "data") loadMetrics();
  if (name === "whatif") initWhatIf();
}
$$(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));

function seg(id, cb) {
  $$(`#${id} button`).forEach(b => b.addEventListener("click", () => {
    $$(`#${id} button`).forEach(x => x.classList.toggle("on", x === b));
    cb(b.dataset);
  }));
}

/* ---------------- palette (validated reference categorical palette) ---------------- */
function palette() {
  const dark = isDark();
  return {
    series: dark ? ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"]
                 : ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"],
    text: dark ? "#c3c2b7" : "#52514e", grid: dark ? "#2f2f2c" : "#e6e6e1", ref: dark ? "#6d6c66" : "#a9a89f",
  };
}

/* ---------------- health ---------------- */
async function health() {
  const el = $("#health");
  try {
    const h = await api("/api/health");
    el.textContent = "Models online"; el.className = "pill ok";
    el.title = `Stage 1: ${h.models["1"]} · Stage 2: ${h.models["2"]}`;
    $("#ver").textContent = h.version;
  } catch (e) {
    el.textContent = "API unavailable"; el.className = "pill err"; el.title = e.message;
  }
}

/* ---------------- assessment form ---------------- */
const useLabs = $("#useLabs");
useLabs.addEventListener("change", () => $("#labFields").classList.toggle("disabled", !useLabs.checked));

$("#bmiBtn").addEventListener("click", () => {
  const h = +$("#hCm").value / 100, w = +$("#wKg").value;
  if (!h || !w) return formError("Enter height and weight to calculate BMI.");
  $("[name=bmi]").value = (w / (h * h)).toFixed(2);
  formError("");
});

const EXAMPLES = [
  { age: 52, gender: "Female", bmi: 31.5, smoking_history: "never", hypertension: false, heart_disease: false, HbA1c_level: 6.1, blood_glucose_level: 145 },
  { age: 28, gender: "Male", bmi: 23.4, smoking_history: "never", hypertension: false, heart_disease: false, HbA1c_level: 5.0, blood_glucose_level: 100 },
  { age: 67, gender: "Male", bmi: 34.2, smoking_history: "former", hypertension: true, heart_disease: true, HbA1c_level: 6.6, blood_glucose_level: 160 },
  { age: 45, gender: "Female", bmi: 27.8, smoking_history: "current", hypertension: true, heart_disease: false, HbA1c_level: 5.8, blood_glucose_level: 130 },
];
let exIdx = 0;
$("#exampleBtn").addEventListener("click", () => {
  exIdx = (exIdx + 1) % EXAMPLES.length;
  const ex = EXAMPLES[exIdx], f = $("#assessForm");
  for (const [k, v] of Object.entries(ex)) {
    const el = f.elements[k];
    if (el.type === "checkbox") el.checked = v; else el.value = v;
  }
});

function formError(msg) { const e = $("#formError"); e.textContent = msg; e.hidden = !msg; }

function readForm() {
  const f = $("#assessForm");
  const bad = $$("input[type=number]", f).filter(i => !i.closest(".bmi-calc") && !(i.closest("#labFields") && !useLabs.checked))
    .find(i => i.value === "" || !i.checkValidity());
  if (bad) {
    const lbl = bad.closest("label").firstChild.textContent.trim();
    throw new Error(`${lbl}: enter a value between ${bad.min} and ${bad.max}.`);
  }
  const v = {
    age: +f.age.value, gender: f.gender.value, bmi: +f.bmi.value,
    hypertension: f.hypertension.checked ? 1 : 0, heart_disease: f.heart_disease.checked ? 1 : 0,
    smoking_history: f.smoking_history.value,
  };
  if (useLabs.checked) { v.HbA1c_level = +f.HbA1c_level.value; v.blood_glucose_level = +f.blood_glucose_level.value; }
  return v;
}

$("#assessForm").addEventListener("submit", async e => {
  e.preventDefault();
  formError("");
  let inputs;
  try { inputs = readForm(); } catch (err) { return formError(err.message); }
  const btn = $("#assessBtn"); btn.disabled = true; btn.textContent = "Assessing…";
  try {
    const r = await api("/api/assess", inputs);
    state.inputs = inputs; state.result = r; state.wiInit = false;
    renderResult(r);
  } catch (err) { formError(err.message); }
  finally { btn.disabled = false; btn.textContent = "Assess risk"; }
});

function gauge(p, color) {
  const a = Math.PI * (1 - p), r = 80, cx = 100, cy = 95;
  const x = cx + r * Math.cos(a), y = cy - r * Math.sin(a);
  return `<svg viewBox="0 0 200 110" role="img" aria-label="Risk ${pct(p)}">
    <path d="M20 95 A80 80 0 0 1 180 95" fill="none" stroke="var(--surface-2)" stroke-width="16" stroke-linecap="round"/>
    ${p > 0.002 ? `<path d="M20 95 A80 80 0 0 1 ${x.toFixed(2)} ${y.toFixed(2)}" fill="none" stroke="${color}" stroke-width="16" stroke-linecap="round"/>` : ""}
  </svg>`;
}
const bandColor = b => ({ Low: "var(--good)", Moderate: "var(--warn)" }[b] || "var(--bad)");

function gaugeCard(el, res, stage) {
  if (!res) {
    el.className = "gauge-card na";
    el.innerHTML = `${gauge(0)}<div class="label"><span class="badge s2">Stage 2</span></div><div class="big">—</div>
      <div class="model">Add HbA1c &amp; glucose to refine</div>`;
    return;
  }
  el.className = "gauge-card";
  el.innerHTML = `${gauge(res.probability, bandColor(res.risk_band))}
    <div class="label"><span class="badge s${stage}">Stage ${stage}</span></div>
    <div class="big">${pct(res.probability)}</div>
    <div class="band band-${res.risk_band}">${res.risk_band} risk ${res.flagged ? "· above model threshold" : ""}</div>
    <div class="model">${res.model} · threshold ${pct(res.threshold)}</div>`;
}

function renderResult(r) {
  $("#resultsEmpty").hidden = true; $("#gauges").hidden = false; $("#explainCard").hidden = false;
  gaugeCard($("#g1"), r.stage1, 1);
  gaugeCard($("#g2"), r.stage2, 2);
  const d = $("#deltaText");
  if (r.stage2) {
    const ch = r.change;
    d.innerHTML = `Adding lab values ${ch >= 0 ? "raised" : "lowered"} the estimate by <b>${Math.abs(ch * 100).toFixed(1)} percentage points</b> (${pct(r.stage1.probability)} → ${pct(r.stage2.probability)}).`;
  } else d.textContent = "Stage 1 only — lab values not supplied.";
  const s2btn = $('#explainStage button[data-stage="2"]');
  s2btn.disabled = !r.stage2;
  if (!r.stage2 && state.explainStage === 2) $('#explainStage button[data-stage="1"]').click();
  renderExplanation();
}

function shapBars(el, contrib, valueOf) {
  const items = Object.entries(contrib).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const max = Math.max(...items.map(([, v]) => Math.abs(v)), 1e-9);
  el.innerHTML = items.map(([k, v]) => {
    const w = (Math.abs(v) / max) * 50;
    const left = v >= 0 ? 50 : 50 - w;
    return `<div class="shap-row" title="${LABELS[k]}: ${v >= 0 ? "+" : ""}${(v * 100).toFixed(2)} percentage points">
      <span class="name">${LABELS[k] || k}${valueOf ? ` <small>${valueOf(k)}</small>` : ""}</span>
      <span class="shap-track"><span class="shap-bar ${v >= 0 ? "up" : "down"}" style="left:${left}%;width:${Math.max(w, 0.4)}%"></span></span>
      <span class="val">${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pp</span></div>`;
  }).join("");
}

function renderExplanation() {
  const r = state.result; if (!r) return;
  const res = state.explainStage === 2 ? r.stage2 : r.stage1;
  if (!res) return;
  const ex = res.explanation;
  $("#baseVal").textContent = pct(ex.base_value);
  const inp = state.inputs;
  shapBars($("#shapBars"), ex.contributions, k => {
    const v = inp[k];
    return k === "hypertension" || k === "heart_disease" ? (v ? "yes" : "no") : v;
  });
}
seg("explainStage", d => { state.explainStage = +d.stage; renderExplanation(); });

/* ---------------- what-if ---------------- */
// [slider, label, decimals a user move is rounded to]. Only sliders the user has moved count as scenario
// changes, so an assessed value is never replaced by the slider's rounding of it.
const WI = { bmi: ["#wi_bmi", "#o_bmi", 1], age: ["#wi_age", "#o_age", 0], HbA1c_level: ["#wi_hba", "#o_hba", 1], blood_glucose_level: ["#wi_glu", "#o_glu", 0] };
const shown = v => String(+(+v).toFixed(2));

function initWhatIf() {
  if (!state.inputs) return;
  const hasLabs = state.inputs.HbA1c_level !== undefined;
  const s2 = $('#wiStage button[data-stage="2"]');
  s2.disabled = !hasLabs;
  if (!hasLabs && state.wiStage === 2) $('#wiStage button[data-stage="1"]').click();
  if (state.wiInit) return;
  state.wiInit = true;
  resetWhatIf();
}

function resetWhatIf() {
  const i = state.inputs;
  state.wiTouched.clear();
  for (const [k, [sel, out]] of Object.entries(WI)) {
    const v = i[k] ?? (k === "HbA1c_level" ? 5.5 : 140);
    $(sel).value = v; $(out).textContent = shown(v);
  }
  $("#wi_smoke").value = i.smoking_history;
  $("#wi_htn").checked = !!i.hypertension;
  runWhatIf();
}
$("#wiReset").addEventListener("click", resetWhatIf);
seg("wiStage", d => {
  state.wiStage = +d.stage;
  $(".sliders").classList.toggle("stage1", state.wiStage === 1);
  if (state.inputs) runWhatIf();
});

let wiTimer;
for (const [k, [sel, out, d]] of Object.entries(WI)) {
  $(sel).addEventListener("input", () => {
    const el = $(sel), v = Math.min(+el.max, Math.max(+el.min, +(+el.value).toFixed(d)));
    el.value = v; $(out).textContent = shown(v); state.wiTouched.add(k);
    clearTimeout(wiTimer); wiTimer = setTimeout(runWhatIf, 180);
  });
}
$("#wi_smoke").addEventListener("change", runWhatIf);
$("#wi_htn").addEventListener("change", runWhatIf);
$("#sweepFeature").addEventListener("change", runSweep);

function scenarioChanges() {
  const i = state.inputs, ch = {}, stage = state.wiStage;
  const cand = { smoking_history: $("#wi_smoke").value, hypertension: $("#wi_htn").checked ? 1 : 0 };
  for (const k of stage === 2 ? Object.keys(WI) : ["bmi", "age"]) {
    if (state.wiTouched.has(k)) cand[k] = +$(WI[k][0]).value;
  }
  for (const [k, v] of Object.entries(cand)) if (i[k] !== v) ch[k] = v;
  return ch;
}

function stageInputs() {
  const i = { ...state.inputs };
  if (state.wiStage === 1) { delete i.HbA1c_level; delete i.blood_glucose_level; }
  return i;
}

async function runWhatIf() {
  if (!state.inputs) return;
  try {
    const r = await api("/api/what-if", { stage: state.wiStage, inputs: stageInputs(), changes: scenarioChanges() });
    const dir = r.delta > 0.0005 ? "up" : r.delta < -0.0005 ? "down" : "";
    $("#wiCompare").innerHTML = `
      <div><div class="k">Original</div><div class="v">${pct(r.original_probability)}</div></div>
      <div><div class="k">Scenario</div><div class="v">${pct(r.new_probability)}</div></div>
      <div><div class="k">Change</div><div class="v ${dir}">${r.delta >= 0 ? "+" : "−"}${Math.abs(r.delta * 100).toFixed(1)} pp</div></div>`;
    state.wiScenario = r.modified_record;
    runSweep();
  } catch (e) { $("#wiCompare").innerHTML = `<div class="error">${e.message}</div>`; }
}

async function runSweep() {
  if (!state.wiScenario) return;
  const feature = $("#sweepFeature").value;
  if (state.wiStage === 1 && (feature === "HbA1c_level" || feature === "blood_glucose_level")) $("#sweepFeature").value = "bmi";
  const f = $("#sweepFeature").value;
  try {
    const inputs = { ...stageInputs(), ...state.wiScenario };
    const r = await api("/api/sweep", { stage: state.wiStage, inputs, feature: f, points: 40 });
    state.sweep = r;
    drawSweep();
  } catch (e) { console.error(e); }
}
for (const opt of $$("#sweepFeature option")) opt.dataset.lab = opt.value.includes("_level") ? "1" : "";

/* ---------------- charts ---------------- */
function baseOpts(xTitle, yTitle) {
  const p = palette();
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: { legend: { labels: { color: p.text, boxWidth: 10, font: { size: 11 } } } },
    scales: {
      x: { type: "linear", min: 0, max: 1, title: { display: true, text: xTitle, color: p.text }, ticks: { color: p.text }, grid: { color: p.grid } },
      y: { min: 0, max: 1, title: { display: true, text: yTitle, color: p.text }, ticks: { color: p.text }, grid: { color: p.grid } },
    },
  };
}
function chart(id, cfg) {
  state.charts[id]?.destroy();
  if (!window.Chart) { $(`#${id}`).replaceWith(Object.assign(document.createElement("p"), { className: "muted small", textContent: "Chart library failed to load." })); return; }
  state.charts[id] = new Chart($(`#${id}`), cfg);
}
const line = (label, pts, color, extra = {}) => ({ label, data: pts, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, ...extra });
const refLine = () => line("Reference", [{ x: 0, y: 0 }, { x: 1, y: 1 }], palette().ref, { borderDash: [4, 4], borderWidth: 1, pointHoverRadius: 0 });

function drawSweep() {
  const r = state.sweep; if (!r) return;
  const p = palette();
  const xs = r.values, cur = state.wiScenario[r.feature];
  const o = baseOpts(LABELS[r.feature], "P(diabetes)");
  o.scales.x.min = xs[0]; o.scales.x.max = xs[xs.length - 1];
  o.plugins.legend.display = false;
  o.plugins.tooltip = { callbacks: { label: c => `${LABELS[r.feature]} ${c.parsed.x}: ${pct(c.parsed.y)}` } };
  chart("sweepChart", { type: "line", data: { datasets: [
    line(`Stage ${state.wiStage}`, xs.map((x, i) => ({ x, y: r.probabilities[i] })), p.series[state.wiStage - 1], { fill: false }),
    { type: "scatter", label: "Scenario", data: cur !== undefined ? [{ x: cur, y: r.probabilities[xs.reduce((b, x, i) => Math.abs(x - cur) < Math.abs(xs[b] - cur) ? i : b, 0)] }] : [],
      pointRadius: 6, backgroundColor: p.series[state.wiStage - 1], borderColor: getComputedStyle(document.body).getPropertyValue("--surface"), borderWidth: 2 },
  ] }, options: o });
}

function drawCurves() {
  const m = state.metrics; if (!m) return;
  const stage = state.curveStage || 1, p = palette();
  const rows = Object.values(m.models).filter(r => r.stage === stage);
  const ds = (fn) => rows.map((r, i) => line(r.model, fn(r.curves), p.series[i]));
  chart("rocChart", { type: "line", data: { datasets: [...ds(c => c.roc.fpr.map((x, i) => ({ x, y: c.roc.tpr[i] }))), refLine()] }, options: baseOpts("False positive rate", "True positive rate") });
  chart("prChart", { type: "line", data: { datasets: ds(c => c.pr.recall.map((x, i) => ({ x, y: c.pr.precision[i] }))) }, options: baseOpts("Recall", "Precision") });
  chart("calChart", { type: "line", data: { datasets: [...ds(c => c.calibration.mean_predicted.map((x, i) => ({ x, y: c.calibration.fraction_positive[i] })))
    .map(d => ({ ...d, pointRadius: 3 })), refLine()] }, options: baseOpts("Mean predicted probability", "Observed positive rate") });
}
function redrawCharts() { drawCurves(); drawSweep(); }

/* ---------------- metrics & data tabs ---------------- */
async function loadMetrics() {
  if (state.metrics) return;
  try {
    state.metrics = await api("/api/metrics");
    renderModels(); renderData();
  } catch (e) {
    $("#kpis").innerHTML = `<div class="error">Could not load metrics: ${e.message}</div>`;
  }
}

const COLS = [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["specificity", "Specificity"],
  ["f1", "F1"], ["roc_auc", "ROC-AUC"], ["pr_auc", "PR-AUC"], ["brier", "Brier ↓"]];

function renderTable() {
  const m = state.metrics, mode = state.thrMode || "test_at_cv_threshold";
  const rows = Object.entries(m.models);
  const sel = new Set(Object.values(m.selected));
  const best = {};
  for (const s of [1, 2]) for (const [c] of COLS) {
    const vals = rows.filter(([, r]) => r.stage === s).map(([, r]) => r[mode][c]);
    best[`${s}${c}`] = c === "brier" ? Math.min(...vals) : Math.max(...vals);
  }
  $("#tableNote").textContent = mode === "test_at_0.5"
    ? "Decision threshold fixed at 0.5. Threshold-free metrics (ROC-AUC, PR-AUC, Brier) are identical in both views."
    : "Decision threshold chosen to maximise F1 on out-of-fold training predictions (never on the test set). Bold = best in stage.";
  $("#metricsTable").innerHTML = `<thead><tr><th>Stage</th><th>Model</th><th>CV PR-AUC</th><th>Thr</th>${COLS.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(([k, r]) => `<tr class="${sel.has(k) ? "sel" : ""}"><td>${r.stage}</td><td>${r.model}</td>
      <td>${fmt(r.cv.pr_auc_mean)} ± ${fmt(r.cv.pr_auc_std)}</td><td>${fmt(r[mode].threshold)}</td>
      ${COLS.map(([c]) => `<td class="${r[mode][c] === best[`${r.stage}${c}`] ? "best" : ""}">${fmt(r[mode][c], 4)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function renderModels() {
  const m = state.metrics;
  const s1 = m.models[m.selected["1"]], s2 = m.models[m.selected["2"]];
  const t1 = s1.test_at_cv_threshold, t2 = s2.test_at_cv_threshold;
  const sc = m.stage_comparison;
  $("#kpis").innerHTML = [
    ["Stage 1 ROC-AUC", fmt(t1.roc_auc), `${s1.model} · PR-AUC ${fmt(t1.pr_auc)}`],
    ["Stage 2 ROC-AUC", fmt(t2.roc_auc), `${s2.model} · PR-AUC ${fmt(t2.pr_auc)}`],
    ["Stage 2 F1 vs Stage 1", `${fmt(t2.f1)} vs ${fmt(t1.f1)}`, `recall ${fmt(t2.recall)} vs ${fmt(t1.recall)}`],
    ["Held-out test records", sc.test_records.toLocaleString(), `same records for both stages · prevalence ${pct(m.dataset.split.test_positive_rate)}`],
  ].map(([k, v, s]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div><div class="sub">${s}</div></div>`).join("");
  renderTable();
  drawCurves();

  const mc = sc.mcnemar, bs = sc.paired_bootstrap, rule = sc["clinical_rule_baseline_HbA1c_ge_6.5_or_glucose_ge_200"];
  const ci = a => `[${(a[0]).toFixed(4)}, ${(a[1]).toFixed(4)}]`;
  const cal = m.calibration;
  $("#stageCompare").innerHTML = `<dl class="kv">
    <dt>Stage 1 model</dt><dd>${s1.model}</dd><dt>Stage 2 model</dt><dd>${s2.model}</dd>
    <dt>ΔROC-AUC (95% CI)</dt><dd>${fmt(t2.roc_auc - t1.roc_auc, 4)} ${ci(bs.roc_auc_diff_ci95)}</dd>
    <dt>ΔPR-AUC (95% CI)</dt><dd>${fmt(t2.pr_auc - t1.pr_auc, 4)} ${ci(bs.pr_auc_diff_ci95)}</dd>
    <dt>McNemar χ² / p</dt><dd>${fmt(mc.chi2, 1)} / ${mc.p_value === 0 ? "< 1e-15 (underflow)" : mc.p_value < 1e-4 ? mc.p_value.toExponential(2) : fmt(mc.p_value, 4)}</dd>
    <dt>Only Stage 1 correct</dt><dd>${mc.a_correct_b_wrong.toLocaleString()} records</dd>
    <dt>Only Stage 2 correct</dt><dd>${mc.a_wrong_b_correct.toLocaleString()} records</dd>
    <dt>Rule baseline (HbA1c ≥ 6.5 or glucose ≥ 200)</dt><dd>F1 ${fmt(rule.f1, 4)} · recall ${fmt(rule.recall, 4)} · precision ${fmt(rule.precision, 4)}</dd>
    ${Object.entries(cal).map(([k, v]) => `<dt>Brier ${k.replace("|", " · ")}</dt><dd>${fmt(v.uncalibrated.brier, 4)} raw · ${fmt(v.isotonic.brier, 4)} isotonic</dd>`).join("")}
  </dl>
  <p class="muted small">Bootstrap: ${bs.resamples} paired resamples of the ${sc.test_records.toLocaleString()} held-out records.</p>`;

  renderImportance();
  $("#cms").innerHTML = Object.values(m.models).map(r => {
    const c = r.test_at_cv_threshold.confusion_matrix, n = c.tn + c.fp + c.fn + c.tp;
    const cell = (v, lab, good) => `<div style="background:color-mix(in srgb, var(${good ? "--s1" : "--s2"}) ${Math.round(12 + 60 * v / n)}%, transparent)">${v.toLocaleString()}<small>${lab}</small></div>`;
    return `<div class="cm"><div class="t">S${r.stage} · ${r.model}</div><div class="m">
      ${cell(c.tn, "TN", true)}${cell(c.fp, "FP", false)}${cell(c.fn, "FN", false)}${cell(c.tp, "TP", true)}</div></div>`;
  }).join("");
}

function renderImportance() {
  const m = state.metrics, stage = state.impStage || 1;
  const ex = m.explainability[m.selected[String(stage)]];
  const el = $("#globalImp");
  el.classList.add("oneside");
  const items = Object.entries(ex.mean_abs_shap).sort((a, b) => b[1] - a[1]);
  const max = items[0][1] || 1;
  el.innerHTML = items.map(([k, v]) => `<div class="shap-row" title="mean |SHAP| ${(v * 100).toFixed(2)} pp">
    <span class="name">${LABELS[k]}</span><span class="shap-track"><span class="shap-bar mag" style="width:${(v / max) * 100}%"></span></span>
    <span class="val">${(v * 100).toFixed(2)} pp</span></div>`).join("");
}

seg("thrMode", d => { state.thrMode = d.mode; renderTable(); });
seg("curveStage", d => { state.curveStage = +d.stage; drawCurves(); });
seg("impStage", d => { state.impStage = +d.stage; renderImportance(); });

function renderData() {
  const m = state.metrics, a = m.dataset.audit, cl = m.dataset.cleaning, sp = m.dataset.split, lk = a.leakage_audit;
  $("#audit").innerHTML = `<dl class="kv">
    <dt>Source</dt><dd>${m.dataset.source}</dd>
    <dt>SHA-256</dt><dd style="word-break:break-all;font-size:.75rem">${m.dataset.sha256}</dd>
    <dt>Raw records</dt><dd>${a.rows.toLocaleString()}</dd>
    <dt>Missing values</dt><dd>${Object.values(a.missing_values).reduce((x, y) => x + y, 0)}</dd>
    <dt>Exact duplicates removed</dt><dd>${cl.duplicates_removed.toLocaleString()} → ${cl.rows_after.toLocaleString()} records</dd>
    <dt>Positive rate</dt><dd>${pct(a.positive_rate, 2)}</dd>
    <dt>Smoking “No Info”</dt><dd>${pct(a.smoking_no_info_rate)} (kept as its own category)</dd>
    <dt>Gender “Other”</dt><dd>${a.categorical_levels.gender.Other ?? 0} records</dd>
    <dt>Age &lt; 18</dt><dd>${a.minors_under_18.toLocaleString()} records</dd>
    <dt>BMI &gt; 60</dt><dd>${a.bmi_over_60.toLocaleString()} records</dd>
    <dt>Train / test</dt><dd>${sp.train.toLocaleString()} / ${sp.test.toLocaleString()} (stratified, seed ${sp.seed})</dd>
  </dl>`;
  $("#leakage").innerHTML = `<ul class="tight">
    <li>Duplicates are removed <b>before</b> the split, so no identical record is in both train and test.</li>
    <li>One frozen stratified 80/20 split is shared by Stage 1 and Stage 2 — both are scored on the same ${sp.test.toLocaleString()} records.</li>
    <li>Scaling and encoding live inside scikit-learn Pipelines, fitted only on training folds; engineered features use fixed published cut-offs.</li>
    <li>Model selection and decision thresholds use cross-validation on training data only — never the test set.</li>
    <li>Stage 1 never sees HbA1c or glucose.</li>
    <li><b>Label-rule finding:</b> the highest HbA1c among non-diabetic records is ${lk.max_HbA1c_among_non_diabetic}% and the highest glucose is ${lk.max_glucose_among_non_diabetic} mg/dL.
      Every one of the ${lk.records_above_either_threshold.toLocaleString()} records above either value is labelled diabetic
      (${lk.positives_explained_by_threshold_rule.toLocaleString()} of ${lk.total_positives.toLocaleString()} positives).
      Stage 2’s high scores therefore partly reflect how the labels were constructed, so they should not be read as real-world diagnostic accuracy.</li>
  </ul>`;
  const fe = m.feature_engineering_experiment;
  $("#feExp").innerHTML = `<p class="muted small">5-fold CV on the training split: raw inputs vs raw + engineered features
    (WHO BMI class, age×BMI, comorbidity count, adult flag; Stage 2 adds ADA HbA1c/glucose range flags). The Decision Tree here is an <em>untuned, unconstrained</em> tree, which overfits; the tuned trees are in Model performance.</p>
    <div class="table-wrap"><table><thead><tr><th>Stage</th><th>Model</th><th>PR-AUC raw</th><th>PR-AUC engineered</th><th>Δ</th><th>ROC-AUC raw</th><th>ROC-AUC engineered</th></tr></thead>
    <tbody>${Object.entries(fe).map(([k, v]) => { const [s, n] = k.split("|"); return `<tr><td>${s.replace("stage", "")}</td><td>${n}</td>
      <td>${fmt(v.raw.pr_auc_mean, 4)}</td><td>${fmt(v.engineered.pr_auc_mean, 4)}</td><td>${fmt(v.engineered.pr_auc_mean - v.raw.pr_auc_mean, 4)}</td>
      <td>${fmt(v.raw.roc_auc_mean, 4)}</td><td>${fmt(v.engineered.roc_auc_mean, 4)}</td></tr>`; }).join("")}</tbody></table></div>`;
  const figs = [["eda_target_distribution.png", "Target distribution"], ["eda_numeric_distributions.png", "Numeric distributions by class"],
    ["eda_glycemic_positive_rate.png", "Diabetes rate by HbA1c / glucose"], ["eda_categorical_positive_rate.png", "Diabetes rate by smoking / age band"],
    ["eda_correlation_heatmap.png", "Correlation heatmap"], ["eda_glycemic_boundary.png", "Glycemic boundary"],
    ["shap_summary_stage1.png", "SHAP summary — Stage 1"], ["shap_summary_stage2.png", "SHAP summary — Stage 2"],
    ["confusion_matrices.png", "Confusion matrices"]];
  $("#figs").innerHTML = figs.map(([f, c]) => `<figure><figcaption>${c}</figcaption><a href="/figures/${f}" target="_blank" rel="noopener"><img src="/figures/${f}" alt="${c}" loading="lazy"></a></figure>`).join("");
}

health();
