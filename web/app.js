/* DiaSense — every number shown comes from the FastAPI backend or its generated reports. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const pct = (p, d = 1) => `${(p * 100).toFixed(d)}%`;
// Model probabilities are never shown as 0 % / 100 %: the extremes come from the dataset's construction, not certainty.
const riskPct = p => (p > 0.999 ? "> 99.9%" : p < 0.001 ? "< 0.1%" : pct(p));
const fmt = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : v);
const num = v => v.toLocaleString();
const LABELS = {
  age: "Age", gender: "Gender", bmi: "BMI", hypertension: "Hypertension", heart_disease: "Heart disease",
  smoking_history: "Smoking", HbA1c_level: "HbA1c", blood_glucose_level: "Glucose",
};
const STEPS = ["patient", "stage1", "stage2", "whatif", "performance", "data"];
const STAGE1_KEYS = ["age", "gender", "bmi", "hypertension", "heart_disease", "smoking_history"];
const state = {
  inputs: null, result: null, step: "patient", wiStage: 1, wiTouched: new Set(),
  metrics: null, leakage: null, leakageError: null, unc: null, uncError: null, fexp: null, fexpError: null, eda: null, edaError: null, charts: {}, appReady: false,
};

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    const msg = Array.isArray(d) ? d.map(e => `${(e.loc || []).slice(-1)[0] ?? ""}: ${e.msg}`).join("; ") : (d || res.statusText);
    throw Object.assign(new Error(msg), { status: res.status });
  }
  return data;
}

/* ---------------- per-tab storage (session only; never credentials) ---------------- */
const sess = {
  get(k) { try { return JSON.parse(sessionStorage.getItem(k)); } catch { return null; } },
  set(k, v) { try { v === null ? sessionStorage.removeItem(k) : sessionStorage.setItem(k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
};
const SESSION = "diasense-session", INPUTS = "diasense-inputs";

/* ---------------- theme ---------------- */
function store(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } }
function load(k) { try { return localStorage.getItem(k); } catch { return null; } }
function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}
const savedTheme = load("diasense-theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$$(".theme-toggle").forEach(b => b.addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store("diasense-theme", next);
  redrawCharts();
}));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawCharts);

function seg(id, cb) {
  $$(`#${id} button`).forEach(b => b.addEventListener("click", () => {
    $$(`#${id} button`).forEach(x => x.classList.toggle("on", x === b));
    cb(b.dataset);
  }));
}

/* ---------------- routing: #/welcome → #/login → #/app/<step> ---------------- */
function parseHash() {
  const h = location.hash.replace(/^#\/?/, "");
  if (h === "login") return { view: "login" };
  const m = h.match(/^app\/(\w+)$/);
  if (m && STEPS.includes(m[1])) return { view: "app", step: m[1] };
  return { view: "welcome" };
}
function navigate(hash) { if (location.hash === hash) route(); else location.hash = hash; }
const go = step => navigate(`#/app/${step}`);

function route() {
  const r = parseHash();
  if (r.view === "app" && !sess.get(SESSION)) return navigate("#/login");
  $$(".view").forEach(v => { v.hidden = v.id !== `view-${r.view}`; });
  if (r.view === "app") {
    const who = sess.get(SESSION);
    $("#userPill").textContent = $("#userPill").title = who.mode === "demo-signin" && who.name ? who.name : "Guest";
    enterApp();
    showStep(r.step);
  } else {
    window.scrollTo(0, 0);
    const h = $(`#view-${r.view} h1`);
    h?.setAttribute("tabindex", "-1"); h?.focus({ preventScroll: true });
  }
}
window.addEventListener("hashchange", route);

function showStep(step) {
  state.step = step;
  sess.set("diasense-step", step);
  const idx = STEPS.indexOf(step);
  $$(".stepper button").forEach(b => {
    const i = STEPS.indexOf(b.dataset.step);
    b.classList.toggle("done", i < idx);
    if (i === idx) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
  });
  $(`.stepper button[data-step="${step}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  $$(".step-panel").forEach(p => { p.hidden = p.id !== `step-${step}`; });
  const panel = $(`#step-${step}`);
  $$(".needs-result", panel).forEach(e => { e.hidden = !!state.result; });
  $$(".has-result", panel).forEach(e => { e.hidden = !state.result; });
  if (step === "whatif") initWhatIf();
  if (step === "performance" || step === "data") loadMetrics();
  window.scrollTo(0, 0);
  const h = $("h2", panel);
  h?.setAttribute("tabindex", "-1"); h?.focus({ preventScroll: true });
}
$$(".stepper button").forEach(b => b.addEventListener("click", () => go(b.dataset.step)));
document.addEventListener("click", e => {
  const t = e.target.closest("[data-go]");
  if (t) { e.preventDefault(); go(t.dataset.go); }
});

/* ---------------- welcome & demo sign-in ---------------- */
$("#enterBtn").addEventListener("click", () => (sess.get(SESSION) ? go(sess.get("diasense-step") || "patient") : navigate("#/login")));
$("#loginBack").addEventListener("click", () => navigate("#/welcome"));

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
function fieldError(input, errEl, msg) {
  errEl.textContent = msg; errEl.hidden = !msg;
  if (msg) input.setAttribute("aria-invalid", "true"); else input.removeAttribute("aria-invalid");
}
const nameInput = $("#name"), email = $("#email"), password = $("#password"), loginMsg = $("#loginMsg");
nameInput.addEventListener("input", () => fieldError(nameInput, $("#nameErr"), ""));
email.addEventListener("input", () => fieldError(email, $("#emailErr"), ""));
password.addEventListener("input", () => fieldError(password, $("#passwordErr"), ""));
$("#pwToggle").addEventListener("click", () => {
  const show = password.type === "password";
  password.type = show ? "text" : "password";
  const t = $("#pwToggle");
  t.textContent = show ? "Hide" : "Show";
  t.setAttribute("aria-pressed", String(show));
  t.setAttribute("aria-label", show ? "Hide password" : "Show password");
});
// No authentication backend exists: any name, well-formed email and non-empty password opens the app.
// Nothing is verified, sent or logged; the password and email are cleared and only the access mode
// and the display name are kept in this tab's sessionStorage.
function startDemo(mode, name) {
  password.value = "";
  if (password.type !== "password") $("#pwToggle").click();
  sess.set(SESSION, name ? { mode, name } : { mode });
  go(sess.get("diasense-step") || "patient");
}
$("#loginForm").addEventListener("submit", e => {
  e.preventDefault();
  loginMsg.hidden = true;
  const nv = nameInput.value.trim(), ev = email.value.trim(), pv = password.value;
  const nMsg = !nv ? "Enter your name." : "";
  const eMsg = !ev ? "Enter your email address." : !EMAIL_RE.test(ev) ? "Enter a valid email address, like name@example.com." : "";
  const pMsg = !pv ? "Enter your password." : "";
  fieldError(nameInput, $("#nameErr"), nMsg);
  fieldError(email, $("#emailErr"), eMsg);
  fieldError(password, $("#passwordErr"), pMsg);
  if (nMsg || eMsg || pMsg) return (nMsg ? nameInput : eMsg ? email : password).focus();
  email.value = ""; nameInput.value = "";
  startDemo("demo-signin", nv);
});
$("#guestBtn").addEventListener("click", () => startDemo("guest"));
// About & Disclaimer: a native modal <dialog>; closing it (Close, Esc or a click outside) leaves the page untouched.
const aboutDialog = $("#aboutDialog");
$("#aboutBtn").addEventListener("click", () => aboutDialog.showModal());
aboutDialog.addEventListener("click", e => {
  const r = aboutDialog.getBoundingClientRect();
  if (e.target === aboutDialog && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) aboutDialog.close();
});
$("#exitBtn").addEventListener("click", () => {
  sess.set(SESSION, null); sess.set(INPUTS, null); sess.set("diasense-step", null);
  state.inputs = null; state.result = null; state.wiInit = false; state.wiScenario = null;
  $("#patientForm").reset(); $("#labForm").reset();
  renderStage2();
  navigate("#/welcome");
});

/* ---------------- app entry ---------------- */
function enterApp() {
  if (state.appReady) return;
  state.appReady = true;
  health();
  loadMetrics();
  const saved = sess.get(INPUTS);         // restore this tab's inputs after a reload
  if (saved && !state.result) {
    fillForm($("#patientForm"), saved);
    if (saved.HbA1c_level !== undefined) fillForm($("#labForm"), saved);
    assess(saved).then(() => showStep(state.step)).catch(() => {});
  }
}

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

/* ---------------- patient information ---------------- */
$("#bmiBtn").addEventListener("click", () => {
  const h = +$("#hCm").value / 100, w = +$("#wKg").value;
  if (!h || !w) return formError("Enter height and weight to calculate BMI.");
  $("#patientForm [name=bmi]").value = (w / (h * h)).toFixed(2);
  formError("");
});

const EXAMPLES = [
  { age: 52, gender: "Female", bmi: 31.5, smoking_history: "never", hypertension: false, heart_disease: false },
  { age: 28, gender: "Male", bmi: 23.4, smoking_history: "never", hypertension: false, heart_disease: false },
  { age: 67, gender: "Male", bmi: 34.2, smoking_history: "former", hypertension: true, heart_disease: true },
  { age: 45, gender: "Female", bmi: 27.8, smoking_history: "current", hypertension: true, heart_disease: false },
];
let exIdx = 0;
$("#exampleBtn").addEventListener("click", () => {
  exIdx = (exIdx + 1) % EXAMPLES.length;
  fillForm($("#patientForm"), EXAMPLES[exIdx]);
  formError("");
});

function fillForm(f, values) {
  for (const [k, v] of Object.entries(values)) {
    const el = f.elements[k];
    if (!el) continue;
    if (el.type === "checkbox") el.checked = !!v; else el.value = v;
  }
}
function formError(msg, sel = "#formError") { const e = $(sel); e.textContent = msg; e.hidden = !msg; }

/* Server-side warnings about lab values (out of training distribution / single-label values). */
function warnList(el, warnings) {
  el.replaceChildren(...(warnings || []).map(w => Object.assign(document.createElement("li"), { textContent: w.message })));
  el.hidden = !el.children.length;
}

function checkNumbers(f) {
  const bad = $$("input[type=number]", f).filter(i => !i.closest(".bmi-calc")).find(i => i.value === "" || !i.checkValidity());
  $$("input[type=number]", f).forEach(i => i.removeAttribute("aria-invalid"));
  if (bad) {
    bad.setAttribute("aria-invalid", "true"); bad.focus();
    const lbl = bad.closest("label").firstChild.textContent.trim();
    throw new Error(`${lbl}: enter a value between ${bad.min} and ${bad.max}.`);
  }
}
function readPatient() {
  const f = $("#patientForm");
  checkNumbers(f);
  return {
    age: +f.age.value, gender: f.gender.value, bmi: +f.bmi.value,
    hypertension: f.hypertension.checked ? 1 : 0, heart_disease: f.heart_disease.checked ? 1 : 0,
    smoking_history: f.smoking_history.value,
  };
}
function readLabs() {
  const f = $("#labForm");
  checkNumbers(f);
  return { HbA1c_level: +f.HbA1c_level.value, blood_glucose_level: +f.blood_glucose_level.value };
}
const labsOf = i => (i && i.HbA1c_level !== undefined ? { HbA1c_level: i.HbA1c_level, blood_glucose_level: i.blood_glucose_level } : {});

async function assess(inputs) {
  const r = await api("/api/assess", inputs);
  state.inputs = inputs; state.result = r; state.wiInit = false;
  sess.set(INPUTS, inputs);
  renderStage1(); renderStage2();
  return r;
}

async function withBusy(btn, busyText, fn) {
  const text = btn.innerHTML; btn.disabled = true; btn.textContent = busyText;
  try { return await fn(); } finally { btn.disabled = false; btn.innerHTML = text; }
}

$("#patientForm").addEventListener("submit", async e => {
  e.preventDefault();
  formError("");
  let p;
  try { p = readPatient(); } catch (err) { return formError(err.message); }
  try {
    // Keep lab values already run in step 3 so the comparison stays in sync without re-typing them.
    await withBusy($("#assessBtn"), "Estimating…", () => assess({ ...p, ...labsOf(state.inputs) }));
    go("stage1");
  } catch (err) { formError(err.message); }
});

$("#labForm").addEventListener("submit", async e => {
  e.preventDefault();
  formError("", "#labError");
  if (!state.inputs) return formError("Enter the patient information first.", "#labError");
  let labs;
  try { labs = readLabs(); } catch (err) { return formError(err.message, "#labError"); }
  const base = Object.fromEntries(STAGE1_KEYS.map(k => [k, state.inputs[k]]));
  try { await withBusy($("#labBtn"), "Running…", () => assess({ ...base, ...labs })); } catch (err) { formError(err.message, "#labError"); }
});

/* ---------------- results ---------------- */
function gauge(p, color) {
  const a = Math.PI * (1 - p), r = 80, cx = 100, cy = 95;
  const x = cx + r * Math.cos(a), y = cy - r * Math.sin(a);
  return `<svg viewBox="0 0 200 110" role="img" aria-label="Risk ${riskPct(p)}">
    <path d="M20 95 A80 80 0 0 1 180 95" fill="none" stroke="var(--surface-2)" stroke-width="16" stroke-linecap="round"/>
    ${p > 0.002 ? `<path d="M20 95 A80 80 0 0 1 ${x.toFixed(2)} ${y.toFixed(2)}" fill="none" stroke="${color}" stroke-width="16" stroke-linecap="round"/>` : ""}
  </svg>`;
}
const bandColor = b => ({ Low: "var(--good)", Moderate: "var(--warn)" }[b] || "var(--bad)");

function gaugeCard(el, res, stage) {
  el.className = "gauge-card";
  el.innerHTML = `${gauge(res.probability, bandColor(res.risk_band))}
    <div class="label"><span class="badge s${stage}">Stage ${stage}</span> ${stage === 1 ? '<span class="tag primary">primary</span>' : '<span class="tag">exploratory</span>'}</div>
    <div class="big">${riskPct(res.probability)}</div>
    <div class="band band-${res.risk_band}">${res.risk_band} risk ${res.flagged ? "· above model threshold" : ""}</div>
    <div class="model">${stage === 1 ? res.model : "Lab-value model"} · threshold ${pct(res.threshold)}</div>`;
}

const valueText = (k, v) => (k === "hypertension" || k === "heart_disease" ? (v ? "yes" : "no")
  : k === "smoking_history" ? ($(`#patientForm option[value="${v}"]`)?.textContent.toLowerCase() ?? v) : v);

function shapBars(el, contrib, valueOf, extraTitle) {
  const items = Object.entries(contrib).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const max = Math.max(...items.map(([, v]) => Math.abs(v)), 1e-9);
  el.innerHTML = items.map(([k, v]) => {
    const w = (Math.abs(v) / max) * 50;
    const left = v >= 0 ? 50 : 50 - w;
    return `<div class="shap-row" title="${LABELS[k]}: ${v >= 0 ? "+" : ""}${(v * 100).toFixed(2)} percentage points${extraTitle ? extraTitle(k, v) : ""}">
      <span class="name">${LABELS[k] || k}${valueOf ? ` <small>${valueOf(k)}</small>` : ""}</span>
      <span class="shap-track"><span class="shap-bar ${v >= 0 ? "up" : "down"}" style="left:${left}%;width:${Math.max(w, 0.4)}%"></span></span>
      <span class="val">${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pp</span></div>`;
  }).join("");
}

function interpretation(res, inputs) {
  const p = res.probability, thr = res.threshold, flag = res.flagged;
  const per100 = p < 0.01 ? "fewer than 1" : p > 0.99 ? "more than 99" : `about ${Math.round(p * 100)}`;
  const contrib = Object.entries(res.explanation.contributions);
  const name = ([k, v]) => `${LABELS[k].toLowerCase()} ${valueText(k, inputs[k])} (${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pp)`;
  const up = contrib.filter(([, v]) => v > 0.0005).sort((a, b) => b[1] - a[1]).slice(0, 2).map(name);
  const down = contrib.filter(([, v]) => v < -0.0005).sort((a, b) => a[1] - b[1]).slice(0, 2).map(name);
  const prev = state.metrics?.dataset.split.test_positive_rate;
  return `<p>The primary model estimates a <b>${riskPct(p)}</b> probability that a record with these six characteristics is labelled
      diabetic in the training dataset — ${per100} in 100 similar records.${prev ? ` For comparison, ${pct(prev)} of the held-out records are diabetic.` : ""}</p>
    <p>This is <b>${flag ? "above" : "below"}</b> the model’s decision threshold of ${pct(thr)} (chosen on training data to balance missed cases
      against false alarms), so in a screening exercise this record would ${flag ? "" : "<b>not</b> "}be flagged for follow-up.</p>
    <p>${up.length ? `Pushed the estimate up most: ${up.join(" and ")}. ` : ""}${down.length ? `Pulled it down most: ${down.join(" and ")}.` : ""}</p>
    ${state.unc ? `<p><b>How reliable is it?</b> ${bandReliability(1, p)} This checks the band as a whole; the model gives no per-patient
      confidence interval, and the numbers apply only to this dataset.</p>` : ""}
    <p class="muted small">“${res.risk_band}” is a display band, not a clinical category. This is an educational estimate, not a diagnosis.</p>`;
}

function renderStage1() {
  const r = state.result; if (!r) return;
  gaugeCard($("#s1Gauge"), r.stage1, 1);
  $("#s1Interp").innerHTML = interpretation(r.stage1, state.inputs);
  $("#baseVal1").textContent = pct(r.stage1.explanation.base_value);
  shapBars($("#shapBars1"), r.stage1.explanation.contributions, k => valueText(k, state.inputs[k]));
}

function renderStage2() {
  const r = state.result, s2 = r?.stage2;
  $("#gauges").hidden = !s2; $("#s2Empty").hidden = !!s2; $("#stage2Note").hidden = !s2; $("#s2ShapCard").hidden = !s2;
  $("#deltaText").innerHTML = "";
  warnList($("#labWarn"), s2?.warnings);
  if (!s2) return;
  gaugeCard($("#g1"), r.stage1, 1);
  gaugeCard($("#g2"), s2, 2);
  const ch = r.change;
  $("#deltaText").innerHTML = `Primary (Stage 1) estimate <b>${riskPct(r.stage1.probability)}</b>. The exploratory lab-value model gives ${riskPct(s2.probability)}
    (${ch >= 0 ? "+" : "−"}${Math.abs(ch * 100).toFixed(1)} pp); this difference is not a validated clinical refinement.`;
  $("#baseVal2").textContent = pct(s2.explanation.base_value);
  shapBars($("#shapBars2"), s2.explanation.contributions, k => valueText(k, state.inputs[k]));
}

/* ---------------- what-if ---------------- */
// [slider, label, decimals a user move is rounded to]. Only sliders the user has moved count as scenario
// changes, so an assessed value is never replaced by the slider's rounding of it.
const WI = { bmi: ["#wi_bmi", "#o_bmi", 1], age: ["#wi_age", "#o_age", 0], HbA1c_level: ["#wi_hba", "#o_hba", 1], blood_glucose_level: ["#wi_glu", "#o_glu", 0] };
const shown = v => String(+(+v).toFixed(2));
$(".sliders").classList.toggle("stage1", state.wiStage === 1);

function initWhatIf() {
  if (!state.inputs) return;
  const hasLabs = state.inputs.HbA1c_level !== undefined;
  $('#wiStage button[data-stage="2"]').disabled = !hasLabs;
  $("#wiLabHint").textContent = hasLabs
    ? "Lab sliders apply only when the exploratory lab-value model is selected above."
    : "Lab sliders are used only by the exploratory lab-value model (run it in step 3 to enable it).";
  $("#wiLabHint").hidden = hasLabs && state.wiStage === 2;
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
  $("#wiLabHint").hidden = state.wiStage === 2;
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
      <div><div class="k">Original</div><div class="v">${riskPct(r.original_probability)}</div></div>
      <div><div class="k">Scenario</div><div class="v">${riskPct(r.new_probability)}</div></div>
      <div><div class="k">Change</div><div class="v ${dir}">${r.delta >= 0 ? "+" : "−"}${Math.abs(r.delta * 100).toFixed(1)} pp</div></div>`;
    warnList($("#wiWarn"), r.warnings);
    // Scenario explanation from the same /api/what-if response (exact SHAP for the modified record)
    const before = r.original_explanation.contributions, rec = r.modified_record;
    $("#wiBase").textContent = pct(r.new_explanation.base_value);
    shapBars($("#wiShap"), r.new_explanation.contributions, k => valueText(k, rec[k]),
      (k, v) => ` (original record ${before[k] >= 0 ? "+" : ""}${(before[k] * 100).toFixed(2)}; change ${v - before[k] >= 0 ? "+" : ""}${((v - before[k]) * 100).toFixed(2)} pp)`);
    state.wiScenario = r.modified_record;
    state.wiProb = r.new_probability;
    runSweep();
  } catch (e) {
    $("#wiCompare").replaceChildren(Object.assign(document.createElement("div"), { className: "error", textContent: e.message }));
    warnList($("#wiWarn"), []);
    $("#wiShap").innerHTML = "";
  }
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

/* ---------------- charts ---------------- */
function palette() {
  const dark = isDark();
  return {
    series: dark ? ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"]
                 : ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"],
    text: dark ? "#c3c2b7" : "#52514e", grid: dark ? "#2f2f2c" : "#e6e6e1", ref: dark ? "#6d6c66" : "#a9a89f",
  };
}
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
  const el = $(`#${id}`);
  if (!el) return;
  if (!window.Chart) { el.replaceWith(Object.assign(document.createElement("p"), { className: "muted small", textContent: "Chart library failed to load." })); return; }
  state.charts[id] = new Chart(el, cfg);
}
const line = (label, pts, color, extra = {}) => ({ label, data: pts, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, ...extra });
const refLine = () => line("Reference", [{ x: 0, y: 0 }, { x: 1, y: 1 }], palette().ref, { borderDash: [4, 4], borderWidth: 1, pointHoverRadius: 0 });

function drawSweep() {
  const r = state.sweep; if (!r) return;
  const p = palette();
  const xs = r.values, cur = state.wiScenario[r.feature];
  const o = baseOpts(LABELS[r.feature], "P(diabetes)");
  o.scales.x.min = xs[0]; o.scales.x.max = xs[xs.length - 1];
  const tv = r.training_values;
  o.plugins.legend.display = !!tv;
  o.plugins.tooltip = { callbacks: { label: c => `${LABELS[r.feature]} ${c.parsed.x}: ${pct(c.parsed.y)}` } };
  const note = $("#sweepNote");
  note.textContent = r.warning ? `${r.warning} Dots mark the values that occur in the training data.` : "";
  note.hidden = !r.warning;
  chart("sweepChart", { type: "line", data: { datasets: [
    line(tv ? "Model response (mostly unseen values)" : `Stage ${state.wiStage}`, xs.map((x, i) => ({ x, y: r.probabilities[i] })),
      p.series[state.wiStage - 1], { fill: false, ...(tv ? { borderDash: [5, 4] } : {}) }),
    ...(tv ? [{ type: "scatter", label: "Values in training data", data: tv.values.map((x, i) => ({ x, y: tv.probabilities[i] })),
      pointRadius: 3, backgroundColor: p.text, borderColor: p.text }] : []),
    // The scenario point is the actual /api/what-if probability, not the nearest sweep grid value
    { type: "scatter", label: "Scenario", data: cur !== undefined && state.wiProb !== undefined ? [{ x: cur, y: state.wiProb }] : [],
      pointRadius: 6, backgroundColor: p.series[state.wiStage - 1], borderColor: getComputedStyle(document.body).getPropertyValue("--surface"), borderWidth: 2 },
  ] }, options: o });
}

function drawCurves() {
  const m = state.metrics; if (!m || !$("#dCurves").open) return;
  const stage = state.curveStage || 1, p = palette();
  const rows = Object.values(m.models).filter(r => r.stage === stage);
  const ds = (fn) => rows.map((r, i) => line(r.model + (m.selected[String(stage)] === `stage${stage}|${r.model}` ? " (selected)" : ""), fn(r.curves), p.series[i]));
  // Operating point of each model at its deployed (CV-chosen) threshold, from the test metrics
  const op = (xy) => ({ type: "scatter", label: "Operating point at CV threshold", pointStyle: "rectRot", pointRadius: 5,
    backgroundColor: rows.map((_, i) => p.series[i]), borderColor: p.text, borderWidth: 1,
    data: rows.map(r => ({ ...xy(r.test_at_cv_threshold), model: r.model, thr: r.test_at_cv_threshold.threshold })) });
  const opts = (xT, yT, fmtPt) => {
    const o = baseOpts(xT, yT);
    o.plugins.tooltip = { callbacks: { label: c => (c.raw.model ? `${c.raw.model} at threshold ${fmt(c.raw.thr)}: ` : `${c.dataset.label}: `) + fmtPt(c.parsed.x, c.parsed.y) } };
    return o;
  };
  chart("rocChart", { type: "line", data: { datasets: [...ds(c => c.roc.fpr.map((x, i) => ({ x, y: c.roc.tpr[i] }))),
    op(t => ({ x: 1 - t.specificity, y: t.recall })), refLine()] },
    options: opts("False positive rate", "True positive rate", (x, y) => `FPR ${pct(x)}, TPR (recall) ${pct(y)}`) });
  chart("prChart", { type: "line", data: { datasets: [...ds(c => c.pr.recall.map((x, i) => ({ x, y: c.pr.precision[i] }))),
    op(t => ({ x: t.recall, y: t.precision }))] },
    options: opts("Recall", "Precision", (x, y) => `recall ${pct(x)}, precision ${pct(y)}`) });
  chart("calChart", { type: "line", data: { datasets: [...ds(c => c.calibration.mean_predicted.map((x, i) => ({ x, y: c.calibration.fraction_positive[i] })))
    .map(d => ({ ...d, pointRadius: 3 })), refLine()] },
    options: opts("Mean predicted probability", "Observed positive rate", (x, y) => `mean predicted ${pct(x)}, observed ${pct(y)} (test-set decile)`) });
}
$("#dCurves").addEventListener("toggle", drawCurves);   // charts need a visible canvas

// Interactive versions of the EDA figures. Data: reports/eda_charts.json (training split only, no patient inputs).
function drawEda() {
  const E = state.eda, note = $("#edaNote");
  if (!$("#dFigs").open) return;
  if (!E) { note.textContent = reportUnavailable(state.edaError, "eda_charts", "scripts/make_figures.py"); return; }
  const [kind, key] = $("#edaView").value.split(":"), p = palette(), name = $("#edaView").selectedOptions[0].textContent;
  const scales = (xT, yT, yMax) => ({ x: { type: "category", title: { display: true, text: xT, color: p.text }, ticks: { color: p.text, autoSkip: true }, grid: { display: false } },
    y: { min: 0, max: yMax, title: { display: true, text: yT, color: p.text }, ticks: { color: p.text, callback: v => pct(v, 0) }, grid: { color: p.grid } } });
  const legend = { labels: { color: p.text, boxWidth: 10, font: { size: 11 } } };
  if (kind === "rate") {
    const rows = E.rates[key];
    const col = r => (r.region === "diabetic_only" ? p.series[1] : r.region === "non_diabetic_only" ? p.series[0] : r.region ? p.ref : p.series[0]);
    note.textContent = `Share of ${num(E.records)} training records labelled diabetic, by ${name.toLowerCase()} (overall ${pct(E.overall_rate)}).`
      + (rows[0].region ? " Colour: orange = value only on diabetic records, blue = only on non-diabetic records, grey = both (target leakage)." : "");
    chart("edaChart", { type: "bar", data: { labels: rows.map(r => r.label), datasets: [{ label: "Diabetes rate", data: rows.map(r => r.rate),
        backgroundColor: rows.map(col), minBarLength: 2 }] },
      options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { label: c => { const r = rows[c.dataIndex]; return [`Diabetes rate ${pct(r.rate, 2)} (95% CI ${pct(r.ci95[0], 2)}–${pct(r.ci95[1], 2)})`,
          `${num(r.positives)} of ${num(r.records)} records`, ...(r.region ? [`Value seen ${r.region === "shared" ? "with both labels" : r.region === "diabetic_only" ? "only on diabetic records" : "only on non-diabetic records"}`] : [])]; } } } },
        scales: scales(name, "Share labelled diabetic", Math.min(1, Math.max(...rows.map(r => r.ci95[1])) * 1.15)) } });
  } else {
    const d = E.distributions[key], n = d.class_records;
    const share = c => d.counts[c].map(v => v / n[c]);
    note.textContent = `Share of each class's training records in each ${key === "age" || key === "bmi" ? "bin" : "value"} (non-diabetic n = ${num(n["0"])}, diabetic n = ${num(n["1"])}).`;
    chart("edaChart", { type: "bar", data: { labels: d.labels, datasets: [
        { label: "non-diabetic (0)", data: share("0"), backgroundColor: p.series[0] },
        { label: "diabetic (1)", data: share("1"), backgroundColor: p.series[1] }] },
      options: { responsive: true, maintainAspectRatio: false, animation: false, interaction: { mode: "index", intersect: false },
        plugins: { legend, tooltip: { callbacks: { title: c => `${name} ${c[0].label}`,
          label: c => { const k = c.datasetIndex ? "1" : "0"; return `${c.dataset.label}: ${num(d.counts[k][c.dataIndex])} records (${pct(c.parsed.y, 2)} of class)`; } } } },
        scales: scales(name, "Share of class records", undefined) } });
  }
}
$("#dFigs").addEventListener("toggle", drawEda);
$("#edaView").addEventListener("change", drawEda);
function redrawCharts() { drawCurves(); drawSweep(); drawEda(); }

/* ---------------- evaluation results (performance + data & method) ---------------- */
let metricsLoading = null;
function loadMetrics() {
  if (state.metrics) return Promise.resolve();
  metricsLoading ??= (async () => {
    try {
      state.metrics = await api("/api/metrics");
    } catch (e) {
      metricsLoading = null;
      const msg = `Could not load evaluation results: ${e.message}.`;
      for (const id of ["#perfIntro", "#compareSimple", "#dmDataset"]) $(id).textContent = msg;
      return;
    }
    const opt = async (path, key) => {   // optional generated reports: keep the error so the page can say why
      try { state[key] = await api(path); state[key + "Error"] = null; } catch (e) { state[key + "Error"] = e; }
    };
    await Promise.all([opt("/api/leakage-evaluation", "leakage"), opt("/api/uncertainty-evaluation", "unc"),
                       opt("/api/feature-experiment", "fexp"), opt("/api/eda-charts", "eda")]);
    renderModels(); renderData(); renderDataMethod(); drawEda();
    if (state.result) renderStage1();      // the interpretation quotes the test-set prevalence
  })();
  return metricsLoading;
}

function reportUnavailable(e, name, script) {
  const why = e?.status === 404 ? "the model server is older than this page — restart the DiaSense server"
    : e?.status === 503 ? `reports/${name}.json is missing — run python ${script}, then reload`
      : `the request failed (${e?.message || "unknown error"})`;
  return `This section could not be loaded: ${why}. No numbers are shown rather than unverified ones.`;
}

// Held-out reliability of the display band a probability falls in (scripts/evaluate_uncertainty.py).
function bandReliability(stage, p) {
  const bands = state.unc?.stages[String(stage)]?.by_display_band;
  const b = bands?.find((x, i) => p >= x.from && (p < x.to || i === bands.length - 1));
  if (!b || !b.records) return "";
  const [lo, hi] = b.observed_rate_ci95;
  return `On the ${num(state.unc.test_records)} held-out test records, the model put ${num(b.records)} in this band
    (${pct(b.from, 0)}–${pct(b.to, 0)}); ${pct(b.observed_rate)} of them were labelled diabetic (95% CI ${pct(lo)}–${pct(hi)}),
    against an average estimate of ${pct(b.mean_predicted)}.${b.records < 100 ? " So few records fall in this band that the check is imprecise." : ""}`;
}

function leakageUnavailable() {
  const e = state.leakageError;
  const why = e?.status === 404
    ? "the model server is older than this page (it has no /api/leakage-evaluation endpoint) — restart the DiaSense server"
    : e?.status === 503
      ? "reports/leakage_evaluation.json is missing — run python scripts/evaluate_leakage.py, then reload"
      : `the request failed (${e?.message || "unknown error"})`;
  return `The leakage-controlled comparison could not be loaded: ${why}. No numbers are shown rather than unverified ones.`;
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
  $("#tableNote").textContent = (mode === "test_at_0.5"
    ? "Decision threshold fixed at 0.5. Threshold-free metrics (ROC-AUC, PR-AUC, Brier) are identical in both views."
    : "Decision threshold chosen to maximise F1 on out-of-fold training predictions (never on the test set). Bold = best in stage.")
    + " Stage 1 rows are the primary result; Stage 2 rows are exploratory and inflated by target leakage.";
  $("#metricsTable").innerHTML = `<thead><tr><th>Stage</th><th>Model</th><th>CV PR-AUC</th><th>Thr</th>${COLS.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(([k, r]) => `<tr class="${sel.has(k) ? "sel" : ""}"><td>${r.stage}</td><td>${r.model}</td>
      <td>${fmt(r.cv.pr_auc_mean)} ± ${fmt(r.cv.pr_auc_std)}</td><td>${fmt(r[mode].threshold)}</td>
      ${COLS.map(([c]) => `<td class="${r[mode][c] === best[`${r.stage}${c}`] ? "best" : ""}">${fmt(r[mode][c], 4)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function renderSummary() {
  const m = state.metrics, s1 = m.models[m.selected["1"]], t = s1.test_at_cv_threshold, c = t.confusion_matrix;
  const pos = c.tp + c.fn, neg = c.tn + c.fp, flagged = c.tp + c.fp, n = pos + neg;
  const s1rocs = Object.values(m.models).filter(r => r.stage === 1).map(r => r.test_at_cv_threshold.roc_auc);
  $("#perfIntro").innerHTML = `Evaluated once on <b>${num(n)} held-out records</b> (${num(pos)} diabetic, ${pct(pos / n)}) that were never used
    for training, tuning or choosing the threshold. Model: ${s1.model}, picked by cross-validation on the training data. All five Stage 1 model
    families scored between ${Math.min(...s1rocs).toFixed(3)} and ${Math.max(...s1rocs).toFixed(3)} ROC-AUC, so the limit is the information
    in six everyday inputs rather than the choice of algorithm.`;
  const ci = state.unc?.stages["1"].metrics_ci95;
  const range = k => (ci ? `<div class="ci">95% CI ${fmt(ci[k].ci95[0])}–${fmt(ci[k].ci95[1])}</div>` : "");
  const tile = (label, value, text, k) => `<div class="tile"><div class="k">${label}</div><div class="v">${value}</div>${range(k)}<p>${text}</p></div>`;
  $("#s1Tiles").innerHTML = [
    tile("ROC-AUC", fmt(t.roc_auc), `Ranking ability. Given one diabetic and one non-diabetic record, the model gives the diabetic one the higher
      risk ${pct(t.roc_auc, 0)} of the time (0.5 = coin flip, 1.0 = perfect).`, "roc_auc"),
    tile("Recall (sensitivity)", fmt(t.recall), `Of the ${num(pos)} diabetic records, it flags ${num(c.tp)} (${pct(t.recall, 0)}) at its decision threshold of ${pct(t.threshold)}.`, "recall"),
    tile("Precision", fmt(t.precision), `Of the ${num(flagged)} records it flags, ${num(c.tp)} (${pct(t.precision, 0)}) are diabetic. Most flags are false alarms,
      which is expected when only ${pct(pos / n)} of records are diabetic.`, "precision"),
    tile("Specificity", fmt(t.specificity), `Of the ${num(neg)} non-diabetic records, ${num(c.tn)} (${pct(t.specificity, 0)}) are correctly not flagged.`, "specificity"),
  ].join("");
  if (ci) $("#perfIntro").insertAdjacentHTML("beforeend", ` The 95% confidence intervals come from ${num(ci.resamples)} bootstrap resamples of the test records.`);
}

function renderCompareSimple() {
  const el = $("#compareSimple");
  if (!state.leakage) { el.innerHTML = `<p class="error"></p>`; $(".error", el).textContent = leakageUnavailable(); return; }
  const ev = state.leakage.test_evaluation, n = state.leakage.counts.test, b = ev.shared_range_bootstrap_stage2_minus_stage1;
  const A = ev.all_test, S = ev.shared_range, S1 = "Stage 1 model (primary)", S2 = "Stage 2 model (exploratory)";
  const rule = A["Data-derived rule (diabetic-only lab value present)"];
  el.innerHTML = `<div class="table-wrap"><table class="simple">
      <thead><tr><th>Test records</th><th>n</th><th>Stage 1 (primary)</th><th>Lab-value model (exploratory)</th></tr></thead>
      <tbody>
        <tr><td>All held-out records — ROC-AUC</td><td>${num(n.records)}</td><td>${fmt(A[S1].roc_auc)}</td><td>${fmt(A[S2].roc_auc)}</td></tr>
        <tr><td>Records whose lab values occur with both labels — ROC-AUC</td><td>${num(n.shared.records)}</td><td><b>${fmt(S[S1].roc_auc)}</b></td><td>${fmt(S[S2].roc_auc)}</td></tr>
      </tbody></table></div>
    <p>On all records the lab-value model looks far better — but ${num(n.diabetic_only.records + n.non_diabetic_only.records)} of the ${num(n.records)}
      test records contain a lab value that only ever appears with one label, which gives the answer away (target leakage). On the
      ${num(n.shared.records)} records where that cannot happen, it is <b>no better than Stage 1</b> (difference in ROC-AUC, 95% CI
      [${b.roc_auc_diff_ci95[0].toFixed(4)}, ${b.roc_auc_diff_ci95[1].toFixed(4)}]).</p>
    <p>A simple rule with no model — “flag the record if a lab value only ever seen on diabetic records is present” — reaches F1 ${fmt(rule.f1, 4)},
      against ${fmt(A[S2].f1, 4)} for the lab-value model. The rule just reproduces how the dataset was labelled
      (${ev.rule_reconstructs_labels.exceptions} exceptions on the test set), so it explains where the lab-value model’s scores come from; neither is clinical validation.</p>
    <p class="note small"><b>Conclusion:</b> Stage 1 is the result to report. The lab-value model may exploit information encoded in the dataset’s
      labels and must not be read as a validated clinical improvement. Full table, sample counts and confusion matrices: “Leakage-controlled comparison” below.</p>`;
}

function renderModels() {
  const m = state.metrics;
  const s1 = m.models[m.selected["1"]], s2 = m.models[m.selected["2"]];
  const t1 = s1.test_at_cv_threshold, t2 = s2.test_at_cv_threshold;
  const sc = m.stage_comparison, lk = state.leakage?.test_evaluation;
  renderSummary();
  renderCompareSimple();
  renderTable();
  renderLeakage();
  renderUncertainty();
  drawCurves();

  const mc = sc.mcnemar, bs = sc.paired_bootstrap, rule = sc["clinical_rule_baseline_HbA1c_ge_6.5_or_glucose_ge_200"];
  const dataRule = lk?.all_test["Data-derived rule (diabetic-only lab value present)"];
  const ci = a => `[${(a[0]).toFixed(4)}, ${(a[1]).toFixed(4)}]`;
  const cal = m.calibration;
  $("#stageCompare").innerHTML = `<p class="muted small">These all-record Stage 2 gains come mostly from lab values that occur with only one label
    (see the leakage-controlled comparison); they measure the dataset's construction, not clinical refinement.</p><dl class="kv">
    <dt>Stage 1 model</dt><dd>${s1.model}</dd><dt>Stage 2 model</dt><dd>${s2.model}</dd>
    <dt>ΔROC-AUC (95% CI)</dt><dd>${fmt(t2.roc_auc - t1.roc_auc, 4)} ${ci(bs.roc_auc_diff_ci95)}</dd>
    <dt>ΔPR-AUC (95% CI)</dt><dd>${fmt(t2.pr_auc - t1.pr_auc, 4)} ${ci(bs.pr_auc_diff_ci95)}</dd>
    <dt>McNemar χ² / p</dt><dd>${fmt(mc.chi2, 1)} / ${mc.p_value === 0 ? "< 1e-15 (underflow)" : mc.p_value < 1e-4 ? mc.p_value.toExponential(2) : fmt(mc.p_value, 4)}</dd>
    <dt>Only Stage 1 correct</dt><dd>${num(mc.a_correct_b_wrong)} records</dd>
    <dt>Only Stage 2 correct</dt><dd>${num(mc.a_wrong_b_correct)} records</dd>
    <dt>ADA cut-off rule (HbA1c ≥ 6.5 or glucose ≥ 200) — weak baseline</dt><dd>F1 ${fmt(rule.f1, 4)} · recall ${fmt(rule.recall, 4)} · precision ${fmt(rule.precision, 4)}</dd>
    ${dataRule ? `<dt>Data-derived rule (diabetic-only lab value present)</dt><dd>F1 ${fmt(dataRule.f1, 4)} · recall ${fmt(dataRule.recall, 4)} · precision ${fmt(dataRule.precision, 4)}</dd>` : ""}
    ${Object.entries(cal).map(([k, v]) => `<dt>Brier ${k.replace("|", " · ")}</dt><dd>${fmt(v.uncalibrated.brier, 4)} raw · ${fmt(v.isotonic.brier, 4)} isotonic</dd>`).join("")}
  </dl>
  <p class="muted small">Bootstrap: ${bs.resamples} paired resamples of the ${num(sc.test_records)} held-out records.</p>`;

  renderImportance();
  $("#cms").innerHTML = Object.values(m.models).map(r => {
    const c = r.test_at_cv_threshold.confusion_matrix, n = c.tn + c.fp + c.fn + c.tp;
    const cell = (v, lab, good) => `<div style="background:color-mix(in srgb, var(${good ? "--s1" : "--s2"}) ${Math.round(12 + 60 * v / n)}%, transparent)">${num(v)}<small>${lab}</small></div>`;
    return `<div class="cm"><div class="t">S${r.stage} · ${r.model}${r.stage === 2 ? ' <span class="tag">exploratory</span>' : ""}</div><div class="m">
      ${cell(c.tn, "TN", true)}${cell(c.fp, "FP", false)}${cell(c.fn, "FN", false)}${cell(c.tp, "TP", true)}</div></div>`;
  }).join("");
}

function renderUncertainty() {
  const el = $("#uncBody"), U = state.unc;
  if (!U) { el.innerHTML = `<p class="error"></p>`; $(".error", el).textContent = reportUnavailable(state.uncError, "uncertainty_evaluation", "scripts/evaluate_uncertainty.py"); return; }
  const keys = [["roc_auc", "ROC-AUC"], ["pr_auc", "PR-AUC"], ["f1", "F1"], ["precision", "Precision"], ["recall", "Recall"], ["specificity", "Specificity"], ["accuracy", "Accuracy"], ["brier", "Brier ↓"]];
  const name = s => (s === "1" ? "Stage 1 (primary)" : "Lab-value model (exploratory)");
  const r = v => `${pct(v.observed_rate)} <span class="muted">(${pct(v.observed_rate_ci95[0])}–${pct(v.observed_rate_ci95[1])})</span>`;
  el.innerHTML = `<p class="muted small">Computed by scripts/evaluate_uncertainty.py from the saved models on the ${num(U.test_records)} held-out records
      (generated ${U.generated_at}). The saved models reproduce every reported test metric and confusion matrix: <b>${U.all_metrics_reproduced ? "yes" : "NO"}</b>.
      Test labels are used only to report these numbers, never to tune.</p>
    <h3>Bootstrap 95% confidence intervals (${num(U.stages["1"].metrics_ci95.resamples)} resamples, decision threshold as deployed)</h3>
    <div class="table-wrap"><table><thead><tr><th>Model</th>${keys.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>
      <tbody>${Object.entries(U.stages).map(([s, v]) => `<tr class="${s === "1" ? "primary" : ""}"><td>${name(s)}</td>${keys.map(([k]) =>
        `<td>${fmt(v.metrics_ci95[k].estimate, 4)}<br><span class="muted small">${fmt(v.metrics_ci95[k].ci95[0], 4)}–${fmt(v.metrics_ci95[k].ci95[1], 4)}</span></td>`).join("")}</tr>`).join("")}</tbody></table></div>
    <h3>Observed diabetes rate by display band (95% Wilson CI)</h3>
    <div class="table-wrap"><table><thead><tr><th>Model</th><th>Band</th><th>Estimate range</th><th>Test records</th><th>Average estimate</th><th>Observed rate (95% CI)</th></tr></thead>
      <tbody>${Object.entries(U.stages).flatMap(([s, v]) => v.by_display_band.map(b => `<tr class="${s === "1" ? "primary" : ""}"><td>${name(s)}</td><td>${b.band}</td>
        <td>${pct(b.from, 0)}–${pct(b.to, 0)}</td><td>${num(b.records)}</td><td>${b.records ? pct(b.mean_predicted) : "—"}</td><td>${b.records ? r(b) : "—"}</td></tr>`)).join("")}</tbody></table></div>
    <p class="muted small">Where the average estimate and the observed rate agree, a probability can be read as “about this many in 100 similar records”.
      These intervals describe sampling uncertainty on this dataset’s test split only. The models are single fitted models, so there is no per-patient
      confidence interval; the lab-value model’s near-certain High band reflects target leakage, not clinical certainty.</p>`;
}

function renderLeakage() {
  const L = state.leakage, note = $("#leakNote"), table = $("#leakTable");
  if (!L) { note.textContent = leakageUnavailable(); table.innerHTML = ""; return; }
  const ev = L.test_evaluation, n = L.counts.test, b = ev.shared_range_bootstrap_stage2_minus_stage1;
  const cols = [["roc_auc", "ROC-AUC"], ["pr_auc", "PR-AUC"], ["f1", "F1"], ["precision", "Precision"], ["recall", "Recall"], ["specificity", "Specificity"]];
  const rows = [
    ...Object.entries(ev.all_test).map(([k, v]) => [`All ${num(n.records)} test records`, k, v]),
    ...Object.entries(ev.shared_range).map(([k, v]) => [`${num(n.shared.records)} shared-range records`, k, v]),
  ];
  note.textContent = `Computed by scripts/evaluate_leakage.py from the saved models (no retraining), generated ${L.generated_at}. `
    + `${num(n.diabetic_only.records)} test records hold a lab value seen only on diabetic records and `
    + `${num(n.non_diabetic_only.records)} one seen only on non-diabetic records; the remaining `
    + `${num(n.shared.records)} (${num(n.shared.positives)} positives) are in the shared range. `
    + `There, Stage 2 is no better than Stage 1 (Stage 2 − Stage 1 ΔROC-AUC 95% CI [${b.roc_auc_diff_ci95[0].toFixed(4)}, ${b.roc_auc_diff_ci95[1].toFixed(4)}]). `
    + "Rules output 0/1, so their ROC-AUC / PR-AUC describe a single operating point. "
    + `The rule and hybrid reproduce the dataset's labelling scheme (${ev.rule_reconstructs_labels.exceptions} exceptions on the test set); they are diagnostics, not clinical baselines.`;
  const cm = v => v.confusion_matrix;
  table.innerHTML = `<thead><tr><th>Records</th><th>Method</th><th>n</th><th>Positives</th>${cols.map(([, l]) => `<th>${l}</th>`).join("")}<th>TP</th><th>FP</th><th>FN</th><th>TN</th></tr></thead>
    <tbody>${rows.map(([where, k, v]) => `<tr class="${k === "Stage 1 model (primary)" ? "primary" : ""}"><td>${where}</td><td>${k}</td>
      <td>${num(v.records)}</td><td>${num(v.positives)}</td>
      ${cols.map(([c]) => `<td>${fmt(v[c], 4)}</td>`).join("")}
      ${["tp", "fp", "fn", "tn"].map(c => `<td>${num(cm(v)[c])}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function renderImportance() {
  const m = state.metrics, stage = state.impStage || 1;
  const ex = m.explainability[m.selected[String(stage)]];
  $("#impNote2").hidden = stage !== 2;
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

function leakageBullets(lk) {
  const L = state.leakage;
  if (!L) {   // fall back to the one-sided audit stored by scripts/train.py
    return `<li><b>Target leakage:</b> ${num(lk.positives_explained_by_threshold_rule)} of ${num(lk.total_positives)} positives
      (raw CSV) have HbA1c above ${lk.max_HbA1c_among_non_diabetic}% or glucose above ${lk.max_glucose_among_non_diabetic} mg/dL, values never seen
      on a non-diabetic record. Stage 2 is exploratory. ${leakageUnavailable()}</li>`;
  }
  const v = L.value_sets_full_data, c = L.counts, list = (a, d = 0) => a.map(x => x.toFixed(d)).join(", ");
  const span = o => { const r = Object.values(o); return `between ${pct(Math.min(...r))} and ${pct(Math.max(...r))}`; };
  const row = (k, name) => `${name}: ${num(c[k].diabetic_only.records)} / ${num(c[k].non_diabetic_only.records)} / ${num(c[k].shared.records)}`;
  const rates = L.shared_range_positive_rate_by_value_raw;
  const lrs = Object.values(L.shared_value_likelihood_ratios_train).flatMap(Object.values);
  return `<li><b>Target leakage in the lab values (Stage 2 inputs).</b> HbA1c ${list(v.HbA1c_level.diabetic_only, 1)}% and glucose
      ${list(v.blood_glucose_level.diabetic_only)} mg/dL occur <b>only on diabetic records</b>; HbA1c ${list(v.HbA1c_level.non_diabetic_only, 1)}% and glucose
      ${list(v.blood_glucose_level.non_diabetic_only)} mg/dL occur <b>only on non-diabetic records</b>. Such a value fixes the label by itself.</li>
    <li>Records with a diabetic-only / non-diabetic-only / only shared lab values — ${row("raw", "raw CSV")} (all ${num(c.raw.diabetic_only.positives)}
      diabetic-only records are diabetic; none of the non-diabetic-only ones is) · ${row("deduplicated", "after deduplication")} · ${row("test", "held-out test")}.</li>
    <li>In the shared range the diabetes rate barely changes with the lab value: it stays ${span(rates.HbA1c_level)} across the shared HbA1c values
      and ${span(rates.blood_glucose_level)} across the shared glucose values, so there is no clinical dose-response for Stage 2 to learn.</li>
    <li>Within each class the lab values are independent of every Stage 1 input (${L.conditional_independence_raw.significant_after_bonferroni} of
      ${L.conditional_independence_raw.n_tests} chi-square tests significant after Bonferroni correction), and each shared value is about equally likely
      under either label (likelihood ratios ${Math.min(...lrs).toFixed(2)}–${Math.max(...lrs).toFixed(2)}).
      So no Stage 2 model can improve on Stage 1 inside the shared range with this dataset.</li>
    <li><b>Stage 2 is therefore exploratory:</b> its high scores reflect how the dataset was built, not real-world diagnostic accuracy.
      Warnings and labels make this visible; they do not remove it.</li>`;
}

function renderData() {
  const m = state.metrics, a = m.dataset.audit, cl = m.dataset.cleaning, sp = m.dataset.split, lk = a.leakage_audit;
  const ib = state.leakage?.imputed_bmi_raw;
  $("#audit").innerHTML = `<dl class="kv">
    <dt>Source</dt><dd>${m.dataset.source}</dd>
    <dt>SHA-256</dt><dd style="word-break:break-all;font-size:.75rem">${m.dataset.sha256}</dd>
    <dt>Raw records</dt><dd>${num(a.rows)}</dd>
    <dt>Missing values</dt><dd>${Object.values(a.missing_values).reduce((x, y) => x + y, 0)}</dd>
    <dt>Exact duplicates removed</dt><dd>${num(cl.duplicates_removed)} → ${num(cl.rows_after)} records</dd>
    <dt>Positive rate (raw)</dt><dd>${pct(a.positive_rate, 2)}</dd>
    <dt>Smoking “No Info” (raw)</dt><dd>${pct(a.smoking_no_info_rate)} (kept as its own category)</dd>
    <dt>Gender “Other” (raw)</dt><dd>${a.categorical_levels.gender.Other ?? 0} records</dd>
    <dt>Age &lt; 18 (raw)</dt><dd>${num(a.minors_under_18)} records</dd>
    <dt>BMI &gt; 60 (raw)</dt><dd>${num(a.bmi_over_60)} records</dd>
    ${ib ? `<dt>BMI ${ib.value} (imputed constant, raw)</dt><dd>${num(ib.records)} records (${pct(ib.share)}); diabetes rate ${pct(ib.positive_rate_imputed)} vs ${pct(ib.positive_rate_recorded)}</dd>` : ""}
    <dt>Train / test (after dedupe)</dt><dd>${num(sp.train)} / ${num(sp.test)} (stratified, seed ${sp.seed})</dd>
  </dl>`;
  $("#leakage").innerHTML = `<ul class="tight">
    <li>Duplicates are removed <b>before</b> the split, so no identical record is in both train and test.</li>
    <li>One frozen stratified 80/20 split is shared by Stage 1 and Stage 2 — both are scored on the same ${num(sp.test)} records.</li>
    <li>Scaling and encoding live inside scikit-learn Pipelines, fitted only on training folds; engineered features use fixed published cut-offs.</li>
    <li>Model selection and decision thresholds use cross-validation on training data only — never the test set.</li>
    <li>Stage 1 never sees HbA1c or glucose, so it is the primary result.</li>
    ${leakageBullets(lk)}
  </ul>`;
  renderFeatureExperiment(m.feature_engineering_experiment);
  const figs = [["eda_target_distribution.png", "Target distribution"], ["eda_numeric_distributions.png", "Numeric distributions by class"],
    ["eda_glycemic_positive_rate.png", "Diabetes rate by HbA1c / glucose"], ["eda_categorical_positive_rate.png", "Diabetes rate by group (95% CI)"],
    ["eda_correlation_heatmap.png", "Correlation heatmap"], ["eda_glycemic_boundary.png", "Glycemic values by label (single-label regions shaded)"],
    ["shap_summary_stage1.png", "SHAP summary — Stage 1"], ["shap_summary_stage2.png", "SHAP summary — Stage 2 (exploratory)"],
    ["confusion_matrices.png", "Confusion matrices"]];
  $("#figs").innerHTML = figs.map(([f, c]) => `<figure><figcaption>${c}</figcaption><a href="/figures/${f}" target="_blank" rel="noopener"><img src="/figures/${f}" alt="${c}" loading="lazy"></a></figure>`).join("");
}

function renderFeatureExperiment(fe) {
  const el = $("#feExp"), F = state.fexp;
  const p = v => (v < 0.001 ? "< 0.001" : fmt(v, 3));
  const sign = v => `${v >= 0 ? "+" : ""}${fmt(v, 4)}`;
  if (!F) {   // only the means stored by scripts/train.py: no significance test possible
    el.innerHTML = `<p class="muted small"></p><ul class="tight">${Object.entries(fe).map(([k, v]) =>
      `<li>${k.replace("|", " · ")}: ${fmt(v.raw.pr_auc_mean, 4)} → ${fmt(v.engineered.pr_auc_mean, 4)} (fold SD ≈ ${fmt(v.raw.pr_auc_std, 4)})</li>`).join("")}</ul>`;
    $("p", el).textContent = `Per-fold results are not available. ${reportUnavailable(state.fexpError, "feature_experiment", "scripts/feature_experiment.py")}
      Mean 5-fold CV PR-AUC recorded by scripts/train.py, raw → engineered (no significance test possible):`;
    return;
  }
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const rows = Object.entries(F.comparisons).map(([k, v]) => {
    const [s, n] = k.split("|"), t = v.test.pr_auc;
    const verdict = t.p_value < 0.05 ? (t.mean_diff > 0 ? "small but consistent gain" : "consistent loss") : "no evidence of a difference";
    return `<tr class="${s === "stage1" ? "primary" : ""}"><td>${s.replace("stage", "")}</td><td>${n}</td><td>${fmt(mean(v.raw.pr_auc), 4)}</td>
      <td>${fmt(mean(v.engineered.pr_auc), 4)}</td><td>${sign(t.mean_diff)}</td><td>${t.folds_improved}/${t.folds}</td><td>${p(t.p_value)}</td><td>${verdict}</td></tr>`;
  }).join("");
  const base = F.ablation_stage1["all six inputs"].scores;
  const abl = Object.entries(F.ablation_stage1).filter(([k]) => k !== "all six inputs")
    .sort((a, b) => a[1].test.pr_auc.mean_diff - b[1].test.pr_auc.mean_diff)
    .map(([k, v]) => `<tr><td>${LABELS[k.replace("without ", "")]}</td><td>${fmt(mean(v.scores.pr_auc), 4)}</td><td>${sign(v.test.pr_auc.mean_diff)}</td>
      <td>${p(v.test.pr_auc.p_value)}</td><td>${sign(v.test.roc_auc.mean_diff)}</td><td>${p(v.test.roc_auc.p_value)}</td></tr>`).join("");
  el.innerHTML = `<p class="muted small">5-fold CV on the training split only (scripts/feature_experiment.py, same folds as training; the test set is not used).
      Raw inputs vs raw + engineered features (WHO BMI class, age×BMI, comorbidity count, adult flag; Stage 2 adds ADA HbA1c/glucose range flags).
      p = Nadeau–Bengio corrected paired t-test over the 5 folds; with only 5 folds a large p means “no evidence”, not “no effect”.
      The Decision Tree is untuned and unconstrained; Gradient Boosting uses the deployed hyperparameters.</p>
    <div class="table-wrap"><table><thead><tr><th>Stage</th><th>Model</th><th>PR-AUC raw</th><th>PR-AUC engineered</th><th>Δ</th><th>Folds improved</th><th>p</th><th>Verdict</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <p class="muted small">The engineered features give the linear model a small, consistent gain (it cannot form these non-linear terms itself) but no
      measurable gain for the selected Gradient Boosting model, which can learn such interactions from the raw inputs. Stage 2’s extra flags are built on the leaked lab values.</p>
    <h3>Which Stage 1 inputs matter? (drop-one ablation, Gradient Boosting)</h3>
    <p class="muted small">All six inputs: PR-AUC ${fmt(mean(base.pr_auc), 4)}, ROC-AUC ${fmt(mean(base.roc_auc), 4)}. Each row replaces one input by a constant.</p>
    <div class="table-wrap"><table><thead><tr><th>Removed input</th><th>PR-AUC</th><th>Δ PR-AUC</th><th>p</th><th>Δ ROC-AUC</th><th>p</th></tr></thead>
      <tbody>${abl}</tbody></table></div>
    <p class="muted small">All six inputs are kept: each removal lowers the mean CV score, most clearly for age and BMI. This is evidence for feature
      selection on this dataset, not causal importance.</p>`;
}

/* Plain-English Data & method summary; every number comes from metrics.json or the leakage report. */
function renderDataMethod() {
  const m = state.metrics, a = m.dataset.audit, cl = m.dataset.cleaning, sp = m.dataset.split;
  const L = state.leakage, s1 = m.models[m.selected["1"]], s2 = m.models[m.selected["2"]];
  const dedup = L?.counts.deduplicated;
  $("#dmDataset").innerHTML = `<p>A public Kaggle dataset, <b>iammustafatz/diabetes-prediction-dataset</b>. Each row is one patient record with eight inputs
      and a yes/no diabetes label. How the records were collected and how the labels were assigned is not documented.</p>
    <dl class="kv">
      <dt>Raw records</dt><dd>${num(a.rows)} (${pct(a.positive_rate, 2)} diabetic)</dd>
      <dt>After removing exact duplicates</dt><dd>${num(cl.rows_after)}${dedup ? ` (${pct(dedup.positives / dedup.records, 2)} diabetic)` : ""} — ${num(cl.duplicates_removed)} duplicates removed</dd>
      <dt>Stage 1 inputs <span class="tag primary">primary</span></dt><dd>age, gender, BMI, hypertension, heart disease, smoking history</dd>
      <dt>Stage 2 adds <span class="tag">exploratory</span></dt><dd>HbA1c and blood glucose (only 18 distinct values each)</dd>
      <dt>Label</dt><dd>diabetes: yes (1) / no (0)</dd>
    </dl>`;
  $("#dmPrep").innerHTML = `<ul class="tight">
      <li><b>Duplicates first.</b> ${num(cl.duplicates_removed)} exact duplicate rows were removed <i>before</i> splitting, so no identical record
        can be in both training and test data. There is no patient ID, so near-duplicates cannot be detected.</li>
      <li><b>Missing information.</b> There are no empty cells, but smoking history is “No Info” for ${pct(a.smoking_no_info_rate)} of records (kept as its
        own category)${L ? `, and BMI is exactly ${L.imputed_bmi_raw.value} for ${pct(L.imputed_bmi_raw.share)} — a fill-in value used by the dataset’s authors` : ""}.</li>
      <li><b>No peeking at test data.</b> Numbers are rescaled and categories encoded inside the model pipeline, so these steps learn only from training data.</li>
      <li><b>Extra features</b> use fixed published cut-offs (WHO BMI classes, age × BMI, number of conditions, adult flag), never statistics from the data.</li>
    </ul>`;
  $("#dmMethod").innerHTML = `<ul class="tight">
      <li><b>One fixed split.</b> ${num(sp.train)} records for training, ${num(sp.test)} held out for the final test (80/20, same diabetic share in each, seed ${sp.seed}).
        Both stages are tested on exactly the same records.</li>
      <li><b>Five model families</b> — logistic regression, decision tree, random forest, gradient boosting and a small neural network — each tuned with
        cross-validation on the training data only. The best by cross-validated PR-AUC was ${s1.model} for Stage 1 and ${s2.model} for Stage 2.</li>
      <li><b>Decision threshold</b> chosen on training data (out-of-fold predictions) to balance missed cases and false alarms:
        ${pct(s1.cv.f1_threshold_from_oof)} for Stage 1.</li>
      <li><b>Explanations</b> are exact Shapley values (SHAP): each input’s share of the change from an average reference record.</li>
      <li><b>Stage 1 is the primary model.</b> Stage 2 is kept as an exploratory demonstration because of the leakage described next.</li>
    </ul>`;
  const n = L?.counts;
  $("#dmEval").innerHTML = `<p>The held-out test set was used only for reporting: ROC-AUC, PR-AUC, precision, recall, specificity, F1, Brier score, calibration,
      confusion matrices, bootstrap 95% confidence intervals and McNemar / paired-bootstrap comparisons (see Model performance).</p>
    <p><b>Target leakage in the lab values.</b> ${n ? `Some HbA1c and glucose values only ever occur with one label. In the raw data
      ${num(n.raw.diabetic_only.records)} records hold a value seen only on diabetic records and ${num(n.raw.non_diabetic_only.records)} a value seen only
      on non-diabetic ones (after deduplication: ${num(n.deduplicated.diabetic_only.records)} and ${num(n.deduplicated.non_diabetic_only.records)};
      in the test set: ${num(n.test.diabetic_only.records)} and ${num(n.test.non_diabetic_only.records)}). Those values reveal the label, so Stage 2’s high
      scores mostly reflect how the dataset was built.` : leakageUnavailable()}</p>
    <p><b>Limitations</b></p>
    <ul class="tight">
      <li>One public dataset with undocumented, likely partly synthetic labels; no external or clinical validation.</li>
      <li>Probabilities reflect this dataset’s ${pct(sp.test_positive_rate)} diabetic share, not any real population.</li>
      <li>The lab-value leakage cannot be removed with this data; it needs real measurements with independently assigned diagnoses.</li>
      <li>No patient IDs and imputed BMI values. Uncertainty is reported for the test metrics (bootstrap CIs) and per risk band (observed rates),
        but there is no per-patient confidence interval.</li>
    </ul>`;
}

route();
