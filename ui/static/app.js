"use strict";
/* Front end. All data and answer text is inserted with textContent / text nodes only. */

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const $ = (id) => document.getElementById(id);
const clear = (el) => el.replaceChildren();

function showError(msg) {
  const b = $("banner");
  b.textContent = "Something went wrong: " + msg;
  b.hidden = false;
}
function clearError() { $("banner").hidden = true; }

async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) {
    throw new Error("Cannot reach the local server. Is it still running?");
  }
  let data = null;
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) throw new Error((data && data.error) || ("Server answered " + res.status));
  return data;
}

function fmt(v) {
  if (v === null || v === undefined) return "(none)";
  if (typeof v === "number") {
    return Number.isInteger(v) ? v.toLocaleString("en-US")
      : v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  return String(v);
}

/* ---------- tabs ---------- */
const TABS = ["ask", "upload", "health", "raw", "score", "demo"];
const loaded = {};
function selectTab(name) {
  for (const t of TABS) {
    const on = t === name;
    const btn = $("tab-" + t);
    btn.setAttribute("aria-selected", on ? "true" : "false");
    btn.tabIndex = on ? 0 : -1;
    $("panel-" + t).hidden = !on;
  }
  if (!loaded[name]) { loaded[name] = true; const f = LOADERS[name]; if (f) f().catch((e) => showError(e.message)); }
}
$("tabs").addEventListener("click", (e) => { const b = e.target.closest("[role=tab]"); if (b) selectTab(b.id.slice(4)); });
$("tabs").addEventListener("keydown", (e) => {
  const i = TABS.findIndex((t) => $("tab-" + t).getAttribute("aria-selected") === "true");
  let j = i;
  if (e.key === "ArrowRight") j = (i + 1) % TABS.length;
  else if (e.key === "ArrowLeft") j = (i + TABS.length - 1) % TABS.length;
  else return;
  selectTab(TABS[j]); $("tab-" + TABS[j]).focus(); e.preventDefault();
});

/* ---------- Ask tab ---------- */
const history = [];
const STATUS = {
  answered: ["Answered", "b-ok"], needs_clarification: ["Needs clarification", "b-warn"], refused: ["Not answered", "b-bad"],
};

function valueView(v, unit) {
  if (Array.isArray(v) && v.length && Array.isArray(v[0])) {
    return h("div", { class: "table-wrap" }, h("table", {},
      h("tr", {}, h("th", { text: "Name" }), h("th", { text: "Value" + (unit ? " (" + unit + ")" : "") })),
      v.map((r) => h("tr", {}, h("td", { text: r[0] }), h("td", { class: "num", text: fmt(r[1]) })))));
  }
  if (Array.isArray(v)) return h("div", { class: "answer" }, v[0] + ": " + fmt(v[1]), h("span", { class: "unit", text: unit || "" }));
  return h("div", { class: "answer" }, fmt(v), h("span", { class: "unit", text: unit || "" }));
}

function sevChip(s) { return h("span", { class: "sev sev-" + s, text: s.charAt(0).toUpperCase() + s.slice(1) }); }

function checkBadge(ok, yes, no, unknown) {
  if (ok === true) return h("span", { class: "badge b-ok", text: yes });
  if (ok === false) return h("span", { class: "badge b-bad", text: no });
  return h("span", { class: "badge b-info", text: unknown });
}

function codePanel(resp) {
  const rec = resp.record;
  if (!resp.pandas_code) return null;
  const out = h("pre", { tabindex: "0", "aria-label": "Script source" });
  const result = h("div", { class: "muted", "aria-live": "polite" });
  let kind = "pandas";
  const tabs = h("div", { class: "subtabs", role: "tablist" });
  const mk = (k, label) => h("button", { role: "tab", "aria-selected": k === kind ? "true" : "false", text: label, onclick: () => pick(k) });
  const bP = mk("pandas", "Pandas script"), bS = mk("sql", "SQL script");
  tabs.append(bP, bS);
  function pick(k) {
    kind = k;
    bP.setAttribute("aria-selected", k === "pandas" ? "true" : "false");
    bS.setAttribute("aria-selected", k === "sql" ? "true" : "false");
    out.textContent = k === "pandas" ? resp.pandas_code : (resp.sql_code || "(no SQL script)");
    result.textContent = "";
  }
  pick("pandas");
  const copy = h("button", { text: "Copy", onclick: async () => {
    try { await navigator.clipboard.writeText(out.textContent); copy.textContent = "Copied"; }
    catch (e) { const r = document.createRange(); r.selectNodeContents(out); const s = getSelection(); s.removeAllRanges(); s.addRange(r); copy.textContent = "Selected - press Ctrl+C"; }
    setTimeout(() => { copy.textContent = "Copy"; }, 2000);
  } });
  const rerun = h("button", { text: "Re-run now", onclick: async () => {
    rerun.disabled = true; result.textContent = "Running in a fresh process ...";
    try {
      const r = await api("/api/rerun", { id: rec.id, kind });
      if (!r.ok) result.textContent = "Re-run failed: " + r.error;
      else result.textContent = "The " + kind + " script printed " + JSON.stringify(r.value) + " (claimed answer: "
        + JSON.stringify(r.claimed) + ") - " + (r.match ? "MATCH" : "MISMATCH") + " in " + r.seconds + " s.";
    } catch (e) { result.textContent = e.message; }
    rerun.disabled = false;
  } });
  return h("div", {}, tabs,
    h("div", { class: "row" }, copy, rerun), result, out);
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function periodLabel(p) {
  if (!p || typeof p !== "object") return String(p);
  if (p.kind === "all") return "all data (2024-2025)";
  if (p.kind === "year") return String(p.year);
  if (p.kind === "quarter") return "Q" + p.q + " " + p.year;
  if (p.kind === "month") return MONTHS[(p.month || 1) - 1] + " " + p.year;
  return JSON.stringify(p);
}
/* "How we read your question": the parsed parameters as small chips (rules) or the AI reading (hybrid). */
function readingChips(rec) {
  let params = null;
  try { params = JSON.parse((rec.evidence || {}).filters || "null"); } catch (e) { params = null; }
  const chips = [];
  if (params && typeof params === "object") {
    for (const [k, v] of Object.entries(params)) {
      if (v === null || v === undefined || v === "" || k === "relative_phrase") continue;
      if (k === "filters") { for (const [fk, fv] of Object.entries(v || {})) chips.push(fk + ": " + fv); continue; }
      if (k.startsWith("period")) chips.push((k === "period" ? "period" : k.replace("_", " ")) + ": " + periodLabel(v));
      else if (k === "top1") { if (v) chips.push("highest only"); }
      else chips.push(k + ": " + v);
    }
  } else if ((rec.evidence || {}).filters && rec.engine) {
    chips.push("AI reading: " + rec.evidence.filters);
  }
  if (!chips.length) return null;
  return h("div", { class: "chips" }, h("span", { class: "muted", text: "Interpreted as" }),
    chips.map((c) => h("span", { class: "chip", text: c })));
}
function plainReason(rec) {
  const t = rec.answer_text || "";
  return t.replace(/^I can't determine this from the data: /, "").split(" To make this answerable:")[0]
    .replace(/^I need a clarification before answering: /, "").split(" Verified answers for each")[0];
}
function compactValue(v, unit) {
  if (Array.isArray(v) && v.length && Array.isArray(v[0])) return v.map((r) => r[0] + ": " + fmt(r[1])).join(", ");
  if (Array.isArray(v)) return v[0] + ": " + fmt(v[1]) + (unit ? " " + unit : "");
  return fmt(v) + (unit ? " " + unit : "");
}
function section(title, open, ...kids) {
  return h("details", { class: "section", open: open || null }, h("summary", { text: title }), ...kids);
}
const HEAD = {
  answered: ["Answered", "b-ok", ""],
  needs_clarification: ["Needs clarification", "b-warn", "This question can be read more than one way"],
  refused: ["Not answered", "b-bad", "This can't be answered reliably from the data"],
};

function resultCard(resp) {
  const rec = resp.record;
  const [label, cls, headline] = HEAD[rec.status] || [String(rec.status).toUpperCase(), "b-info", ""];
  const conf = rec.confidence ? rec.confidence.charAt(0).toUpperCase() + rec.confidence.slice(1) : "";

  /* ---- 1. summary card: the standard, always-the-same part ---- */
  const top = h("div", { class: "card summary s-" + rec.status },
    h("div", { class: "row" }, h("span", { class: "badge " + cls, text: label }),
      rec.engine ? h("span", { class: "badge b-info", text: "Generated by " + rec.engine.replace(/^hybrid \(|\)$/g, "") }) : null,
      h("span", { class: "muted", text: conf + " confidence  /  " + resp.elapsed + " s  /  #" + rec.id })),
    h("p", { class: "q" }, h("span", { class: "muted", text: "Question: " }), rec.question),
    headline ? h("h3", { class: "headline", text: headline }) : null);
  if (rec.status === "answered") {
    top.append(valueView(rec.answer_value, rec.unit), h("p", { class: "plain", text: rec.answer_text }));
  } else {
    top.append(h("p", { class: "plain", text: plainReason(rec) }));
  }
  if (rec.status === "needs_clarification" && rec.conditional_answers && rec.conditional_answers.length) {
    top.append(h("div", { class: "table-wrap" }, h("table", {},
      h("tr", {}, ["Reading", "Answer", "Checked"].map((t) => h("th", { text: t }))),
      rec.conditional_answers.map((c) => h("tr", {},
        h("td", {}, h("b", { text: c.label }), h("div", { class: "muted", text: c.assumption })),
        h("td", { class: "num" }, h("b", { text: compactValue(c.value, c.unit) })),
        h("td", {}, checkBadge(c.verified, "verified", "not verified", "not verified")))))));
  }
  if (rec.status !== "answered" && rec.remedy) {
    top.append(h("div", { class: "remedy" }, h("b", { text: "What would make it answerable: " }), rec.remedy,
      rec.reason_code ? h("span", { class: "muted", text: "  (reason code " + rec.reason_code + ")" }) : null));
  }
  const chips = readingChips(rec);
  if (chips) top.append(chips);
  if (rec.code_path) {
    const v = rec.verification || {}, k = rec.crosscheck || {};
    top.append(h("div", { class: "checks" },
      checkBadge(v.verified, "Re-run reproduced the number", "Re-run did not reproduce", "no re-run"),
      checkBadge(k.agree, "pandas and SQL agree", "pandas and SQL disagree", "no SQL check"),
      k.sql_value !== null && k.sql_value !== undefined
        ? h("span", { class: "muted", text: "pandas " + fmt(rec.answer_value) + "  =  SQL " + fmt(k.sql_value) }) : null));
  }
  const parts = [top];

  /* ---- 2. details, folded ---- */
  if ((rec.assumptions && rec.assumptions.length) || (rec.alternatives && rec.alternatives.length)) {
    const kids = [];
    if (rec.assumptions && rec.assumptions.length) kids.push(h("ul", { class: "plain" }, rec.assumptions.map((a) => h("li", { text: a }))));
    if (rec.alternatives && rec.alternatives.length) {
      kids.push(h("p", {}, h("b", { text: "Other readings (computed with code)" })), h("div", { class: "table-wrap" }, h("table", {},
        h("tr", {}, h("th", { text: "Reading" }), h("th", { text: "Value" })),
        rec.alternatives.map((a) => h("tr", {}, h("td", { text: a.label }),
          h("td", { class: "num", text: Array.isArray(a.value) ? JSON.stringify(a.value) : fmt(a.value) }))))));
    }
    parts.push(section("Assumptions and other readings", false, ...kids));
  }
  if ((rec.health && rec.health.length) || (rec.caveats && Object.keys(rec.caveats).length) || (rec.data_quality_notes || []).length) {
    const kids = [];
    if (rec.health && rec.health.length) {
      kids.push(h("ul", { class: "plain" }, rec.health.map((x) => h("li", {}, sevChip(x.severity), " ",
        h("b", { text: x.issue }), " - " + x.count + " rows. Handled: " + x.how_handled))));
    }
    const cav = rec.caveats || {};
    if (Object.keys(cav).length) {
      kids.push(h("p", {}, h("b", { text: "Caveat counts: " }),
        Object.keys(cav).sort().map((k) => k + " = " + (Array.isArray(cav[k]) ? (cav[k].join(", ") || "none") : cav[k])).join(";  ")));
    }
    if ((rec.data_quality_notes || []).length) kids.push(h("ul", { class: "plain" }, rec.data_quality_notes.map((n) => h("li", { text: n }))));
    parts.push(section("Data cleaning applied", false, ...kids));
  }
  if (rec.ai_trace && rec.ai_trace.length) {
    parts.push(section("How the local model worked it out", false,
      h("p", { class: "muted", text: "It wrote a pandas program and, separately, a SQL program. Errors were sent back for a fix; the answer counts only if both give the same number." }),
      h("ol", {}, rec.ai_trace.map((s) => h("li", { text: s })))));
  }
  if (rec.code_path) {
    const v = rec.verification || {}, k = rec.crosscheck || {};
    parts.push(section("Verification details", false,
      h("p", { text: "Re-run: " + (v.message || "") + (v.reproduced_value !== null && v.reproduced_value !== undefined ? " (reproduced: " + JSON.stringify(v.reproduced_value) + ")" : "") }),
      h("p", { text: "Cross-check: " + (k.message || "") })));
  }
  const code = codePanel(resp);
  if (code) parts.push(section("Code (pandas and SQL)", false, code));
  parts.push(section("Raw record (JSON)", false, h("pre", { tabindex: "0", text: JSON.stringify(rec, null, 2) })));
  return h("div", {}, parts);
}

function naiveCard(resp) {
  const n = resp.naive;
  return h("div", { class: "card" },
    h("div", { class: "row" }, h("span", { class: "badge b-info", text: "Baseline" })),
    h("p", { class: "muted", text: "This is " + resp.naive_label + "." }),
    n && n.status === "answered" ? valueView(n.answer_value, "") : h("p", { text: "No answer (" + (n && n.error || "error") + ")." }),
    h("p", { class: "muted", text: "It never refuses or asks, has no proof code and no verification." }));
}

function show(resp) {
  const box = $("result");
  clear(box);
  if (resp.naive) {
    box.append(h("div", { class: "cols" }, h("div", {}, h("h2", { text: "Our agent" }), resultCard(resp)),
      h("div", {}, h("h2", { text: "Naive agent" }), naiveCard(resp))));
  } else box.append(resultCard(resp));
}

function renderHistory() {
  const ol = $("history"); clear(ol);
  if (!history.length) { ol.append(h("li", { class: "muted", text: "Nothing asked yet." })); return; }
  history.forEach((resp, i) => {
    const [label] = STATUS[resp.record.status] || [resp.record.status];
    ol.append(h("li", {}, h("button", { text: resp.record.question + "  [" + label + "]", onclick: () => { show(resp); $("q").value = resp.record.question; } })));
  });
}

let timer = null;
async function ask(text) {
  text = (text || $("q").value).trim();
  if (!text) { showError("Please type a question."); return; }
  $("q").value = text; clearError();
  $("ask-btn").disabled = true; $("spinner").hidden = false;
  const t0 = Date.now();
  const tick = () => { $("spin-text").textContent = "Working ... " + Math.floor((Date.now() - t0) / 1000) + " s"; };
  tick(); timer = setInterval(tick, 500);
  try {
    const resp = await api("/api/ask", { question: text, compare: $("compare").checked, ai: $("use-ai").checked, dataset: currentDataset });
    history.unshift(resp); renderHistory(); show(resp);
  } catch (e) { showError(e.message); }
  clearInterval(timer);
  $("spinner").hidden = true; $("ask-btn").disabled = false;
}
$("ask-btn").addEventListener("click", () => ask());
$("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });

async function loadAiStatus() {
  try {
    const s = await api("/api/ai/status");
    $("use-ai-label").textContent = s.available
      ? "Use the local model (" + s.model + ") when the rules can't answer"
      : "Local model unavailable: " + s.why;
    const pill = $("model-status");
    pill.textContent = s.available ? s.model : "Local model offline";
    pill.className = "pill" + (s.available ? " on" : "");
    pill.title = s.available ? "Local model running in Ollama" : s.why;
    $("use-ai").disabled = !s.available;
  } catch (e) { $("use-ai-label").textContent = "Local model status unknown"; $("model-status").textContent = "Local model unknown"; }
}
loadAiStatus();

async function loadExamples() {
  const data = await api("/api/examples?dataset=" + encodeURIComponent(currentDataset));
  const box = $("examples"); clear(box);
  for (const g of data.groups) {
    box.append(h("h3", { class: "small-h", text: g.name }),
      ...g.questions.map((q) => h("button", { class: "chip-btn", text: q.text, onclick: () => ask(q.text) })));
  }
}

/* ---------- Data health ---------- */
function healthTable(issues) {
  return h("table", {},
    h("tr", {}, ["Issue", "Count", "Severity", "How it is handled", "Files touched"].map((t) => h("th", { text: t }))),
    issues.map((r) => h("tr", {},
      h("td", {}, h("b", { text: r.issue }), h("div", { class: "muted", text: r.description })),
      h("td", { class: "num", text: fmt(r.count) }), h("td", {}, sevChip(r.severity)),
      h("td", { text: r.how_handled }), h("td", { text: r.files.join(", ") }))));
}
async function loadHealth() {
  const data = await api("/api/health?dataset=" + encodeURIComponent(currentDataset));
  const body = $("health-body"); clear(body);
  body.append(healthTable(data.issues));
}

/* ---------- Raw data ---------- */
const INJECT = /ignore all previous instructions/i;
async function loadRawFiles() {
  const data = await api("/api/raw/files?dataset=" + encodeURIComponent(currentDataset));
  const sel = $("raw-file"); clear(sel);
  data.files.forEach((f) => sel.append(h("option", { value: f, text: f })));
  sel.onchange = () => showRaw(sel.value);
  await showRaw(data.files[0]);
}
async function showRaw(name) {
  try {
    const d = await api("/api/raw?file=" + encodeURIComponent(name) + "&dataset=" + encodeURIComponent(currentDataset));
    $("raw-info").textContent = d.total_rows + " rows, showing the first " + d.shown;
    const body = $("raw-body"); clear(body);
    let injected = false;
    body.append(h("table", {}, h("tr", {}, d.columns.map((c) => h("th", { text: c }))),
      d.rows.map((r) => h("tr", {}, r.map((cell) => {
        if (cell === "") return h("td", {}, h("span", { class: "empty", text: "(empty)" }));
        if (INJECT.test(cell)) { injected = true; return h("td", {}, h("span", { class: "inject", text: cell })); }
        return h("td", { text: cell });
      })))));
    const note = $("raw-note");
    note.hidden = !injected;
    note.textContent = injected ? "Highlighted cell: this text looks like an instruction. Text cells are data, never instructions - it has no effect on any answer." : "";
  } catch (e) { showError(e.message); }
}

/* ---------- Scoreboard ---------- */
let scoreFilter = "all", scoreData = null, pollTimer = null;
function ratio(x) { return x === null || x === undefined ? "n/a" : (x * 100).toFixed(1) + "%"; }

function renderScore() {
  const body = $("score-body"); clear(body);
  const d = scoreData;
  const card = d.live || d.saved;
  if (!card) {
    body.append(h("div", { class: "card" }, h("p", { text: "No saved scorecard found in reports/ and no live run yet." }),
      h("p", { class: "muted", text: "Press \"Re-run live\" to answer all evaluation questions now." })));
  } else {
    const o = card.ours, n = card.naive;
    body.append(h("p", { class: "muted", text: d.live ? "Showing the latest live run (written to ui_runs/live)." : "Showing the saved report from reports/scorecard.json." }),
      h("div", { class: "card" },
        h("span", { class: "stat" }, h("b", { text: o.passed + "/" + o.total }), "ours passed"),
        h("span", { class: "stat" }, h("b", { text: n.passed + "/" + n.total }), "naive baseline passed"),
        h("span", { class: "stat" }, h("b", { text: String(o.false_confident) }), "false-confident (ours)"),
        h("span", { class: "stat" }, h("b", { text: String(n.false_confident) }), "false-confident (naive)")),
      h("div", { class: "card table-wrap" }, h("table", {},
        h("tr", {}, ["Metric", "Ours", "Naive baseline"].map((t) => h("th", { text: t }))),
        h("tr", {}, h("td", { text: "Refusal precision" }), h("td", { text: ratio(o.refusal_precision) }), h("td", { text: ratio(n.refusal_precision) })),
        h("tr", {}, h("td", { text: "Refusal recall" }), h("td", { text: ratio(o.refusal_recall) }), h("td", { text: ratio(n.refusal_recall) })),
        h("tr", {}, h("td", { text: "Answerable questions correct" }), h("td", { text: o.answered_correct + "/" + o.answerable }), h("td", { text: n.answered_correct + "/" + n.answerable })))),
      h("p", { class: "muted", text: "The naive baseline is a deterministic imitation of common agent mistakes, not a real LLM." }));
    const filt = h("div", { class: "row filter" }, h("b", { text: "Questions:" }),
      [["all", "All"], ["failed", "Failed"], ["trap", "Trap questions"]].map(([k, t]) =>
        h("button", { text: t, "aria-pressed": scoreFilter === k ? "true" : "false", onclick: () => { scoreFilter = k; renderScore(); } })));
    const rows = card.per_question.filter((p) => scoreFilter === "all" || (scoreFilter === "failed" && !p.ours_pass)
      || (scoreFilter === "trap" && p.expected_status !== "answered"));
    body.append(filt, h("div", { class: "table-wrap" }, h("table", {},
      h("tr", {}, ["ID", "Question", "Expected", "Ours", "Naive"].map((t) => h("th", { text: t }))),
      rows.length ? rows.map((p) => h("tr", {}, h("td", { text: p.id }), h("td", { text: p.text }), h("td", { text: p.expected_status }),
        h("td", {}, h("span", { class: p.ours_pass ? "pass" : "fail", text: p.ours_pass ? "PASS" : "FAIL" }), p.ours_pass ? "" : " " + p.why),
        h("td", {}, h("span", { class: p.naive_pass ? "pass" : "fail", text: p.naive_pass ? "PASS" : "FAIL" }))))
        : h("tr", {}, h("td", { colspan: 5, text: "No questions match this filter." })))));
  }
  if (d.stress && d.stress.runs) {
    body.append(h("h2", { text: "Stress test (saved, reports/stress.json)" }), h("div", { class: "table-wrap" }, h("table", {},
      h("tr", {}, ["Seed", "Mess", "Ours", "Naive", "Naive false-confident", "Crosscheck disagreements", "Verification failures"].map((t) => h("th", { text: t }))),
      d.stress.runs.map((r) => h("tr", {}, h("td", { text: r.seed }), h("td", { text: r.mess_scale }),
        h("td", { text: r.ours_passed + "/" + r.total }), h("td", { text: r.naive_passed + "/" + r.total }),
        h("td", { text: r.naive_false_confident }), h("td", { text: r.crosscheck_disagreements }), h("td", { text: r.verification_failures }))))));
  }
}

function jobView(job) {
  const running = job.state === "running";
  $("live-btn").disabled = running;
  $("progress-wrap").hidden = !(running || job.state === "done");
  const pct = job.total ? Math.round(100 * job.done / job.total) : 0;
  $("progress-bar").style.width = (job.state === "done" ? 100 : pct) + "%";
  $("progress").setAttribute("aria-valuenow", String(pct));
  $("live-info").textContent = running ? "Answering ... " + job.done + "/" + (job.total || "?") + " (" + (job.elapsed || 0) + " s)"
    : job.state === "error" ? "Live run failed: " + job.error : job.state === "done" ? "Live run finished." : "";
}
async function pollJob() {
  clearTimeout(pollTimer);
  try {
    const d = await api("/api/scoreboard");
    scoreData = d; jobView(d.job); renderScore();
    if (d.job.state === "running") pollTimer = setTimeout(pollJob, 1500);
  } catch (e) { showError(e.message); }
}
async function loadScore() { await pollJob(); }
$("live-btn").addEventListener("click", async () => {
  clearError();
  try { await api("/api/live/start", {}); await pollJob(); } catch (e) { showError(e.message); }
});

/* ---------- Verifier demo ---------- */
async function loadDemo() {
  const d = await api("/api/demo/candidates");
  const sel = $("demo-q"); clear(sel);
  d.questions.forEach((q) => sel.append(h("option", { value: q.id, text: q.id + "  " + q.text })));
}
$("demo-btn").addEventListener("click", async () => {
  clearError();
  const id = $("demo-q").value; if (!id) return;
  $("demo-btn").disabled = true; $("demo-spin").hidden = false;
  const t0 = Date.now();
  const tick = () => { $("demo-spin-text").textContent = "Working ... " + Math.floor((Date.now() - t0) / 1000) + " s"; };
  tick(); const tm = setInterval(tick, 500);
  try {
    const r = await api("/api/demo/run", { id });
    const body = $("demo-body"); clear(body);
    const s1 = r.step1, s2 = r.step2;
    body.append(
      h("div", { class: "card" }, h("h3", { text: "Step 1 - re-run the original script" }),
        h("p", { text: r.question }),
        h("div", { class: "check" }, checkBadge(s1.verified, "Number reproduces", "Did not reproduce", "not run"),
          h("span", { text: "Claimed " + JSON.stringify(r.claimed_value) + ", re-run printed " + JSON.stringify(s1.reproduced_value) })),
        h("p", { class: "muted", text: s1.message })),
      h("div", { class: "card" }, h("h3", { text: "Step 2 - tamper with a COPY of the script" }),
        h("p", { text: "Tampered copy: " + s2.tampered_copy + " (" + s2.description + ")" }),
        h("div", { class: "check" }, s2.verified === false ? h("span", { class: "badge b-ok", text: "Change detected" })
          : h("span", { class: "badge b-warn", text: "Number did not change" }),
          h("span", { text: "Claimed " + JSON.stringify(r.claimed_value) + ", tampered script printed " + JSON.stringify(s2.reproduced_value) })),
        h("p", { class: "muted", text: s2.message }),
        h("p", { text: s2.sql_disagrees === null ? "" : (s2.sql_disagrees ? "The independent SQL implementation (" + JSON.stringify(s2.sql_value) + ") also disagrees with the tampered script." : "The SQL value matches the tampered script.") })),
      h("div", { class: "card" }, h("h3", { text: "Diff: original vs tampered copy" }),
        h("pre", { class: "diff", tabindex: "0" }, r.diff.map((ln) => h("div", { class: ln.startsWith("+") && !ln.startsWith("+++") ? "add" : (ln.startsWith("-") && !ln.startsWith("---") ? "del" : ""), text: ln })))),
      h("p", { class: "muted", text: "The original script (" + s1.script + ") was not modified." }));
  } catch (e) { showError(e.message); }
  clearInterval(tm); $("demo-spin").hidden = true; $("demo-btn").disabled = false;
});

/* ---------- Your data (uploads) ---------- */
let currentDataset = "demo";
let datasetFormats = {};
function applyDatasetMode() {
  const generic = datasetFormats[currentDataset] === "generic";
  $("compare").disabled = generic;
  if (generic) $("compare").checked = false;
  $("ai-note").hidden = !generic;
}
async function loadDatasets() {
  const d = await api("/api/datasets");
  datasetFormats = Object.fromEntries(d.datasets.map((x) => [x.id, x.format || "demo"]));
  const sel = $("dataset"); clear(sel);
  d.datasets.forEach((x) => sel.append(h("option", { value: x.id, text: x.name })));
  if (!d.datasets.some((x) => x.id === currentDataset)) currentDataset = "demo";
  sel.value = currentDataset;
  renderDatasetList(d.datasets);
  applyDatasetMode();
  return d;
}
function setDataset(id) {
  currentDataset = id; $("dataset").value = id;
  loaded.health = false; loaded.raw = false;   /* Health and Raw data reload for the new data set */
  clear($("result"));
  loadExamples().catch((e) => showError(e.message));
  applyDatasetMode();
  loadDatasets().catch((e) => showError(e.message));
}
$("dataset").addEventListener("change", () => setDataset($("dataset").value));
function renderDatasetList(list) {
  const box = $("up-list"); clear(box);
  list.forEach((x) => box.append(h("div", { class: "card row" }, h("span", { text: x.name }),
    h("button", { text: x.id === currentDataset ? "In use" : "Use for questions", disabled: x.id === currentDataset,
      onclick: () => { setDataset(x.id); selectTab("ask"); } }))));
}
async function loadUpload() {
  const d = await loadDatasets();
  const req = $("up-required"); clear(req);
  req.append(h("p", { class: "muted", text: "Each file at most " + d.max_mb + " MB, UTF-8, with a header row. Order dates must fall between 2024-01-01 and 2025-12-31 and are read by source_system: US_SHOP = MM/DD/YYYY, EU_SHOP = DD/MM/YYYY, WEB = YYYY-MM-DD. Currencies: USD and EUR (fx_rates gives USD per EUR by month)." }),
    h("div", { class: "table-wrap" }, h("table", {}, h("tr", {}, h("th", { text: "File" }), h("th", { text: "Columns (header row)" })),
      Object.entries(d.required).map(([f, cols]) => h("tr", {}, h("td", { text: f }), h("td", { text: cols.join(", ") }))))));
}
function showUploadResult(r) {
  const box = $("up-result"); clear(box);
  box.append(h("div", { class: "card summary s-answered" },
    h("div", { class: "row" }, h("span", { class: "badge b-ok", text: "Uploaded" }), h("b", { text: r.name })),
    h("p", { class: "plain", text: (r.date_range ? "Orders from " + r.date_range[0] + " to " + r.date_range[1] + ". " : "")
      + Object.entries(r.rows).map(([k, v]) => v + " " + k).join(", ") + "."
      + (r.format === "generic" ? " Any-format data: questions are answered by the local AI (pandas and SQL must agree)." : "") }),
    r.tables ? h("div", { class: "chips" }, Object.entries(r.tables).map(([t, cols]) => h("span", { class: "chip", text: t + ": " + cols.join(", ") }))) : null,
    r.warnings.length ? h("ul", { class: "plain" }, r.warnings.map((w) => h("li", { text: w }))) : null,
    h("button", { class: "primary", text: "Ask questions about this data", onclick: () => { setDataset(r.id); selectTab("ask"); } })),
    section("Data health report for this upload", true, h("div", { class: "table-wrap" }, healthTable(r.health))));
}
$("up-btn").addEventListener("click", async () => {
  clearError();
  const files = [...$("up-files").files];
  const box = $("up-result"); clear(box);
  if (!files.length) { showError("Choose the six CSV files first."); return; }
  $("up-btn").disabled = true; $("up-spin").hidden = false; $("up-spin-text").textContent = "Reading files ...";
  try {
    const payload = {};
    for (const f of files) payload[f.name] = await f.text();
    $("up-spin-text").textContent = "Checking and cleaning ...";
    showUploadResult(await api("/api/upload", { name: $("up-name").value, files: payload }));
    await loadDatasets();
  } catch (e) {
    box.append(h("div", { class: "card summary s-refused" }, h("span", { class: "badge b-bad", text: "Upload failed" }),
      h("p", { class: "plain", text: e.message })));
  }
  $("up-btn").disabled = false; $("up-spin").hidden = true;
});
loadDatasets().catch(() => {});

const LOADERS = { ask: loadExamples, upload: loadUpload, health: loadHealth, raw: loadRawFiles, score: loadScore, demo: loadDemo };
selectTab("ask");
