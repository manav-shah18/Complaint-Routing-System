/*
 * Frontend for the Complaint Routing System.
 *
 * Talks ONLY to the backend API (never to the model or database directly):
 *   GET  /health       -> which model is serving
 *   POST /predict      -> classify without saving
 *   POST /complaints   -> classify and save
 *   GET  /complaints   -> history
 */

const API = window.location.origin;

const el = (id) => document.getElementById(id);

// ---------------------------------------------------------------- helpers

function setHidden(node, hidden) {
  node.classList.toggle("hidden", hidden);
}

function pct(value) {
  return (value * 100).toFixed(1) + "%";
}

async function apiRequest(path, options) {
  const response = await fetch(API + path, options);
  let data;
  try {
    data = await response.json();
  } catch (_err) {
    data = {};
  }
  if (!response.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((item) => item.msg).join("; ")
      : data.detail;
    throw new Error(detail || `Request failed (${response.status}). Please try again.`);
  }
  return data;
}

function chip(text, cssClass, tag) {
  const span = document.createElement("span");
  span.className = "chip" + (cssClass ? " " + cssClass : "");
  span.textContent = text;
  if (tag) {
    const tagEl = document.createElement("span");
    tagEl.className = "tag";
    tagEl.textContent = tag;
    span.appendChild(tagEl);
  }
  return span;
}

function fillChips(container, items, cssClass) {
  container.innerHTML = "";
  if (!items || items.length === 0) {
    container.appendChild(chip("none found", "muted"));
    return;
  }
  items.forEach((item) => container.appendChild(chip(item.text, cssClass, item.tag)));
}

function fillKeyValues(table, rows) {
  table.innerHTML = "";
  rows.forEach(([key, value]) => {
    const tr = document.createElement("tr");
    const k = document.createElement("td");
    k.textContent = key;
    const v = document.createElement("td");
    v.textContent = value;
    tr.append(k, v);
    table.appendChild(tr);
  });
}

function drawBars(container, probabilities) {
  container.innerHTML = "";
  if (!probabilities) {
    container.appendChild(chip("not available for this model", "muted"));
    return;
  }
  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  const top = entries[0][0];
  entries.forEach(([name, value]) => {
    const row = document.createElement("div");
    row.className = "bar-row" + (name === top ? " top" : "");

    const label = document.createElement("span");
    label.textContent = name;

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = Math.max(value * 100, 0.5) + "%";
    track.appendChild(fill);

    const val = document.createElement("span");
    val.className = "bar-value";
    val.textContent = pct(value);

    row.append(label, track, val);
    container.appendChild(row);
  });
}

// ---------------------------------------------------------------- rendering

function renderResult(data) {
  // Un-hide FIRST, not last. This function has no try/catch around each
  // section, so if a future field turns out missing or a shape changes and
  // one of the lines below throws, whatever rendered before that point stays
  // visible instead of the whole panel silently staying hidden behind a
  // generic error message. Costs nothing today (nothing here currently
  // throws); only matters the day something does.
  setHidden(el("results"), false);

  // Routing decision. A complaint that failed the quality gate is routed to
  // "Human Review"; the model's own guess is shown underneath as a suggestion.
  const deptValue = el("dept-value");
  deptValue.textContent = data.department;
  deptValue.className = data.suggested_department ? "big dept-review" : "big";

  if (data.suggested_department) {
    el("dept-conf").textContent =
      "model suggested: " + data.suggested_department +
      " (" + pct(data.suggested_department_confidence) + ")";
  } else {
    el("dept-conf").textContent = "confidence " + pct(data.department_confidence);
  }

  const urgency = el("urgency-value");
  urgency.textContent = data.urgency;
  urgency.className = "big urgency-" + data.urgency;
  el("urgency-conf").textContent =
    data.urgency_confidence != null ? "confidence " + pct(data.urgency_confidence) : "rule-based estimate";

  const statusEl = el("status-value");
  statusEl.textContent = data.routing_status.replace("_", " ");
  statusEl.className = "big status-" + data.routing_status;

  // Low-quality input: show why it was held back instead of a confident answer.
  const reasons = data.review_reasons || [];
  const warning = el("review-warning");
  const list = el("review-reasons");
  list.innerHTML = "";
  if (reasons.length) {
    reasons.forEach((reason) => {
      const li = document.createElement("li");
      li.textContent = reason;
      list.appendChild(li);
    });
    setHidden(warning, false);
  } else {
    setHidden(warning, true);
  }
  el("saved-id").textContent = data.complaint_id ? "saved as #" + data.complaint_id : "not saved";

  el("urgency-source-note").textContent =
    data.urgency_source === "model"
      ? "Urgency came from the model's urgency head. Note: it was trained on heuristic urgency labels, not human-verified ones."
      : "This model has no urgency head, so urgency came from the documented keyword rule (heuristic fallback).";

  // NLP panel
  const steps = data.nlp_steps || {};
  el("nlp-clean").textContent = steps.clean_text || "(empty)";
  el("nlp-processed").textContent = steps.processed_text || "(empty)";

  fillChips(
    el("nlp-pos"),
    (steps.pos_tags || []).slice(0, 60).map(([token, tag]) => ({ text: token, tag })),
  );

  fillChips(
    el("nlp-entities"),
    (data.entities || []).map((e) => ({ text: e.text, tag: e.label })),
    "entity",
  );

  const info = data.extracted_information || {};
  const signals = info.urgency_signals || {};
  fillKeyValues(el("nlp-extracted"), [
    ["Money", (info.money || []).join(", ") || "—"],
    ["Dates", (info.dates || []).join(", ") || "—"],
    ["Order IDs", (data.order_ids || []).join(", ") || "—"],
    ["Emails", (info.emails || []).join(", ") || "—"],
    ["URLs", (info.urls || []).join(", ") || "—"],
    ["Phone numbers", (info.phone_numbers || []).join(", ") || "—"],
    ["Urgency keywords", (signals.matched_keywords || []).join(", ") || "—"],
  ]);

  const features = steps.linguistic_features || {};
  fillKeyValues(el("nlp-features"), [
    ["Word count", features.word_count ?? "—"],
    ["Adjective ratio", features.adjective_ratio?.toFixed(3) ?? "—"],
    ["Adverb ratio", features.adverb_ratio?.toFixed(3) ?? "—"],
    ["Noun ratio", features.noun_ratio?.toFixed(3) ?? "—"],
    ["Verb count", features.verb_count ?? "—"],
  ]);

  // DL panel
  const model = data.model_info || {};
  el("dl-model-note").textContent =
    "Model: " + (model.run_name || "unknown") + " (" + (model.model_type || "?") + ") running on " + (model.device || "?") + ".";

  drawBars(el("dl-dept-bars"), data.department_probabilities);
  drawBars(el("dl-urgency-bars"), data.urgency_probabilities);

  const explanation = data.explanation || {};
  if (explanation.attention_weights_available) {
    el("dl-attention-note").textContent =
      "These are the words the model's attention layer weighted most heavily when choosing a department.";
    fillChips(
      el("dl-tokens"),
      (explanation.important_tokens || []).map((t) => ({ text: t.token, tag: t.weight.toFixed(3) })),
      "token",
    );
  } else {
    el("dl-attention-note").textContent =
      "The feedforward baseline has no attention layer, so per-word importance is not available. Train the LSTM or GRU model to see this.";
    el("dl-tokens").innerHTML = "";
  }
}

function renderHistory(payload) {
  const table = el("history-table");
  const tbody = table.querySelector("tbody");
  tbody.innerHTML = "";

  if (!payload.complaints || payload.complaints.length === 0) {
    setHidden(table, true);
    setHidden(el("history-empty"), false);
    return;
  }

  payload.complaints.forEach((row) => {
    const tr = document.createElement("tr");
    const snippet = row.complaint_text.length > 110 ? row.complaint_text.slice(0, 110) + "…" : row.complaint_text;
    const when = new Date(row.created_at).toLocaleString();

    [
      row.id,
      snippet,
      row.department,
      row.urgency,
      row.department_confidence == null ? "—" : pct(row.department_confidence),
      row.routing_status,
      when,
    ].forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (index === 1) td.className = "complaint-cell";
      if (index === 3) td.className = "urgency-" + row.urgency;
      if (index === 5) td.className = "status-" + row.routing_status;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  setHidden(el("history-empty"), true);
  setHidden(table, false);
}

// ---------------------------------------------------------------- actions

async function loadHealth() {
  const banner = el("model-banner");
  try {
    const data = await apiRequest("/health");
    if (data.model_loaded) {
      const info = data.model_info || {};
      banner.textContent =
        "Model ready: " + (info.run_name || "trained model") + " — " + data.departments.length + " departments, " +
        data.database_complaints + " complaints stored.";
      banner.classList.remove("bad");
    } else {
      banner.textContent = data.model_load_error
        ? "Model unavailable: " + data.model_load_error
        : "No trained model is loaded. Check the model setup, then restart the server.";
      banner.classList.add("bad");
    }
  } catch (err) {
    banner.textContent = "Cannot reach the backend. Is the server running?";
    banner.classList.add("bad");
  }
}

async function submitComplaint() {
  const text = el("complaint-input").value.trim();
  const errorBox = el("error-box");
  const loadingBox = el("loading-box");
  const button = el("predict-btn");

  setHidden(errorBox, true);

  if (text.length < 10) {
    errorBox.textContent = "Please enter a complaint of at least 10 characters.";
    setHidden(errorBox, false);
    return;
  }

  const endpoint = el("save-checkbox").checked ? "/complaints" : "/predict";

  button.disabled = true;
  setHidden(loadingBox, false);
  setHidden(el("results"), true);

  try {
    const data = await apiRequest(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ complaint: text }),
    });

    renderResult(data);
    if (endpoint === "/complaints") {
      await loadHistory();
      await loadQueue();
      await loadHealth();
    }
  } catch (err) {
    errorBox.textContent = err.message;
    setHidden(errorBox, false);
  } finally {
    button.disabled = false;
    setHidden(loadingBox, true);
  }
}

function historyQuery() {
  const params = new URLSearchParams({ limit: "25" });
  const search = el("filter-search").value.trim();
  if (search) params.set("search", search);
  ["status", "urgency", "department", "sort"].forEach((key) => {
    const value = el("filter-" + key).value;
    if (value) params.set(key, value);
  });
  return params.toString();
}

async function loadHistory() {
  const empty = el("history-empty");
  empty.textContent = "Loading complaint history…";
  setHidden(empty, false);
  try {
    const data = await apiRequest("/complaints?" + historyQuery());
    renderHistory(data);
    if (data.total === 0) {
      empty.textContent = "No complaints match these filters.";
    }
  } catch (err) {
    empty.textContent = "Could not load history: " + err.message;
    setHidden(empty, false);
    setHidden(el("history-table"), true);
  }
}

// ---------------------------------------------------------------- queue

function renderQueueStats(summary) {
  const container = el("queue-stats");
  container.innerHTML = "";
  const needsReview = summary.by_status.needs_review || 0;

  const cards = [
    { k: "Needs review", n: needsReview, alert: needsReview > 0 },
    { k: "In progress", n: summary.by_status.in_progress || 0 },
    { k: "Queued", n: summary.by_status.queued || 0 },
    { k: "Resolved", n: summary.by_status.resolved || 0 },
    { k: "High urgency", n: summary.by_urgency.High || 0, alert: (summary.by_urgency.High || 0) > 0 },
    { k: "Total", n: summary.total },
  ];

  cards.forEach((card) => {
    const div = document.createElement("div");
    div.className = "stat" + (card.alert ? " alert" : "");
    div.innerHTML = '<span class="n"></span><span class="k"></span>';
    div.querySelector(".n").textContent = card.n;
    div.querySelector(".k").textContent = card.k;
    container.appendChild(div);
  });
}

function actionButton(label, cssClass, complaintId, nextStatus) {
  const button = document.createElement("button");
  button.className = cssClass;
  button.textContent = label;
  button.addEventListener("click", () => setStatus(complaintId, nextStatus, button));
  return button;
}

function renderQueue(payload) {
  const table = el("queue-table");
  const tbody = table.querySelector("tbody");
  tbody.innerHTML = "";

  if (!payload.complaints || payload.complaints.length === 0) {
    setHidden(table, true);
    setHidden(el("queue-empty"), false);
    return;
  }

  payload.complaints.forEach((row) => {
    const tr = document.createElement("tr");

    const snippet = row.complaint_text.length > 90
      ? row.complaint_text.slice(0, 90) + "…"
      : row.complaint_text;

    const suggested = row.suggested_department
      ? row.suggested_department +
        (row.suggested_department_confidence != null
          ? " (" + pct(row.suggested_department_confidence) + ")"
          : "")
      : row.department;

    [String(row.id), snippet, suggested, row.urgency].forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (index === 1) td.className = "complaint-cell";
      if (index === 3) td.className = "urgency-" + row.urgency;
      tr.appendChild(td);
    });

    const reasons = document.createElement("td");
    reasons.className = "reasons-cell";
    reasons.textContent = (row.review_reasons || []).join(" ") || "—";
    tr.appendChild(reasons);

    const actions = document.createElement("td");
    actions.className = "action-cell";
    if (row.routing_status === "needs_review") {
      actions.appendChild(actionButton("Start", "start", row.id, "in_progress"));
    }
    actions.appendChild(actionButton("Resolve", "resolve", row.id, "resolved"));
    actions.appendChild(actionButton("Reject", "reject", row.id, "rejected"));
    tr.appendChild(actions);

    tbody.appendChild(tr);
  });

  setHidden(el("queue-empty"), true);
  setHidden(table, false);
}

async function setStatus(complaintId, nextStatus, button) {
  button.disabled = true;
  try {
    await apiRequest("/complaints/" + complaintId + "/status", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ routing_status: nextStatus }),
    });
    await loadQueue();
    await loadHistory();
  } catch (err) {
    button.disabled = false;
    const errorBox = el("error-box");
    errorBox.textContent = err.message;
    setHidden(errorBox, false);
  }
}

async function loadQueue() {
  const queueEmpty = el("queue-empty");
  queueEmpty.textContent = "Loading review queue…";
  setHidden(queueEmpty, false);
  try {
    const [summary, queue] = await Promise.all([
      apiRequest("/queue/summary"),
      apiRequest("/complaints?status=needs_review&sort=priority&limit=25"),
    ]);
    renderQueueStats(summary);
    renderQueue(queue);
  } catch (err) {
    queueEmpty.textContent = "Could not load the queue: " + err.message;
    setHidden(queueEmpty, false);
    setHidden(el("queue-table"), true);
  }
}

async function loadDepartments() {
  try {
    const data = await apiRequest("/health");
    const select = el("filter-department");
    (data.departments || []).concat(["Human Review"]).forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      select.appendChild(option);
    });
  } catch (err) {
    /* filter simply stays as "Any department" */
  }
}

// ---------------------------------------------------------------- wiring

el("predict-btn").addEventListener("click", submitComplaint);
el("refresh-history").addEventListener("click", loadHistory);
el("refresh-queue").addEventListener("click", loadQueue);

document.querySelectorAll(".example-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    el("complaint-input").value = btn.dataset.text;
  });
});

// Filters re-query the server rather than filtering in the browser, so paging
// and totals stay correct.
["filter-status", "filter-urgency", "filter-department", "filter-sort"].forEach((id) => {
  el(id).addEventListener("change", loadHistory);
});

let searchTimer = null;
el("filter-search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(loadHistory, 250);  // debounce while typing
});

el("clear-filters").addEventListener("click", () => {
  el("filter-search").value = "";
  ["filter-status", "filter-urgency", "filter-department"].forEach((id) => (el(id).value = ""));
  el("filter-sort").value = "recent";
  loadHistory();
});

loadHealth();
loadDepartments();
loadHistory();
loadQueue();
