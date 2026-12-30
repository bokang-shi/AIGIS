"use strict";

const el = (id) => document.getElementById(id);
let token = "";
let capabilities;
let canonical = [];
let packet;
let activeJob;
let structureUrl;
let symbols = {};
let viewNumber = 0;

function item(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function announce(text, warning = false) {
  el("progress").textContent = text;
  el("progress").classList.toggle("warning", warning);
}

function problem(error) {
  announce(error.message || "The request could not be completed.", true);
}

async function api(path, data, binary = false) {
  const options = {headers: {Authorization: "Bearer " + token}, cache: "no-store",
    credentials: "omit", redirect: "error", referrerPolicy: "no-referrer"};
  if (data !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = "The private workspace could not process this request.";
    try {
      message = (await response.json()).error || message;
    } catch (_) {}
    throw new Error(message);
  }
  return binary ? response.blob() : response.json();
}

function resetView() {
  canonical = [];
  activeJob = null;
  el("consent").checked = false;
  el("retention").hidden = true;
  packet = null;
  symbols = {};
  viewNumber++;
  el("ranked").hidden = el("identity").hidden = el("exports").hidden = el("view").hidden = true;
  el("empty").hidden = false;
  for (const id of ["predictions", "evidence", "canonical", "molecule"]) el(id).replaceChildren();
  if (structureUrl) URL.revokeObjectURL(structureUrl);
  structureUrl = null;
  el("structure").removeAttribute("src");
  announce("");
}

function routes() {
  const engine = el("engine");
  const coverage = el("coverage").value;
  const installed = capabilities.available.includes(coverage);
  engine.replaceChildren();
  if (installed || capabilities.prepared_only) {
    const model = coverage === "reviewed" ? "Reviewed" : capabilities.established_model || "Preview";
    engine.add(new Option(model[0].toUpperCase() + model.slice(1) + " · Local", "local"));
  }
  const remote = coverage === "reviewed" ? "reviewed" : "historical";
  if (capabilities.provider_routes.includes(remote)) {
    const name = remote === "historical" ? "Specialist H" : "Reviewed";
    const localH = remote === "historical" && capabilities.local_specialist;
    engine.add(new Option(name + (localH ? " · Local GPU" : " · Scheduled"), remote));
  }
}

function help() {
  const engine = el("engine").value;
  const historical = engine === "historical";
  const localH = historical && capabilities.local_specialist;
  const scheduled = engine !== "local" && !localH;
  const joint = el("mode").value === "Joint Prediction";
  const reviewed = el("coverage").value === "reviewed";
  const preview = capabilities.prepared_only;
  const selective = !historical && capabilities.profiles.some(
    row => row.coverage === el("coverage").value && row.mode === el("mode").value
      && row.objective === "selective");
  el("objective").options[1].disabled = !selective;
  if (!selective) el("objective").value = "balanced";
  el("coverage-field").hidden = preview || capabilities.available.length === 1 &&
    !capabilities.profiles.some(row => row.coverage !== el("coverage").value);
  el("routing").hidden = preview || el("engine").options.length < 2;
  el("objective-field").hidden = preview || !selective;
  const maxRows = historical ? 160 : capabilities.max_queries;
  const label = el("engine").selectedOptions[0]?.textContent || "";
  const description = [];
  if (el("routing").hidden) description.push(label);
  if (el("coverage-field").hidden) description.push(reviewed ? "20,429 proteins" : "2,117 proteins");
  description.push("Up to " + maxRows + " rows");
  el("environment").textContent = preview ? "Structure preview · Up to " + maxRows + " rows" :
    description.join(" · ");
  el("strategy").textContent = joint
    ? "Share evidence across at least two distinct molecules."
    : "Score each molecule separately.";
  el("coverage-note").textContent = reviewed && !scheduled
    ? "Reviewed human proteins. The first prediction takes longer while the model loads." : "";
  el("objectiveNote").textContent = el("objective").value === "selective"
    ? reviewed ? "Use measured responses to refine the order."
      : "Keep the first three targets and reduce weak returns."
    : "";
  el("engineNote").textContent = localH
    ? "Uses the local GPU and CPU. Allow about 10 minutes for a small request. Balanced ranking only."
    : historical ? "Balanced ranking only. Up to 160 molecules." : "";
  el("response").disabled = preview || historical || (!capabilities.response && engine !== "reviewed");
  if (el("response").disabled) el("response").checked = false;
  el("response-field").hidden = el("response").disabled;
  el("responseNote").textContent = el("response").checked
    ? "Adds a relative activity score. May take longer." : "";
  el("remote").hidden = !scheduled;
  el("run").textContent = scheduled ? "Submit job" : "Predict";
  el("retention").textContent = "Save results before changing settings. Downloads expire after 30 minutes.";
  el("empty-title").textContent = joint ? "Ready for a library" : "Ready for a molecule";
  el("empty-text").textContent = preview
    ? "Paste a SMILES string or open a file and select Check inputs to view the structures."
    : "Check inputs to preview structures, or " + (scheduled ? "submit a job" : "select Predict") +
      " to rank ten targets per eligible compound.";
}

el("access").addEventListener("submit", async event => {
  event.preventDefault();
  token = el("token").value;
  el("token").value = "";
  el("error").textContent = "";
  try {
    capabilities = await api("/api/status");
    for (const option of el("coverage").options)
      option.disabled = !capabilities.prepared_only && !capabilities.profiles.some(row => row.coverage === option.value);
    if (capabilities.available.length) el("coverage").value = capabilities.available[0];
    routes();
    el("run").hidden = capabilities.prepared_only;
    el("login").hidden = true;
    el("workspace").hidden = el("lock").hidden = false;
    help();
    describe(el("semantics"), Object.fromEntries(Object.entries(capabilities.scores).filter(([k]) => k !== "interpretation")));
    el("smiles").focus();
  } catch (e) {
    token = "";
    el("error").textContent = e.message;
  }
});
el("lock").addEventListener("click", () => {
  token = "";
  resetView();
  el("request").reset();
  location.reload();
});

function requestData() {
  const lines = el("smiles").value.split(/\r?\n/).filter(line => line.trim());
  if (!lines.length || lines.length > capabilities.max_queries)
    throw new Error("Use between 1 and " + capabilities.max_queries + " molecules.");
  const rows = lines.map((line, i) => {
    const fields = line.trim().split("\t");
    if (fields.length > 2 || (fields.length === 2 && !fields[0].trim()))
      throw new Error("Use one SMILES or an ID and a tab before each SMILES.");
    const smiles = fields.pop().trim();
    const query_id = fields.length ? fields[0].trim() : "query-" + String(i + 1).padStart(3, "0");
    if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(query_id))
      throw new Error("Use short letters, digits, dots, dashes and underscores for IDs.");
    if (!smiles || /[.\s]/.test(smiles)) throw new Error("Use one parent SMILES per row, without spaces or fragments.");
    return {query_id, smiles};
  });
  if (new Set(rows.map(row => row.query_id)).size !== rows.length)
    throw new Error("Use unique query identifiers.");
  if (el("mode").value === "Joint Prediction" && rows.length < 2)
    throw new Error("Joint Prediction needs at least two distinct molecules.");
  return {mode: el("mode").value, objective: el("objective").value, coverage: el("coverage").value,
    response: el("response").checked, queries: rows};
}

function describe(node, facts) {
  node.replaceChildren();
  for (const [key, value] of Object.entries(facts)) {
    if (value && typeof value === "object") {
      for (const [name, nested] of Object.entries(value)) describeValue(node, name, nested);
    } else describeValue(node, key, value);
  }
}

function describeValue(node, key, value) {
  const label = key.replaceAll("_", " ");
  const shown = value === null ? "Unavailable" : typeof value === "string" ? value.replaceAll("_", " ")
    : typeof value === "boolean" ? (value ? "Yes" : "No") : Number.isInteger(value) ? value : value.toFixed(6);
  node.append(item("dt", label[0].toUpperCase() + label.slice(1)), item("dd", shown));
}

function rankTable(row) {
  const body = el("predictions");
  body.replaceChildren();
  const reviewed = packet.coverage === "reviewed";
  const historical = packet.delivery === "historical_h";
  el("ordinal").hidden = !historical;
  if (historical) el("ordinal").textContent =
    "H returns ordinal predictions. Parent rank shows the position before the final ordering step.";
  let columns = historical ? [["parent_rank", "Parent rank"], ["protected", "Protected"]] : reviewed
    ? [["direct_historical_support", "Historical support"], ["registered_in_2024", "2024 record"],
       ["anchor_rank", "Anchor rank"]]
    : [["retrieval_score", "Retrieval"], ["molecular_score", "Molecular"], ["ranking_score", "Ranking"]];
  if (!historical && !reviewed && row.targets.every(t => t.ranking_score === t.molecular_score)) {
    columns = [["retrieval_score", "Retrieval"], ["ranking_score", "Molecular ranking"]];
  }
  if (!reviewed && packet.objective === "selective") columns.push(["selection_score", "Selective"]);
  if (packet.response) columns.push(["response_margin", "Response"]);
  const secondary = ["retrieval_score", "molecular_score", "selection_score", "registered_in_2024", "anchor_rank"];
  const labels = row.targets.some(t => symbols[t.accession]);
  const head = el("columns");
  head.replaceChildren();
  for (const [key, title] of [["rank", "Rank"], ["accession", "UniProt"],
      ...(labels ? [["symbol", "Symbol"]] : []), ...columns]) {
    const cell = item("th", title);
    cell.scope = "col";
    if (secondary.includes(key)) cell.className = "secondary-column";
    head.append(cell);
  }
  for (const t of row.targets) {
    const tr = document.createElement("tr");
    tr.append(item("td", t.rank));
    const button = item("button", t.accession);
    button.type = "button";
    button.className = "plain";
    button.addEventListener("click", () => {
      for (const line of body.children) {
        line.classList.toggle("selected", line === tr);
        line.querySelector("button").setAttribute("aria-pressed", String(line === tr));
      }
      el("target").textContent = [t.accession, symbols[t.accession], "Evidence"].filter(Boolean).join(" · ");
      const scores = {};
      for (const [key] of columns) if (key in t) scores[key] = t[key];
      if (packet.response) scores.response_status = t.response_status;
      const facts = {...t.evidence};
      if (packet.objective === "balanced") delete facts.balanced_top_ten;
      describe(el("evidence"), {...scores, ...facts});
    });
    const cell = document.createElement("td");
    cell.append(button);
    tr.append(cell);
    if (labels) {
      const label = item("td", symbols[t.accession] || "—");
      label.className = "symbol";
      tr.append(label);
    }
    for (const [k] of columns) {
      const value = (k in t ? t[k] : t.evidence[k]) ?? null;
      const shown = value === null ? "—" : typeof value === "boolean" ? (value ? "Yes" : "No")
        : ["anchor_rank", "parent_rank"].includes(k) ? String(value) : value.toFixed(5);
      const v = item("td", shown);
      if (secondary.includes(k)) v.className = "secondary-column";
      v.title = k === "response_margin" && value === null
        ? t.response_status.replaceAll("_", " ")
        : value === null ? "Unavailable or inapplicable" : String(value);
      tr.append(v);
    }
    body.append(tr);
  }
  body.querySelector("button").click();
}

async function render() {
  const sequence = ++viewNumber;
  const id = el("molecule").value;
  const chosen = canonical.find(q => q.query_id === id);
  el("canonical").textContent = chosen.smiles;
  el("profile").textContent = el("coverage").value + " · " + el("objective").value;
  el("ranked").hidden = el("identity").hidden = true;
  el("structure").removeAttribute("src");
  el("context").textContent = "Canonical input";
  if (packet) {
    const row = packet.results.find(q => q.query_id === id);
    if (row) {
      if (row.identity_alert) {
        el("identity").textContent = "Historical overlap. Treat these hypotheses as flagged. Response evidence is withheld.";
        el("identity").hidden = false;
      }
      el("context").textContent = packet.mode;
      const evidence = row.evidence;
      if (typeof evidence.peer_weight === "number") {
        el("context").textContent += " · " + evidence.contributing_peers +
          " contributing peers · weight " + evidence.peer_weight.toFixed(3);
      } else if (typeof evidence.qualifying_peers === "number") {
        el("context").textContent += " · " + evidence.qualifying_peers + " qualifying peers";
      }
      el("order").textContent = packet.delivery === "historical_h" ? "Specialist H" :
        packet.coverage === "reviewed" ? "Reviewed" :
        el("engine").selectedOptions[0].textContent.split(" · ")[0];
      rankTable(row);
      el("ranked").hidden = false;
    } else {
      el("identity").hidden = false;
      const decision = packet.status.find(s => s.query_id === id).state;
      el("identity").textContent = decision === "overlap_guard"
        ? "Historical overlap. Ranks and library votes were withheld."
        : "The specialist withheld this row (" + decision.replaceAll("_", " ") + ").";
    }
  }
  const image = await api("/api/structure", {smiles: chosen.smiles}, true);
  if (sequence !== viewNumber) return;
  if (structureUrl) URL.revokeObjectURL(structureUrl);
  structureUrl = URL.createObjectURL(image);
  el("structure").src = structureUrl;
}

async function execute(predict) {
  const provider = el("engine").value !== "local";
  const localH = el("engine").value === "historical" && capabilities.local_specialist;
  const scheduled = provider && !localH;
  if (predict && scheduled && !el("consent").checked) {
    announce("Confirm that you want to send these molecules to the private cluster.", true);
    return;
  }
  resetView();
  el("controls").disabled = true;
  try {
    const data = requestData();
    announce("Checking inputs…");
    const checked = await api("/api/prepare", data);
    canonical = checked.rows;
    for (const row of canonical) el("molecule").add(new Option(row.query_id, row.query_id));
    el("picker").hidden = canonical.length < 2;
    el("single-query").hidden = canonical.length !== 1;
    el("single-query").textContent = canonical.length === 1 ? canonical[0].query_id : "";
    el("empty").hidden = true;
    el("view").hidden = false;
    if (window.innerWidth <= 800) el("progress").scrollIntoView({block: "start"});
    await render();
    announce(canonical.length === 1 ? "Structure ready" : canonical.length + " inputs · " + checked.distinct + " distinct structures");
    if (!predict || capabilities.prepared_only) return;
    if (el("engine").value === "historical" && canonical.length > 160)
      throw new Error("Specialist H accepts at most 160 rows. Choose Agreement for larger libraries.");
    activeJob = (await api(provider ? "/api/provider" : "/api/jobs", data)).id;
    const began = Date.now();
    const path = "/api/jobs/" + activeJob;
    while (true) {
      const status = await api(path);
      if (status.state === "failed")
        throw new Error(status.detail || "The prediction worker failed. Check the private installation using the CLI.");
      if (status.state === "complete") {
        symbols = status.symbols || {};
        break;
      }
      const elapsed = Math.floor((Date.now() - began) / 1000);
      const detail = status.detail || (scheduled ? "Waiting for the private scheduler and prediction worker"
        : status.state === "queued" ? "Queued for prediction"
        : data.coverage === "reviewed" ? "Predicting across 20,429 proteins locally"
        : localH ? "Starting Specialist H on this computer" : "Predicting targets on this computer");
      announce(detail + " · " + elapsed + " s");
      await new Promise(resolve => setTimeout(resolve, scheduled ? 5000 : 1200));
    }
    packet = await api(path + "/predictions.json");
    const complete = packet.results.length;
    const seconds = Math.max(1, Math.round((Date.now() - began) / 1000));
    const elapsed = seconds < 60 ? seconds + " s" : Math.floor(seconds / 60) + " min " + seconds % 60 + " s";
    const outcomes = complete === packet.submitted
      ? (complete === 1 ? "1 molecule ranked" : complete + " molecules ranked")
      : complete + " of " + packet.submitted + " molecules ranked";
    announce(outcomes + " · " + elapsed);
    const accepted = new Set(packet.results.map(row => row.query_id));
    for (const option of el("molecule").options) {
      if (!accepted.has(option.value)) option.text += " · withheld";
    }
    if (packet.results.length) el("molecule").value = packet.results[0].query_id;
    el("exports").hidden = false;
    el("retention").hidden = false;
    await render();
  } catch (e) {
    problem(e);
  } finally {
    el("controls").disabled = false;
  }
}

el("molecule").addEventListener("change", () => render().catch(problem));
el("request").addEventListener("submit", e => { e.preventDefault(); execute(true); });
el("preview").addEventListener("click", () => execute(false));
el("save").addEventListener("click", async () => {
  try {
    const name = el("format").value;
    const file = await api("/api/jobs/" + activeJob + "/" + name, undefined, true);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1500);
  } catch (e) {
    problem(e);
  }
});
el("smiles").addEventListener("input", resetView);
for (const id of ["mode", "objective", "coverage", "response", "engine"])
  el(id).addEventListener("change", () => {
    resetView();
    if (id === "coverage") routes();
    help();
  });
async function example(name) {
  try {
    const data = (await (await fetch("/assets/examples.json")).json())[name];
    el("smiles").value = data.queries.map(r => r.query_id + "\t" + r.smiles).join("\n");
    el("mode").value = data.mode;
    resetView();
    help();
  } catch (e) {
    problem(e);
  }
}
el("example").addEventListener("click", () => example("library"));
el("single").addEventListener("click", () => example("single"));

async function loadFile(files) {
  if (el("controls").disabled || !files.length) return;
  try {
    if (files.length !== 1 || files[0].size > 1048576)
      throw new Error("Choose one SMILES or TSV file under 1 MiB.");
    const data = (await files[0].text()).replace(/^\uFEFF/, "").trimEnd();
    const lines = data.split(/\r?\n/);
    const header = lines[0].toLowerCase().trim();
    if (/^(?:query_id|id)\tsmiles$|^smiles$/.test(header)) lines.shift();
    // Standard .smi is SMILES then optional ID. Explicit TSV headers win.
    const reverse = /^smiles\t(?:query_id|id)$/.test(header);
    if (reverse) lines.shift();
    const smi = /\.smi$/i.test(files[0].name) && !header.includes("id\tsmiles");
    const rows = lines.filter(line => line.trim()).map(line => {
      if (!smi && !reverse) return line;
      const fields = line.trim().split(/\s+/);
      if (fields.length > 2) throw new Error("Use at most one short ID per SMILES.");
      return fields.reverse().join("\t");
    });
    if (!rows.length) throw new Error("This file has no molecule rows.");
    el("smiles").value = rows.join("\n");
    resetView();
    announce(rows.length + " rows loaded. Check inputs before prediction.");
  } catch (e) {
    problem(e);
  } finally {
    el("file").value = "";
  }
}
el("load").addEventListener("click", () => el("file").click());
el("file").addEventListener("change", () => loadFile(el("file").files));
for (const type of ["dragover", "dragleave", "drop"]) {
  el("smiles").addEventListener(type, e => {
    e.preventDefault();
    el("smiles").classList.toggle("drag", type === "dragover");
    if (type === "drop") loadFile(e.dataTransfer.files);
  });
}
el("clear").addEventListener("click", () => {
  el("smiles").value = "";
  resetView();
  el("smiles").focus();
});
