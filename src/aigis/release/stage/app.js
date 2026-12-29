"use strict";

const el = (id) => document.getElementById(id);
let token = "";
let capabilities;
let canonical = [];
let packet;
let activeJob;
let structureUrl;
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
  packet = null;
  viewNumber++;
  el("ranked").hidden = el("identity").hidden = el("exports").hidden = el("view").hidden = true;
  el("empty").hidden = false;
  for (const id of ["predictions", "evidence", "canonical", "molecule"]) el(id).replaceChildren();
  if (structureUrl) URL.revokeObjectURL(structureUrl);
  structureUrl = null;
  el("structure").removeAttribute("src");
  announce("");
}

function help() {
  const joint = el("mode").value === "Joint Prediction";
  const reviewed = el("coverage").value === "reviewed";
  const selective = capabilities.profiles.some(
    row => row.coverage === el("coverage").value && row.mode === el("mode").value
      && row.objective === "selective");
  el("objective").options[1].disabled = !selective;
  if (!selective) el("objective").value = "balanced";
  el("strategy").textContent = joint
    ? "Share evidence among eligible peers in this library. Keep the library together."
    : "Predict each eligible molecule using its own evidence.";
  el("objectiveNote").textContent = !selective
    ? "Reviewed Joint Prediction supports Balanced ordering only."
    : el("objective").value === "selective"
      ? reviewed ? "Use the reviewed model’s measured-response evidence."
        : "Protect ranks 1–3 and penalise weak historical neighbours in the remaining positions."
      : "Use the recommended ranking for the chosen catalogue.";
  el("responseNote").textContent = capabilities.response
    ? "Report a separate margin for supported targets."
    : "The optional response model is unavailable in this session.";
  el("retention").textContent = capabilities.prepared_only
    ? "Chemistry checks are active. Prediction requires a private model installation."
    : (capabilities.accelerated ? "Accelerated CPU session. " : capabilities.warm ? "Warm CPU session. " : "") +
      (!reviewed && capabilities.established_model === "agreement" ? "Experimental Agreement model. " : "") +
      "Downloads expire 30 minutes after completion." +
      (reviewed ? " The historical reviewed service also retains a private result in the operator’s storage." : "");
}

el("access").addEventListener("submit", async event => {
  event.preventDefault();
  token = el("token").value;
  el("token").value = "";
  el("error").textContent = "";
  try {
    capabilities = await api("/api/status");
    el("release").textContent = "Research " + capabilities.release;
    el("environment").textContent = capabilities.prepared_only
      ? "Private session · Input checks only"
      : "Private session · Up to " + capabilities.max_queries + " molecules";
    for (const option of el("coverage").options)
      option.disabled = !capabilities.prepared_only && !capabilities.available.includes(option.value);
    if (capabilities.available.length) el("coverage").value = capabilities.available[0];
    el("response").disabled = !capabilities.response;
    el("run").hidden = capabilities.prepared_only;
    el("login").hidden = true;
    el("workspace").hidden = el("lock").hidden = false;
    help();
    describe(el("semantics"), capabilities.scores);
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
  const columns = reviewed
    ? [["direct_historical_support", "Historical support"], ["registered_in_2024", "2024 record"],
       ["anchor_rank", "Anchor rank"]]
    : [["retrieval_score", "Retrieval"], ["molecular_score", "Molecular"], ["ranking_score", "Ranking"]];
  if (!reviewed && packet.objective === "selective") columns.push(["selection_score", "Selective"]);
  if (packet.response) columns.push(["response_margin", "Response"]);
  const secondary = ["retrieval_score", "molecular_score", "selection_score", "registered_in_2024", "anchor_rank"];
  const head = el("columns");
  head.replaceChildren();
  for (const [key, title] of [["rank", "Rank"], ["accession", "UniProt"], ...columns]) {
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
      el("target").textContent = t.accession + " · Evidence";
      const scores = {};
      for (const [key] of columns) if (key in t) scores[key] = t[key];
      describe(el("evidence"), {...scores, response_status: t.response_status, ...t.evidence});
    });
    const cell = document.createElement("td");
    cell.append(button);
    tr.append(cell);
    for (const [k] of columns) {
      const value = (k in t ? t[k] : t.evidence[k]) ?? null;
      const shown = value === null ? "—" : typeof value === "boolean" ? (value ? "Yes" : "No")
        : k === "anchor_rank" ? String(value) : value.toFixed(5);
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
      el("order").textContent = row.applied.replaceAll("_", " ");
      rankTable(row);
      el("ranked").hidden = false;
    } else {
      el("identity").hidden = false;
      el("identity").textContent = "Historical overlap. Ranks and library votes were withheld.";
    }
  }
  const image = await api("/api/structure", {smiles: chosen.smiles}, true);
  if (sequence !== viewNumber) return;
  if (structureUrl) URL.revokeObjectURL(structureUrl);
  structureUrl = URL.createObjectURL(image);
  el("structure").src = structureUrl;
}

async function execute(predict) {
  resetView();
  el("controls").disabled = true;
  try {
    const data = requestData();
    announce("Checking inputs…");
    const checked = await api("/api/prepare", data);
    canonical = checked.rows;
    for (const row of canonical) el("molecule").add(new Option(row.query_id, row.query_id));
    el("empty").hidden = true;
    el("view").hidden = false;
    await render();
    announce(canonical.length + " accepted inputs · " + checked.distinct + " distinct structures");
    if (!predict || capabilities.prepared_only) return;
    activeJob = (await api("/api/jobs", data)).id;
    const path = "/api/jobs/" + activeJob;
    while (true) {
      const status = await api(path);
      if (status.state === "failed")
        throw new Error("The prediction worker failed. Check the private installation using the CLI.");
      if (status.state === "complete") break;
      announce(status.state === "queued" ? "Queued for prediction…" : "Predicting targets…");
      await new Promise(resolve => setTimeout(resolve, 2000));
    }
    packet = await api(path + "/predictions.json");
    announce(packet.results.length + " of " + packet.submitted + " molecules received rankings.");
    el("exports").hidden = false;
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
for (const id of ["mode", "objective", "coverage", "response"])
  el(id).addEventListener("change", () => { resetView(); help(); });
el("example").addEventListener("click", async () => {
  try {
    const data = (await (await fetch("/assets/examples.json")).json()).library;
    el("smiles").value = data.queries.map(r => r.query_id + "\t" + r.smiles).join("\n");
    el("mode").value = data.mode;
    resetView();
    help();
  } catch (e) {
    problem(e);
  }
});
el("load").addEventListener("click", () => el("file").click());
el("file").addEventListener("change", async () => {
  try {
    const file = el("file").files[0];
    if (!file) return;
    if (file.size > 1048576) throw new Error("Choose a text or TSV file under 1 MiB.");
    el("smiles").value = (await file.text()).replace(/^query_id\tsmiles\r?\n/i, "");
    resetView();
  } catch (e) {
    problem(e);
  } finally {
    el("file").value = "";
  }
});
el("clear").addEventListener("click", () => {
  el("smiles").value = "";
  resetView();
  el("smiles").focus();
});
