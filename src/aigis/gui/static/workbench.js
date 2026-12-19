"use strict";

const $ = (name) => document.getElementById(name);
const examples = {
  caffeine: "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
  aspirin: "CC(=O)Oc1ccccc1C(=O)O",
  ibuprofen: "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
};
const number = (n) => n.toLocaleString("en-GB");
const fixed = (v) => v == null ? "—" : v.toFixed(3);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const el = (tag, label, cls) => {
  const x = document.createElement(tag);
  if (label !== undefined) x.textContent = label;
  if (cls) x.className = cls;
  return x;
};
let batch = false, ready = false, busy = false, statusInfo, output;
let drawTimer, currentURL, drawID = 0, revision = 0;

function error(text = "") {
  $("error").textContent = text;
  $("error").hidden = !text;
}
function feedback(label, message, spinner = true) {
  $("answers").hidden = true;
  $("pending").hidden = false;
  $("working").textContent = label;
  $("work-note").textContent = message;
  document.querySelector(".spinner").hidden = !spinner;
}
function state() {
  $("run").disabled = busy || !ready;
  $("task").disabled = busy || !ready || statusInfo.models.length < 2;
  $("count").disabled = busy;
  $("exclude").disabled = busy;
  $("run").querySelector("span").textContent = busy ? "Predicting…" : ready ?
    (batch ? "Predict batch" : "Predict targets") : "Loading models…";
  $("single").setAttribute("aria-pressed", String(!batch));
  $("batch").setAttribute("aria-pressed", String(batch));
  $("one").hidden = batch;
  $("many").hidden = !batch;
  $("smiles").disabled = batch;
  $("batch-input").disabled = !batch;
  $("batch-input").required = batch;
  $("smiles").required = !batch;
}
function updateTask() {
  if (!ready) return;
  const model = statusInfo.models.find(x => x.id === $("task").value);
  const key = model.kind === "Integrated" ? "transfer" : model.kind.toLowerCase();
  const data = statusInfo.resources.installed[key];
  const task = model.id === "expanded" ? "general" : model.id.replace(/^expanded-/, "");
  $("exclude-wrap").hidden = key !== "expanded";
  const eligible = key === "expanded" ? data.eligible[task] : data.eligible;
  $("task-note").textContent = model.description;
  $("task-summary").textContent = model.kind + " model  ·  " + number(eligible) +
    (key === "fusion" ? " indexed human proteins" : " eligible human proteins");
}
function changed() {
  revision++;
  error();
  if (ready) feedback(batch ? "Ready for a batch" : "Ready to predict",
    batch ? "Results can be inspected by molecule or downloaded together." :
      "Choose the number of targets and select Predict targets.", false);
}
function selectTab(next) {
  if (next === batch) return;
  batch = next;
  state();
  changed();
  if (!batch) draw();
}

async function request(path, data) {
  const options = data == null ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  };
  const res = await fetch(path, options);
  if (!res.headers.get("content-type")?.includes("application/json"))
    throw new Error("The local service could not process this request.");
  const obj = await res.json();
  if (!res.ok) throw new Error(obj.error || "The request failed.");
  return obj;
}
function draw() {
  clearTimeout(drawTimer);
  const token = ++drawID, value = $("smiles").value.trim();
  $("structure").hidden = true;
  $("structure-hint").hidden = false;
  $("structure-hint").textContent = value ? "Drawing structure…" : "Enter a SMILES string";
  if (currentURL) { URL.revokeObjectURL(currentURL); currentURL = null; }
  if (!value) return;
  drawTimer = setTimeout(async () => {
    try {
      if (/\s/.test(value)) throw new Error();
      const res = await fetch("/api/structure", {method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify({smiles:value})});
      if (!res.ok) throw new Error();
      const image = await res.blob();
      if (token !== drawID) return;
      currentURL = URL.createObjectURL(image);
      $("structure").src = currentURL;
      $("structure").hidden = false;
      $("structure-hint").hidden = true;
    } catch {
      if (token === drawID) $("structure-hint").textContent = "Check the SMILES string";
    }
  }, 220);
}
function referenceLanes(data, row) {
  if (data.integration === "fusion") {
    return {positive:{ligands:row.assay_active},weak:{ligands:row.assay_weak}};
  }
  if (data.integration === "expanded") {
    const tasks = data.task === "general" ? ["affinity","inhibition"] : [data.task];
    const count = label => tasks.reduce((n, k) =>
      n + row["chembl_" + k + "_" + label] + row["patent_" + k + "_" + label], 0);
    return {positive:{ligands:count("active")}, weak:{ligands:count("weak")}};
  }
  if (data.integration === "integrated") {
    // The paired libraries are disjoint. Compact affinity records can overlap
    // the paired records, so they are shown separately in the evidence panel.
    const merged = response => {
      const a = row.evidence.affinity[response], i = row.evidence.inhibition[response];
      return {ligands:a.ligands+i.ligands,similarity:Math.max(a.similarity||0,i.similarity||0)};
    };
    return {positive:merged("positive"),weak:merged("weak")};
  }
  if (row.evidence) return row.evidence[data.model];
  return {positive:{ligands:row.affinity_positive_count,similarity:row.affinity_positive_similarity},
    weak:{ligands:row.affinity_weak_count,similarity:row.affinity_weak_similarity}};
}
function evidence(data, row, index) {
  const holder = $("evidence");
  const heading = el("div", undefined, "feature-label");
  heading.append(el("h3", (row.symbol || row.accession) + " evidence"), el("span", row.accession));
  if (row.chembl_target_id) heading.append(el("span", row.chembl_target_id));
  const grid = el("div",undefined,"details-grid");
  const field = (label, value, note) => {
    const item = el("div",undefined,"item");
    item.append(el("span",label),el("b",value),el("small",note));
    grid.append(item);
  };
  const source = (label, lane) => {
    const n = lane.ligands;
    const matches = number(n) + (n === 1 ? " ligand" : " ligands");
    const note = n ? ("Closest " + fixed(lane.similarity) + (lane.closest_id ? "\n" + lane.closest_id : "")) : "No reference record";
    field(label, matches, note);
  };
  let message;
  if (data.integration === "fusion") {
    field("Broad rank", row.broad_rank == null ? "No records" : number(row.broad_rank),
      number(row.broad_records) + " reference associations");
    field("General rank", number(row.general_rank), "Before combining the two rankings");
    field("Measured activity", number(row.assay_active) + " / " + number(row.assay_weak),
      "Active / weak endpoint records");
    field("Closest match", fixed(row.closest_active), "Highest mean Dice for a positive record");
    message = row.stage === "reranked" ?
      "The broad model had a weight of " + (100 * row.broad_weight).toFixed(1) + "% in one part of the ranking. The final score also uses assay evidence and support for less studied proteins." :
      "This protein falls outside the first 64 candidates. Its position follows the initial nomination order.";
  } else if (data.integration === "expanded") {
    for (const [name, sourceLabel] of [["chembl","ChEMBL 34"],["patent","BindingDB patents"]]) {
      for (const [task, label] of [["affinity","Ki / Kd"], ["inhibition","IC50"]]) {
        const key = name + "_" + task;
        field(sourceLabel, number(row[key+"_active"]) + " / " + number(row[key+"_weak"]), label + " active / weak");
      }
    }
    message = "Relative scores for this molecule: Ki / Kd " + row.affinity_mass.toPrecision(3) +
      ", IC50 " + row.inhibition_mass.toPrecision(3) + ", broader activity " + row.broad_mass.toPrecision(3) +
      ". General averages the three scores. Zero indicates no support in that component.";
  } else if (row.evidence) {
    for (const [k, lanes] of Object.entries(row.evidence)) {
      const tag = k === "affinity" ? "Ki / Kd" : "IC50";
      source(tag + " active", lanes.positive);
      source(tag + " weak", lanes.weak);
    }
    const link = row.strongest_link;
    const place = row.rank_without_messages == null ? "outside the selected " + data.requested_targets :
      "rank " + row.rank_without_messages;
    message = "Without protein links, this model placed " + (row.symbol || row.accession) + (row.rank_without_messages == null ? " " : " at ") + place + ". ";
    if (link) {
      message += "The strongest weighted link connected " + (link.symbol || link.accession) +
        " to this target by " + link.relation + " evidence.";
    } else message += "The selected senders had no direct link to this protein.";
    if (!row.has_ligand_records) message += " No ligand records are available here. This prediction relies on protein links.";
    if (data.integration === "integrated") {
      const old = row.compact_rank ? "Compact rank " + row.compact_rank :
        (row.compact_eligible ? "Outside the compact shortlist" : "Outside the compact index");
      const detail = old + ". The compact library contains " + number(row.affinity_positive_count) +
        " active and " + number(row.affinity_weak_count) + " weak ligands. ";
      const leading = row.leading_endpoint === "affinity" ? "Ki / Kd" : "IC50";
      message = detail + (row.leading_endpoint ? leading + " supplied the stronger paired score. " : "") + message;
    }
    if (data.integration === "support-weighted") {
      const n = row.evidence[data.model].positive.ligands;
      if (n === 0) message += " Without active examples for this task, the target keeps its scaled transfer score.";
      else if (n < 5) message += " With fewer than five active ligands, the model keeps part of the transfer score.";
      else message += " This target has enough active ligands to combine molecular and transfer scores.";
    }
  } else {
    const lanes = referenceLanes(data, row);
    source("Active affinity", lanes.positive);
    source("Weak affinity", lanes.weak);
    field("Affinity vote",row.neural_addition ? "—" : fixed(row.affinity_evidence),"Share of active support");
    field("Other studies",row.neural_addition ? "—" : fixed(row.alternative_study_evidence),"Excludes the inferred study");
    message = row.neural_addition ? "A neural encoder added this protein after the initial ligand search. The two vote features were unavailable." :
      "Ligand counts refer to the affinity reference. The vote gives more weight to similar molecules.";
  }
  holder.replaceChildren(heading, grid, el("p",message,"evidence-note"));
  document.querySelectorAll("#targets tr").forEach((tr,j) => {
    tr.classList.toggle("selected", j === index);
    tr.querySelector("button").setAttribute("aria-pressed", String(j === index));
  });
}
function table(data, name) {
  const n = data.results.length;
  const prefix = name ? name + " · " : "";
  const expanded = data.integration === "expanded";
  const fusion = data.integration === "fusion";
  const task = expanded ? data.task : data.model;
  const title = fusion ? "Fusion" : (task === "general" ? "General" : task === "affinity" ? "Ki / Kd" : "IC50") +
    (expanded ? " · expanded" : "");
  $("last-heading").textContent = fusion ? "Closest match" : expanded ? "Broad records" : "Closest active";
  const pool = number(data.candidate_count);
  $("summary").textContent = prefix + title + " · " + n + " of " + pool + " candidates · " + data.seconds.toFixed(2) + " s";
  $("summary").title = data.canonical_smiles;
  const alerts = [];
  if (data.excluded_accessions?.length) alerts.push("Omitted from the list: " + data.excluded_accessions.join(", ") + ".");
  if (data.disconnected_input) alerts.push("This structure contains multiple fragments.");
  if (data.same_morgan2_as_reference) alerts.push("The reference contains an identical Morgan fingerprint. A close reference match can affect the order.");
  if (n < data.requested_targets) alerts.push("Only " + n + " candidates were retrieved.");
  $("warning").textContent = alerts.join(" ");
  $("warning").hidden = !alerts.length;
  const body = $("targets");
  body.replaceChildren();
  data.results.forEach((row, i) => {
    const tr = el("tr"), symbol = el("button", row.symbol || row.accession);
    const action = el("td");
    symbol.setAttribute("aria-controls","evidence");
    symbol.setAttribute("aria-label", "Inspect " + symbol.textContent + " evidence");
    action.append(symbol);
    const {positive,weak} = referenceLanes(data,row);
    const sim = el("td",undefined,"sim");
    if (expanded) sim.textContent = number(row.broad_records);
    else if (fusion) sim.textContent = fixed(row.closest_active);
    else if (positive.ligands) {
      const bar = el("div",undefined,"meter"), m = el("meter");
      m.value = positive.similarity;
      m.setAttribute("aria-label","Mean active fingerprint similarity");
      bar.append(m,el("span",fixed(positive.similarity)));
      sim.append(bar);
    } else sim.textContent = "—";
    const end = el("td",undefined,"end");
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    const use = document.createElementNS("http://www.w3.org/2000/svg","use");
    use.setAttribute("href","#chevron");
    svg.setAttribute("aria-hidden","true");
    svg.append(use); end.append(svg);
    const shown = row.score == null ? "—" : ["support-weighted","integrated","expanded","fusion"].includes(data.integration) ? row.score.toPrecision(3) : fixed(row.score);
    tr.append(el("td",row.rank,"rank"),action,el("td",row.accession),el("td",shown,"number"),
              el("td",number(positive.ligands)+" / "+number(weak.ligands),"numeric-count"),sim,end);
    tr.addEventListener("click", () => {
      evidence(data,row,i);
      const area = $("evidence");
      if (area.getBoundingClientRect().bottom > window.innerHeight) area.scrollIntoView({block:"nearest"});
      if (window.matchMedia("(max-width: 650px)").matches) area.focus({preventScroll:true});
    });
    body.append(tr);
  });
  document.querySelector(".scroll").scrollTop = 0;
  $("interpretation").textContent = fusion ?
    "Counts include Ki, Kd and IC50 records. A close match can also come from broader ChEMBL associations. Select a protein to compare ranks." :
    expanded ?
    "Active and weak counts cover the selected endpoints. Broad records are additional ChEMBL associations. Scores rank targets for one molecule." :
    data.integration === "integrated" ?
    "Counts and similarity use the paired Ki / Kd and IC50 libraries. Select a target to see both sources and the compact rank. Scores are relative to this molecule." :
    (data.model === "general" ? "Counts refer to Ki / Kd ligands." :
    "Counts refer to " + title + " ligands. Changing the target count can change the order.") +
    (data.integration === "support-weighted" ?
      " The score combines molecular and protein evidence. Use it to compare targets for this molecule." :
      " Scores are relative to this molecule.");
  if (n) evidence(data,data.results[0],0);
  else $("evidence").replaceChildren(el("p","No candidate has measurable fingerprint overlap."));
}
function showBatch(i) {
  const item = output[i];
  $("invalid-row").hidden = !item.error;
  $("success").hidden = Boolean(item.error);
  if (item.error) {
    $("summary").textContent = "Batch results";
    $("invalid-row").textContent = item.error;
  } else table(item.prediction, item.id);
}
function results(job, data) {
  $("pending").hidden = true;
  $("answers").hidden = false;
  $("selector").hidden = !batch;
  $("invalid-row").hidden = true;
  $("success").hidden = false;
  for (const kind of ["csv","json"]) {
    $(kind).href = "/api/export/" + job + "/" + kind;
  }
  if (batch) {
    output = data;
    $("batch-item").replaceChildren(...data.map((r,i) => new Option((i+1) + ". " + r.id + (r.error ? " · error" : ""), i)));
    $("batch-totals").textContent = data.filter(r => r.prediction).length + " of " + data.length + " predicted";
    showBatch(0);
  } else {
    const sel = $("examples");
    table(data, sel.value ? sel.selectedOptions[0].textContent : "Custom input");
  }
}
async function run(initial = false) {
  if (busy || !ready) return;
  const id = revision;
  error();
  busy = true;
  state();
  try {
    const payload = {model: $("task").value, top_k: Number($("count").value)};
    if (!$("exclude-wrap").hidden) payload.exclude = identifiers("exclude");
    if (batch) {
      payload.kind = "batch";
      const lines = $("batch-input").value.split(/\r?\n/).map(x => x.trim()).filter(Boolean);
      if (!lines.length || lines.length > 100) throw new Error("Enter between 1 and 100 molecules.");
      payload.items = lines.map((line,i) => {
        const [smiles,...name] = line.split(/\s+/);
        return {smiles, id: name.join(" ") || String(i+1)};
      });
    } else {
      payload.smiles = $("smiles").value.trim();
      if (!payload.smiles || /\s/.test(payload.smiles)) throw new Error("Enter one SMILES string without spaces.");
    }
    feedback(batch ? "Predicting the batch…" : "Ranking targets…", batch ?
      "All molecules are processed on this computer." : "Comparing the molecule with the loaded reference.");
    const r = await request("/api/jobs",payload);
    for (;;) {
      await pause(180);
      const record = await request("/api/jobs/" + r.job);
      if (record.status === "failed") throw new Error(record.error);
      if (record.status === "complete") {
        if (id === revision) {
          results(r.job,record.result);
          if (!initial && window.matchMedia("(max-width:800px)").matches) $("answers").scrollIntoView();
        }
        break;
      }
    }
  } catch (ex) {
    if (id === revision) {
      feedback("Prediction unavailable","Check your input and try again.",false);
      error(ex.message);
    }
  } finally {
    busy = false;
    state();
  }
}
function installed(entries) {
  const container = $("installed");
  container.replaceChildren();
  $("show-probes").hidden = !entries.expanded;
  for (const [key,v] of Object.entries(entries)) {
    const c = el("article");
    if (key === "fusion") {
      c.append(el("h3","Fusion"),el("code",v.bundle),
        el("p",number(v.eligible)+" indexed human proteins"),
        el("p","Broad ChEMBL associations and measured activity from ChEMBL and BindingDB patents. The model reranks 64 candidates locally."));
      container.append(c);
      continue;
    }
    if (key === "expanded") {
      const a = v.eligible;
      c.append(el("h3","Expanded model"),el("code",v.bundle),
        el("p", "General " + number(a.general) + " · Affinity " + number(a.affinity) + " · Inhibition " + number(a.inhibition)),
        el("p","Trained with ChEMBL 34 and BindingDB patent measurements through 2023. Only targets with supporting records are eligible."));
      container.append(c);
      continue;
    }
    const note = key === "compact" ?
      "The compact model ranks candidates using affinity measurements and study evidence." :
      "The paired research model scores all 2,637 proteins. Of these, 646 have no direct ligand record in either library. Predictions for them are exploratory.";
    c.append(el("h3",key === "compact" ? "Compact CPU" : "Protein transfer"),
      el("code",v.bundle),el("p", number(v.ligands) + " ligands · " + number(v.eligible) + " eligible proteins"),
      el("p",note));
    container.append(c);
  }
}
async function boot() {
  draw();
  state();
  try {
    for (;;) {
      statusInfo = await request("/api/status");
      if (statusInfo.error) throw new Error(statusInfo.error);
      if (statusInfo.ready) break;
      await pause(400);
    }
    $("task").replaceChildren(...statusInfo.models.map(m => new Option(m.label,m.id)));
    installed(statusInfo.resources.installed);
    $("hardware").textContent = "Local CPU";
    $("hardware").className = "ready";
    ready = true;
    state();
    updateTask();
    if (revision === 0) await run(true);
    else changed();
  } catch (ex) {
    $("hardware").textContent = "Unavailable";
    feedback("Unable to load the models","Check the launch command in the terminal.",false);
    $("run").querySelector("span").textContent = "Models unavailable";
    error(ex.message);
  }
}

$("clear").onclick = () => {
  $("smiles").value = "";
  $("smiles").dispatchEvent(new Event("input"));
  $("smiles").focus();
};
$("smiles").oninput = () => { $("examples").value = ""; changed(); draw(); };
$("examples").onchange = () => {
  const v = examples[$("examples").value];
  if (v) { $("smiles").value = v; draw(); }
  changed();
  if (v && !busy && ready) run(true);
};
function identifiers(id) {
  return $(id).value.split(/[,\s]+/).filter(Boolean);
}
$("exclude").oninput = changed;
$("show-probes").onclick = () => $("probe-view").showModal();
$("close-probes").onclick = () => $("probe-view").close();
$("probe-form").oninput = () => $("probe-result").replaceChildren();
$("probe-form").onsubmit = async (event) => {
  event.preventDefault();
  const holder = $("probe-result");
  const panel = identifiers("probe-panel");
  const fields = Array.from($("probe-form").elements);
  const pct = x => (100*x).toFixed(1) + "%";
  const name = x => x.symbol || x.accession;
  const pair = {first:$("probe-a").value, second:$("probe-b").value, panel:panel.length ? panel : null};
  fields.forEach(x => x.disabled = true);
  holder.textContent = "Comparing aligned pockets…";
  try {
    const data = await request("/api/probes", pair);
    const [a,b] = data.candidates.map(name);
    holder.replaceChildren(el("h3","Pocket identity across " + number(data.eligible_probes) + " eligible assays"));
    for (const r of data.probes) {
      const row = el("p");
      row.append(el("b",name(r) + " (" + r.accession + ")"),
        document.createTextNode(" · " + pct(r.first_identity) + " with " + a + " and " + pct(r.second_identity) + " with " + b));
      holder.append(row);
    }
    holder.append(el("p","These two assays favour opposite candidates by pocket identity. No binding measurement is inferred."));
  } catch (ex) { holder.textContent = ex.message; }
  finally { fields.forEach(x => x.disabled = false); }
};
$("count").oninput = changed;
$("task").onchange = () => { changed(); updateTask(); };
$("batch-input").oninput = changed;
$("sample").onclick = () => {
  $("batch-input").value = Object.entries(examples).map(([name,s]) => s+" "+name).join("\n");
  changed();
};
$("file").onchange = async () => {
  const f = $("file").files[0];
  if (!f) return;
  changed();
  if (f.size > 1024*1024) { error("Choose a text file smaller than 1 MB."); return; }
  try {
    $("batch-input").value = await f.text();
    $("file").value = "";
  } catch { error("The batch file could not be read."); }
};
$("input-panel").addEventListener("submit",(event) => {event.preventDefault();run();});
$("batch-item").onchange = () => showBatch(Number($("batch-item").value));
$("single").onclick = () => selectTab(false);
$("batch").onclick = () => selectTab(true);
$("details").onclick = () => $("resources").showModal();
$("dismiss").onclick = () => $("resources").close();
boot();
