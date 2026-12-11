'use strict';
// Shared by the installed application and the GitHub Pages walkthrough.
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const table = (headers, rows) => `<div class="table-wrap"><table><thead><tr>${headers.map(h => `<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const fmt = n => typeof n === 'number' ? n.toLocaleString(undefined, {maximumFractionDigits: 5}) : esc(n);
const staticMode = document.body.dataset.backend === 'static';
let demoData, activeModels = [], ready = false, busy = false, lastPrediction = null;
const downloadURLs = new Map();
const modelName = id => activeModels.find(m => m.id === id)?.label || id;
function showError(message = '') { $('error').textContent = message; $('error').hidden = !message; }
function blobDownload(content, type, filename) {
  const a = document.createElement('a'); const url = URL.createObjectURL(new Blob([content], {type}));
  a.href = url; a.download = filename; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csvCell(value) {
  let s = String(value ?? ''); if (/^[\s]*[=+\-@]/.test(s)) s = "'" + s;
  return '"' + s.replaceAll('"', '""') + '"';
}
function csvContent(result, kind) {
  let rows;
  if (kind === 'predict') rows = result.results.map(r => ({...r, model:result.model, mode:result.mode}));
  else if (kind === 'compare') rows = Object.values(result).flatMap(p => p.results.map(r => ({...r, model:p.model, mode:p.mode})));
  else rows = result.flatMap(item => item.error ? [{id:item.id,error:item.error}] : item.prediction.results.map(r => ({...r,id:item.id,model:item.prediction.model,mode:item.prediction.mode})));
  const fields = ['id','mode','model','rank','gene_symbol','uniprot_accession','score','supporting_ligand_count','error'];
  return [fields.join(','), ...rows.map(r => fields.map(f => csvCell(r[f])).join(','))].join('\r\n');
}
function downloads(container, result, kind) {
  for (const url of downloadURLs.get(container.id) || []) URL.revokeObjectURL(url);
  const urls = []; container.replaceChildren();
  for (const format of ['csv', 'json']) {
    const content = format === 'json' ? JSON.stringify(result, null, 2) : csvContent(result, kind);
    const url = URL.createObjectURL(new Blob([content], {type:format === 'json' ? 'application/json' : 'text/csv'}));
    urls.push(url); const a = document.createElement('a'); a.className = 'download'; a.href = url;
    a.download = `aigis_${kind}.${format}`; a.textContent = `Download ${format.toUpperCase()}`; container.append(a);
  }
  downloadURLs.set(container.id, urls);
}
async function fetchJSON(url, options) {
  const response = await fetch(url, options); const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed'); return data;
}
function settings() {
  const top_k = Number($('top-k').value);
  if (!Number.isInteger(top_k) || top_k < 1 || top_k > 5000) throw new Error('Top-K must be an integer between 1 and 5000.');
  return {smiles:$('smiles').value.trim(), model:$('model').value, top_k};
}
function exampleFor(smiles) {
  const example = demoData.examples.find(x => x.smiles === smiles);
  if (!example) throw new Error('This static walkthrough supports only the listed examples. Arbitrary-SMILES inference requires the installed GUI and a reference.');
  return example;
}
function demoPredict(options) {
  const example = exampleFor(options.smiles); const p = example.predictions[options.model];
  if (!p) throw new Error('Model unavailable in this demonstration.');
  return {...p, target_k:options.top_k, results:p.results.slice(0,options.top_k)};
}
async function drawStructure(smiles) {
  let url;
  if (staticMode) url = 'data/' + exampleFor(smiles).structure;
  else {
    const response = await fetch('api/structure', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({smiles})});
    if (!response.ok) throw new Error((await response.json()).error);
    url = URL.createObjectURL(await response.blob());
  }
  const img = document.createElement('img'); img.alt = 'Molecular structure for the selected SMILES'; img.src = url;
  if (!staticMode) img.onload = () => URL.revokeObjectURL(url);
  $('structure').replaceChildren(img); $('structure').classList.remove('empty');
}
function renderPrediction(p) {
  lastPrediction = p; $('canonical').textContent = p.canonical_smiles;
  $('result-maturity').textContent = p.synthetic ? 'Synthetic example' : 'Live chemical';
  $('overview').innerHTML = `<strong>${esc(modelName(p.model))}</strong><div class="stat-grid"><div class="stat"><strong>${p.results.length}</strong><span>Targets shown</span></div><div class="stat"><strong>${p.candidate_count}</strong><span>Candidates</span></div><div class="stat"><strong>${p.synthetic ? 'Demo' : fmt(p.seconds)+'s'}</strong><span>${p.synthetic ? 'Fixed fixture' : 'Inference time'}</span></div></div><p>${esc(p.candidate_universe)}</p><p class="muted">${esc(p.note)}</p>`;
  $('results-table').classList.remove('empty');
  $('results-table').innerHTML = p.results.length ? table(['Rank','Target','Identifier','Score','Chemical rank','Integrated rank','Supporting ligands'], p.results.map(r => [r.rank,esc(r.gene_symbol),esc(r.uniprot_accession),fmt(r.score),r.chemical_rank,r.integrated_rank ?? 'N/A',r.supporting_ligand_count])) : '<p>No target has positive chemical support in this reference.</p>';
  downloads($('downloads'), p, 'predict');
  $('target-select').innerHTML = p.results.map((r,i) => `<option value="${i}">${r.rank}. ${esc(r.gene_symbol || r.uniprot_accession)}</option>`).join('');
  renderEvidence();
}
function renderEvidence() {
  const row = lastPrediction?.results[Number($('target-select').value) || 0];
  if (!row) { $('evidence-results').textContent = 'No candidate to inspect.'; return; }
  $('evidence-results').classList.remove('empty');
  $('evidence-results').innerHTML = `<h3>${esc(row.gene_symbol || row.uniprot_accession)}</h3><p>${lastPrediction.synthetic ? 'All associations and similarity values below are invented demonstration data.' : 'Direct reference ligand support. This evidence does not establish a causal binding mechanism.'}</p>${table(['Reference ligand','Chemical similarity','Reference SMILES'],(row.supporting_ligands || []).map(x => [esc(x.ligand_id),fmt(x.similarity),`<span class="mono">${esc(x.smiles)}</span>`]))}`;
}
function renderCompare(result) {
  const names = Object.keys(result); const union = [...new Set(names.flatMap(n => result[n].results.map(r => r.uniprot_accession)))];
  const maps = Object.fromEntries(names.map(n => [n, Object.fromEntries(result[n].results.map(r => [r.uniprot_accession,r]))]));
  $('compare-results').innerHTML = `<div id="compare-downloads"></div><h3>Rank overlap</h3>${table(['Target',...names.map(modelName)],union.map(a => [esc(names.map(n => maps[n][a]?.gene_symbol).find(Boolean) || a),...names.map(n => maps[n][a]?.rank ?? 'Outside shown K')]))}<h3>Candidate pools</h3>${table(['Model','Candidates','Scope'],names.map(n => [esc(modelName(n)),result[n].candidate_count,esc(result[n].candidate_universe)]))}`;
  downloads($('compare-downloads'), result, 'compare');
}
function renderBatch(result) {
  $('batch-results').innerHTML = `<div id="batch-downloads"></div>${table(['Molecule','Status','First target'],result.map(x => [esc(x.id),esc(x.error || 'Complete'),esc(x.prediction?.results[0]?.gene_symbol || 'None')]))}`;
  downloads($('batch-downloads'), result, 'batch');
}
function renderNetwork(graph) {
  const nodes = graph.nodes || [], positions = Object.fromEntries(nodes.map((node,i) => [node.id,{x:450+280*Math.cos(2*Math.PI*i/Math.max(nodes.length,1)),y:200+130*Math.sin(2*Math.PI*i/Math.max(nodes.length,1))}]));
  let svg = '<svg viewBox="0 0 900 400" role="img" aria-label="Provider-supplied protein network">';
  for (const e of graph.edges || []) {
    const a = positions[e.source], b = positions[e.destination]; if (!a || !b) continue;
    svg += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke-width="2"><title>${esc(e.label || 'Provider relationship')}</title></line>`;
  }
  for (const n of nodes) { const p = positions[n.id]; svg += `<g><circle cx="${p.x}" cy="${p.y}" r="12" fill="#244f7a"/><text x="${p.x}" y="${p.y-22}" text-anchor="middle">${esc(n.label)}</text></g>`; }
  $('network').classList.remove('empty'); $('network').innerHTML = nodes.length ? svg+'</svg>' : 'No graph configured.';
  $('network-note').textContent = graph.note;
}
async function run(kind, extra = {}) {
  if (!ready || busy) return; showError(); busy = true; setEnabled(false); $('activity').textContent = 'Processing request';
  try {
    const options = {...settings(),...extra,kind}; let result;
    if (kind !== 'batch') await drawStructure(options.smiles);
    if (staticMode) {
      if (kind === 'predict') result = demoPredict(options);
      else if (kind === 'compare') result = Object.fromEntries(activeModels.filter(m => m.available).map(m => [m.id,demoPredict({...options,model:m.id})]));
      else if (kind === 'network') result = exampleFor(options.smiles).network;
      else result = options.items.map(item => {try { return {id:item.id,prediction:demoPredict({...options,smiles:item.smiles})}; } catch (e) { return {id:item.id,error:e.message}; }});
    } else {
      const submission = await fetchJSON('api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(options)});
      while (true) {
        await new Promise(resolve => setTimeout(resolve, 300)); const job = await fetchJSON('api/jobs/'+submission.job);
        if (job.status === 'complete') { result = job.result; break; }
        if (job.status === 'failed') throw new Error(job.error); $('activity').textContent = job.status === 'queued' ? 'Queued for local inference' : 'Running local inference';
      }
    }
    if (kind === 'predict') renderPrediction(result); else if (kind === 'compare') renderCompare(result); else if (kind === 'network') renderNetwork(result); else renderBatch(result);
    $('activity').textContent = staticMode ? 'Synthetic walkthrough loaded. No inference was run.' : 'Completed locally.';
  } catch (e) { showError(e.message); $('activity').textContent = 'Request not completed'; }
  finally { busy = false; setEnabled(ready); }
}
function setEnabled(enabled) {
  for (const id of ['run','compare-run','network-run','batch-run','smiles','model','top-k','example']) $(id).disabled = !enabled;
}
function showModels(models, resources) {
  activeModels = models; $('model').innerHTML = models.map(m => `<option value="${esc(m.id)}" ${m.available ? '' : 'disabled'}>${esc(m.label)}${m.available ? '' : ' (unavailable)'}</option>`).join('');
  $('models-table').innerHTML = table(['Model','Availability','Details'],models.map(m => [esc(m.label),m.available ? esc(m.kind) : 'Requires separate provider',esc(m.description)]));
  $('resource-details').textContent = resources.note || 'No reference loaded. Configure a reference and restart, or choose --demo explicitly.';
  $('universe').textContent = resources.protein_count ? `${resources.protein_count} ${staticMode || resources.mode?.includes('synthetic') ? 'synthetic targets' : 'reference proteins'}` : 'No reference configured';
}
async function initialise() {
  try {
    demoData = await fetchJSON(staticMode ? 'data/examples.json' : 'demo/examples.json');
    if (staticMode) {
      showModels(demoData.models, {protein_count:8,note:demoData.notice}); ready = true;
      $('resource-status').textContent = 'Static demonstration';
    } else {
      let status;
      do { status = await fetchJSON('api/status'); if (!status.ready && !status.error) await new Promise(r => setTimeout(r,300)); } while (!status.ready && !status.error);
      ready = status.ready; showModels(status.models, status.resources || {}); $('resource-status').textContent = status.ready ? 'Resources ready' : 'Resources unavailable';
      if (status.error) showError(status.error);
      if (!status.mode.includes('synthetic')) { $('mode-notice').textContent = 'Live chemical inference using your configured reference. Private pretrained models are not bundled.'; setEnabled(ready); return; }
    }
    $('edition').textContent = 'SYNTHETIC WALKTHROUGH'; $('mode-notice').textContent = 'Synthetic demonstration. Targets, scores, similarities and relationships are illustrative; no live inference is run.';
    $('drawing-kind').textContent = staticMode ? 'Pre-rendered RDKit structure' : 'RDKit';
    $('input-hint').textContent = 'Fixed synthetic rankings. This is not a binding prediction or Model D output.';
    $('example-control').hidden = false; $('example').innerHTML = demoData.examples.map((x,i) => `<option value="${i}">${esc(x.name)}</option>`).join('');
    $('example').onchange = () => { $('smiles').value = demoData.examples[Number($('example').value)].smiles; invalidate(); };
    $('smiles').value = demoData.examples[0].smiles; setEnabled(ready);
  } catch (e) { showError(e.message); $('resource-status').textContent = 'Unable to load resources'; }
}
function invalidate() {
  lastPrediction = null; for (const id of ['results-table','overview','evidence-results','compare-results','network','structure']) $(id).textContent = 'Inputs changed. Run the selected operation again.';
  $('canonical').textContent = ''; $('downloads').replaceChildren(); $('activity').textContent = ''; $('target-select').replaceChildren(); showError();
}
document.querySelectorAll('nav button').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('nav button').forEach(b => {b.classList.toggle('active',b === button); b.setAttribute('aria-pressed',String(b === button));});
  document.querySelectorAll('.tab').forEach(section => section.hidden = section.id !== 'tab-'+button.dataset.tab);
  $('input-card').hidden = button.dataset.tab === 'resources';
  $('page-heading').textContent = {predict:'Target prediction workspace',compare:'Model comparison',evidence:'Supporting evidence',network:'Protein network',resources:'Models and resources'}[button.dataset.tab];
}));
$('run').onclick = () => run('predict'); $('compare-run').onclick = () => run('compare'); $('network-run').onclick = () => run('network'); $('target-select').onchange = renderEvidence;
$('batch-run').onclick = () => {
  const items = $('batch-input').value.split(/\r?\n/).filter(x => x.trim() && !x.trim().startsWith('#')).map((line,i) => {const [smiles,...id] = line.trim().split(/\s+/); return {smiles,id:id.join(' ') || String(i+1)};});
  if (!items.length || items.length > 100) { showError('Supply 1 to 100 batch molecules.'); return; } run('batch',{items});
};
$('config-download').onclick = () => { const reference = $('reference-path').value.trim(); if (!reference) {showError('Enter a reference path.');return;} blobDownload(JSON.stringify({reference},null,2),'application/json','aigis-gui.json'); };
for (const id of ['smiles','model','top-k']) $(id).addEventListener('input',invalidate);
initialise();
