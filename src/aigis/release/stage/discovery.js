"use strict";
// Explicit coverage for new clients. Older API clients can still request both.
function configureDiscovery(status) {
  const control = el("d-coverage");
  const supported = status.discovery_coverage || status.available;
  for (const option of control.options) option.disabled = !supported.includes(option.value);
  const first = [...control.options].find(option => !option.disabled);
  el("tasks").hidden = !first;
  if (first) {
    control.value = first.value;
    control.dispatchEvent(new Event("change"));
  }
}

(() => {
  // Shared session, same ordinary dispatcher and release-native structure preview.
  const get = id => document.getElementById(id);
  const add = (parent,tag,content,style) => {
    const obj = document.createElement(tag);
    if (content !== undefined) obj.textContent = content;
    if (style) obj.className = style;
    parent.append(obj);
    return obj;
  };
  const text = (parent,value,css) => add(parent,"p",value,css);
  const number = x => Number.isFinite(x) ? x.toLocaleString("en-GB") : "—";
  const fmt = x => Number.isFinite(x) ? x.toFixed(3) : "—";
  const states = ["active","weak","conflict","withheld","mechanism","unsigned"];
  const label = {active:"Active", weak:"Weak", conflict:"Conflict", withheld:"Withheld",
                 mechanism:"Curated", unsigned:"Unresolved", unrecorded:"No direct record"};
  const meaning = {
    within_endpoint:"Measurements for this parent disagree within an endpoint.",
    between_endpoints:"Different endpoints for this parent fall on opposite sides of 1 µM.",
    identity_group:"The conflict involves related forms or an uncertain parent match.",
    assay_review:"The assay or target assignment could not be verified for human activity.",
    interval_review:"The reported range crosses 1 µM or needs source review. It supplies no potency label.",
    prior_conflict:"Removing disputed observations would resolve an earlier conflict. Its label remains withheld.",
    source_review:"The publication or assay does not support a direct potency label. See the source measurements below.",
    cross_source_conflict:"Reports linked through a verified equivalent structure disagree across sources. No potency label was assigned.",
    source_exclusion:"This protein is implicated in a disputed assignment. It is excluded from new nominations.",
    curated_exclusion:"A direct mechanism annotation excludes this protein or a sequence equivalent.",
    no_eligible_measurement:"No eligible measurement establishes a direction for this assignment.",
    registration:"Assay registration only. No activity value was used.",
    related_assignment:"Related target assignment under review.",
    reference_only:"Reference assignment only. No eligible measurement."
  };
  const reasons = {
    nonhuman_assay:"withheld · nonhuman assay",
    origin_unverified:"withheld · origin unverified",
    ambiguous_interval:"withheld · range spans 1 µM",
    invalid_interval:"withheld · source limits reversed",
    source_assignment:"withheld · assay assignment disputed",
    source_units:"withheld · reported units disputed",
    source_species:"withheld · species or construct disputed",
    source_endpoint:"withheld · reported value or bound disputed",
    source_retracted:"withheld · retracted publication",
    cellular_readout:"withheld · cellular response, direct potency unconfirmed",
    cross_source_conflict:"withheld · cross-source disagreement",
    withheld_conflict:"withheld · previous conflict",
    date_or_source:"date or source ineligible",
    assignment_review:"assignment under review",
    ineligible_or_indeterminate:"ineligible or inconclusive"
  };
  const amount = new Intl.NumberFormat("en-GB",{maximumSignificantDigits:9});
  const identityLabel=target=>{
    const sign=label[target.status];
    if(target.identity_scope==="group")return sign+" · Related form";
    if(target.identity_scope==="mixed")return sign+" · Mixed forms";
    if(target.identity_scope==="unverified")return sign+" · Unverified form";
    return sign;
  };
  const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));
  let data, image, startTime, rendering = 0;
  function switchTask(known) {
    get("switch-known").setAttribute("aria-pressed",String(known));
    get("switch-usual").setAttribute("aria-pressed",String(!known));
    get("known-grid").hidden = !known;
    get("ordinary-grid").hidden = known;
    get(known ? "d-text" : "smiles").focus();
  }
  get("switch-known").onclick = () => switchTask(true);
  get("switch-usual").onclick = () => switchTask(false);
  function clearResult() {
    rendering++;
    if (image) URL.revokeObjectURL(image);
    image = null;
    data = null;
    get("d-choice").replaceChildren();
    get("d-result").replaceChildren();
    get("d-view").hidden = true;
    get("d-welcome").hidden = false;
    status("");
  }
  function status(value,problem=false) {
    const node = get("d-status");
    node.textContent = value;
    node.classList.toggle("problem",problem);
  }
  function resetText(value) {
    clearResult();
    get("d-text").value=value.replace(/(?:\r?\n)+$/, "");
    get("d-text").setSelectionRange(0,0);
    get("d-text").scrollTop=0;
    get("d-signs").value="";get("d-confirm").checked=false;
    get("d-panel").open=false;get("d-submit").textContent="Find additional targets";
    get("d-text").focus();
  }
  const established = () => get("d-coverage").value === "established";
  const hasResults = () => get("d-signs").value.trim().length > 0;
  function submitLabel() {
    get("d-submit").textContent = established() && hasResults()
      ? "Predict with measurements" : "Find additional targets";
  }
  get("d-coverage").addEventListener("change", () => {
    clearResult();
    const enabled = established();
    get("d-panel").hidden = !enabled;
    get("d-panel").open = enabled && hasResults();
    for (const id of ["d-signs","d-confirm","d-endpoint"]) get(id).disabled = !enabled;
    get("d-confirm").checked = false;
    get("d-coverage-note").textContent = enabled
      ? "Recorded targets are excluded before ranking."
      : "Recorded targets are excluded. Experiment-guided prediction requires Established targets.";
    submitLabel();
  });
  function panelChange() {
    clearResult();
    get("d-confirm").checked=false;
    submitLabel();
  }
  get("d-endpoint").addEventListener("change",panelChange);
  get("d-signs").addEventListener("input",panelChange);
  get("d-confirm").addEventListener("change",clearResult);
  get("d-text").addEventListener("input",()=>{
    const reset=hasResults();
    get("d-signs").value="";
    panelChange();
    if(reset)status("Compound list changed. Enter experimental results again for these structures.");
  });
  get("d-clear").onclick = () => resetText("");
  const examples = [
    ["Aspirin", "CHEMBL25"],
    ["Sertraline", "CHEMBL809"],
    ["Telmisartan", "CHEMBL1017"],
    ["Imatinib", "CHEMBL941"],
    ["Captopril", "CHEMBL1560"]
  ];
  let lastExample;
  get("d-example").onclick = () => {
    const choices = examples.filter(entry => entry !== lastExample);
    lastExample = choices[Math.floor(Math.random() * choices.length)];
    resetText(lastExample.join("\t"));
  };
  get("d-file-open").onclick = () => get("d-file").click();
  async function loadKnown(files) {
    if (get("d-controls").disabled || !files.length) return;
    if (files.length !== 1) return status("Choose one input file.",true);
    const file = files[0];
    if (file.size>1024*1024 || !/\.(txt|tsv|smi)$/i.test(file.name)) {
      status("Choose a small .smi, .txt or .tsv file.",true);return;
    }
    try {
      const rows = compoundFileRows(await file.text(), file.name);
      if (!get("d-controls").disabled) resetText(rows.join("\n"));
    } catch (e) { status(e.message || "Unable to read this file.",true); }
  }
  get("d-file").onchange = async event => {
    await loadKnown(event.target.files);
    event.target.value = "";
  };
  for (const type of ["dragover","dragleave","drop"]) {
    get("d-text").addEventListener(type,event => {
      event.preventDefault();
      get("d-text").classList.toggle("drag",type==="dragover");
      if (type==="drop") loadKnown(event.dataTransfer.files);
    });
  }
  function recordDetail(panel,target,view,key) {
    panel.replaceChildren();
    add(panel,"h3",(target.gene || target.accession) + " · " + target.name);
    if (view==="history") {
      text(panel,identityLabel(target) + " · " + target.source.join(" · "));
      // The deployment supplement reports endpoints and dates for this
      // parent. Its counts also include eligible records of related forms.
      const parentOnly=key==="deployment" && target.reports>0;
      const relatedOnly=key==="deployment" && target.basis==="related_assignment";
      const eligible=parentOnly?target.counts.eligible:target.reports;
      if(target.reports && (target.identity_scope==="parent" || target.identity_scope==="mixed"))
        text(panel,number(target.parent_records)+" of "+number(eligible)+" signed records match this parent structure.");
      if(target.identity_scope==="group")
        text(panel,"These measurements belong to a related structure. No signed measurement here matches the submitted parent.","d-small");
      if(target.identity_scope==="unverified")
        text(panel,"A matching parent structure could not be verified for this group result.","d-small");
      const grouped=!parentOnly && ["mixed","unverified","group"].includes(target.identity_scope);
      if(grouped && target.parent_records && target.parent_endpoints?.length)
        text(panel,"Parent · "+target.parent_endpoints.join(", ")+" · "+target.parent_first+
          (target.parent_first!==target.parent_last?"–"+target.parent_last:""));
      if (target.endpoints.length) text(panel,(grouped?"Group · ":parentOnly?"Parent · ":"")+target.endpoints.join(", ") + " · " + number(target.reports) +
        (target.reports===1?" signed record":" signed records"));
      if (target.first) text(panel,(grouped?"Group report year ":parentOnly?"Parent report year ":"Report year ") + target.first +
        (target.last && target.last!==target.first?"–"+target.last:"")+
        (target.year_entered?" · Latest source entry "+target.year_entered:""));
      if(target.parent_reference)text(panel,"Parent record · "+target.parent_reference,"d-ref");
      if(target.reference && target.reference!==target.parent_reference)text(panel,"Group record · "+target.reference,"d-ref");
      if (relatedOnly) text(panel,"The related measurement excludes this protein from discovery. It gives this parent no potency label.","d-small");
      else if (meaning[target.basis]) text(panel,meaning[target.basis],"d-small");
      if (target.withheld_reports && target.reports) {
        const noun=target.withheld_reports===1?" measurement was":" measurements were";
        text(panel,number(target.withheld_reports)+" additional"+noun+" withheld after source review.","d-small");
      }
      if(target.observations?.length) {
        text(panel,"Source measurements","d-view-key");
        for(const obs of target.observations) {
          const verdict=obs.side?label[obs.side]+" range":reasons[obs.reason];
          const form=obs.form==="parent"?"parent":obs.form==="related"?"related form":"unverified form";
          const origin=obs.origin_uncertain && obs.side?" · origin unclear in assay text":"";
          const reading=Number.isFinite(obs.lower_nm) && Number.isFinite(obs.upper_nm)
            ? " "+amount.format(obs.lower_nm)+"–"+amount.format(obs.upper_nm)+" nM"
            : Number.isFinite(obs.value_nm)?" "+obs.relation+" "+amount.format(obs.value_nm)+" nM":"";
          text(panel,obs.endpoint+reading+" · "+verdict+" · "+form+origin,"d-observation");
          text(panel,obs.year+" · "+obs.source+" #"+obs.source_id+" · "+obs.reference,"d-ref");
        }
        if(target.omitted_observations)text(panel,number(target.omitted_observations)+" further measurements in the history bank.","d-small");
      }
      for(const reason of ["date_or_source","assignment_review","ineligible_or_indeterminate"]) {
        if(target.counts?.[reason])text(panel,number(target.counts[reason])+" · "+reasons[reason],"d-small");
      }
      return;
    }
    if (view==="overall") {
      text(panel,"Rank "+target.rank+" · "+identityLabel(target));
      text(panel,"This Established ranking includes known targets. Historical records can contribute to the score.","d-small");
      return;
    }
    if (key==="joint") {
      text(panel,(target.independent_rank==null?"Panel evidence only":"Independent rank "+target.independent_rank)+" · Joint rank "+target.rank+
        " · Adjustment "+(target.panel_shift>0?"+":"")+fmt(target.panel_shift),"d-view-key");
      for(const peer of target.panel_evidence) text(panel,peer.label+" · reported "+peer.sign+" · Dice "+fmt(peer.dice),"d-small");
    }
    const channel=target.protein.slice().sort((a,b)=>b.value-a.value);
    text(panel,"Prior support · " + number(target.active_support)+" active and "+number(target.weak_support)+" weak chemical identities");
    if (target.witnesses.length) {
      const witnesses=target.witnesses.map(w=>label[w.sign]+" · group "+w.group+" · "+fmt(w.similarity)+
                                    (w.reference?" · "+w.reference:""));
      text(panel,"Related compounds","d-view-key");
      for (const v of witnesses.slice(0,3)) text(panel,v,"d-small");
    } else text(panel,"No matching witness in the displayed chemical neighbourhood.","d-small");
    if (channel.length) {
      text(panel,"Protein relationships","d-view-key");
      text(panel,channel.map(t=>t.channel+(t.anchor?" via "+t.anchor:"")+" "+fmt(t.value)).join(" · "),"d-small");
    }
    if(target.chemical_only){
      text(panel,"Ranked by chemically related compounds. No active protein anchor was used.","d-small");
      return;
    }
    if(target.weak_history){
      text(panel,"Molecular adjustment "+(target.response_shift>=0?"+":"")+fmt(target.response_shift)+
        " · No prior active was available for a protein comparison.","d-small");
      return;
    }
    if(target.source_adjusted){
      text(panel,"Source review found no qualifying direct support. This estimate uses transferred evidence without the historical response or annual adjustments.","d-small");
    } else if(key==="established" || key==="joint"){
      text(panel,(target.primary?"Initial nominee":"Admitted from the wider catalogue")+
        " · response adjustment "+(target.response_shift>=0?"+":"")+fmt(target.response_shift)+
        (target.response_shift<0?" before support adjustment":""),"d-small");
      if (target.annual_response!==undefined && target.primary){
        const signed=v=>(v>=0?"+":"")+fmt(v);
        text(panel,"Annual models · measured response "+signed(target.annual_response)+
          " · retrieval "+signed(target.annual_retrieval)+". These adjustments affect ranking priority.","d-small");
      }
    }
    text(panel,"Profile signal · "+(key==="reviewed"?"co-activity ":"signed record density ")+fmt(target.profile)+
         ". Evidence values are channel-specific. They do not measure affinity.","d-small");
  }
  // Check only the registered mechanisms returned for this query. A known
  // binding to the group does not assign an activity label to any member.
  function relatedMechanisms(row, targets, summary) {
    const names = new Map([
      ["PROTEIN COMPLEX", "complex"],
      ["PROTEIN FAMILY", "family"],
      ["PROTEIN COMPLEX GROUP", "complex group"],
      ["SELECTIVITY GROUP", "selectivity group"]
    ]);
    const related = new Map();
    for (const target of targets) {
      const matches = [];
      for (const m of row.mechanisms || []) {
        const kind = names.get(m.kind);
        if (kind && Array.isArray(m.members) && m.members.includes(target.accession)) {
          const form = m.source_cid && m.source_cid !== m.cid ? " · related form " + m.source_cid : "";
          matches.push({kind, detail: "Curated " + kind + " · " + m.label + " · ChEMBL 34 #" + m.id + form});
        }
      }
      if (matches.length) related.set(target.accession, matches);
    }
    if (related.size) {
      const items = Array.from(related, ([acc, matches]) => {
        const kinds = Array.from(new Set(matches.map(item => item.kind)));
        return acc + " (" + kinds.join(", ") + ")";
      });
      const note = text(summary, "Known mechanism context · " + items.join(" · ") +
        ". Membership alone does not establish direct binding to an individual protein.", "d-note d-related");
      note.id = "d-related-context";
      note.setAttribute("role", "note");
    }
    return related;
  }
  function drawTable(container,records,view,key,related=new Map()) {
    container.replaceChildren();
    if (!records.length) { text(container,"No matching records.");return; }
    const wrap=add(container,"div",undefined,"table"+(view==="history"?" d-history":""));
    wrap.tabIndex=0;
    wrap.setAttribute("role","region");
    wrap.setAttribute("aria-label",views[view]);
    const table=add(wrap,"table");
    const row=add(add(table,"thead"),"tr");
    const fields = view==="extra" ? ["Rank","UniProt","Gene","Active support","Weak support","Priority"] :
          view==="history" ? ["UniProt","Gene","Evidence","Endpoint","First year"] : ["Rank","UniProt","Gene","Recorded evidence"];
    fields.forEach(name=>{
      const cell=add(row,"th",name);
      if (["Active support","Weak support","Priority","First year"].includes(name)) cell.classList.add("numeric");
      if (["Active support","Weak support","First year","Endpoint"].includes(name)) cell.classList.add("optional");
      cell.scope="col";
    });
    const body=add(table,"tbody");
    const panel=add(container,"div",undefined,"d-record");
    panel.setAttribute("aria-live","polite");
    let selected;
    const choose=(tr,entry)=>{
      if (selected) {
        selected.classList.remove("selected");
        selected.querySelector("button").setAttribute("aria-pressed","false");
      }
      tr.querySelector("button").setAttribute("aria-pressed","true");
      tr.classList.add("selected");selected=tr;
      recordDetail(panel,entry,view,key);
      for (const match of related.get(entry.accession) || []) {
        text(panel, match.detail, "d-small d-related-detail");
      }
    };
    for (const entry of records) {
      const tr=add(body,"tr");
      if (entry.rank) add(tr,"td",entry.rank);
      const btn=add(add(tr,"td"),"button",entry.accession,"plain");
      btn.type="button";btn.title="Inspect evidence for "+entry.name;
      if (related.has(entry.accession)) btn.setAttribute("aria-describedby","d-related-context");
      add(tr,"td",entry.gene||"—");
      if (view==="extra") {
        add(tr,"td",number(entry.active_support),"optional numeric");
        add(tr,"td",number(entry.weak_support),"optional numeric");
        add(tr,"td",key==="established"?entry.score.toPrecision(3):fmt(entry.score),"numeric");
      } else {
        add(tr,"td",identityLabel(entry),entry.status);
        if (view==="history") {
          add(tr,"td",entry.endpoints.join(", ")||entry.detail_endpoints?.join(", ")||"—","optional");
          add(tr,"td",entry.first||entry.detail_year||"—","optional numeric");
        }
      }
      tr.onclick=()=>choose(tr,entry);
      if (!selected) choose(tr,entry);
    }
  }
  function options(node,items,kind,change) {
    const sel=add(node,"select");sel.setAttribute("aria-label",kind);
    items.forEach(([key,value])=>sel.add(new Option(value,key)));
    sel.onchange=()=>change(sel.value);
    return sel;
  }
  const views = {
    extra:"Additional predicted targets",
    history:"Recorded interactions",
    overall:"Ranking including known targets"
  };
  function drawRows(row,view,parent) {
    parent.replaceChildren();
    const bar=add(parent,"div",undefined,"d-title");
    const title=add(bar,"h2");
    const extra=add(parent,"div");
    const area=add(parent,"div");
    if (view==="extra") {
      title.textContent=coverageName(data.coverage);
      const choices = row.joint ? ["joint","established"] : [data.coverage];
      if (!row[data.coverage]) {
        text(extra,row.explanation || "No supported predictions for this coverage.","d-caption");
        return;
      }
      const change=key=>{
        const target=row[key];
        extra.replaceChildren();
        text(extra,number(target.budget)+" proteins · "+number(target.excluded)+" exclusions · "+
             number(target.nominees)+" candidates ranked","d-caption");
        if(target.source_withheld)text(extra,number(target.source_withheld)+
          " candidates withheld after source review. Prior exclusions are counted separately.","d-small");
        if(target.method==="chemical_neighbours")text(extra,
          "Exploratory · Only targets supported by active chemical neighbours are shown. This ranking can contain fewer than ten proteins.","d-small");
        if(target.method==="weak_history")text(extra,
          "Only weak measurements qualified. Related molecules inform this ranking and historical targets stay excluded.","d-small");
        if(key==="joint")text(extra,target.endpoint+" measurements from "+Object.keys(target.changes.dice).length+
          " panel member(s) · "+target.changes.changed+" scores updated · "+target.changes.replaced+" new entries in the top ten","d-small");
        else if(row.joint)text(extra,"Independent Prediction · no new panel measurements used","d-small");
        const related = relatedMechanisms(row,target.targets,extra);
        drawTable(area,target.targets,view,key,related);
        text(area,"Each entry is a hypothesis without a direct match in this snapshot. Compare priorities within this ranking only.","d-note");
      };
      if (row.joint) options(bar,[["joint","Experiment-guided prediction"],
        ["established","Independent Prediction"]],"Compare predictions",change);
      else if (row[data.coverage].method==="chemical_neighbours") add(bar,"span","Chemistry only","d-view-key");
      change(choices[0]);
    } else if (view==="history") {
      title.textContent="Recorded interactions";
      text(extra,"Active and weak refer to potency. An eligible measurement, bound or range must fall wholly at or below 1 µM for active, or above 1 µM for weak. A curated mechanism can exist without either label.","d-caption");
      const look=add(extra,"div",undefined,"d-filter");
      const find=add(look,"input");find.placeholder="Search by gene, protein or ID";
      find.setAttribute("aria-label","Filter recorded interactions");
      const update=()=>{
        const q=find.value.toLowerCase().trim();
        const match=row.history.filter(t=>(!sel.value||t.status===sel.value) &&
                 [t.name,t.accession,t.gene,t.reference,t.parent_reference].join(" ").toLowerCase().includes(q));
        drawTable(area,match,view,row.identity?.deployment_only?"deployment":undefined);
      };
      const sel=options(look,[["","All proteins"],...states.map(k=>[k,label[k]])],
                       "Evidence class",update);
      find.oninput=update;
      text(extra,"All listed entries are excluded before nomination, including uncertain and reference-only assignments.","d-caption");
      update();
    } else {
      title.textContent="Established targets";
      add(bar,"span","2,117 proteins · Agreement","d-view-key");
      text(extra,"This comparison always uses the Established model. Previously recorded targets can appear here.","d-caption");
      drawTable(area,row.overall,view);
    }
  }
  async function renderKnown() {
    const r=data.results[get("d-choice").selectedIndex];
    const root=get("d-result");root.replaceChildren();
    const rev=++rendering;
    if (image) URL.revokeObjectURL(image);
    image=null;
    if (r.issue) {
      add(root,"h2","No eligible match in the installed history");
      text(root,"Check the ChEMBL ID or parent SMILES. This installation covers a subset of ChEMBL and BindingDB. A valid medicine can be absent or lack an eligible parent match.","d-caption");
      text(root,"Use one parent per line. Try an example to check the installation.","d-note");
      return;
    }
    const line=add(root,"div",undefined,"molecule");
    const picture=add(line,"img");picture.alt="Parent chemical structure";picture.hidden=true;
    const description=add(line,"div");
    text(description,r.sender?"Measured compound":r.joint?"Experiment-guided prediction":"Independent Prediction","d-view-key");
    add(description,"h2",r.label+(r.cid && r.label!==r.cid?" · "+r.cid:""));
    add(description,"code",r.smiles);
    const totals=states.map(k=>[k,r.history.filter(t=>t.status===k).length]);
    const summary=totals.filter(([k,n])=>n||k==="active"||k==="weak").map(([k,n])=>number(n)+" "+label[k].toLowerCase());
    text(description,"Recorded in the identity group · "+number(r.history.length)+" proteins · "+summary.join(" · "),"d-note");
    const scope=r.identity;
    if(scope)text(description,"Matching parent · "+number(scope.matched_active)+" active (≤1 µM) · "+number(scope.matched_weak)+" weak (>1 µM)","d-note");
    if(r.mechanisms?.length) {
      const box=add(description,"details",undefined,"d-mechanisms");
      const single=r.mechanisms[0];
      const genes=single.proteins.map(t=>t.gene||t.accession);
      const title=r.mechanisms.length===1?single.action+
        (genes.length && genes.length<=4?" · "+genes.join(", "):""):number(r.mechanisms.length)+" annotations";
      add(box,"summary","Curated mechanism · "+title);
      for(const m of r.mechanisms) {
        const members=m.proteins.map(t=>t.gene||t.accession).join(", ");
        const form=m.source_cid && m.source_cid!==m.cid?" · related form "+m.source_cid:"";
        text(box,m.action+" · "+m.kind.toLowerCase()+" · "+m.label+(members?" ("+members+")":"")+" · "+m.target+" · ChEMBL 34 #"+m.id+form,"d-note");
      }
      text(box,"Mechanism annotations are separate from potency. Family or complex membership alone gives no individual activity label.","d-note");
    }
    for (const note of r.eligibility_notes || []) {
      if (r.reviewed?.method !== "chemical_neighbours" || !note.startsWith("The full human proteome ranking"))
        text(description,note,"d-note");
    }
    if (r.supplemental_exclusions) {
      const n=r.supplemental_exclusions;
      text(description,n+" additional ChEMBL 36 assay registration"+(n===1?"":"s")+" excluded. Activity was not used.","d-note");
    }
    if (r.sender) {
      text(description,"Results from this compound guide predictions for other members of the library.","d-note");
      text(description,"Submitted "+data.panel.endpoint+" results · "+r.sender.map(t=>t.accession+" "+t.sign).join(", "),"d-note");
    }
    const switches=add(root,"div",undefined,"d-choices");
    const detail=add(root,"div");
    const buttons={};
    const show=key=>{
      for (const [k,v] of Object.entries(buttons)) v.setAttribute("aria-pressed",String(k===key));
      drawRows(r,key,detail);
    };
    for (const [key,title] of Object.entries(views)) {
      if (r.sender && key==="extra")continue;
      buttons[key]=add(switches,"button",title);buttons[key].type="button";buttons[key].onclick=()=>show(key);
    }
    show(r.sender?"history":"extra");
    try {
      const blob=await api("/api/structure",{smiles:r.smiles},true);
      if (rendering===rev) {image=URL.createObjectURL(blob);picture.src=image;picture.hidden=false;}
    } catch (_) { /* Evidence stays usable if the structure renderer is unavailable. */ }
  }
  get("d-choice").onchange=renderKnown;
  get("d-export").onclick=()=>{
    if (!data) return;
    const a=add(document.body,"a");
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
    a.href=url;
    a.download="AIGIS-additional-targets-"+(data.coverage==="reviewed"?"full-proteome":"established")+".json";
    a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  };
  get("discovery").addEventListener("submit",async e=>{
    e.preventDefault();clearResult();
    const lines=get("d-text").value.split(/\r?\n/).filter(x=>x.trim());
    get("d-controls").disabled=true;
    get("d-text").scrollLeft=get("d-text").scrollTop=0;
    try {
      if (!lines.length || lines.length>16) throw new Error("Use 1 to 16 compounds.");
      const queries=lines.map((line,i)=>{
        const parts=line.split("\t");
        if (parts.length>2 || parts.some(p=>!p.trim())) throw new Error("Use one compound per line, optionally preceded by a label and a tab.");
        const compound=parts.at(-1).trim();
        const id=/^CHEMBL[0-9]+$/i.test(compound);
        return {label:parts.length===2?parts[0].trim():"Query "+(i+1),compound:id?compound.toUpperCase():compound};
      });
      startTime=performance.now();status("Checking historical records…");
      const coverage=get("d-coverage").value;
      if (!coverage || get("d-coverage").selectedOptions[0].disabled)
        throw new Error("Choose an available target coverage.");
      const request={queries,coverage};
      const entries=established() ? get("d-signs").value.split(/\r?\n/).filter(x=>x.trim()) : [];
      if(entries.length) {
        get("d-panel").open=true;
        if (!get("d-confirm").checked) throw new Error("Confirm comparable assays and the 1 µM activity threshold.");
        const measurements=entries.map(line=>{
          const parts=line.split("\t").map(k=>k.trim());
          if(parts.length!==3)throw new Error("Use a label, accession and active or weak, separated by tabs.");
          return {label:parts[0],accession:parts[1].toUpperCase(),sign:parts[2].toLowerCase()};
        });
        request.panel={comparable:true,endpoint:get("d-endpoint").value,measurements};
      }
      const key=(await api("/api/discovery",request)).job;
      let record;
      do {
        await sleep(1100);
        record=await api("/api/discovery/"+key);
        const elapsed=Math.round((performance.now()-startTime)/1000);
        status(record.progress+" · "+elapsed+" s");
        if (record.state==="failed") throw new Error(record.progress);
      } while(record.state!=="done");
      const result=await api("/api/discovery/"+key+"/result");
      if (result.coverage!==coverage || result.results.some(row=>row[established()?"reviewed":"established"]))
        throw new Error("The returned coverage did not match your request. Run the prediction again.");
      data=result;
      for (const [i,r] of data.results.entries())get("d-choice").add(new Option(r.label+(r.issue?" · no eligible match":r.sender?" · measured":""),String(i)));
      get("d-welcome").hidden=true;
      get("d-view").hidden=false;
      get("d-choice").selectedIndex=Math.max(0,data.results.findIndex(r=>!r.issue&&!r.sender));
      const ready=data.results.filter(r=>r[coverage]).length;
      const unmatched=data.results.filter(r=>r.issue).length;
      const unavailable=unmatched?" · "+unmatched+" without an eligible match":"";
      status(ready+" of "+(queries.length-data.results.filter(r=>r.sender).length)+" ranked"+unavailable+" · "+record.elapsed+" s · Ready to save");
      await renderKnown();
      if(window.innerWidth<800)get("d-status").scrollIntoView({block:"start"});
    } catch(err) {status(err.message,true);}
    finally {get("d-controls").disabled=false;}
  });
})();
