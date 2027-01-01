"use strict";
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
    curated_exclusion:"A direct mechanism annotation excludes this protein or a sequence equivalent.",
    no_eligible_measurement:"No eligible measurement establishes a direction for this assignment.",
    registration:"Assay registration only. No activity value was used.",
    related_assignment:"Related target assignment under review.",
    reference_only:"Reference assignment only. No eligible measurement."
  };
  const reasons = {
    nonhuman_assay:"withheld · nonhuman assay",
    origin_unverified:"withheld · origin unverified",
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
    get("d-text").value=value;
    get("d-signs").value="";get("d-confirm").checked=false;
    get("d-panel").open=false;get("d-submit").textContent="Find additional targets";
    get("d-text").focus();
  }
  get("d-coverage").addEventListener("change",clearResult);
  function panelChange() {
    clearResult();
    get("d-confirm").checked=false;
    get("d-submit").textContent=get("d-signs").value.trim()?"Predict with measurements":"Find additional targets";
  }
  get("d-endpoint").addEventListener("change",panelChange);
  get("d-signs").addEventListener("input",panelChange);
  get("d-confirm").addEventListener("change",clearResult);
  get("d-text").addEventListener("input",()=>{
    const reset=!!get("d-signs").value.trim();
    get("d-signs").value="";
    panelChange();
    if(reset)status("Compound list changed. Enter panel results again for these structures.");
  });
  get("d-clear").onclick = () => resetText("");
  get("d-example").onclick = () => resetText("Sertraline\tCHEMBL809");
  get("d-file-open").onclick = () => get("d-file").click();
  get("d-file").onchange = async event => {
    const file = event.target.files[0];
    event.target.value="";
    if (!file) return;
    if (file.size>1024*1024 || !/\.(txt|tsv|smi)$/i.test(file.name)) {
      status("Choose a small .smi, .txt or .tsv file.",true);return;
    }
    try { resetText((await file.text()).replace(/^\uFEFF/,"").replace(/^label\tcompound\r?\n/i,"")); }
    catch (_) { status("Unable to read this file.",true); }
  };
  function recordDetail(panel,target,view,key) {
    panel.replaceChildren();
    add(panel,"h3",(target.gene || target.accession) + " · " + target.name);
    if (view==="history") {
      text(panel,identityLabel(target) + " · " + target.source.join(" · "));
      if(target.reports && (target.identity_scope==="parent" || target.identity_scope==="mixed"))
        text(panel,number(target.parent_records)+" of "+number(target.reports)+" signed records match this parent structure.");
      if(target.identity_scope==="group")
        text(panel,"These measurements belong to a related structure. No signed measurement here matches the submitted parent.","d-small");
      if(target.identity_scope==="unverified")
        text(panel,"A matching parent structure could not be verified for this group result.","d-small");
      const grouped=["mixed","unverified","group"].includes(target.identity_scope);
      if(grouped && target.parent_records && target.parent_endpoints?.length)
        text(panel,"Parent · "+target.parent_endpoints.join(", ")+" · "+target.parent_first+
          (target.parent_first!==target.parent_last?"–"+target.parent_last:""));
      if (target.endpoints.length) text(panel,(grouped?"Group · ":"")+target.endpoints.join(", ") + " · " + number(target.reports) +
        (target.reports===1?" signed record":" signed records"));
      if (target.first) text(panel,(grouped?"Group report year ":"Report year ") + target.first +
        (target.last && target.last!==target.first?"–"+target.last:"")+
        (target.year_entered?" · Latest source entry "+target.year_entered:""));
      if(target.parent_reference)text(panel,"Parent record · "+target.parent_reference,"d-ref");
      if(target.reference && target.reference!==target.parent_reference)text(panel,"Group record · "+target.reference,"d-ref");
      if (meaning[target.basis]) text(panel,meaning[target.basis],"d-small");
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
          text(panel,obs.endpoint+" "+obs.relation+" "+amount.format(obs.value_nm)+" nM · "+verdict+" · "+form+origin,"d-observation");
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
      text(panel,"Independent rank "+target.independent_rank+" · Joint rank "+target.rank+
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
    if(key==="established" || key==="joint"){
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
  function drawTable(container,records,view,key) {
    container.replaceChildren();
    if (!records.length) { text(container,"No matching records.");return; }
    const wrap=add(container,"div",undefined,"table"+(view==="history"?" d-history":""));
    const table=add(wrap,"table");
    const row=add(add(table,"thead"),"tr");
    const fields = view==="extra" ? ["Rank","UniProt","Gene","Active support","Weak support","Priority"] :
          view==="history" ? ["UniProt","Gene","Evidence","Endpoint","First year"] : ["Rank","UniProt","Gene","History"];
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
      if (selected) selected.classList.remove("selected");
      tr.classList.add("selected");selected=tr;
      recordDetail(panel,entry,view,key);
    };
    for (const entry of records) {
      const tr=add(body,"tr");
      if (entry.rank) add(tr,"td",entry.rank);
      const btn=add(add(tr,"td"),"button",entry.accession,"plain");
      btn.type="button";btn.title="Inspect evidence for "+entry.name;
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
  function drawRows(row,view,parent) {
    parent.replaceChildren();
    const bar=add(parent,"div",undefined,"d-title");
    const title=add(bar,"h2");
    const extra=add(parent,"div");
    const area=add(parent,"div");
    if (view==="extra") {
      title.textContent="Additional targets";
      const catalogs=["joint","established","reviewed"].filter(k=>!!row[k]);
      if (!catalogs.length) {text(extra,row.explanation || "No historical active maps to this catalogue.");return;}
      const change=key=>{
        const target=row[key];
        extra.replaceChildren();
        text(extra,number(target.budget)+" proteins · "+number(target.excluded)+" exclusions · "+
             number(target.nominees)+" candidates ranked","d-caption");
        if(target.method==="chemical_neighbours")text(extra,
          "Exploratory · Only targets supported by active chemical neighbours are shown. This ranking can contain fewer than ten proteins.","d-small");
        if(target.method==="weak_history")text(extra,
          "Only weak measurements qualified. Related molecules inform this ranking and historical targets stay excluded.","d-small");
        if(key==="joint")text(extra,target.endpoint+" measurements from "+Object.keys(target.changes.dice).length+
          " panel member(s) · "+target.changes.changed+" scores updated · "+target.changes.replaced+" new entries in the top ten","d-small");
        else if(row.joint)text(extra,"Independent Prediction · no new panel measurements used","d-small");
        drawTable(area,target.targets,view,key);
        text(area,"Each entry is a hypothesis without a direct match in this snapshot. Compare priorities within this ranking only.","d-note");
      };
      if (catalogs.length>1) options(bar,catalogs.map(k=>[k,row[k].name]),"Discovery catalogue",change);
      else add(bar,"span",row[catalogs[0]].name,"d-view-key");
      change(catalogs[0]);
    } else if (view==="history") {
      title.textContent="Historical evidence";
      text(extra,"Active means a qualifying measurement at or below 1 µM. Weak means above 1 µM. Neither label establishes clinical effect.","d-caption");
      const look=add(extra,"div",undefined,"d-filter");
      const find=add(look,"input");find.placeholder="Search by gene, protein or ID";
      find.setAttribute("aria-label","Filter historical evidence");
      const update=()=>{
        const q=find.value.toLowerCase().trim();
        const match=row.history.filter(t=>(!sel.value||t.status===sel.value) &&
                 [t.name,t.accession,t.gene,t.reference,t.parent_reference].join(" ").toLowerCase().includes(q));
        drawTable(area,match,view);
      };
      const sel=options(look,[["","All proteins"],...states.map(k=>[k,label[k]])],
                       "Evidence class",update);
      find.oninput=update;
      text(extra,"All listed entries are excluded before nomination, including uncertain and reference-only assignments.","d-caption");
      update();
    } else {
      title.textContent="Overall ranking";
      add(bar,"span","Established · Agreement","d-view-key");
      text(extra,row.withheld?"Target prediction withheld this known compound. Its overall ranking here includes historical evidence.":"Known records may appear among the ten highest overall targets.","d-caption");
      drawTable(area,row.overall,view);
    }
  }
  async function renderKnown() {
    const r=data.results[get("d-choice").selectedIndex];
    const root=get("d-result");root.replaceChildren();
    const rev=++rendering;
    if (image) URL.revokeObjectURL(image);
    image=null;
    if (r.issue) {text(root,r.issue,"d-caption");return;}
    const line=add(root,"div",undefined,"molecule");
    const picture=add(line,"img");picture.alt="Parent chemical structure";picture.hidden=true;
    const description=add(line,"div");
    text(description,r.sender?"Measured panel member":r.joint?"Joint Prediction":"Independent Prediction","d-view-key");
    add(description,"h2",r.label+(r.cid && r.label!==r.cid?" · "+r.cid:""));
    add(description,"code",r.smiles);
    const totals=states.map(k=>[k,r.history.filter(t=>t.status===k).length]);
    const summary=totals.filter(([k,n])=>n||k==="active"||k==="weak").map(([k,n])=>number(n)+" "+label[k].toLowerCase());
    text(description,"Group history · "+number(r.history.length)+" proteins · "+summary.join(" · "),"d-note");
    const scope=r.identity;
    if(scope)text(description,"Matching parent · "+number(scope.matched_active)+" active · "+number(scope.matched_weak)+" weak","d-note");
    if(r.mechanisms?.length) {
      const box=add(description,"details",undefined,"d-mechanisms");
      const single=r.mechanisms[0];
      const genes=single.proteins.map(t=>t.gene||t.accession);
      const title=r.mechanisms.length===1?single.action+
        (genes.length && genes.length<=4?" · "+genes.join(", "):""):number(r.mechanisms.length)+" annotations";
      add(box,"summary","Curated mechanism · "+title);
      for(const m of r.mechanisms) {
        const members=m.proteins.map(t=>t.gene||t.accession).join(", ");
        text(box,m.action+" · "+m.kind.toLowerCase()+" · "+m.label+(members?" ("+members+")":"")+" · "+m.target+" · ChEMBL 34 #"+m.id,"d-note");
      }
      text(box,"Mechanism annotations are separate from potency. Family or complex membership alone gives no individual activity label.","d-note");
    }
    for(const note of r.eligibility_notes || [])text(description,note,"d-note");
    if (r.supplemental_exclusions) {
      const n=r.supplemental_exclusions;
      text(description,n+" additional ChEMBL 36 assay registration"+(n===1?"":"s")+" excluded. Activity was not used.","d-note");
    }
    if (r.sender) {
      text(description,r.explanation,"d-note");
      text(description,"Submitted "+data.panel.endpoint+" results · "+r.sender.map(t=>t.accession+" "+t.sign).join(", "),"d-note");
    }
    const switches=add(root,"div",undefined,"d-choices");
    const detail=add(root,"div");
    const buttons={};
    const show=key=>{
      for (const [k,v] of Object.entries(buttons)) v.setAttribute("aria-pressed",String(k===key));
      drawRows(r,key,detail);
    };
    for (const [key,title] of [["extra","Additional"],["history","History"],["overall","Overall"]]) {
      if (r.sender && key==="extra")continue;
      buttons[key]=add(switches,"button",title);buttons[key].type="button";buttons[key].onclick=()=>show(key);
    }
    show(r.established || r.reviewed?"extra":"history");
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
    a.href=url;a.download="AIGIS-additional-targets.json";a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  };
  get("discovery").addEventListener("submit",async e=>{
    e.preventDefault();clearResult();
    const lines=get("d-text").value.split(/\r?\n/).filter(x=>x.trim());
    get("d-controls").disabled=true;
    try {
      if (!lines.length || lines.length>16) throw new Error("Use 1 to 16 compounds.");
      const queries=lines.map((line,i)=>{
        const parts=line.trim().split("\t");
        if (parts.length>2) throw new Error("Use one compound per line, optionally preceded by a label and a tab.");
        const compound=parts.at(-1).trim();
        const id=/^CHEMBL[0-9]+$/i.test(compound);
        return {label:parts.length===2?parts[0].trim():"Query "+(i+1),compound:id?compound.toUpperCase():compound};
      });
      startTime=performance.now();status("Checking historical records…");
      const request={queries,reviewed:get("d-coverage").value==="both"};
      const entries=get("d-signs").value.split(/\r?\n/).filter(x=>x.trim());
      if(entries.length) {
        get("d-panel").open=true;
        if (!get("d-confirm").checked) throw new Error("Confirm the shared assay and 1 µM split for Joint Prediction.");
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
      data=await api("/api/discovery/"+key+"/result");
      for (const [i,r] of data.results.entries())get("d-choice").add(new Option(r.label+(r.issue?" · check input":r.sender?" · measured":""),String(i)));
      get("d-welcome").hidden=true;
      get("d-view").hidden=false;
      get("d-choice").selectedIndex=Math.max(0,data.results.findIndex(r=>!r.issue&&!r.sender));
      const ready=data.results.filter(r=>r.established||r.reviewed).length;
      status(ready+" of "+(queries.length-data.results.filter(r=>r.sender).length)+" ranked · "+record.elapsed+" s · Ready to save");
      await renderKnown();
      if(window.innerWidth<800)get("d-status").scrollIntoView({block:"start"});
    } catch(err) {status(err.message,true);}
    finally {get("d-controls").disabled=false;}
  });
})();
