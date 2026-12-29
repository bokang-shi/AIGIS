"use strict";

(async () => {
  const el = id => document.getElementById(id);
  const mode = el("case"), model = el("model"), query = el("query");
  const fmt = x => x == null ? "—" : x.toFixed(5);
  const notes = {
    single: "The model ranks this compound using its own evidence. The last column shows how the same target ranks when five peers join the library.",
    library: "The library can change both membership and order. Molecular scores come before sharing. Ranking scores include the library contribution.",
    "selective-response": "Ranks 1–3 are protected. The selector can admit a new protein or reorder lower ranks. Response is a separate signed margin.",
    reviewed: "The reviewed catalogue spans 20,429 proteins. This route supplies ordinal ranks. Numeric molecular and ranking scores are unavailable."
  };
  function cells(tr, tag, values) {
    tr.replaceChildren();
    for (const value of values) {
      const cell = document.createElement(tag);
      cell.textContent = value;
      if (tag === "th") cell.scope = "col";
      tr.append(cell);
    }
  }
  try {
    const response = await fetch("assets/rankings.json", {credentials: "omit"});
    if (!response.ok) throw Error("Missing archive");
    const archive = await response.json();
    function show() {
      const kind = mode.value;
      const reviewed = kind === "reviewed";
      const selective = kind === "selective-response";
      model.disabled = reviewed;
      model.options[1].textContent = reviewed ? "Reviewed" : "Kernel";
      if (reviewed) model.value = "outputs";
      const path = model.value + "/" + kind;
      const example = archive[path];
      const previous = query.value;
      query.replaceChildren(...example.rows.map(r => new Option(r.id, r.id)));
      query.disabled = example.rows.length === 1;
      const row = example.rows.find(r => r.id === previous) || example.rows[0];
      query.value = row.id;
      const other = archive[model.value + "/" + (kind === "single" ? "library" : selective ? "library" : "single")];
      const reference = !reviewed && other.rows.find(r => r.id === row.id);
      el("smiles").textContent = row.smiles;
      el("example-structure").src = "assets/" + row.id + ".svg";
      el("version").textContent = "· " + example.release;
      el("source").href = "https://github.com/bokang-shi/AIGIS/tree/main/examples/research/" + path;
      el("scope").textContent = reviewed ? "Reviewed · 20,429 proteins" : "Established · 2,117 eligible proteins";
      el("insight").textContent = row.targets[0][0] + " ranks first for " + row.id;
      el("explanation").textContent = notes[kind];
      const columns = ["Rank", "UniProt"];
      if (!reviewed) columns.push(...(selective ? ["Priority", "Response"] : ["Molecular", "Ranking"]));
      if (reference) columns.push(selective ? "Balanced rank" : kind === "single" ? "Joint rank" : "Independent rank");
      cells(el("head"), "th", columns);
      el("ranks").replaceChildren();
      row.targets.forEach(([id, mass, score, priority, margin], i) => {
        const values = [i + 1, id];
        if (!reviewed) values.push(...(selective ? [fmt(priority), fmt(margin)] : [fmt(mass), fmt(score)]));
        if (reference) {
          const match = reference.targets.findIndex(t => t[0] === id);
          values.push(match < 0 ? "Outside 10" : match + 1);
        }
        const tr = document.createElement("tr");
        cells(tr, "td", values);
        el("ranks").append(tr);
      });
      el("caption").textContent = reviewed ? "Ordinal predictions only." :
        (selective ? "A dash marks an inapplicable priority or missing margin. " : "Scores are rounded. ") +
        (reference ? "Outside 10 means the protein was absent from the comparison list." :
         "The standalone example covers example-01 only.");
    }
    for (const control of [mode, model, query]) control.addEventListener("change", show);
    show();
  } catch (_) {
    el("insight").textContent = "The saved results could not be read. Open the original files below.";
  }
})();
