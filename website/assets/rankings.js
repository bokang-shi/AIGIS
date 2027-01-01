"use strict";

(async () => {
  const el = id => document.getElementById(id);
  const saved = el("case"), query = el("query");
  const fmt = x => x == null ? "—" : x.toFixed(5);
  const yesNo = x => x == null ? "—" : x ? "Yes" : "No";
  const releaseURL = "https://github.com/bokang-shi/AIGIS/tree/v1.0.0rc1/examples/research/";
  const cases = {
    single: {
      reference: "library",
      headings: ["Molecular", "Ranking"],
      comparison: "Joint rank",
      description: "This molecule was scored alone. Compare the last column to see where each target ranks alongside five other compounds.",
    },
    library: {
      reference: "single",
      headings: ["Molecular", "Ranking"],
      comparison: "Independent rank",
      description: "Molecular scores precede evidence sharing. Ranking scores include the contribution of other compounds in this library.",
    },
    "selective-response": {
      reference: "library",
      headings: ["Priority", "Relative activity"],
      comparison: "Balanced rank",
      description: "Selective kept the first three targets and used the priority score to refine the remaining seven places. The relative activity score is a separate annotation.",
    },
    reviewed: {
      headings: ["Direct support", "2024 record"],
      description: "The full human proteome contains 20,429 human proteins. The last two columns show direct historical support and presence in the 2024 records.",
    }
  };

  function fillRow(tr, tag, values) {
    tr.replaceChildren();
    for (const value of values) {
      const cell = document.createElement(tag);
      if (tag === "th") cell.scope = "col";
      cell.append(value);
      tr.append(cell);
    }
  }

  function accession(id) {
    const a = document.createElement("a");
    a.href = "https://www.uniprot.org/uniprotkb/" + encodeURIComponent(id) + "/entry";
    a.textContent = id;
    a.setAttribute("aria-label", id + " on UniProt");
    return a;
  }

  try {
    const response = await fetch("assets/rankings.json", {credentials: "omit"});
    if (!response.ok) throw Error("Missing archive");
    const archive = await response.json();

    function show(kind, selectedID) {
      const study = cases[kind];
      const example = archive[kind];
      const row = example.rows.find(r => r.id === selectedID) || example.rows[0];
      saved.value = kind;
      query.replaceChildren(...example.rows.map(r => new Option(r.id, r.id)));
      query.value = row.id;
      query.disabled = example.rows.length === 1;
      el("query-field").hidden = query.disabled;
      const reference = study.reference && archive[study.reference].rows.find(r => r.id === row.id);
      const full = example.coverage === "reviewed";
      const coverage = full ? "20,429 human proteins" : "2,117 established proteins";
      const objective = example.objective === "selective" ? "Selective" : "Balanced";
      el("scope").textContent = coverage + " · " + objective + (example.response ? " with relative activity scores" : "");
      el("release").textContent = "AIGIS " + example.release + " archive, 29 Dec 2026";
      el("source").href = releaseURL + example.source;
      el("smiles").textContent = row.smiles;
      el("example-structure").src = "assets/" + row.id + ".svg";
      el("example-structure").alt = "Molecular structure of " + row.id;
      el("insight").textContent = row.targets[0][0] + " ranks first for " + row.id;
      el("explanation").textContent = study.description;

      const columns = ["Rank", "UniProt", ...study.headings];
      if (reference) columns.push(study.comparison);
      fillRow(el("head"), "th", columns);
      el("ranks").replaceChildren();
      row.targets.forEach(([id, first, second], i) => {
        const format = full ? yesNo : fmt;
        const values = [String(i + 1), accession(id), format(first), format(second)];
        if (reference) {
          const match = reference.targets.findIndex(t => t[0] === id);
          values.push(match < 0 ? "Outside 10" : String(match + 1));
        }
        const tr = document.createElement("tr");
        fillRow(tr, "td", values);
        el("ranks").append(tr);
      });
      el("caption").textContent = full
        ? "A high rank without direct support is a hypothesis for follow-up."
        : (example.response ? "A dash marks an unavailable priority or activity score. " : "Scores are rounded. ") +
          (reference ? "Outside 10 means the protein was absent from the comparison list."
                     : "Only example-01 has a saved independent ranking.");
    }

    function fromLocation() {
      const [kind, id] = location.hash.slice(1).split("/");
      show(Object.hasOwn(cases, kind) ? kind : "single", id);
    }
    function change() {
      show(saved.value, query.value);
      const suffix = query.disabled || query.selectedIndex === 0 ? "" : "/" + query.value;
      history.replaceState(null, "", "#" + saved.value + suffix);
    }
    saved.addEventListener("change", change);
    query.addEventListener("change", change);
    window.addEventListener("hashchange", fromLocation);
    fromLocation();
    saved.disabled = false;
    el("ranking-table").hidden = false;
  } catch {
    saved.disabled = query.disabled = true;
    el("insight").textContent = "Open the source files to view these rankings.";
  }
})();
