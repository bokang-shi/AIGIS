"use strict";

(async () => {
  const panel = document.getElementById("sample");
  const buttons = Array.from(document.querySelectorAll("button[data-case]"));
  try {
    const response = await fetch("assets/rankings.json", {credentials: "omit"});
    if (!response.ok) throw Error("Example unavailable");
    const data = await response.json();
    const example = kind => data[kind].rows[0];
    const render = kind => {
      for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.case === kind));
      const query = example(kind);
      const other = example(kind === "single" ? "library" : "single");
      const list = document.createElement("ol");
      list.setAttribute("aria-label", "Top three predicted proteins");
      query.targets.slice(0, 3).forEach(([id], i) => {
        const li = document.createElement("li");
        const name = document.createElement("strong");
        const rank = document.createElement("span");
        const comparison = document.createElement("span");
        const previous = other.targets.findIndex(t => t[0] === id);
        rank.textContent = String(i + 1).padStart(2, "0");
        name.textContent = id;
        comparison.textContent = (previous < 0 ? "Outside top 10" : "#" + (previous + 1)) +
          (kind === "single" ? " in library" : " alone");
        li.append(rank, name, comparison);
        list.append(li);
      });
      panel.replaceChildren(list);
      document.querySelector(".preview a").href = "examples.html#" + kind;
    };
    buttons.forEach(button => button.addEventListener("click", () => render(button.dataset.case)));
    render("single");
    document.querySelector(".switch").hidden = false;
  } catch {
    document.querySelector(".switch").hidden = true;
    panel.textContent = "Open the example explorer to see the full ranking.";
  }
})();
