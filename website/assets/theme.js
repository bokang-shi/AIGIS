"use strict";

// The site stays in its default style without JavaScript or a saved choice.
(() => {
  const control = document.getElementById("theme");
  function show(enabled) {
    document.documentElement.classList.toggle("terminal", enabled);
    control.setAttribute("aria-pressed", String(enabled));
  }
  let enabled = false;
  try { enabled = localStorage.getItem("aigis.terminal") === "true"; }
  catch { /* Local preferences are optional. */ }
  show(enabled);
  control.hidden = false;
  control.addEventListener("click", () => {
    enabled = !enabled;
    show(enabled);
    try { localStorage.setItem("aigis.terminal", String(enabled)); }
    catch { /* Keep the choice for the open page. */ }
  });
})();
