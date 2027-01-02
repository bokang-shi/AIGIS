// Optional browser regression. Run with Node and Playwright from this checkout.
// No fitted assets, network requests or real session credentials are needed.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(process.env.PW_LIB || "playwright");
const source = path.resolve(__dirname, "../src/aigis/release");
const drugs = fs.readFileSync(path.resolve(__dirname, "../examples/research/AIGIS_Additional_Targets.tsv"),
  "utf8").trim().split(/\r?\n/).slice(1);
const axes = ["established", "reviewed"];
const profiles = axes.flatMap(coverage => ["Independent Prediction", "Joint Prediction"].flatMap(mode =>
  ["balanced", "selective"].filter(key => !(mode === "Joint Prediction" && coverage === "reviewed" &&
    key === "selective")).map(objective => ({coverage, mode, objective}))));
const capability = {release:"test", max_queries:512, scores:{}, profiles, available:axes,
  additional_targets:true, discovery_coverage:axes, response:true};
const base = "http://127.0.0.1:8123";
const labels = ["Established targets · 2,117 proteins", "Full human proteome · 20,429 proteins"];

async function exercise(browser, changes, check) {
  const p = await browser.newPage();
  const errors = [], sent = [];
  const field = id => p.locator("#" + id);
  p.setDefaultTimeout(5000);
  p.on("pageerror", ex => errors.push(ex.message));
  await p.route("**/*", async route => {
    const req = route.request(), url = new URL(req.url());
    if (url.origin !== base) { errors.push(url.origin); return route.abort(); }
    const file = url.pathname.split("/").pop() || "index.html";
    if (url.pathname === "/api/status") return route.fulfill({json:{...capability,...changes}});
    if (url.pathname === "/api/discovery") {
      sent.push(req.postDataJSON());
      return route.fulfill({status:400,json:{error:"Test request intercepted"}});
    }
    if (["index.html","app.js","app.css","discovery.js","discovery.css"].includes(file))
      return route.fulfill({path:path.join(source,"stage",file)});
    if (file === "examples.json") return route.fulfill({path:path.join(source,file)});
    if (/\.(svg|css)$/.test(file)) return route.fulfill({status:204});
    errors.push(url.pathname);
    return route.abort();
  });
  try {
    await p.goto(base);
    await field("token").fill("t".repeat(48));
    await p.locator("#access button").click();
    await field("workspace").waitFor();
    await check(p, field, sent);
    assert.deepEqual(errors, []);
  } finally { await p.close(); }
}

(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.AIGIS_CHROME || undefined});
  try {
    await exercise(browser, {}, async (p, field, sent) => {
      for (const key of ["coverage","d-coverage"])
        assert.deepEqual(await field(key).locator("option").allTextContents(), labels);
      await field("response").check();
      assert(await field("responseLimit").isVisible());
      await field("objective").selectOption("selective");
      assert.match(await field("objectiveNote").innerText(), /weak historical/);
      await field("coverage").selectOption("reviewed");
      await field("mode").selectOption("Joint Prediction");
      assert.equal(await field("objective").inputValue(), "balanced");
      assert(await field("objective-field").isHidden());
      await field("switch-known").click();
      assert(!await field("d-panel").evaluate(panel => panel.open));
      const seen = await p.evaluate(() => {
        // Exercise every random bucket deterministically.
        const values = [], random = Math.random;
        try {
          for (let i=0; i<50; i++) {
            Math.random = () => i ? ((i-1)%4 + 0.5)/4 : 0;
            document.getElementById("d-example").click();
            values.push(document.getElementById("d-text").value);
          }
        } finally { Math.random = random; }
        return values;
      });
      assert.deepEqual(new Set(seen), new Set(drugs));
      assert(seen.every((v,i) => !i || v !== seen[i-1]));
      assert.equal(sent.length,0);
      await field("d-text").fill(drugs.slice(0,2).join("\n"));
      await p.locator("#d-panel summary").click();
      await field("d-signs").fill("Sertraline\tP48066\tactive");
      await field("d-submit").click();
      assert.match(await field("d-status").innerText(), /Confirm/);
      assert.equal(sent.length,0);
      await field("d-confirm").check();
      await field("d-coverage").selectOption("reviewed");
      assert(await field("d-panel").isHidden());
      assert(await field("d-signs").isDisabled());
      await field("d-submit").click();
      await p.getByText("Test request intercepted").waitFor();
      assert.equal(sent[0].coverage, "reviewed");
      assert(!("panel" in sent[0]));
      await field("d-coverage").selectOption("established");
      assert(!await field("d-confirm").isChecked());
      await field("d-text").fill(drugs[2]);
      assert.equal(await field("d-signs").inputValue(),"");
      await field("switch-usual").click();
      assert.equal(await field("mode").inputValue(),"Joint Prediction");
    });
    for (const key of axes) {
      await exercise(browser, {available:[key], profiles:profiles.filter(v=>v.coverage===key),
        discovery_coverage:[key],response:false}, async (p,field) => {
        for (const id of ["coverage","d-coverage"]) {
          assert.equal(await field(id).inputValue(),key);
          assert.equal(await field(id).locator("option:disabled").count(),1);
        }
        assert(await field("response-field").isHidden());
        await field("switch-known").click();
        assert.equal(await field("d-panel").isVisible(),key==="established");
      });
    }
    await exercise(browser, {prepared_only:true,available:[],additional_targets:false,response:false},
      async (p,field) => {
        for (const id of ["tasks","coverage-field","objective-field","response-field","run"])
          assert(await field(id).isHidden());
        assert(await field("preview").isVisible());
      });
    await exercise(browser, {available:["established"],additional_targets:false,response:false},
      async (p,field) => {
        await field("smiles").fill("CCO");
        await field("coverage").selectOption("reviewed");
        await field("run").click();
        assert.match(await field("progress").innerText(),/private cluster/);
        await field("consent").check();
        await field("coverage").selectOption("established");
        assert(!await field("consent").isChecked());
      });
    console.log("PASS workspace controls, examples, measurement routing, unavailable settings, preview and consent");
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode=1; });
