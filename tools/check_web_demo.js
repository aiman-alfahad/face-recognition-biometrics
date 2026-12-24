#!/usr/bin/env node
/* Check that the JavaScript in docs/index.html gives the same numbers as the
   Python code (reference values written by tools/export_web_model.py), then
   run the page's UI script once against a minimal fake DOM to catch errors.

       node tools/check_web_demo.js
*/
"use strict";
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const html = fs.readFileSync(path.join(root, "docs", "index.html"), "utf8");
function script(id) {
  const m = html.match(new RegExp('<script id="' + id + '">([\\s\\S]*?)</script>'));
  if (!m) throw new Error("script #" + id + " not found");
  return m[1];
}
const env = new Function(script("fb-data") + "\n" + script("fb-core") + "\nreturn {FB: FB, MODEL: FB_MODEL};")();
const { FB, MODEL } = env;
FB.init(MODEL);
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, "web_reference.json"), "utf8"));
let ok = true;
const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
function check(cond, msg) { console.log((cond ? "PASS " : "FAIL ") + msg); ok = ok && cond; }

// 1. PRNG
const r = FB.mulberry32(12345);
const js = [r(), r(), r(), r()];
check(maxDiff(js, [0.97972826776094735, 0.30675226449966431, 0.48420542152598500, 0.81793441250920296]) === 0,
      "mulberry32 stream identical to Python");

// 2. reference probes (clean and perturbed)
const faces = FB.faces();
for (const c of ref.cases) {
  const x = FB.perturb(faces[c.index], c.params);
  for (const m of ["eigen", "fisher"]) {
    const f = FB.embed(x, m), s = FB.subjectScores(f, m);
    const top = s.indexOf(Math.max(...s));
    const bits = Array.from(FB.biohash(f, FB.subjectKey(MODEL.labels[c.index], 0), MODEL.bits)).join("");
    const df = maxDiff(Array.from(f), c[m].features), ds = maxDiff(s, c[m].subject_scores);
    check(df < 1e-9 && ds < 1e-9 && top === c[m].top1 && bits === c[m].bits_true_key,
          `image ${c.index} ${JSON.stringify(c.params)} ${m}: features |diff| ${df.toExponential(1)}, scores |diff| ${ds.toExponential(1)}, top-1 ${top} vs ${c[m].top1}, BioHash bits ${bits === c[m].bits_true_key ? "identical" : "DIFFERENT"}`);
  }
}

// 3. whole-model numbers (200 probes x 40 subjects)
const keys0 = Array.from({ length: MODEL.n_subjects }, (_, s) => FB.subjectKey(s, 0));
for (const m of ["eigen", "fisher"]) {
  const p = MODEL.python[m];
  const d = FB.distributions(m, "plain", keys0), e = FB.eer(d.genuine, d.impostor);
  check(Math.abs(d.rank1 - p.rank1) < 1e-12 && Math.abs(e.eer - p.eer) < 1e-9 && Math.abs(e.threshold - p.eer_threshold) < 1e-9,
        `${m}: rank-1 JS ${d.rank1.toFixed(4)} vs Python ${p.rank1.toFixed(4)}, EER JS ${e.eer.toFixed(6)} vs Python ${p.eer.toFixed(6)}`);
  const b = FB.distributions(m, "bio", keys0), eb = FB.eer(b.genuine, b.impostor);
  check(Math.abs(b.rank1 - p.biohash_rank1) < 1e-12 && Math.abs(eb.eer - p.biohash_eer) < 1e-9,
        `${m} BioHash: rank-1 JS ${b.rank1.toFixed(4)} vs Python ${p.biohash_rank1.toFixed(4)}, EER JS ${eb.eer.toFixed(6)} vs Python ${p.biohash_eer.toFixed(6)}`);
}

// 4. UI smoke test with a tiny fake DOM
function fakeCtx() {
  return new Proxy({}, { get: (t, k) => k === "createImageData" ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) :
    (k in t ? t[k] : () => {}), set: (t, k, v) => { t[k] = v; return true; } });
}
const els = {};
function el(id) {
  if (!els[id]) {
    const e = { id, value: "0", min: "0", max: "1", step: "0.01", hidden: false, innerHTML: "", textContent: "", className: "",
      clientWidth: 400, clientHeight: 220, width: 0, height: 0, children: [],
      setAttribute() {}, appendChild(c) { this.children.push(c); return c; }, getContext: () => fakeCtx() };
    if (id === "method") e.value = "fisher";
    els[id] = e;
  }
  return els[id];
}
const document = { getElementById: el, createElement: () => el("_tmp" + Math.random()), documentElement: {} };
const window = { devicePixelRatio: 2, addEventListener() {} };
const getComputedStyle = () => ({ getPropertyValue: () => "#123456" });
try {
  new Function("document", "window", "getComputedStyle",
    script("fb-data") + "\n" + script("fb-core") + "\n" + script("fb-ui"))(document, window, getComputedStyle);
  const fire = (id, prop, val) => { if (val !== undefined) els[id].value = String(val); els[id][prop].call(els[id]); };
  fire("method", "onchange", "eigen"); fire("noise", "oninput", 0.2); fire("occ", "oninput", 0.3);
  fire("mBio", "onclick"); fire("reissue", "onclick"); fire("thr", "oninput", 0.8); fire("toEer", "onclick");
  fire("rand", "onclick"); fire("reseed", "onclick"); fire("subj", "onchange", 7); fire("claim", "onchange", 3);
  fire("method", "onchange", "fisher"); fire("mPlain", "onclick"); fire("reset", "onclick");
  check(/ACCEPT|REJECT/.test(els.verdict.textContent) && els.resTable.innerHTML.includes("Fisherfaces"),
        "UI script runs through all controls without errors (verdict: " + els.verdict.textContent + ")");
} catch (err) { check(false, "UI script threw: " + err.stack); }

console.log(ok ? "\nALL CHECKS PASSED" : "\nSOME CHECKS FAILED");
process.exit(ok ? 0 : 1);
