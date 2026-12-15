// Smoke test of a rendered desk page: runs its inline script against a stand-in DOM (the page only uses
// getElementById and createElementNS) and fails if the script throws or a main section stays empty.
//   node web/render_check.js OUT.html
const fs = require("fs"), els = {};
const fake = () => new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => 0 : (k in t ? t[k] : (t[k] = fake())),
  set: (t, k, v) => (t[k] = v, true), apply: () => fake() });
global.document = { getElementById: id => (els[id] ??= fake()), createElementNS: () => fake() };
const html = fs.readFileSync(process.argv[2], "utf8");
(0, eval)([...html.matchAll(/<script(?![^>]*src)[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]).join("\n;\n"));
const text = id => String(typeof els[id]?.innerHTML === "string" ? els[id].innerHTML : "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
for (const id of ["overview", "opencards"]) if (!text(id)) { console.error("render check FAILED, empty section:", id); process.exit(1); }
if (/"tournament": ?\{"sessions"/.test(html) && !text("labtbl")) { console.error("render check FAILED, empty section: labtbl"); process.exit(1); }
console.log("render ok:", text("overview").slice(0, 150), "…", (text("opencards").match(/†/g) || []).length, "carried-price marks");
