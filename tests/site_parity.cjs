// Harness for tests/test_site.py: runs the web app's core.js on a JSON job read from stdin.
"use strict";
const fs = require("fs");
const path = require("path");
const core = require(path.join(__dirname, "..", "site", "js", "core.js"));
const yaml = require(path.join(__dirname, "..", "site", "vendor", "js-yaml.min.js"));

const job = JSON.parse(fs.readFileSync(0, "utf8"));
let out;
if (job.kind === "compare") {
  const cmp = core.compare(job.current, job.baseline, job.config);
  out = { comparison: cmp, markdown: core.renderComparison(cmp, job.current, job.run_url || null, job.agreement || null) };
} else if (job.kind === "format") {
  out = job.items.map(([fmt, v]) => core.pyFormat(fmt, v));
} else if (job.kind === "suite") {
  const res = core.checkSuite(yaml.load(job.text), job.suite_kind, job.schema);
  out = { valid: res.cases.map(c => c.id), invalid: res.errors.map(e => e.index), errors: res.errors };
} else if (job.kind === "ci") {
  out = job.items.map(([opts, thresholds]) => core.ciFiles(opts, thresholds));
} else if (job.kind === "results") {
  out = core.checkResults(job.data, job.schema);
}
process.stdout.write(JSON.stringify(out));
