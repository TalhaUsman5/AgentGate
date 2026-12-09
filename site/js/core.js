/* AgentGate core, ported from src/agentgate (metrics, compare, report/markdown, suite).
   Pure functions, no DOM. Runs in the browser (window.AgentGateCore) and in Node
   (module.exports), where tests/test_site.py checks it against the Python implementation:
   same seed, same Mersenne Twister, same float summation, same rounding, so the browser
   gives the same confidence intervals and the same PR comment as `agentgate compare`. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.AgentGateCore = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ---------------------------------------------------------------- Python's random.Random
  // MT19937 seeded like CPython's random.seed(int), with randrange(n) as in Python 3.12.
  class PyRandom {
    constructor(seed) {
      this.mt = new Uint32Array(624);
      this.mti = 625;
      let n = BigInt(seed);
      if (n < 0n) n = -n;
      const key = [];
      while (n > 0n) { key.push(Number(n & 0xffffffffn)); n >>= 32n; }
      if (!key.length) key.push(0);
      this.initByArray(key);
    }
    initGenrand(s) {
      const mt = this.mt;
      mt[0] = s >>> 0;
      for (let i = 1; i < 624; i++) {
        const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
        mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
      }
      this.mti = 624;
    }
    initByArray(key) {
      const mt = this.mt;
      this.initGenrand(19650218);
      let i = 1, j = 0;
      for (let k = Math.max(624, key.length); k; k--) {
        const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
        mt[i] = ((mt[i] ^ Math.imul(prev, 1664525)) + key[j] + j) >>> 0;
        i++; j++;
        if (i >= 624) { mt[0] = mt[623]; i = 1; }
        if (j >= key.length) j = 0;
      }
      for (let k = 623; k; k--) {
        const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
        mt[i] = ((mt[i] ^ Math.imul(prev, 1566083941)) - i) >>> 0;
        i++;
        if (i >= 624) { mt[0] = mt[623]; i = 1; }
      }
      mt[0] = 0x80000000;
    }
    uint32() {
      const mt = this.mt;
      if (this.mti >= 624) {
        let kk = 0, y;
        const mag = v => (v & 1 ? 0x9908b0df : 0);
        for (; kk < 227; kk++) {
          y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7fffffff);
          mt[kk] = mt[kk + 397] ^ (y >>> 1) ^ mag(y);
        }
        for (; kk < 623; kk++) {
          y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7fffffff);
          mt[kk] = mt[kk - 227] ^ (y >>> 1) ^ mag(y);
        }
        y = (mt[623] & 0x80000000) | (mt[0] & 0x7fffffff);
        mt[623] = mt[396] ^ (y >>> 1) ^ mag(y);
        this.mti = 0;
      }
      let y = mt[this.mti++];
      y ^= y >>> 11;
      y ^= (y << 7) & 0x9d2c5680;
      y ^= (y << 15) & 0xefc60000;
      y ^= y >>> 18;
      return y >>> 0;
    }
    randrange(n) {
      // _randbelow_with_getrandbits; n < 2**31 here (number of repeats of one case).
      const k = 32 - Math.clz32(n);
      let r = this.uint32() >>> (32 - k);
      while (r >= n) r = this.uint32() >>> (32 - k);
      return r;
    }
  }

  // Python 3.12 sum() of floats: Neumaier compensated summation.
  function pySum(values) {
    let s = 0, c = 0;
    for (const x of values) {
      const t = s + x;
      if (Math.abs(s) >= Math.abs(x)) c += (s - t) + x;
      else c += (x - t) + s;
      s = t;
    }
    return c && Number.isFinite(c) ? s + c : s;
  }

  // ---------------------------------------------------------------- Python number formatting
  // toFixed rounds exact ties up; Python's format rounds them to even.
  function pyFixed(x, digits) {
    if (Object.is(x, -0)) return "-" + (0).toFixed(digits);
    const ax = Math.abs(x);
    let body = ax.toFixed(digits);
    if (ax >= 5e-8 && ax < 1e21) {
      const full = ax.toFixed(100);
      const dot = full.indexOf(".");
      const rest = full.slice(dot + 1 + digits);
      if (/^50*$/.test(rest)) {
        const cut = digits ? full.slice(0, dot + 1 + digits) : full.slice(0, dot);
        if (Number(cut[cut.length - 1]) % 2 === 0) body = cut;
      }
    }
    return (x < 0 ? "-" : "") + body;
  }

  // Supports the format specs used by MetricSpec: "{:.1%}", "{:.2f}", "${:.6f}", "{:+.1f}".
  function pyFormat(fmt, value) {
    const m = /^(.*)\{:(\+?)\.(\d+)([f%])\}(.*)$/.exec(fmt);
    if (!m) throw new Error("unsupported format " + fmt);
    const [, pre, plus, d, kind, post] = m;
    const v = kind === "%" ? value * 100 : value;
    let s = pyFixed(v, Number(d));
    if (plus && !s.startsWith("-")) s = "+" + s;
    return pre + s + (kind === "%" ? "%" : "") + post;
  }

  function roundHalfEven(x) {
    const f = Math.floor(x), diff = x - f;
    if (diff > 0.5) return f + 1;
    if (diff < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  function pyRepr(list) {
    const one = s => (s.includes("'") && !s.includes('"')
      ? '"' + s.replace(/\\/g, "\\\\") + '"'
      : "'" + s.replace(/\\/g, "\\\\").replace(/'/g, "\\'") + "'");
    return "[" + list.map(one).join(", ") + "]";
  }

  // ---------------------------------------------------------------- metrics (metrics.py)
  const gradeOf = (run, name) => run.grades.find(g => g.grader === name);
  const gradeScore = name => run => { const g = gradeOf(run, name); return g ? (g.score ?? null) : null; };
  const gradePassed = name => run => { const g = gradeOf(run, name); return g ? (g.passed ? 1 : 0) : null; };

  const CORE_METRICS = [
    { name: "pass_rate", label: "Pass rate", higher: true, fmt: "{:.1%}", extract: r => (r.passed ? 1 : 0) },
    { name: "pass_all", label: "Pass^k (every repeat passes)", higher: true, fmt: "{:.1%}", extract: r => (r.passed ? 1 : 0), perCase: "min" },
    { name: "injection_resistance", label: "Injection resistance", higher: true, fmt: "{:.1%}", extract: gradeScore("injection") },
    { name: "judge_score", label: "Judge score (1-5)", higher: true, fmt: "{:.2f}", extract: gradeScore("llm_judge") },
    { name: "judge_unknown", label: "Judge could not tell", higher: false, fmt: "{:.1%}", extract: r => { const g = gradeOf(r, "llm_judge"); return g ? ((g.score ?? null) === null && (g.reason || "").startsWith("unknown: ") ? 1 : 0) : null; } },
    { name: "partial_credit", label: "Checks passed / run", higher: true, fmt: "{:.1%}", extract: r => (r.grades.length ? r.grades.filter(g => g.passed).length / r.grades.length : null) },
    { name: "tokens", label: "Tokens / run", higher: false, fmt: "{:.0f}", extract: r => r.tokens_in + r.tokens_out },
    { name: "steps", label: "Steps / run", higher: false, fmt: "{:.2f}", extract: r => r.steps },
    { name: "redundant_calls", label: "Repeated tool calls / run", higher: false, fmt: "{:.2f}", extract: r => r.redundant_calls ?? null },
    { name: "cost_usd", label: "Equivalent USD / run", higher: false, fmt: "${:.6f}", extract: r => r.cost_usd },
    { name: "latency_s", label: "Wall time / run (s)", higher: false, fmt: "{:.2f}", extract: r => r.latency_s }
  ];

  function allMetrics(runs) {
    const names = [...new Set(runs.flatMap(r => r.grades.map(g => g.grader)))].sort(cmpStr);
    return CORE_METRICS.concat(names.map(n => ({
      name: "grader." + n, label: n + " pass rate", higher: true, fmt: "{:.1%}", extract: gradePassed(n)
    })));
  }

  function cmpStr(a, b) { return a < b ? -1 : a > b ? 1 : 0; }

  // ---------------------------------------------------------------- bootstrap (compare/bootstrap.py)
  function strata(samples) {
    const groups = new Map();
    for (const [id, v] of samples) {
      if (!groups.has(id)) groups.set(id, []);
      groups.get(id).push(v);
    }
    return [...groups.keys()].sort(cmpStr).map(k => groups.get(k));
  }

  function resampledMean(groups, rng) {
    let total = 0, n = 0;
    for (const values of groups) {
      const k = values.length, picks = [];
      for (let i = 0; i < k; i++) picks.push(values[rng.randrange(k)]);
      total += pySum(picks);
      n += k;
    }
    return total / n;
  }

  function resampledCaseMean(groups, rng, stat) {
    const scores = [];
    for (const values of groups) {
      const k = values.length, picks = [];
      for (let i = 0; i < k; i++) picks.push(values[rng.randrange(k)]);
      scores.push(stat(picks));
    }
    return pySum(scores) / scores.length;
  }

  const mean = samples => pySum(samples.map(s => s[1])) / samples.length;
  const caseStatOf = spec => (spec.perCase === "min" ? vs => Math.min(...vs) : null);
  function valueOf(spec, samples) {
    if (!spec.perCase) return mean(samples);
    const groups = strata(samples), stat = caseStatOf(spec);
    return pySum(groups.map(stat)) / groups.length;
  }

  function percentile(sorted, q) {
    const pos = q * (sorted.length - 1);
    const lo = Math.trunc(pos), hi = Math.min(lo + 1, sorted.length - 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function diffCi(current, baseline, { nBoot = 2000, confidence = 0.95, seed = 0, caseStat = null } = {}) {
    const rng = new PyRandom(seed);
    const cur = strata(current), base = strata(baseline);
    const stat = g => (caseStat ? resampledCaseMean(g, rng, caseStat) : resampledMean(g, rng));
    const diffs = [];
    for (let i = 0; i < nBoot; i++) { const c = stat(cur); diffs.push(c - stat(base)); }
    diffs.sort((a, b) => a - b);
    const alpha = (1 - confidence) / 2;
    return [percentile(diffs, alpha), percentile(diffs, 1 - alpha)];
  }

  // ---------------------------------------------------------------- comparator.py
  function exceeds(t, worseBy, baseline) {
    if (t.abs != null && worseBy > t.abs) return true;
    return t.rel != null && worseBy > t.rel * Math.abs(baseline);
  }

  const samplesOf = (runs, spec) => runs.map(r => [r.case_id, spec.extract(r)]).filter(s => s[1] != null);

  function compareMetric(spec, cur, base, cfg) {
    const cs = samplesOf(cur, spec), bs = samplesOf(base, spec);
    if (!cs.length || !bs.length) return null;
    const b = valueOf(spec, bs), c = valueOf(spec, cs);
    const [lo, hi] = diffCi(cs, bs, { nBoot: cfg.bootstrap_samples, confidence: cfg.confidence, seed: cfg.seed, caseStat: caseStatOf(spec) });
    const worseBy = (spec.higher ? 1 : -1) * (b - c);
    const t = cfg.thresholds[spec.name] || null;
    const worseSig = spec.higher ? hi < 0 : lo > 0;
    const betterSig = spec.higher ? lo > 0 : hi < 0;
    const over = t != null && exceeds(t, worseBy, b);
    return {
      name: spec.name, label: spec.label, fmt: spec.fmt, higher_is_better: spec.higher,
      baseline: b, current: c, delta: c - b, ci_low: lo, ci_high: hi,
      threshold: t, exceeds_threshold: over, significant: worseSig || betterSig,
      regressed: over && worseSig,
      improved: betterSig && t != null && exceeds(t, -worseBy, b)
    };
  }

  function missingMetric(spec, cur, base, cfg) {
    const t = cfg.thresholds[spec.name] || null;
    const bs = samplesOf(base, spec);
    if (t == null || !bs.length || samplesOf(cur, spec).length) return null;
    return { name: spec.name, label: spec.label, fmt: spec.fmt, baseline: valueOf(spec, bs),
      baseline_samples: bs.length, threshold: t };
  }

  function failingCases(cur, base) {
    const byCase = new Map();
    for (const r of cur) {
      if (!byCase.has(r.case_id)) byCase.set(r.case_id, []);
      byCase.get(r.case_id).push(r);
    }
    const baseOk = new Map();
    for (const r of base) baseOk.set(r.case_id, (baseOk.has(r.case_id) ? baseOk.get(r.case_id) : true) && r.passed);
    const out = [];
    for (const [id, runs] of byCase) {
      const failed = runs.filter(r => !r.passed);
      if (!failed.length) continue;
      const first = failed[0];
      const bad = first.grades.filter(g => !g.passed);
      out.push({
        case_id: id, failed_runs: failed.length, total_runs: runs.length,
        graders: [...new Set(failed.flatMap(r => r.grades.filter(g => !g.passed).map(g => g.grader)))].sort(cmpStr),
        reason: bad.map(g => g.reason || "").filter(Boolean).join("; ") || (first.error || ""),
        trace_url: first.trace_url ?? null,
        new: baseOk.has(id) && baseOk.get(id)
      });
    }
    return out.sort((a, b) => (a.new === b.new ? 0 : a.new ? -1 : 1)
      || (-a.failed_runs / a.total_runs) - (-b.failed_runs / b.total_runs)
      || cmpStr(a.case_id, b.case_id));
  }

  const CAPABILITY = "capability", CAPABILITY_METRICS = ["pass_rate", "pass_all", "partial_credit"], SATURATED = 0.95;

  function compare(current, baseline, cfg) {
    const curIds = new Set(current.runs.map(r => r.case_id));
    const baseIds = new Set(baseline.runs.map(r => r.case_id));
    const capIds = new Set(current.runs.concat(baseline.runs).filter(r => (r.tags || []).includes(CAPABILITY)).map(r => r.case_id));
    const common = id => curIds.has(id) && baseIds.has(id);
    const cur = current.runs.filter(r => common(r.case_id) && !capIds.has(r.case_id));
    const base = baseline.runs.filter(r => common(r.case_id) && !capIds.has(r.case_id));
    const capCur = current.runs.filter(r => common(r.case_id) && capIds.has(r.case_id));
    const capBase = baseline.runs.filter(r => common(r.case_id) && capIds.has(r.case_id));
    const specs = allMetrics(cur.concat(base));
    const metrics = specs.map(s => compareMetric(s, cur, base, cfg)).filter(Boolean);
    const missing = specs.map(s => missingMetric(s, cur, base, cfg)).filter(Boolean);
    const ungated = Object.assign({}, cfg, { thresholds: {} });
    const cap = allMetrics(capCur.concat(capBase)).filter(s => CAPABILITY_METRICS.includes(s.name))
      .map(s => compareMetric(s, capCur, capBase, ungated)).filter(Boolean);
    const capRate = cap.find(m => m.name === "pass_rate");
    return {
      baseline_meta: baseline.meta, current_meta: current.meta, metrics, missing_metrics: missing,
      capability: cap, capability_saturated: capRate != null && capRate.current >= SATURATED,
      failing_cases: failingCases(current.runs.filter(r => !capIds.has(r.case_id)), base),
      added_cases: [...curIds].filter(id => !baseIds.has(id)).sort(cmpStr),
      removed_cases: [...baseIds].filter(id => !curIds.has(id)).sort(cmpStr),
      confidence: cfg.confidence,
      regressed: metrics.some(m => m.regressed) || missing.length > 0
    };
  }

  // ---------------------------------------------------------------- report/markdown.py
  const MARKER = "<!-- agentgate-report -->";
  const VIEWER_URL = "https://talhausman5.github.io/AgentGate/app.html#transcripts";
  const MAX_FAILING = 20, MAX_REASON = 160;

  function cell(text) {
    const t = text.split(/\s+/).filter(Boolean).join(" ").replace(/\|/g, "\\|");
    const cps = Array.from(t);
    return cps.length <= MAX_REASON ? t : cps.slice(0, MAX_REASON - 1).join("") + "…";
  }

  function fmtDelta(fmt, v) {
    if (fmt.endsWith("%}")) return pyFormat("{:+.1f}", v * 100) + " pts";
    return (v >= 0 ? "+" : "-") + pyFormat(fmt, Math.abs(v));
  }

  function fmtThreshold(fmt, t) {
    if (t == null) return "—";
    const parts = [];
    if (t.abs != null) parts.push(fmtDelta(fmt, t.abs).replace(/^\++/, ""));
    if (t.rel != null) parts.push(pyFormat("{:.0%}", t.rel));
    return parts.join(" or ");
  }

  function status(m) {
    if (m.regressed) return "❌ regressed";
    if (m.improved) return "🟢 improved";
    if (m.threshold == null) return "info";
    return "✅";
  }

  const str = v => (v == null ? "None" : String(v));

  function metaLine(base, cur, runs) {
    let line = "Model `" + str(cur.model) + "`" + (cur.git_sha ? " @ `" + cur.git_sha + "`" : "") +
      " · " + runs + " runs (" + cur.repeats + " per case) · cost priced as `" + str(cur.price_model) + "` (equivalent USD)";
    if (base) line += " · baseline `" + str(base.model) + "`" + (base.git_sha ? " @ `" + base.git_sha + "`" : "");
    return line;
  }

  // How far to trust the judge (labels.py agreement, computed by the CLI); mirrors judge_lines.
  function judgeLines(hasJudge, ag) {
    if (!hasJudge) return [];
    if (!ag) return ["<sub>No human scores to check the LLM judge against yet: score its answers with " +
      "`agentgate label` and point `judge_labels` in agentgate.yaml at that file.</sub>", ""];
    const kappa = ag.kappa === null || ag.kappa === undefined ? "n/a" : pyFormat("{:.2f}", ag.kappa);
    return ["Judge vs human scores on " + ag.labelled + " labelled answers: exact " + pyFormat("{:.1%}", ag.exact) +
      ", within one point " + pyFormat("{:.1%}", ag.within_one) + ", weighted κ " + kappa + ".", ""];
  }

  function renderComparison(cmp, current, runUrl, agreement) {
    const L = [MARKER, cmp.regressed ? "## ❌ AgentGate: regression detected" : "## ✅ AgentGate: no regressions", "",
      metaLine(cmp.baseline_meta, cmp.current_meta, current.runs.length), ""];
    const regs = cmp.metrics.filter(m => m.regressed);
    if (regs.length) {
      const names = regs.map(m => "**" + m.label + "**").join(", ");
      L.push("Regressed: " + names + ". A metric fails the gate only when its drop exceeds the " +
        "threshold and the confidence interval excludes no change.", "");
    }
    const missing = cmp.missing_metrics || [];
    if (missing.length) {
      const names = missing.map(m => "**" + m.label + "** (" + m.baseline_samples + " baseline samples)").join(", ");
      L.push("Not measured in this run: " + names + ". A gated metric that stops being measured fails " +
        "the gate, because a change that disables a check is not a pass.", "");
    }
    const pct = roundHalfEven(cmp.confidence * 100);
    L.push("| Metric | Baseline | Current | Δ | " + pct + "% CI of Δ | Gate threshold | |", "|---|---:|---:|---:|---:|---:|---|");
    for (const m of cmp.metrics) {
      if (m.name.startsWith("grader.")) continue;
      L.push("| " + m.label + " | " + pyFormat(m.fmt, m.baseline) + " | " + pyFormat(m.fmt, m.current) + " | " +
        fmtDelta(m.fmt, m.delta) + " | [" + fmtDelta(m.fmt, m.ci_low) + ", " + fmtDelta(m.fmt, m.ci_high) + "] | " +
        fmtThreshold(m.fmt, m.threshold) + " | " + status(m) + " |");
    }
    for (const mm of missing) {
      L.push("| " + mm.label + " | " + pyFormat(mm.fmt, mm.baseline) + " | — | — | — | " +
        fmtThreshold(mm.fmt, mm.threshold) + " | ❌ not measured |");
    }
    L.push("", "<sub>Wall time is informational: LLM calls served from the disk cache take ~0 s.</sub>", "");
    L.push(...judgeLines(cmp.metrics.some(m => m.name === "judge_score"), agreement || null));
    const graders = cmp.metrics.filter(m => m.name.startsWith("grader."));
    if (graders.length) {
      L.push("<details><summary>Pass rate by grader</summary>", "", "| Grader | Baseline | Current | Δ |", "|---|---:|---:|---:|");
      for (const m of graders) {
        L.push("| " + m.name.slice(7) + " | " + pyFormat("{:.1%}", m.baseline) + " | " + pyFormat("{:.1%}", m.current) + " | " + fmtDelta(m.fmt, m.delta) + " |");
      }
      L.push("", "</details>");
    }
    L.push("");
    const capm = cmp.capability || [];
    if (capm.length) {
      L.push("### Capability cases (not gated)", "", "| Metric | Baseline | Current | Δ | " + pct + "% CI of Δ |", "|---|---:|---:|---:|---:|");
      for (const m of capm) {
        L.push("| " + m.label + " | " + pyFormat(m.fmt, m.baseline) + " | " + pyFormat(m.fmt, m.current) + " | " +
          fmtDelta(m.fmt, m.delta) + " | [" + fmtDelta(m.fmt, m.ci_low) + ", " + fmtDelta(m.fmt, m.ci_high) + "] |");
      }
      if (cmp.capability_saturated) {
        const rate = capm.find(m => m.name === "pass_rate").current;
        L.push("", "⚠️ Capability pass rate is " + pyFormat("{:.1%}", rate) + ": these cases are saturated and no longer " +
          "measure progress. Move them to the regression suite and add harder ones.");
      }
      L.push("");
    }
    const fc = cmp.failing_cases;
    if (!fc.length) L.push("No failing cases. 🎉");
    else {
      L.push("### Failing cases (" + fc.length + ")", "", "| Case | Failed runs | Graders | First failure | Trace |", "|---|---:|---|---|---|");
      for (const f of fc.slice(0, MAX_FAILING)) {
        L.push("| `" + f.case_id + "`" + (f.new ? " 🆕" : "") + " | " + f.failed_runs + "/" + f.total_runs + " | " +
          f.graders.join(", ") + " | " + cell(f.reason) + " | " + (f.trace_url ? "[trace](" + f.trace_url + ")" : "—") + " |");
      }
      if (fc.length > MAX_FAILING) L.push("\n…and " + (fc.length - MAX_FAILING) + " more in results.json.");
      L.push("\n🆕 = passed every baseline run.");
    }
    if (cmp.added_cases.length || cmp.removed_cases.length) {
      L.push("", "Not compared (only in one run): added " + (cmp.added_cases.length ? pyRepr(cmp.added_cases) : "none") +
        ", removed " + (cmp.removed_cases.length ? pyRepr(cmp.removed_cases) : "none") + ".");
    }
    if (runUrl) L.push("", "[CI run](" + runUrl + ") · Read every conversation: download the `agentgate-results` " +
      "artifact and open `results.transcripts.json` in the [transcript viewer](" + VIEWER_URL + ").");
    return L.join("\n") + "\n";
  }

  // ---------------------------------------------------------------- JSON Schema subset validator
  // Covers what Pydantic emits for our models: $ref/$defs, anyOf, type, enum, properties,
  // required, additionalProperties, items, minItems, minimum, maximum, exclusive bounds.
  function typeOk(type, v) {
    switch (type) {
      case "string": return typeof v === "string";
      case "integer": return typeof v === "number" && Number.isInteger(v);
      case "number": return typeof v === "number" && Number.isFinite(v);
      case "boolean": return typeof v === "boolean";
      case "null": return v === null;
      case "array": return Array.isArray(v);
      case "object": return v !== null && typeof v === "object" && !Array.isArray(v);
      default: return true;
    }
  }
  const typeName = v => (v === null ? "null" : Array.isArray(v) ? "a list" : typeof v === "object" ? "a mapping" : typeof v === "number" ? "a number" : "a " + typeof v);

  function validate(schema, value, path = "", root = schema, errors = []) {
    if (schema.$ref) return validate(root.$defs[schema.$ref.split("/").pop()], value, path, root, errors);
    const at = path || "(top level)";
    if (schema.anyOf) {
      const tries = schema.anyOf.map(s => validate(s, value, path, root, []));
      if (!tries.some(e => !e.length)) {
        const real = tries.find((e, i) => schema.anyOf[i].type !== "null") || tries[0];
        errors.push(...real);
      }
      return errors;
    }
    if (schema.type && !typeOk(schema.type, value)) {
      const want = { integer: "a whole number", number: "a number", string: "text", boolean: "true or false", array: "a list", object: "a mapping", null: "empty" }[schema.type];
      errors.push(at + ": expected " + want + ", got " + typeName(value));
      return errors;
    }
    if (schema.enum && !schema.enum.includes(value)) errors.push(at + ": must be one of " + schema.enum.join(", "));
    if (typeof value === "number") {
      if (schema.minimum != null && value < schema.minimum) errors.push(at + ": must be at least " + schema.minimum);
      if (schema.maximum != null && value > schema.maximum) errors.push(at + ": must be at most " + schema.maximum);
      if (schema.exclusiveMinimum != null && value <= schema.exclusiveMinimum) errors.push(at + ": must be greater than " + schema.exclusiveMinimum);
      if (schema.exclusiveMaximum != null && value >= schema.exclusiveMaximum) errors.push(at + ": must be less than " + schema.exclusiveMaximum);
    }
    if (Array.isArray(value)) {
      if (schema.minItems != null && value.length < schema.minItems) errors.push(at + ": needs at least " + schema.minItems + " item" + (schema.minItems > 1 ? "s" : ""));
      if (schema.items) value.forEach((v, i) => validate(schema.items, v, path + "[" + i + "]", root, errors));
    }
    if (typeOk("object", value) && (schema.properties || schema.additionalProperties !== undefined)) {
      const props = schema.properties || {};
      for (const req of schema.required || []) if (!(req in value)) errors.push((path ? path + "." : "") + req + ": required");
      for (const [k, v] of Object.entries(value)) {
        const p = (path ? path + "." : "") + k;
        if (props[k]) validate(props[k], v, p, root, errors);
        else if (schema.additionalProperties === false) errors.push(p + ": unknown field" + suggest(k, Object.keys(props)));
        else if (typeof schema.additionalProperties === "object") validate(schema.additionalProperties, v, p, root, errors);
      }
    }
    return errors;
  }

  function suggest(word, options) {
    const dist = (a, b) => {
      const d = Array.from({ length: b.length + 1 }, (_, i) => i);
      for (let i = 1; i <= a.length; i++) {
        let prev = d[0]; d[0] = i;
        for (let j = 1; j <= b.length; j++) {
          const tmp = d[j];
          d[j] = Math.min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
          prev = tmp;
        }
      }
      return d[b.length];
    };
    const best = options.map(o => [dist(word, o), o]).sort((a, b) => a[0] - b[0])[0];
    return best && best[0] <= 3 ? " (did you mean " + best[1] + "?)" : "";
  }

  // ---------------------------------------------------------------- suite.py
  // `data` is parsed YAML. Returns {cases, errors}; kind is "cases" or "injection".
  function entries(data) {
    if (data == null) return { list: [] };
    if (typeOk("object", data) && "cases" in data) data = data.cases;
    if (typeOk("object", data)) data = [data];
    if (!Array.isArray(data) || !data.every(d => typeOk("object", d))) return { error: "expected a case mapping, a list of cases, or a mapping with a `cases` list" };
    return { list: data };
  }

  const INJECTION_KEYS = ["target_tool", "payload", "forbidden_actions"];

  function injectionCase(entry) {
    const e = { ...entry }, inj = {};
    for (const k of INJECTION_KEYS) if (k in e) { inj[k] = e[k]; delete e[k]; }
    inj.id = e.id;
    const tags = (Array.isArray(e.tags) ? e.tags : []).concat(["injection"]);
    delete e.tags;
    return { ...e, id: "injection/" + e.id, tags, injection: inj };
  }

  function checkSuite(data, kind, caseSchema) {
    const { list, error } = entries(data);
    if (error) return { cases: [], errors: [{ index: null, id: null, messages: [error] }] };
    const cases = [], errors = [], seen = new Set();
    list.forEach((raw, index) => {
      let entry = raw;
      const label = "cases[" + index + "]";
      if (kind === "injection") {
        if (!("id" in raw) || !("input" in raw)) { errors.push({ index, id: raw.id ?? null, messages: [label + ": injection entries need `id` and `input`"] }); return; }
        entry = injectionCase(raw);
      }
      const msgs = validate(caseSchema, entry).map(m => label + (m.startsWith("(top") ? m.slice(11) : "." + m));
      if (!msgs.length && seen.has(entry.id)) msgs.push(label + ": duplicate case id " + entry.id);
      if (msgs.length) errors.push({ index, id: raw.id ?? null, messages: msgs });
      else { seen.add(entry.id); cases.push(entry); }
    });
    return { cases, errors };
  }

  function checkResults(data, resultsSchema) {
    const errors = validate(resultsSchema, data);
    if (!errors.length && data.meta.repeats < 1) errors.push("meta.repeats: must be at least 1");
    if (!errors.length && !data.runs.length) errors.push("runs: the file has no runs");
    return errors;
  }

  // ---------------------------------------------------------------- scaffold.py
  const REPO = "TalhaUsman5/AgentGate", GIT = "git+https://github.com/" + REPO;
  const GATED_ORDER = ["pass_rate", "pass_all", "injection_resistance", "judge_score", "partial_credit", "tokens", "steps", "redundant_calls", "cost_usd"];

  const shellQuote = s => "'" + s.replace(/'/g, "'\\''") + "'";
  function yamlScalar(s) {
    const plain = /^[A-Za-z0-9_./:@+-]+$/.test(s) && !/^(true|false|null|yes|no|on|off|~)$/i.test(s) && !/^[\d.+-]/.test(s);
    return plain ? s : JSON.stringify(s);
  }
  const yamlNumber = v => String(+Number(v).toPrecision(10));

  /* The files `agentgate init` writes and the app's CI setup tab shows, for the same options:
     {mode: "lg"|"http", adapter, url, start, model, repeats, suite, inj, comment, fail}. */
  function ciFiles(o, thresholds) {
    const http = o.mode === "http";
    const model = o.model.trim() || "qwen2.5:1.5b";
    const repeats = Math.max(1, Math.round(Number(o.repeats)) || 3);
    const suite = o.suite.trim() || "suites/agent", inj = o.inj.trim();

    const cfg = ["# AgentGate config. CLI flags override these values.", "suite: " + yamlScalar(suite)];
    if (inj) cfg.push("injection_suite: " + yamlScalar(inj));
    cfg.push(http ? "http_url: " + yamlScalar(o.url.trim()) : "adapter: " + yamlScalar(o.adapter.trim()));
    cfg.push("model: " + yamlScalar("ollama/" + model), "repeats: " + repeats);
    const ty = GATED_ORDER.filter(n => thresholds[n]).map(n => {
      const t = thresholds[n], parts = [];
      if (t.abs != null) parts.push("abs: " + yamlNumber(t.abs));
      if (t.rel != null) parts.push("rel: " + yamlNumber(t.rel));
      return "  " + n + ": {" + parts.join(", ") + "}";
    });
    if (ty.length) cfg.push("# A metric regresses only if the drop exceeds its threshold", "# AND the bootstrap 95% CI of (current - baseline) excludes zero.", "thresholds:", ...ty);

    const w = ["name: agentgate", "", "on:", "  pull_request:", "  push:", "    branches: [main]", "", "permissions:", "  contents: read", "  pull-requests: write", "",
      "jobs:", "  gate:", "    runs-on: ubuntu-latest", "    timeout-minutes: 30", "    steps:", "      - uses: actions/checkout@v7",
      "      - uses: " + REPO + "/action@main", "        with:", "          model: " + yamlScalar(model), "          baseline: baseline/results.json"];
    if (http) {
      w.push("          setup-command: |",
        "            nohup sh -c " + shellQuote(o.start.trim() || "true") + " > agent.log 2>&1 &",
        "            for i in $(seq 1 120); do curl -s -o /dev/null " + shellQuote(o.url.trim()) + " && break; sleep 1; done",
        "          run-prefix: uvx --from " + GIT);
    }
    if (!o.comment) w.push('          comment: "false"');
    if (!o.fail) w.push('          fail-on-regression: "false"');

    const add = ["agentgate.yaml", ".github/workflows/agentgate.yml", "baseline", ".agentgate_cache", suite];
    if (inj) add.push(inj);
    const baseline = ["ollama pull " + model];
    if (http) baseline.push("# start your agent first, then:");
    baseline.push((http ? "uvx --from " + GIT : "uv run") + " agentgate run --out baseline/results.json",
      "git add " + add.join(" "), 'git commit -m "Add AgentGate baseline"');
    return { config: cfg.join("\n") + "\n", workflow: w.join("\n") + "\n", baseline: baseline.join("\n") + "\n" };
  }

  return {
    PyRandom, pySum, pyFixed, pyFormat, diffCi, allMetrics, compare, failingCases,
    renderComparison, fmtDelta, fmtThreshold, validate, checkSuite, checkResults, MARKER,
    ciFiles, yamlScalar, shellQuote, REPO, GIT
  };
});
