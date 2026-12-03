/* gpumonitor page: turns the serve JSON (/v1/snapshot, /v1/history, /v1/events) into a task-manager
   view. Every value goes through the `html` tag, which escapes it unless it is markup the tag built,
   so process and model names (untrusted text) can never become markup. No DOM, no network. */
(function (root) {
  "use strict";

  /** Markup the `html` tag produced; the only value it inserts without escaping. */
  function Raw(html) {
    this.html = html;
  }

  var ENTITIES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  function esc(value) {
    return String(value).replace(/[&<>"']/g, (c) => ENTITIES[c]);
  }

  function part(value) {
    if (value === null || value === undefined || value === false) return "";
    if (value instanceof Raw) return value.html;
    if (Array.isArray(value)) return value.map(part).join("");
    return esc(value);
  }

  /** Tagged template: html`<b>${name}</b>` escapes `name`; nested html`` results pass through. */
  function html(strings) {
    var out = strings[0];
    for (var i = 1; i < strings.length; i++) out += part(arguments[i]) + strings[i];
    return new Raw(out);
  }

  var MIB = 1048576;
  var GIB = 1073741824;
  var known = (v) => v !== null && v !== undefined;

  function size(bytes) {
    if (!known(bytes)) return "n/a";
    return bytes >= GIB ? (bytes / GIB).toFixed(2) + " GiB" : Math.floor(bytes / MIB) + " MiB";
  }

  function num(v, digits, unit) {
    return known(v) ? Number(v).toFixed(digits) + (unit || "") : "n/a";
  }

  var two = (n) => (n < 10 ? "0" : "") + n;

  function clock(t) {
    var d = new Date(t * 1000);
    return two(d.getHours()) + ":" + two(d.getMinutes()) + ":" + two(d.getSeconds());
  }

  function day(t) {
    var d = new Date(t * 1000);
    return d.getFullYear() + "-" + two(d.getMonth() + 1) + "-" + two(d.getDate()) + " " + clock(t);
  }

  /** The verdict's state word and the theme variant that colors it. */
  function state(verdict) {
    var word = String(verdict || "").split(":")[0];
    return { word: word || "unknown", variant: { free: "ok", idle: "violet", busy: "warn" }[word] || "unk" };
  }

  // Theme fills per process kind and per LLM memory segment.
  var KIND_FILL = {
    LLM: "pink", embedding: "teal", speech: "lime", AI: "violet", compute: "amber", video: "red",
    "3D": "blue", browser: "blue", app: "cyan", compositor: "unk", system: "unk",
  };
  var SEGMENT_FILL = { weights: "pink", kv: "amber", compute: "violet", runtime: "teal", unknown: "unk" };
  var kindFill = (kind) => KIND_FILL[kind] || "cyan";

  /** A proportional stacked bar: parts of [bytes, fill, title] against `total`. */
  function stack(parts, total) {
    var spans = parts
      .filter((p) => p[0] > 0 && total > 0)
      .map((p) => html`<span class="f-${p[1]}" style="flex-basis:${((p[0] / total) * 100).toFixed(2)}%" title="${p[2]}"></span>`);
    return html`<div class="stack">${spans}</div>`;
  }

  function legend(items) {
    return html`<div class="legend inline">${items.map(
      (i) => html`<div><span class="dot fill f-${i[0]}"></span>${i[1]} <b>${i[2]}</b>${i[3] ? html` <span class="faint">${i[3]}</span>` : ""}</div>`,
    )}</div>`;
  }

  /** An area graph of one history field over the window, with gaps where it was not read. */
  function graph(title, buckets, field, max, from, span, shown, fill, tall) {
    var W = 600;
    var H = tall ? 120 : 60;
    var peak = null;
    var last = null;
    var runs = [];
    var run = null;
    buckets.forEach((b) => {
      var v = b[field];
      if (!known(v)) {
        run = null;
        return;
      }
      peak = peak === null ? v : Math.max(peak, v);
      last = v;
      var x = Math.max(0, Math.min(W, ((b.t - from) / span) * W));
      var y = H - Math.max(0, Math.min(1, v / max)) * (H - 2);
      if (!run) runs.push((run = []));
      run.push([x, y]);
    });
    var paths = runs.map((r) => {
      var line = r.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("");
      var area = line + "L" + r[r.length - 1][0].toFixed(1) + " " + H + "L" + r[0][0].toFixed(1) + " " + H + "Z";
      return html`<path class="area" d="${area}"/><path class="line" d="${line}"/>`;
    });
    var grid = [0.25, 0.5, 0.75].map((f) => html`<line x1="0" x2="${W}" y1="${(H * f).toFixed(1)}" y2="${(H * f).toFixed(1)}"/>`);
    return html`<figure class="graph g-${fill}${tall ? " tall" : ""}">
<figcaption><span>${title}</span><b>${last === null ? "no data" : shown(last)}</b><em>${peak === null ? "" : "peak " + shown(peak)}</em></figcaption>
<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${title}, last hour"><g class="grid">${grid}</g>${paths}</svg>
<div class="axis"><span>60 min ago</span><span>now</span></div></figure>`;
  }

  function graphs(gpu, hist, now) {
    var g = hist && hist.gpus ? hist.gpus.filter((h) => h.index === gpu.index)[0] : null;
    if (!g) return html`<p class="empty">The hour of history loads with the next refresh.</p>`;
    var span = hist.minutes * 60;
    var from = now - span;
    var memMax = g.mem_total || gpu.mem_total || 1;
    var powMax = gpu.power_limit_w || g.summary.peak_power_w || 1;
    var busy = g.buckets.filter((b) => b.busy).map((b) => {
      var x = Math.max(0, ((b.t - from) / span) * 600);
      return html`<rect x="${x.toFixed(1)}" y="0" width="${((10 / span) * 600).toFixed(2)}" height="4"/>`;
    });
    return html`<div class="graphs">
${graph("GPU utilization", g.buckets, "util_max", 100, from, span, (v) => v + " %", "cyan", true)}
${graph("Dedicated memory", g.buckets, "mem_used_max", memMax, from, span, size, "pink", true)}
${graph("Temperature", g.buckets, "temp_max", 100, from, span, (v) => v + " C", "amber", false)}
${graph("Power", g.buckets, "power_max_w", powMax, from, span, (v) => v.toFixed(0) + " W", "teal", false)}
</div>
<div class="busy-strip"><span>Busy</span><svg viewBox="0 0 600 4" preserveAspectRatio="none" role="img" aria-label="Busy in the last hour">${busy}</svg><b>${busy.length ? busy.length * 10 + " s busy in the hour" : "not busy in the hour"}</b></div>`;
  }

  function throttle(list) {
    if (!known(list)) return html`<span class="badge unk">not read</span>`;
    if (!list.length) return html`<span class="badge ok">none</span>`;
    return html`${list.map((r) => html`<span class="badge warn">${r}</span> `)}`;
  }

  /** The device panel: identity, VRAM stacked by process kind, the live counters. */
  function device(gpu, snapshot) {
    var st = state(gpu.verdict);
    var byKind = {};
    gpu.processes.forEach((p) => {
      if (p.vram_bytes) byKind[p.kind] = (byKind[p.kind] || 0) + p.vram_bytes;
    });
    var kinds = Object.keys(byKind).sort((a, b) => byKind[b] - byKind[a]);
    var accounted = kinds.reduce((s, k) => s + byKind[k], 0);
    var other = Math.max(0, (gpu.mem_used || 0) - accounted);
    var parts = kinds.map((k) => [byKind[k], kindFill(k), k + " " + size(byKind[k])]);
    if (other) parts.push([other, "unk", "not attributed " + size(other)]);
    var items = kinds.map((k) => [kindFill(k), k, size(byKind[k])]);
    if (other) items.push(["unk", "not attributed", size(other)]);
    if (known(gpu.mem_total)) items.push(["free", "free", size(gpu.mem_total - (gpu.mem_used || 0))]);
    var c = gpu.clocks || {};
    var pcie = gpu.pcie || {};
    var ids = ["driver " + (snapshot.driver || "n/a"), "CUDA " + (snapshot.cuda || "n/a"), gpu.driver_model, gpu.pci_bus];
    return html`<h2><i></i>GPU ${gpu.index} ${gpu.name || "unknown"}<span class="r">${ids.filter(Boolean).join(", ")}</span></h2>
<div class="verdict"><span class="pill ${st.variant}"><i class="live"></i>${st.word}</span><span class="mono">${gpu.verdict}</span></div>
<div class="vram-head"><span>VRAM</span><b>${size(gpu.mem_used)} of ${size(gpu.mem_total)}</b></div>
${stack(parts, gpu.mem_total || gpu.mem_used || 0)}
${legend(items)}
<div class="counters">
<div><span>GPU</span><b>${num(gpu.util_gpu, 0, " %")}</b></div>
<div><span>Memory controller</span><b>${num(gpu.util_mem, 0, " %")}</b></div>
<div><span>Temperature</span><b>${num(gpu.temp, 0, " C")}</b></div>
<div><span>Power</span><b>${num(gpu.power_w, 0, "")} of ${num(gpu.power_limit_w, 0, " W")}</b></div>
<div><span>SM clock</span><b>${num(c.sm_mhz, 0, "")} of ${num(c.sm_max_mhz, 0, " MHz")}</b></div>
<div><span>Memory clock</span><b>${num(c.mem_mhz, 0, " MHz")}</b></div>
<div><span>PCIe</span><b>${pcie.gen ? "gen " + pcie.gen + " x" + pcie.width : "n/a"}</b></div>
<div><span>Fan</span><b>${num(gpu.fan_pct, 0, " %")}</b></div>
</div>
<div class="row throttle"><span class="dim">Throttle</span>${throttle(gpu.throttle)}</div>`;
  }

  function modelOf(p) {
    return p.models.filter((m) => m.kind !== "LoRA adapter" && m.kind !== "vision projector")[0] || null;
  }

  function rate(p) {
    var s = p.llm && p.llm.server;
    return s && known(s.gen_tokens_per_s) ? s.gen_tokens_per_s : null;
  }

  var ACTIVITY_ORDER = { active: 2, idle: 1, unknown: 0 };

  /** Sort keys for the process table, one value per process. */
  var SORTS = {
    pid: (p) => p.pid,
    name: (p) => p.name.toLowerCase(),
    user: (p) => (p.user || "").toLowerCase(),
    kind: (p) => p.kind,
    vram: (p) => p.vram_bytes || 0,
    spill: (p) => p.shared_bytes || 0,
    paged: (p) => p.paged_bytes || 0,
    gpu: (p) => p.gpu_pct || 0,
    activity: (p) => ACTIVITY_ORDER[p.activity] || 0,
    rate: (p) => rate(p) || 0,
  };

  function sorted(processes, sort) {
    var key = SORTS[sort.key] || SORTS.vram;
    var sign = sort.desc ? -1 : 1;
    return processes.slice().sort((a, b) => {
      var x = key(a);
      var y = key(b);
      return x < y ? -sign : x > y ? sign : a.pid - b.pid;
    });
  }

  var COLUMNS = [
    ["pid", "PID", "n"], ["name", "Process", ""], ["user", "Owner", ""], ["kind", "Kind", ""],
    [null, "Runtime", ""], ["vram", "GPU memory", "n"], ["spill", "Spill (RAM)", "n"],
    ["paged", "Paged (RAM)", "n"], ["gpu", "GPU", "n"], ["activity", "Activity", ""],
    [null, "Model", ""], ["rate", "Tokens/s", "n"],
  ];

  function activity(a) {
    return html`<span class="badge ${{ active: "warn", idle: "violet" }[a] || "unk"}">${a}</span>`;
  }

  function processTable(gpu, ui) {
    if (!gpu.processes.length) return html`<p class="empty">No processes on this GPU.</p>`;
    var head = COLUMNS.map((c) => {
      if (!c[0]) return html`<th>${c[1]}</th>`;
      var on = ui.sort.key === c[0];
      var aria = on ? (ui.sort.desc ? "descending" : "ascending") : "none";
      return html`<th class="${c[2]}" aria-sort="${aria}"><button class="sort${on ? " on" : ""}" data-sort="${c[0]}">${c[1]}</button></th>`;
    });
    var rows = sorted(gpu.processes, ui.sort).map((p) => {
      var sel = ui.selected && ui.selected.gpu === gpu.index && ui.selected.pid === p.pid;
      var m = modelOf(p);
      return html`<tr class="proc${sel ? " sel" : ""}" data-gpu="${gpu.index}" data-pid="${p.pid}" tabindex="0" aria-selected="${sel ? "true" : "false"}">
<td data-l="PID" class="n m">${p.pid}</td>
<td data-l="Process" class="m name">${p.name}</td>
<td data-l="Owner">${p.user || "n/a"}</td>
<td data-l="Kind"><span class="kind k-${kindFill(p.kind)}">${p.kind}</span></td>
<td data-l="Runtime" class="dim">${p.runtimes.join(" ")}</td>
<td data-l="GPU memory" class="n strong">${size(p.vram_bytes)}</td>
<td data-l="Spill (RAM)" class="n">${size(p.shared_bytes)}</td>
<td data-l="Paged (RAM)" class="n dim">${size(p.paged_bytes)}</td>
<td data-l="GPU" class="n">${num(p.gpu_pct, 0, " %")}</td>
<td data-l="Activity">${activity(p.activity)}</td>
<td data-l="Model" class="m model">${m ? m.name : ""}</td>
<td data-l="Tokens/s" class="n">${known(rate(p)) ? rate(p).toFixed(1) : ""}</td>
</tr>`;
    });
    return html`<div class="tw"><table class="procs stack-sm"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function serverLine(s) {
    var bits = [s.kind + " on port " + s.port];
    if (known(s.n_ctx)) bits.push("ctx " + s.n_ctx);
    if (s.slots_total) bits.push((s.slots_busy || 0) + " of " + s.slots_total + " slots busy");
    if (known(s.requests_running)) bits.push(s.requests_running + " running");
    if (known(s.requests_waiting)) bits.push(s.requests_waiting + " queued");
    if (known(s.gen_tokens_per_s)) bits.push(s.gen_tokens_per_s.toFixed(1) + " tok/s out");
    if (known(s.prompt_tokens_per_s)) bits.push(s.prompt_tokens_per_s.toFixed(1) + " tok/s in");
    if (known(s.kv_cache_usage)) bits.push("KV cache " + (s.kv_cache_usage * 100).toFixed(0) + " % used");
    return bits.join(", ");
  }

  /** The selected process: its memory, the LLM breakdown as a stacked bar, model and server. */
  function inspector(p) {
    if (!p) return html`<p class="empty">Select a process to see what is inside its GPU memory.</p>`;
    var llm = p.llm;
    var segs = llm ? llm.segments : [];
    var segTotal = segs.reduce((s, x) => s + x.bytes, 0);
    var rest = segs.length && p.vram_bytes > segTotal ? p.vram_bytes - segTotal : 0;
    var parts = segs.map((s) => [s.bytes, SEGMENT_FILL[s.kind] || "unk", s.label + " " + size(s.bytes)]);
    var items = segs.map((s) => [SEGMENT_FILL[s.kind] || "unk", s.label, size(s.bytes), s.exact ? "exact" : "estimate"]);
    if (rest) {
      parts.push([rest, "unk", "outside the estimate " + size(rest)]);
      items.push(["unk", "outside the estimate", size(rest), ""]);
    }
    var breakdown = segs.length
      ? html`<div class="vram-head"><span>LLM memory</span><b>${size(segTotal + rest)}</b></div>${stack(parts, segTotal + rest)}${legend(items)}`
      : html`<p class="dim">No LLM memory breakdown: ${p.models.length ? "this model kind is not split." : "no model file is loaded."}</p>`;
    var models = p.models.length
      ? html`<div class="tw"><table class="models"><thead><tr><th>Model</th><th>Kind</th><th>Arch</th><th>Quant</th><th class="n">Params</th><th class="n">Layers</th><th class="n">Train ctx</th><th class="n">Size</th><th>Evidence</th></tr></thead><tbody>${p.models.map(
          (m) => html`<tr><td class="m">${m.name}</td><td>${m.kind || ""}</td><td>${m.arch || ""}</td><td>${m.quant || ""}</td><td class="n">${known(m.params) ? (m.params / 1e9).toFixed(2) + " B" : ""}</td><td class="n">${m.layers || ""}</td><td class="n">${m.ctx_train || ""}</td><td class="n">${size(m.size_bytes)}</td><td class="dim">${m.sources.join(", ")}</td></tr>`,
        )}</tbody></table></div>`
      : "";
    var s = llm && llm.server;
    var server = s
      ? html`<div class="kv"><span>Server</span><b>${serverLine(s)}</b></div>${s.error ? html`<div class="note">${s.error}</div>` : ""}${s.note ? html`<div class="note info">${s.note}</div>` : ""}`
      : "";
    var ctx = llm && known(llm.n_ctx)
      ? html`<div class="kv"><span>Context</span><b>${llm.n_ctx} tokens${known(llm.kv_bytes_per_token) ? ", KV " + size(llm.kv_bytes_per_token * 1024) + " per 1k tokens" : ""}</b></div>`
      : "";
    var notes = llm && llm.notes.length ? html`<ul class="notes">${llm.notes.map((n) => html`<li>${n}</li>`)}</ul>` : "";
    return html`<div class="inspector-head"><b class="m">${p.name}</b> <span class="faint">pid ${p.pid}</span> <span class="kind k-${kindFill(p.kind)}">${p.kind}</span> ${activity(p.activity)}</div>
<div class="figs">
<div><span>GPU memory</span><b>${size(p.vram_bytes)}</b></div>
<div><span>Spill (RAM)</span><b>${size(p.shared_bytes)}</b></div>
<div><span>Paged (RAM)</span><b>${size(p.paged_bytes)}</b></div>
<div><span>GPU</span><b>${num(p.gpu_pct, 0, " %")}</b></div>
<div><span>Owner</span><b>${p.user || "n/a"}</b></div>
<div><span>Runtime</span><b>${p.runtimes.join(" ") || "n/a"}</b></div>
</div>
${breakdown}
<div class="facts">${ctx}${server}</div>${models}${notes}
${p.access_denied ? html`<div class="note">The process or its mapped files could not be read; nothing was guessed.</div>` : ""}`;
  }

  function findProcess(snapshot, sel) {
    if (!snapshot || !snapshot.gpus || !sel) return null;
    var g = snapshot.gpus.filter((x) => x.index === sel.gpu)[0];
    return g ? g.processes.filter((p) => p.pid === sel.pid)[0] || null : null;
  }

  /** The process selected when none is: the largest one with an LLM breakdown, else the largest. */
  function defaultSelection(snapshot) {
    var best = null;
    (snapshot && snapshot.gpus ? snapshot.gpus : []).forEach((g) =>
      g.processes.forEach((p) => {
        var score = (p.llm && p.llm.segments.length ? 1e18 : 0) + (p.vram_bytes || 0);
        if (!best || score > best.score) best = { gpu: g.index, pid: p.pid, score: score };
      }),
    );
    return best ? { gpu: best.gpu, pid: best.pid } : null;
  }

  /** Each GPU: the device panel with its graphs, its process table and the selected process. */
  function gpus(snapshot, hist, ui) {
    if (!snapshot) return html``;
    if (!snapshot.gpus) return html`<p class="empty">No GPU readings.</p>`;
    if (!snapshot.gpus.length) return html`<p class="empty">No NVIDIA GPU found.</p>`;
    var now = hist && hist.taken ? hist.taken : snapshot.taken;
    return html`${snapshot.gpus.map((g) => {
      var sel = ui.selected && ui.selected.gpu === g.index ? findProcess(snapshot, ui.selected) : null;
      return html`<div class="card s12 device">${device(g, snapshot)}${graphs(g, hist, now)}</div>
<div class="card s12"><h2><i></i>Processes on GPU ${g.index}<span class="r">${g.processes.length} using it, select one for its detail</span></h2>${processTable(g, ui)}</div>
${sel ? html`<div class="card s12 inspector"><h2><i></i>Process detail<span class="r">GPU ${g.index}</span></h2>${inspector(sel)}</div>` : ""}`;
    })}`;
  }

  /** The host's own errors and a failed refresh, as banners. */
  function banners(snapshot, failure, lastOk) {
    var out = [];
    if (failure) out.push(html`<div class="banner stale" role="status">${lastOk ? "Stale since " + clock(lastOk) + ": " : ""}${failure}</div>`);
    if (snapshot) snapshot.errors.forEach((e) => out.push(html`<div class="banner error"><div><b>Reading error</b><span>${e}</span></div></div>`));
    return html`${out}`;
  }

  var EVENT_VARIANT = { start: "ok", stop: "unk", "model-change": "violet" };
  var EVENTS_SHOWN = 100;

  /** The model events of the last 24 hours, newest first. */
  function events(view) {
    if (!view) return html``;
    var list = (view.events || []).slice().reverse();
    var rows = list.slice(0, EVENTS_SHOWN).map((e) => {
      var m = e.kind === "model-change" ? (e.previous_model || "n/a") + " to " + (e.model || "n/a") : e.model || "";
      return html`<tr>
<td data-l="When" class="m">${day(e.t)}</td>
<td data-l="GPU" class="n">${e.gpu}</td>
<td data-l="Event"><span class="badge ${EVENT_VARIANT[e.kind] || "unk"}">${e.kind}</span></td>
<td data-l="Process" class="m">${e.name} <span class="faint">${e.pid}</span></td>
<td data-l="Owner">${e.user || "n/a"}</td>
<td data-l="Model" class="m">${m}</td>
<td data-l="GPU memory" class="n">${size(e.vram_bytes)}</td>
</tr>`;
    });
    var note = list.length > EVENTS_SHOWN ? EVENTS_SHOWN + " of " + list.length + " shown" : "recorded since " + day(view.since);
    var body = rows.length
      ? html`<div class="tw"><table class="stack-sm"><thead><tr><th>When</th><th>GPU</th><th>Event</th><th>Process</th><th>Owner</th><th>Model</th><th class="n">GPU memory</th></tr></thead><tbody>${rows}</tbody></table></div>`
      : html`<p class="empty">No model started, stopped or changed in the window.</p>`;
    return html`<div class="card s12"><h2><i></i>Model events, last ${view.hours} h<span class="r">${note}</span></h2>${body}</div>`;
  }

  /** The header pill: the busiest state across the host's GPUs. */
  function summary(snapshot) {
    if (!snapshot || !snapshot.gpus || !snapshot.gpus.length) return { word: "no GPUs", variant: "unk" };
    var states = snapshot.gpus.map((g) => state(g.verdict));
    var words = ["busy", "idle", "free"];
    for (var i = 0; i < words.length; i++) {
      var hit = states.filter((s) => s.word === words[i]);
      if (hit.length) return { word: hit.length + " of " + states.length + " " + words[i], variant: hit[0].variant };
    }
    return { word: "unknown", variant: "unk" };
  }

  var api = {
    html: html, esc: esc, Raw: Raw, size: size, clock: clock, gpus: gpus, inspector: inspector,
    events: events, banners: banners, summary: summary, defaultSelection: defaultSelection,
    findProcess: findProcess, SORTS: SORTS,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GpuPage = api;
})(this);
