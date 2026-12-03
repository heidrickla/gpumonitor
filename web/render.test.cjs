// node --test web/render.test.cjs: the page's markup from fixture serve JSON.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const page = require("./render.js");

const HOSTILE = '<img src=x onerror="alert(1)">&\'';
const ESCAPED = "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&amp;&#39;";
const GIB = 1073741824;
const UI = { sort: { key: "vram", desc: true }, selected: { gpu: 0, pid: 7 } };

function snapshot(name, model) {
  return {
    host: "host.example",
    taken: 1767225600,
    driver: "580.00",
    cuda: "13.0",
    errors: [name],
    gpus: [
      {
        index: 0,
        name: "NVIDIA RTX",
        pci_bus: null,
        mem_total: 16 * GIB,
        mem_used: 9 * GIB,
        util_gpu: 40,
        temp: 60,
        power_w: 120,
        power_limit_w: 285,
        clocks: {},
        pcie: {},
        throttle: [name],
        verdict: "busy: " + name,
        processes: [
          {
            pid: 7,
            name: name,
            kind: "LLM",
            user: name,
            runtimes: ["llama.cpp", name],
            vram_bytes: 8 * GIB,
            shared_bytes: null,
            paged_bytes: null,
            gpu_pct: 50,
            activity: "active",
            access_denied: false,
            models: [{ name: model, kind: "LLM", arch: name, quant: "Q8_0", sources: [name] }],
            llm: {
              n_ctx: 32768,
              kv_bytes_per_token: 131072,
              notes: [name],
              segments: [
                { label: "weights", bytes: 5 * GIB, kind: "weights", exact: false },
                { label: "KV cache", bytes: 2 * GIB, kind: "kv", exact: false },
                { label: name, bytes: GIB / 2, kind: "compute", exact: true },
              ],
              server: { kind: "llama-server", port: 8080, gen_tokens_per_s: 41.5, error: name, note: name },
            },
          },
          { pid: 9, name: "Xorg", kind: "compositor", user: "root", runtimes: [], vram_bytes: GIB / 4, models: [], llm: null, activity: "idle" },
        ],
      },
    ],
  };
}

function history() {
  return {
    taken: 1767225600,
    minutes: 60,
    gpus: [
      {
        index: 0,
        mem_total: 16 * GIB,
        summary: { peak_power_w: 200 },
        buckets: [
          { t: 1767222000, util_max: 10, mem_used_max: 4 * GIB, temp_max: 50, power_max_w: 80, busy: false },
          { t: 1767225590, util_max: 90, mem_used_max: 9 * GIB, temp_max: 70, power_max_w: 200, busy: true },
        ],
      },
    ],
  };
}

const events = (name) => ({
  hours: 24,
  since: 1767222000,
  events: [{ t: 1767225000, gpu: 0, pid: 7, name: name, user: name, model: name, previous_model: name, vram_bytes: 1, kind: "model-change" }],
});

test("a process name with markup is escaped everywhere it is shown", () => {
  const snap = snapshot(HOSTILE, HOSTILE);
  const markup = [
    page.gpus(snap, history(), UI).html,
    page.inspector(snap.gpus[0].processes[0]).html,
    page.events(events(HOSTILE)).html,
    page.banners(snap, HOSTILE, 1767225600).html,
  ];
  markup.forEach((m) => assert.equal(typeof m, "string"));
  const all = markup.join("");
  assert.ok(!all.includes("<img"), "raw markup reached the page");
  assert.ok(all.includes(ESCAPED), "the name is not shown escaped");
});

test("the html tag passes its own markup through and escapes the rest", () => {
  const inner = page.html`<b>${"<i>"}</b>`;
  assert.equal(page.html`<p>${inner}${["<", page.html`<br>`]}${null}</p>`.html, "<p><b>&lt;i&gt;</b>&lt;<br></p>");
});

test("the selected process shows its LLM memory as a stacked bar", () => {
  const snap = snapshot("llama-server", "Qwen3-8B");
  const markup = page.gpus(snap, history(), UI).html;
  const detail = markup.slice(markup.indexOf("Process detail"));
  assert.ok(detail.length > 0 && markup.includes("Process detail"), "no detail panel");
  // weights 5, KV 2, compute 0.5 and 0.5 GiB outside the estimate, of 8 GiB measured.
  for (const [fill, pct] of [["pink", "62.50"], ["amber", "25.00"], ["violet", "6.25"], ["unk", "6.25"]]) {
    assert.ok(detail.includes(`class="f-${fill}" style="flex-basis:${pct}%"`), `${fill} ${pct}% missing`);
  }
  for (const text of ["weights", "KV cache", "5.00 GiB", "2.00 GiB", "512 MiB", "outside the estimate", "exact", "estimate", "Qwen3-8B", "41.5 tok/s out"]) {
    assert.ok(detail.includes(text), `${text} missing from the detail`);
  }
});

test("no detail panel without a selection, and the default picks the model server", () => {
  const snap = snapshot("llama-server", "Qwen3-8B");
  assert.ok(!page.gpus(snap, history(), { sort: UI.sort, selected: null }).html.includes("Process detail"));
  assert.deepEqual(page.defaultSelection(snap), { gpu: 0, pid: 7 });
});

test("the process table sorts by the chosen column", () => {
  const snap = snapshot("llama-server", "Qwen3-8B");
  const order = (sort) => [...page.gpus(snap, null, { sort, selected: null }).html.matchAll(/data-pid="(\d+)"/g)].map((m) => m[1]);
  assert.deepEqual(order({ key: "vram", desc: true }), ["7", "9"]);
  assert.deepEqual(order({ key: "vram", desc: false }), ["9", "7"]);
  assert.deepEqual(order({ key: "name", desc: false }), ["7", "9"]);
  assert.deepEqual(order({ key: "name", desc: true }), ["9", "7"]);
});

test("the graphs draw the hour of history", () => {
  const markup = page.gpus(snapshot("a", "b"), history(), UI).html;
  for (const title of ["GPU utilization", "Dedicated memory", "Temperature", "Power"]) assert.ok(markup.includes(title));
  assert.ok(markup.includes("peak 90 %"));
  assert.ok(markup.includes("10 s busy in the hour"));
});
