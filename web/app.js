/* gpumonitor page: polls the serve routes it is served from and redraws. GET only, same origin;
   the markup comes from render.js, which escapes every value. */
(function () {
  "use strict";
  var page = window.GpuPage;

  // The only requests the page makes: the existing read-only routes.
  var ROUTES = [
    { key: "snapshot", path: "/v1/snapshot", every: 2000 },
    { key: "history", path: "/v1/history?minutes=60", every: 10000 },
    { key: "events", path: "/v1/events?hours=24", every: 30000 },
  ];

  var data = { snapshot: null, history: null, events: null };
  var ui = { sort: { key: "vram", desc: true }, selected: null, chosen: false };
  var failure = null;
  var lastOk = null;

  function put(id, markup) {
    document.getElementById(id).innerHTML = markup.html;
  }

  function draw() {
    var snap = data.snapshot;
    if (snap) {
      document.getElementById("host").textContent = snap.host + ", updated " + page.clock(snap.taken);
      var s = page.summary(snap);
      var pill = document.getElementById("state");
      pill.className = "pill " + s.variant;
      pill.textContent = s.word;
      // Keep the reader's choice while that process lives; otherwise show the biggest model.
      if (!ui.chosen || !page.findProcess(snap, ui.selected)) {
        ui.selected = page.defaultSelection(snap);
        ui.chosen = false;
      }
    }
    put("errors", page.banners(snap, failure, lastOk));
    put("gpus", page.gpus(snap, data.history, ui));
    put("events", page.events(data.events));
  }

  function poll(route) {
    fetch(route.path, { method: "GET", cache: "no-store", credentials: "omit" })
      .then(function (r) {
        if (!r.ok) throw new Error(route.path + " answered " + r.status);
        return r.json();
      })
      .then(function (body) {
        data[route.key] = body;
        if (route.key === "snapshot") {
          failure = null;
          lastOk = body.taken;
        }
      })
      .catch(function (e) {
        if (route.key === "snapshot") failure = "the service did not answer (" + e.message + ")";
      })
      .then(function () {
        draw();
        setTimeout(poll, route.every, route);
      });
  }

  function select(row) {
    ui.selected = { gpu: Number(row.dataset.gpu), pid: Number(row.dataset.pid) };
    ui.chosen = true;
    draw();
  }

  var gpusEl = document.getElementById("gpus");
  gpusEl.addEventListener("click", function (ev) {
    var sort = ev.target.closest("[data-sort]");
    if (sort) {
      var key = sort.dataset.sort;
      ui.sort = { key: key, desc: ui.sort.key === key ? !ui.sort.desc : key !== "name" && key !== "user" && key !== "kind" };
      draw();
      return;
    }
    var row = ev.target.closest("tr[data-pid]");
    if (row) select(row);
  });
  gpusEl.addEventListener("keydown", function (ev) {
    var row = ev.target.closest("tr[data-pid]");
    if (row && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      select(row);
    }
  });

  var help = document.getElementById("help");
  document.getElementById("explain").addEventListener("click", function () {
    help.hidden = !help.hidden;
    this.classList.toggle("on", !help.hidden);
  });

  function tick() {
    document.getElementById("clock").textContent = new Date().toLocaleTimeString([], { hour12: false });
  }

  ROUTES.forEach(poll);
  tick();
  setInterval(tick, 1000);
})();
