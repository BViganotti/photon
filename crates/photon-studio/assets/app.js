/* Photon Studio browser application. No frameworks, no external assets. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    status: null,
    busy: false,
    gpu: null,
    reference: null,
    difference: null,
    view: "gpu",
    bootedAt: Date.now(),
    game: {
      loaded: false,
      playing: false,
      busy: false,
      timer: null,
      token: 0,
      held: { left: false, right: false, boost: false },
      image: null,
    },
  };

  /* ---------------------------------------------------------------- utils */

  function setStatus(text, kind = "") {
    const box = $("compile-status");
    box.textContent = text;
    box.className = "status-box" + (kind ? " " + kind : "");
  }

  function showToast(message, bad = false) {
    const toast = $("toast");
    toast.textContent = message;
    toast.className = "toast" + (bad ? " bad" : "");
    toast.hidden = false;
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => {
      toast.hidden = true;
    }, 3400);
  }

  function setConnection(ok, text) {
    $("conn-dot").className = "dot " + (ok ? "ok" : "bad");
    $("conn-text").textContent = text;
  }

  async function api(path, body) {
    const options = { method: "GET", headers: {} };
    if (body !== undefined) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const response = await fetch(path, options);
    let data;
    try {
      data = await response.json();
    } catch (error) {
      throw new Error(`${path}: HTTP ${response.status} with a non-JSON body`);
    }
    if (!response.ok) {
      throw new Error(data.error || `${path}: HTTP ${response.status}`);
    }
    return data;
  }

  function loadImage(source) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("could not decode the PNG frame"));
      image.src = source;
    });
  }

  async function drawImageInto(canvas, source) {
    const image = await loadImage(source);
    canvas.width = image.width;
    canvas.height = image.height;
    const context = canvas.getContext("2d");
    context.imageSmoothingEnabled = false;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0);
  }

  function cell(text, className = "") {
    const td = document.createElement("td");
    td.textContent = text;
    if (className) td.className = className;
    return td;
  }

  function textNode(tag, text, className = "") {
    const element = document.createElement(tag);
    element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function number(value, digits = 0) {
    return Number(value).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function formatUptime(seconds) {
    const total = Math.max(0, Math.floor(seconds));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}h ${m}m ${s}s`;
    if (m > 0) return `${m}m ${s}s`;
    return `${s}s`;
  }

  /* ------------------------------------------------------------ navigation */

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((tab) => {
      const active = tab.dataset.tab === name;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === "tab-" + name);
    });
    if (name === "run") {
      if (!state.game.loaded) {
        loadGameFrame();
      } else if (state.game.image) {
        drawImageInto($("game-canvas"), state.game.image).catch(() => {});
      }
    } else {
      stopPlaying();
    }
    if (name === "diag") updateSystemPanel();
  }

  function bindTabs() {
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => switchTab(tab.dataset.tab));
    });
  }

  /* ----------------------------------------------------------- shader lab */

  function editorPayload() {
    const [width, height] = $("size-select").value.split("x").map(Number);
    return {
      vertex: $("vertex-editor").value,
      fragment: $("fragment-editor").value,
      mesh: $("mesh-select").value,
      width,
      height,
      yaw: Number($("yaw").value),
      pitch: Number($("pitch").value),
      distance: Number($("distance").value),
      spin: Number($("spin").value),
      reference: $("reference-toggle").checked,
    };
  }

  function syncSliders() {
    $("yaw-value").textContent = $("yaw").value + "°";
    $("pitch-value").textContent = $("pitch").value + "°";
    $("distance-value").textContent = Number($("distance").value).toFixed(1);
    $("spin-value").textContent = $("spin").value + "°";
  }

  function showErrors(errors) {
    const panel = $("errors-panel");
    const list = $("error-list");
    list.replaceChildren();
    if (!errors || errors.length === 0) {
      panel.hidden = true;
      return;
    }
    for (const error of errors) {
      const item = document.createElement("li");
      if (error.line) {
        item.textContent = `${error.stage} ${error.line}:${error.column} — ${error.message}`;
      } else {
        item.textContent = error.message || String(error);
      }
      list.appendChild(item);
    }
    panel.hidden = false;
  }

  function clearErrors() {
    $("errors-panel").hidden = true;
    $("error-list").replaceChildren();
  }

  function showTrace(trace) {
    const body = $("trace-body");
    body.replaceChildren();
    if (!trace || trace.length === 0) {
      const row = document.createElement("tr");
      row.className = "empty-row";
      const td = document.createElement("td");
      td.colSpan = 8;
      td.textContent = "This frame recorded no draws.";
      row.appendChild(td);
      body.appendChild(row);
      return;
    }
    trace.forEach((row, index) => {
      const tr = document.createElement("tr");
      tr.appendChild(cell(String(index)));
      tr.appendChild(cell(row.label || "—"));
      tr.appendChild(cell(number(row.triangles)));
      tr.appendChild(cell(number(row.fragments)));
      tr.appendChild(cell(number(row.passed)));
      tr.appendChild(cell(number(row.discarded), row.discarded > 0 ? "warn-text" : ""));
      tr.appendChild(cell(number(row.fragment_steps)));
      tr.appendChild(cell(number(row.texture_samples)));
      body.appendChild(tr);
    });
  }

  function layoutGroup(title, rows) {
    const group = document.createElement("div");
    group.className = "layout-group";
    group.appendChild(textNode("h3", title));
    if (!rows || rows.length === 0) {
      group.appendChild(textNode("div", "none", "layout-empty"));
      return group;
    }
    for (const row of rows) {
      const line = document.createElement("div");
      line.className = "layout-row";
      if (typeof row === "string") {
        line.appendChild(textNode("span", row));
        line.appendChild(textNode("span", "sampler"));
      } else {
        line.appendChild(textNode("span", row.name));
        line.appendChild(textNode("span", `${row.type} @${row.slot}`));
      }
      group.appendChild(line);
    }
    return group;
  }

  function showLayout(compile) {
    const panel = $("program-layout");
    panel.replaceChildren();
    if (!compile) {
      panel.appendChild(textNode("div", "Compile a shader to see its layout.", "muted"));
      return;
    }
    panel.appendChild(layoutGroup("Vertex uniforms", compile.vertex.uniforms));
    panel.appendChild(layoutGroup("Vertex attributes", compile.vertex.attributes));
    panel.appendChild(layoutGroup("Vertex samplers", compile.vertex.samplers));
    panel.appendChild(layoutGroup("Fragment uniforms", compile.fragment.uniforms));
    panel.appendChild(layoutGroup("Fragment samplers", compile.fragment.samplers));
    panel.appendChild(layoutGroup("Varyings", compile.varyings));
    $("vertex-isa").textContent = compile.vertex.isa || "—";
    $("fragment-isa").textContent = compile.fragment.isa || "—";
    $("vertex-count").textContent = `${compile.vertex.instructions} instructions`;
    $("fragment-count").textContent = `${compile.fragment.instructions} instructions`;
  }

  function updateStageMeta(data, elapsed) {
    const report = data.report;
    $("stage-badge").textContent =
      `${data.width} × ${data.height} · ${report.draws} draw${report.draws === 1 ? "" : "s"}`;
    $("frame-meta").textContent =
      `hash ${data.frame_hash} · ${number(report.fragments)} frags · ${number(report.triangles)} tris · ${elapsed.toFixed(0)} ms`;
    const badge = $("diff-badge");
    if (data.difference) {
      badge.hidden = false;
      if (data.difference.different === 0) {
        badge.textContent = `reference exact · ${number(data.difference.pixels)} px`;
        badge.className = "badge";
      } else {
        badge.textContent =
          `${number(data.difference.different)} px differ · max ${data.difference.max_channel}`;
        badge.className = "badge warn";
      }
    } else {
      badge.hidden = true;
    }
    $("view-reference").disabled = !data.reference_image;
  }

  function clearPixelSample() {
    $("pixel-empty").hidden = false;
    $("pixel-card").hidden = true;
    $("pixel-marker").hidden = true;
  }

  function showPixel(pixel) {
    $("pixel-empty").hidden = true;
    $("pixel-card").hidden = false;
    const [r, g, b, a] = pixel.rgba;
    $("pixel-swatch").style.background = `rgba(${r}, ${g}, ${b}, ${a / 255})`;
    $("pixel-hex").textContent = pixel.hex;
    $("pixel-coord").textContent = `x ${pixel.x} · y ${pixel.y} · sample center +0.5`;
    $("pixel-rgb").textContent = `${r}, ${g}, ${b}`;
    $("pixel-alpha").textContent = `${a} / 255`;
    $("pixel-depth").textContent = Number(pixel.depth).toFixed(6);
    $("pixel-stencil").textContent = String(pixel.stencil);
    if (pixel.draw_call) {
      const draw = pixel.draw_call;
      $("pixel-draw").textContent =
        `${draw.label || "draw"} #${draw.draw} · tri ${draw.triangle}/${draw.triangles} · ${draw.program_name}`;
    } else {
      $("pixel-draw").textContent = "not covered by a draw";
    }
    if (pixel.reference) {
      $("pixel-reference").textContent =
        `${pixel.reference.hex} · d ${Number(pixel.reference.depth).toFixed(4)}`;
    } else {
      $("pixel-reference").textContent = "not rendered";
    }
  }

  function placeMarker(x, y) {
    const canvas = $("stage-canvas");
    const wrap = $("canvas-wrap");
    const canvasRect = canvas.getBoundingClientRect();
    const wrapRect = wrap.getBoundingClientRect();
    const left = canvasRect.left - wrapRect.left + ((x + 0.5) / canvas.width) * canvasRect.width;
    const top = canvasRect.top - wrapRect.top + ((y + 0.5) / canvas.height) * canvasRect.height;
    const marker = $("pixel-marker");
    marker.style.left = left + "px";
    marker.style.top = top + "px";
    marker.hidden = false;
  }

  async function inspectAt(x, y) {
    try {
      const pixel = await api("/api/inspect", { x, y });
      showPixel(pixel);
      placeMarker(pixel.x, pixel.y);
    } catch (error) {
      showToast(error.message, true);
    }
  }

  function setView(view) {
    if (view === "reference" && !state.reference) return;
    state.view = view;
    $("view-gpu").classList.toggle("active", view === "gpu");
    $("view-reference").classList.toggle("active", view === "reference");
    const source = view === "gpu" ? state.gpu : state.reference;
    if (source) drawImageInto($("stage-canvas"), source).catch(() => {});
  }

  async function renderFrame() {
    if (state.busy) return;
    state.busy = true;
    clearErrors();
    syncSliders();
    $("canvas-busy").hidden = false;
    setStatus("Compiling shaders and rasterizing…", "busy");
    const started = performance.now();
    try {
      const data = await api("/api/render", editorPayload());
      if (!data.ok) {
        showErrors(data.errors);
        setStatus(`Compilation failed · ${(data.errors || []).length} error(s)`, "bad");
        return;
      }
      state.gpu = data.image;
      state.reference = data.reference_image || null;
      state.difference = data.difference || null;
      clearPixelSample();
      await drawImageInto($("stage-canvas"), state.gpu);
      setView("gpu");
      showTrace(data.trace);
      showLayout(data.compile);
      updateStageMeta(data, performance.now() - started);
      setStatus(
        `Rendered ${number(data.report.fragments)} fragments in ${data.report.draws} draw${data.report.draws === 1 ? "" : "s"}.`,
        "ok"
      );
      setConnection(true, "127.0.0.1 · loopback");
    } catch (error) {
      setStatus(error.message, "bad");
      showToast(error.message, true);
    } finally {
      state.busy = false;
      $("canvas-busy").hidden = true;
    }
  }

  function bindLab() {
    $("render-button").addEventListener("click", renderFrame);
    $("reset-shaders").addEventListener("click", () => {
      if (!state.status) return;
      $("vertex-editor").value = state.status.default_vertex;
      $("fragment-editor").value = state.status.default_fragment;
      clearErrors();
      setStatus("Defaults restored. Render to compile them.", "");
    });
    ["yaw", "pitch", "distance", "spin"].forEach((id) => {
      $(id).addEventListener("input", syncSliders);
    });
    $("view-gpu").addEventListener("click", () => setView("gpu"));
    $("view-reference").addEventListener("click", () => setView("reference"));
    $("stage-canvas").addEventListener("click", (event) => {
      if (!state.gpu) return;
      const canvas = event.currentTarget;
      const rect = canvas.getBoundingClientRect();
      const x = Math.floor(((event.clientX - rect.left) / rect.width) * canvas.width);
      const y = Math.floor(((event.clientY - rect.top) / rect.height) * canvas.height);
      if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return;
      inspectAt(x, y);
    });
    document.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        renderFrame();
      }
    });
  }

  /* ------------------------------------------------------------- game tab */

  function updateGameTrace(trace) {
    const body = $("game-trace");
    body.replaceChildren();
    if (!trace || trace.length === 0) {
      const row = document.createElement("tr");
      row.className = "empty-row";
      const td = document.createElement("td");
      td.colSpan = 3;
      td.textContent = "No draws.";
      row.appendChild(td);
      body.appendChild(row);
      return;
    }
    for (const row of trace) {
      const tr = document.createElement("tr");
      tr.appendChild(cell(row.label || "—"));
      tr.appendChild(cell(number(row.triangles)));
      tr.appendChild(cell(number(row.fragments)));
      body.appendChild(tr);
    }
  }

  function updateGame(data) {
    if (!data.ok) {
      showToast(data.error || "game render failed", true);
      return;
    }
    state.game.image = data.image;
    const token = ++state.game.token;
    drawImageInto($("game-canvas"), data.image)
      .then(() => {
        if (token !== state.game.token) return;
      })
      .catch(() => {});
    const game = data.state;
    $("game-hash").textContent = data.frame_hash;
    $("game-score").textContent = number(game.score);
    $("game-hull").textContent = String(Math.max(0, game.hull));
    $("game-hull").className = "mono " + (game.hull <= 1 ? "bad-text" : "");
    $("game-crystals").textContent = number(game.crystals);
    $("game-hits").textContent = number(game.hits);
    $("game-distance").textContent = number(game.distance) + " m";
    $("game-speed").textContent = number(game.speed, 1);
    $("game-entities").textContent = number(game.entities);
    $("game-particles").textContent = number(game.particles);
    $("game-frame").textContent = number(game.frame);
    $("game-draws").textContent = `${data.report.draws} draws · ${number(data.report.fragments)} frags`;
    updateGameTrace(data.trace);
    if (game.game_over) {
      stopPlaying();
      showToast("Hull lost — press Reset to run again.", true);
    }
  }

  async function gamePost(path, body) {
    if (state.game.busy) return null;
    state.game.busy = true;
    $("game-busy").hidden = false;
    try {
      const data = await api(path, body);
      updateGame(data);
      return data;
    } catch (error) {
      showToast(error.message, true);
      return null;
    } finally {
      state.game.busy = false;
      $("game-busy").hidden = true;
    }
  }

  async function loadGameFrame() {
    state.game.loaded = true;
    if (state.game.busy) return;
    state.game.busy = true;
    $("game-busy").hidden = false;
    try {
      const data = await api("/api/game/frame");
      updateGame(data);
    } catch (error) {
      showToast(error.message, true);
      state.game.loaded = false;
    } finally {
      state.game.busy = false;
      $("game-busy").hidden = true;
    }
  }

  function steerValue() {
    let steer = 0;
    if (state.game.held.left) steer -= 1;
    if (state.game.held.right) steer += 1;
    return steer;
  }

  async function gameStep() {
    if (state.game.busy) return;
    await gamePost("/api/game/step", {
      steps: 1,
      steer: steerValue(),
      boost: state.game.held.boost,
    });
  }

  function stopPlaying() {
    state.game.playing = false;
    clearTimeout(state.game.timer);
    state.game.timer = null;
    $("game-play").textContent = "Play";
  }

  function playLoop() {
    if (!state.game.playing) {
      state.game.timer = null;
      return;
    }
    gameStep().finally(() => {
      if (state.game.playing) {
        state.game.timer = setTimeout(playLoop, 40);
      } else {
        state.game.timer = null;
      }
    });
  }

  function startPlaying() {
    if (state.game.playing) return;
    state.game.playing = true;
    $("game-play").textContent = "Pause";
    playLoop();
  }

  function togglePlaying() {
    if (state.game.playing) stopPlaying();
    else startPlaying();
  }

  function holdButton(id, key) {
    const button = $(id);
    const down = (event) => {
      event.preventDefault();
      state.game.held[key] = true;
      button.classList.add("active");
    };
    const up = () => {
      state.game.held[key] = false;
      button.classList.remove("active");
    };
    button.addEventListener("pointerdown", down);
    button.addEventListener("pointerup", up);
    button.addEventListener("pointercancel", up);
    button.addEventListener("pointerleave", up);
  }

  function isTyping() {
    const tag = document.activeElement && document.activeElement.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  }

  function bindGame() {
    $("game-play").addEventListener("click", togglePlaying);
    $("game-step").addEventListener("click", () => {
      if (!state.game.playing) gameStep();
    });
    $("game-reset").addEventListener("click", async () => {
      stopPlaying();
      state.game.loaded = true;
      Object.assign(state.game.held, { left: false, right: false, boost: false });
      document.querySelectorAll(".steer-group button").forEach((button) => button.classList.remove("active"));
      await gamePost("/api/game/reset", { width: 320, height: 200 });
    });
    holdButton("steer-left", "left");
    holdButton("steer-right", "right");
    holdButton("boost", "boost");

    document.addEventListener("keydown", (event) => {
      if (document.querySelector("#tab-run.active") === null || isTyping()) return;
      if (event.key === "ArrowLeft" || event.key === "a" || event.key === "A") {
        state.game.held.left = true;
        $("steer-left").classList.add("active");
        event.preventDefault();
      } else if (event.key === "ArrowRight" || event.key === "d" || event.key === "D") {
        state.game.held.right = true;
        $("steer-right").classList.add("active");
        event.preventDefault();
      } else if (event.key === " " || event.key === "Spacebar") {
        state.game.held.boost = true;
        $("boost").classList.add("active");
        event.preventDefault();
      } else if (event.key === "p" || event.key === "P") {
        togglePlaying();
      } else if (event.key === "r" || event.key === "R") {
        $("game-reset").click();
      }
    });
    document.addEventListener("keyup", (event) => {
      if (event.key === "ArrowLeft" || event.key === "a" || event.key === "A") {
        state.game.held.left = false;
        $("steer-left").classList.remove("active");
      } else if (event.key === "ArrowRight" || event.key === "d" || event.key === "D") {
        state.game.held.right = false;
        $("steer-right").classList.remove("active");
      } else if (event.key === " " || event.key === "Spacebar") {
        state.game.held.boost = false;
        $("boost").classList.remove("active");
      }
    });
  }

  /* ---------------------------------------------------------- diagnostics */

  function updateSystemPanel() {
    if (!state.status) return;
    const status = state.status;
    $("sys-profile").textContent = status.profile;
    $("sys-version").textContent = "v" + status.version;
    $("sys-limits").textContent =
      `${status.limits.min_size}–${status.limits.max_size} px · ${number(status.limits.max_pixels)} px max`;
    const seconds = status.uptime_ms / 1000 + (Date.now() - state.bootedAt) / 1000;
    $("sys-uptime").textContent = formatUptime(seconds);
    const list = $("feature-list");
    list.replaceChildren();
    for (const feature of status.features || []) {
      list.appendChild(textNode("li", feature));
    }
  }

  async function runSelfTest() {
    const button = $("run-selftest");
    button.disabled = true;
    $("selftest-summary").textContent = "Running checks…";
    $("selftest-summary").className = "status-box busy";
    const started = performance.now();
    try {
      const data = await api("/api/selftest", {});
      const body = $("selftest-body");
      body.replaceChildren();
      for (const check of data.checks || []) {
        const tr = document.createElement("tr");
        tr.appendChild(cell(check.name));
        tr.appendChild(cell(check.ok ? "PASS" : "FAIL", check.ok ? "ok-text" : "bad-text"));
        tr.appendChild(cell(Number(check.ms).toFixed(1)));
        tr.appendChild(cell(check.detail, check.ok ? "" : "bad-text"));
        body.appendChild(tr);
      }
      const summary = data.summary || { passed: 0, failed: 0, total: 0 };
      $("selftest-summary").textContent =
        `${summary.passed}/${summary.total} checks passed in ${(performance.now() - started).toFixed(0)} ms` +
        (summary.failed ? ` · ${summary.failed} failed` : " · all clear");
      $("selftest-summary").className = "status-box " + (summary.failed ? "bad" : "ok");
    } catch (error) {
      $("selftest-summary").textContent = error.message;
      $("selftest-summary").className = "status-box bad";
    } finally {
      button.disabled = false;
    }
  }

  function bindDiagnostics() {
    $("run-selftest").addEventListener("click", runSelfTest);
    setInterval(() => {
      if (document.querySelector("#tab-diag.active")) updateSystemPanel();
    }, 1000);
  }

  /* ----------------------------------------------------------------- boot */

  async function boot() {
    bindTabs();
    bindLab();
    bindGame();
    bindDiagnostics();
    syncSliders();
    try {
      const status = await api("/api/status");
      state.status = status;
      state.bootedAt = Date.now();
      $("version-pill").textContent = "v" + status.version;
      $("vertex-editor").value = status.current.vertex || status.default_vertex;
      $("fragment-editor").value = status.current.fragment || status.default_fragment;
      setConnection(true, "127.0.0.1 · loopback");
      setStatus(
        `Connected · ${status.profile} server · ${status.limits.max_size}px lab limit`,
        "ok"
      );
      updateSystemPanel();
      await renderFrame();
    } catch (error) {
      setConnection(false, "offline");
      setStatus(`Cannot reach the Studio API: ${error.message}`, "bad");
    }
  }

  boot();
})();
