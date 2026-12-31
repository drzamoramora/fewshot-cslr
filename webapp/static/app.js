// LESCO web demo: live camera (WebSocket) and video-file recognition.
"use strict";

const $ = (s) => document.querySelector(s);
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const FPS = 15;
const SEND_WIDTH = 640;

let INFO = null;

// ------------------------------------------------------------------ utils
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const k of kids) if (k) e.append(k);
  return e;
}
function toast(msg, ms = 2200) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}
const pct = (x) => `${Math.round(x * 100)}%`;
const fmtT = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;

// Dictionary example videos load only while on screen and release their decoder when they
// scroll away: browsers cap the number of live video players, and past the cap the extra
// ones stay black.
const lazyVideos = new IntersectionObserver((entries) => {
  for (const { target: v, isIntersecting } of entries) {
    if (isIntersecting) {
      if (!v.getAttribute("src")) { v.src = v.dataset.src; v.load(); }
      if (v.dataset.autoplay) v.play().catch(() => {});
    } else if (v.getAttribute("src")) {
      v.pause();
      v.removeAttribute("src");
      v.load();
    }
  }
}, { rootMargin: "200px" });

const trackedVideos = new Set();
function releaseDetached() {     // results replaced on screen: free their players too
  for (const v of trackedVideos) {
    if (v.isConnected) continue;
    lazyVideos.unobserve(v);
    trackedVideos.delete(v);
    if (v.getAttribute("src")) { v.pause(); v.removeAttribute("src"); v.load(); }
  }
}

function exampleVideo(url, autoplay = true) {
  // sweep after this task: videos built in the same batch are attached by then
  clearTimeout(releaseDetached._t);
  releaseDetached._t = setTimeout(releaseDetached, 0);
  const v = el("video", { muted: "", loop: "", playsinline: "", preload: "auto" });
  trackedVideos.add(v);
  v.muted = true;
  v.dataset.src = url;
  if (autoplay) v.dataset.autoplay = "1";
  lazyVideos.observe(v);
  return v;
}

function candidateCards(cands) {
  const box = el("div", { class: "cands" });
  cands.forEach((c, i) => {
    const bar = el("div", { class: "bar" }, el("i"));
    bar.firstChild.style.width = pct(c.score);
    box.append(el("div", { class: "cand" + (i === 0 ? " top" : "") },
      exampleVideo(c.example_url),
      el("div", { class: "body" },
        el("div", { class: "rank", text: `#${i + 1}` }),
        el("div", { class: "label", text: c.label }),
        bar,
        el("div", { class: "score", text: `similarity ${pct(c.score)}` }))));
  });
  return box;
}

function drawHands(ctx, hands, w, h, color = "#3cc58a") {
  ctx.lineWidth = Math.max(2, w / 320);
  for (const hand of hands || []) {
    if (!hand) continue;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (const [a, b] of HAND_EDGES) {
      ctx.moveTo(hand[a][0] * w, hand[a][1] * h);
      ctx.lineTo(hand[b][0] * w, hand[b][1] * h);
    }
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    for (const p of hand) { ctx.beginPath(); ctx.arc(p[0] * w, p[1] * h, ctx.lineWidth * 1.2, 0, 7); ctx.fill(); }
  }
}

// ------------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${b.dataset.tab}`));
  if (b.dataset.tab !== "file") $("#player").pause();
}));

// ------------------------------------------------------------- model info
async function loadInfo() {
  INFO = await (await fetch("/api/info")).json();
  const m = INFO.metrics || {};
  const f = (x) => (x == null ? "–" : x.toFixed(3));
  $("#model").innerHTML = `model <b>${INFO.run}</b><br>${INFO.n_signs} signs · isolated top-1 <b>${f(m.isolated_top1)}</b>` +
    ` · top-3 <b>${f(m.isolated_top3)}</b> · sentence SER <b>${f(m.sentence_ser)}</b>`;
  const grid = $("#dictGrid");
  for (const s of INFO.signs) {
    const v = exampleVideo(`/media/example/${s.examples[0]}`, false);
    const card = el("div", { class: "cand" }, v,
      el("div", { class: "body" }, el("div", { class: "label", text: s.label }),
        el("div", { class: "score", text: `${s.examples.length} examples` })));
    card.addEventListener("mouseenter", () => { if (v.getAttribute("src")) v.play().catch(() => {}); });
    card.addEventListener("mouseleave", () => { v.pause(); v.currentTime = 0; });
    grid.append(card);
  }
  const samples = await (await fetch("/api/samples")).json();
  for (const s of samples) $("#sampleSel").append(el("option", { value: s.name, text: s.name.replace(/\.mp4$/i, "") }));
}

// =================================================================== LIVE
const live = { ws: null, stream: null, inflight: false, last: 0, mode: "sign", history: [] };
const cam = $("#cam"), camOverlay = $("#camOverlay");
const grab = document.createElement("canvas");

function setStatus(s) {
  const p = $("#status");
  p.textContent = s;
  p.className = `pill ${s}`;
}

async function startCamera() {
  try {
    live.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
  } catch (e) {
    toast("Camera not available: " + e.message, 4000);
    return;
  }
  cam.srcObject = live.stream;
  await cam.play();
  $("#stage").style.aspectRatio = `${cam.videoWidth} / ${cam.videoHeight}`;
  $("#camPlaceholder").classList.add("hidden");
  $("#camBtn").textContent = "Stop camera";
  const proto = location.protocol === "https:" ? "wss" : "ws";
  live.ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  live.ws.binaryType = "arraybuffer";
  live.ws.onopen = sendConfig;
  live.ws.onmessage = (ev) => onLiveMessage(JSON.parse(ev.data));
  live.ws.onclose = () => { live.inflight = false; };
  live.inflight = false;
  requestAnimationFrame(pump);
}

function stopCamera() {
  if (live.ws) live.ws.close();
  if (live.stream) live.stream.getTracks().forEach((t) => t.stop());
  live.ws = live.stream = null;
  cam.srcObject = null;
  $("#camPlaceholder").classList.remove("hidden");
  $("#camBtn").textContent = "Start camera";
  camOverlay.getContext("2d").clearRect(0, 0, camOverlay.width, camOverlay.height);
  setStatus("idle");
}

function sendConfig() {
  if (live.ws && live.ws.readyState === 1)
    live.ws.send(JSON.stringify({ type: "config", mode: live.mode, rest_k: parseFloat($("#restK").value) }));
}

function pump(now) {
  if (!live.stream) return;
  requestAnimationFrame(pump);
  if (!live.ws || live.ws.readyState !== 1 || live.inflight || now - live.last < 1000 / FPS - 2) return;
  if (!cam.videoWidth) return;
  live.last = now;
  live.inflight = true;
  const w = SEND_WIDTH, h = Math.round(SEND_WIDTH * cam.videoHeight / cam.videoWidth);
  grab.width = w; grab.height = h;
  grab.getContext("2d").drawImage(cam, 0, 0, w, h);
  const t = performance.now();
  grab.toBlob(async (blob) => {
    if (!blob || !live.ws || live.ws.readyState !== 1) { live.inflight = false; return; }
    const jpg = new Uint8Array(await blob.arrayBuffer());
    const buf = new Uint8Array(8 + jpg.length);
    new DataView(buf.buffer).setFloat64(0, t, true);
    buf.set(jpg, 8);
    live.ws.send(buf);
  }, "image/jpeg", 0.75);
}

function drawLive(msg) {
  const w = cam.videoWidth, h = cam.videoHeight;
  if (camOverlay.width !== w) { camOverlay.width = w; camOverlay.height = h; }
  const ctx = camOverlay.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (msg.rest_line != null && msg.rest_line < 1) {
    ctx.setLineDash([14, 10]);
    ctx.strokeStyle = "rgba(255,255,255,.7)";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(0, msg.rest_line * h); ctx.lineTo(w, msg.rest_line * h); ctx.stroke();
    ctx.setLineDash([]);
  }
  drawHands(ctx, msg.hands, w, h, msg.status === "signing" ? "#3cc58a" : "#5b8ff0");
}

function onLiveMessage(m) {
  if (m.type === "frame") {
    live.inflight = false;
    drawLive(m);
    if (!live.processing) setStatus(m.status);
    $("#warn").classList.toggle("hidden", m.shoulders);
    $("#warn").textContent = "Shoulders not visible: step back so the camera sees your upper body.";
  } else if (m.type === "processing") {
    live.processing = true;
    setStatus("processing");
  } else if (m.type === "ignored") {
    live.processing = false;
    toast("Hands did not move enough — ignored");
  } else if (m.type === "sign") {
    live.processing = false;
    showSign(m);
  } else if (m.type === "sentence") {
    live.processing = false;
    showSentence(m);
  } else if (m.type === "error") {
    live.processing = false;
    toast("Error: " + m.message, 4000);
  }
}

function showSign(m) {
  const box = $("#liveResult");
  box.className = "result";
  box.replaceChildren();
  $("#resultMeta").textContent = `${m.duration.toFixed(1)} s`;
  if (m.rejected) {
    box.append(el("div", { class: "none" }, el("strong", { text: "No clear match" }),
      document.createTextNode("The sign was not similar enough to any dictionary sign. Try again.")));
    if ($("#showLow").checked) {
      const c = candidateCards(m.candidates);
      c.classList.add("low");
      box.append(el("p", { class: "muted", text: `Possible signs (below the ${pct(m.threshold)} threshold):` }), c);
    }
    return;
  }
  box.append(candidateCards(m.candidates));
  addHistory([{ label: m.candidates[0].label, status: "confirmed" }]);
}

function showSentence(m) {
  const box = $("#liveResult");
  box.className = "result";
  box.replaceChildren();
  $("#resultMeta").textContent = `${m.duration.toFixed(1)} s`;
  if (!m.segments.length) {
    box.append(el("div", { class: "none" }, el("strong", { text: "No signs recognised" })));
    return;
  }
  const chips = el("div", { class: "chips" });
  for (const s of m.segments) chips.append(el("span", { class: "chip " + s.status, text: s.label }));
  box.append(chips);
  const best = m.segments.filter((s) => s.status === "confirmed");
  if (best.length) {
    box.append(el("p", { class: "muted", text: "Most similar signs for each confirmed sign:" }));
    for (const s of best.slice(0, 4)) box.append(el("div", { class: "muted", text: s.label.toUpperCase() }), candidateCards(s.candidates));
  }
  addHistory(m.segments);
}

function addHistory(segs) {
  live.history.push(...segs);
  const h = $("#history");
  h.replaceChildren();
  for (const s of live.history.slice(-40)) h.append(el("span", { class: "chip " + s.status, text: s.label }));
}

$("#camBtn").addEventListener("click", () => (live.stream ? stopCamera() : startCamera()));
document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
  live.mode = b.dataset.mode;
  $("#resultTitle").textContent = live.mode === "sign" ? "Most similar signs" : "Recognised sentence";
  sendConfig();
}));
$("#restK").addEventListener("input", (e) => { $("#restKVal").textContent = (+e.target.value).toFixed(1); sendConfig(); });
$("#clearHist").addEventListener("click", () => {
  live.history = [];
  $("#history").replaceChildren(el("span", { class: "muted", text: "nothing yet" }));
});

// =================================================================== FILE
const player = $("#player"), playerOverlay = $("#playerOverlay");
let fileRes = null, fileUrl = null;

async function analyzeFile(file) {
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = URL.createObjectURL(file);
  const fd = new FormData();
  fd.append("file", file);
  await runAnalysis(fileUrl, () => fetch("/api/analyze", { method: "POST", body: fd }), file.name);
}

async function analyzeSample(name) {
  await runAnalysis(`/media/sentence/${encodeURIComponent(name)}`,
    () => fetch(`/api/analyze-sample/${encodeURIComponent(name)}`, { method: "POST" }), name);
}

async function runAnalysis(src, request, name) {
  player.pause();
  player.src = src;
  $("#playerPlaceholder").classList.add("hidden");
  fileRes = null;
  renderFileResult(null);
  $("#fileStatus").innerHTML = `<span class="spinner"></span>Recognising ${name}…`;
  try {
    const r = await request();
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    fileRes = await r.json();
  } catch (e) {
    $("#fileStatus").textContent = "Error: " + e.message;
    return;
  }
  $("#fileStatus").textContent = `${name} · processed in ${fileRes.seconds.toFixed(1)} s`;
  renderFileResult(fileRes);
  player.currentTime = 0;
  player.play().catch(() => {});
}

function renderFileResult(r) {
  const list = $("#segList"), tl = $("#timeline");
  list.replaceChildren();
  tl.querySelectorAll(".seg-block").forEach((x) => x.remove());
  $("#refBox").classList.add("hidden");
  $("#nowSign").replaceChildren();
  $("#fileMeta").textContent = "";
  const one = $("#oneSign");
  one.className = "result empty";
  one.textContent = "—";
  if (!r) { list.append(el("li", { class: "muted", text: "Processing…" })); return; }
  $("#fileMeta").textContent = r.text;
  if (!r.segments.length) list.append(el("li", { class: "muted", text: "No signs found." }));
  r.segments.forEach((s, i) => {
    const alts = s.candidates.slice(1).map((c) => `${c.label} ${pct(c.score)}`).join(" · ");
    const li = el("li", { class: "pending", "data-i": i },
      el("div", { class: "t", text: `${fmtT(s.start)}–${fmtT(s.end)}` }),
      el("div", {}, el("div", { class: "g " + s.status, text: s.status === "confirmed" ? s.label : `${s.label}?` }),
        el("div", { class: "alts", text: `${pct(s.confidence)}${alts ? " · also: " + alts : ""}` })),
      exampleVideo(s.candidates[0].example_url));
    li.addEventListener("click", () => { player.currentTime = s.start; player.play(); });
    list.append(li);
    const b = el("div", { class: "seg-block " + s.status, text: s.label });
    b.style.left = pct(s.start / r.duration);
    b.style.width = pct((s.end - s.start) / r.duration);
    tl.append(b);
  });
  if (r.reference) {
    const c = r.comparison;
    const box = $("#refBox");
    box.innerHTML = `Reference: <b>${r.reference.join(" ").toUpperCase()}</b><br>` +
      `Recognised (confirmed): <b>${r.glosses.join(" ").toUpperCase() || "–"}</b><br>` +
      `${c.errors} error(s) out of ${c.ref_len} signs`;
    box.classList.remove("hidden");
  }
  const o = r.as_one_sign;
  one.className = "result";
  one.replaceChildren();
  if (o.rejected) one.append(el("div", { class: "none" }, el("strong", { text: "No clear match" }),
    document.createTextNode("Below the confidence threshold — for a sentence this is expected.")));
  one.append(candidateCards(o.candidates));
}

function onPlayerTime() {
  if (!fileRes) return;
  const t = player.currentTime, r = fileRes;
  $("#playhead").style.left = pct(Math.min(1, t / r.duration));
  let current = -1;
  document.querySelectorAll("#segList li[data-i]").forEach((li) => {
    const s = r.segments[+li.dataset.i];
    li.classList.toggle("pending", t < s.start);
    const on = t >= s.start && t < s.end;
    li.classList.toggle("current", on);
    if (on) current = +li.dataset.i;
  });
  const now = $("#nowSign");
  if (current !== now._i) {
    now._i = current;
    now.replaceChildren();
    if (current >= 0) {
      const s = r.segments[current];
      now.append(el("span", { class: "big " + s.status, text: s.status === "confirmed" ? s.label : `${s.label}?` }),
        el("span", { class: "muted", text: `${pct(s.confidence)} confidence` }));
    }
  }
  drawPlayerLandmarks(t);
}

function drawPlayerLandmarks(t) {
  const lm = fileRes && fileRes.landmarks;
  const w = player.videoWidth, h = player.videoHeight;
  if (!lm || !lm.times.length || !w) return;
  if (playerOverlay.width !== w) { playerOverlay.width = w; playerOverlay.height = h; }
  let lo = 0, hi = lm.times.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (lm.times[mid] <= t) lo = mid; else hi = mid - 1; }
  const ctx = playerOverlay.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  drawHands(ctx, lm.hands[lo], w, h);
}

player.addEventListener("loadedmetadata", () => {
  $("#playerStage").style.aspectRatio = `${player.videoWidth} / ${player.videoHeight}`;
});
player.addEventListener("timeupdate", onPlayerTime);
player.addEventListener("seeked", onPlayerTime);
(function tick() { if (!player.paused) onPlayerTime(); requestAnimationFrame(tick); })();
$("#timeline").addEventListener("click", (e) => {
  if (!fileRes) return;
  const r = e.currentTarget.getBoundingClientRect();
  player.currentTime = ((e.clientX - r.left) / r.width) * fileRes.duration;
});
$("#fileInput").addEventListener("change", (e) => e.target.files[0] && analyzeFile(e.target.files[0]));
$("#sampleSel").addEventListener("change", (e) => e.target.value && analyzeSample(e.target.value));
const drop = $("#drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  if (e.dataTransfer.files[0]) analyzeFile(e.dataTransfer.files[0]);
});

loadInfo().catch((e) => { $("#model").textContent = "model not loaded: " + e.message; });
