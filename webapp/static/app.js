// Sign language web demo: video-file recognition for LESCO and, when the server has it,
// GSL (selector in the header).
"use strict";

const $ = (s) => document.querySelector(s);
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

let INFO = null;
let LANG = "lesco";
const q = () => `?lang=${LANG}`;

// Static mode (window.STATIC_DEMO, set by the static build of tools/build_space.py): no server.
// The page reads the exported snapshot (demo_assets/) instead of the API, and uploading a
// video is not available (it needs the models, i.e. the demo run locally).
const STATIC = !!window.STATIC_DEMO;
const SAMPLE_KEYS = {};
const A = (...p) => ["demo_assets", LANG, ...p].join("/");
const exampleUrl = (i) => (STATIC ? A("examples", `${i}.mp4`) : `/media/example/${i}${q()}`);
const fixUrl = (u) => (STATIC ? u.replace(/^\/media\/example\/(\d+)\?lang=(\w+)$/, "demo_assets/$2/examples/$1.mp4") : u);
const LANGS = {
  lesco: { title: "LESCO Sign Recognition",
           sub: "Costa Rican Sign Language · MediaPipe landmarks · BiLSTM + temporal classifier + DTW",
           note: "" },
  gsl:   { title: "GSL Sign Recognition",
           sub: "Greek Sign Language · same method and settings as LESCO",
           note: "GSL samples are sentences of a signer the model never saw in training (a fixed random draw " +
                 "from the signer-independent development split). The dictionary has 10 examples per gloss, cut " +
                 "from training sentences and re-aligned by the method. Labels are the Greek glosses of the dataset. " +
                 "Recognizing sentences over 306 glosses from so few examples is hard: on the unseen test signer the " +
                 "word error rate is 0.62 (see the paper), so most sentences still have several errors." },
};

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
      exampleVideo(fixUrl(c.example_url)),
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
  const r = await fetch(STATIC ? A("info.json") : "/api/info" + q());
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  INFO = await r.json();
  const m = INFO.metrics || {};
  const f = (x) => (x == null ? "–" : x.toFixed(3));
  $("#model").innerHTML = LANG === "gsl"
    ? `model <b>${INFO.run}</b><br>${INFO.n_signs} glosses · ${INFO.n_examples} dictionary examples` +
      (INFO.test_wer != null ? ` · test WER <b>${f(INFO.test_wer)}</b>` : "")
    : `model <b>${INFO.run}</b><br>${INFO.n_signs} signs · isolated top-1 <b>${f(m.isolated_top1)}</b>` +
      ` · top-3 <b>${f(m.isolated_top3)}</b> · sentence SER <b>${f(m.sentence_ser)}</b>`;
  const L = LANGS[LANG];
  $("#appTitle").textContent = L.title;
  $("#appSub").textContent = L.sub;
  $("#langNote").textContent = L.note;
  $("#langNote").classList.toggle("hidden", !L.note);
  const grid = $("#dictGrid");
  grid.replaceChildren();
  for (const s of INFO.signs) {
    const v = exampleVideo(exampleUrl(s.examples[0]), false);
    const card = el("div", { class: "cand" }, v,
      el("div", { class: "body" }, el("div", { class: "label", text: s.label }),
        el("div", { class: "score", text: `${s.examples.length} examples` })));
    card.addEventListener("mouseenter", () => { if (v.getAttribute("src")) v.play().catch(() => {}); });
    card.addEventListener("mouseleave", () => { v.pause(); v.currentTime = 0; });
    grid.append(card);
  }
  const samples = await (await fetch(STATIC ? A("samples.json") : "/api/samples" + q())).json();
  for (const s of samples) SAMPLE_KEYS[s.name] = s.key;
  const sel = $("#sampleSel");
  sel.replaceChildren(el("option", { value: "", text: LANG === "gsl" ? "GSL sentences (unseen signer)…" : "LESCO-Sentences…" }));
  for (const s of samples) sel.append(el("option", { value: s.name, text: s.title }));
}

async function setLang(lang) {
  if (lang === LANG) return;
  LANG = lang;
  document.querySelectorAll("#langSel .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.lang === lang));
  player.pause();
  player.removeAttribute("src");
  player.load();
  playerOverlay.getContext("2d").clearRect(0, 0, playerOverlay.width, playerOverlay.height);
  $("#playerPlaceholder").classList.remove("hidden");
  fileRes = null;
  renderFileResult(null);
  $("#segList").replaceChildren(el("li", { class: "muted", text: "Load a video to start." }));
  $("#fileStatus").textContent = "";
  $("#model").textContent = "loading model…";
  try { await loadInfo(); } catch (e) { $("#model").textContent = "model not loaded: " + e.message; }
}

async function initLangs() {
  let langs = ["lesco"];
  try { langs = await (await fetch(STATIC ? "demo_assets/languages.json" : "/api/languages")).json(); } catch (e) { /* LESCO only */ }
  if (STATIC) {
    $("#drop").classList.add("hidden");
    $("#orSample").textContent = "Pick a sample sentence:";
    $("#staticNote").classList.remove("hidden");
  }
  document.querySelectorAll("#langSel .seg-btn").forEach((b) => {
    b.classList.toggle("hidden", !langs.includes(b.dataset.lang));
    b.addEventListener("click", () => setLang(b.dataset.lang));
  });
  $("#langSel").classList.toggle("hidden", langs.length < 2);
}

// =================================================================== FILE
const player = $("#player"), playerOverlay = $("#playerOverlay");
let fileRes = null, fileUrl = null;

async function analyzeFile(file) {
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = URL.createObjectURL(file);
  const fd = new FormData();
  fd.append("file", file);
  await runAnalysis(fileUrl, () => fetch("/api/analyze" + q(), { method: "POST", body: fd }), file.name);
}

async function analyzeSample(name) {
  if (STATIC) {
    const k = SAMPLE_KEYS[name];
    await runAnalysis(A("sentences", `${k}.mp4`), () => fetch(A("results", `${k}.json`)), name);
    return;
  }
  const path = name.split("/").map(encodeURIComponent).join("/");
  await runAnalysis(`/media/sentence/${path}${q()}`,
    () => fetch(`/api/analyze-sample/${path}${q()}`, { method: "POST" }), name);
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
      exampleVideo(fixUrl(s.candidates[0].example_url)));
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
    const nRef = new Set(r.reference).size;
    box.innerHTML = `Reference: <b>${r.reference.join(" ").toUpperCase()}</b><br>` +
      `Recognised (confirmed): <b>${r.glosses.join(" ").toUpperCase() || "–"}</b><br>` +
      `${c.tp} of ${nRef} reference signs found · ${c.errors} error(s) for ${c.ref_len} signs ` +
      `(wrong, missing or extra; error rate ${(c.errors / c.ref_len).toFixed(2)})`;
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

initLangs().then(() => {
  const want = new URLSearchParams(location.search).get("lang");
  const btn = document.querySelector(`#langSel .seg-btn[data-lang="${want}"]:not(.hidden)`);
  if (btn && want !== LANG) {
    LANG = want;
    document.querySelectorAll("#langSel .seg-btn").forEach((x) => x.classList.toggle("active", x === btn));
  }
  return loadInfo();
}).catch((e) => { $("#model").textContent = "model not loaded: " + e.message; });
