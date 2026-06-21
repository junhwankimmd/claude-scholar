// Supertonic TTS — performance dashboard frontend (vanilla JS, no build step).
const $ = (id) => document.getElementById(id);
const API = (p) => p; // same-origin; backend serves this page

const state = { history: [], runCount: 0, lastChart: null };

// ----------------------------------------------------------------------------
// Init: health + voices/languages
// ----------------------------------------------------------------------------
async function init() {
  bindControls();
  await Promise.all([loadHealth(), loadVoices()]);
}

async function loadHealth() {
  try {
    const h = await fetch(API("/api/health")).then((r) => r.json());
    const ep = $("ep-badge");
    ep.textContent = "backend: " + (h.execution_provider || (h.use_gpu_requested ? "GPU(pending)" : "CPU(pending)"));
    ep.className = "badge " + (h.execution_provider ? "badge-accent" : "badge-muted");

    const lb = $("load-badge");
    if (h.model_loaded) {
      lb.textContent = `model: loaded (${h.load_time_s}s)`;
      lb.className = "badge badge-good";
    } else if (!h.onnx_dir_exists) {
      lb.textContent = "model: assets missing";
      lb.className = "badge badge-bad";
      showError(`Model assets not found at ${h.onnx_dir}. Download them first (see README / scripts/download_assets.sh). The UI works but synthesis will return 503 until assets exist.`);
    } else {
      lb.textContent = "model: not loaded (lazy)";
      lb.className = "badge badge-muted";
    }
  } catch (e) {
    $("load-badge").textContent = "backend: unreachable";
    $("load-badge").className = "badge badge-bad";
  }
}

async function loadVoices() {
  try {
    const v = await fetch(API("/api/voices")).then((r) => r.json());
    const langSel = $("lang");
    langSel.innerHTML = "";
    (v.languages || ["en"]).forEach((l) => {
      const o = document.createElement("option");
      o.value = l; o.textContent = l;
      if (l === "en") o.selected = true;
      langSel.appendChild(o);
    });
    const voiceSel = $("voice");
    voiceSel.innerHTML = "";
    (v.voices || []).forEach((name) => {
      const o = document.createElement("option");
      o.value = name; o.textContent = name;
      if (name === v.default_voice) o.selected = true;
      voiceSel.appendChild(o);
    });
    if (!v.voices || !v.voices.length) {
      const o = document.createElement("option");
      o.value = "M1"; o.textContent = "M1 (no assets)";
      voiceSel.appendChild(o);
    }
    if (v.total_step) {
      $("steps").min = v.total_step.min; $("steps").max = v.total_step.max;
      $("steps").value = v.total_step.default; $("steps-val").textContent = v.total_step.default;
    }
    if (v.speed) {
      $("speed").min = v.speed.min; $("speed").max = v.speed.max;
      $("speed").value = v.speed.default; $("speed-val").textContent = v.speed.default;
    }
  } catch (e) { /* health already reported */ }
}

// ----------------------------------------------------------------------------
// Controls
// ----------------------------------------------------------------------------
function bindControls() {
  $("steps").addEventListener("input", (e) => ($("steps-val").textContent = e.target.value));
  $("speed").addEventListener("input", (e) => ($("speed-val").textContent = e.target.value));
  $("gen-btn").addEventListener("click", onGenerate);
  $("bench-btn").addEventListener("click", onBenchmark);
  $("clear-history").addEventListener("click", () => { state.history = []; renderHistory(); });
}

function reqBody() {
  return {
    text: $("text").value,
    lang: $("lang").value,
    voice: $("voice").value,
    total_step: parseInt($("steps").value, 10),
    speed: parseFloat($("speed").value),
  };
}

function setBusy(busy) {
  $("gen-btn").disabled = busy;
  $("bench-btn").disabled = busy;
}

function showError(msg) { const e = $("error"); e.textContent = msg; e.classList.remove("hidden"); }
function clearError() { $("error").classList.add("hidden"); }

async function postJSON(path, body) {
  const r = await fetch(API(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch (e) {}
    throw new Error(`${r.status}: ${detail}`);
  }
  return r.json();
}

// ----------------------------------------------------------------------------
// Generate (single)
// ----------------------------------------------------------------------------
async function onGenerate() {
  clearError();
  setBusy(true);
  $("gen-btn").textContent = "Generating…";
  try {
    const body = reqBody();
    const res = await postJSON("/api/synthesize", body);
    renderMetrics(res.metrics);
    renderAudio(res.wav_base64, body);
    addHistory(body, res.metrics);
    refreshBadgeProvider(res.execution_provider);
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
    $("gen-btn").textContent = "Generate";
  }
}

function renderMetrics(m) {
  $("m-rtf").textContent = m.rtf;
  $("m-xrt").textContent = m.speedup_xrt + "×";
  $("m-infer").textContent = m.inference_time_s;
  $("m-audio").textContent = m.audio_duration_s;
  $("m-cps").textContent = m.chars_per_sec;
  $("m-sr").textContent = (m.sample_rate / 1000) + "k";
  // color RTF: <1 good, >=1 bad
  $("m-rtf").style.color = m.rtf < 1 ? "var(--good)" : "var(--bad)";
}

function renderAudio(b64, req) {
  const url = "data:audio/wav;base64," + b64;
  $("player").src = url;
  const dl = $("download");
  dl.href = url;
  dl.download = `supertonic_${req.lang}_${req.voice}.wav`;
  dl.classList.remove("disabled");
  dl.removeAttribute("aria-disabled");
}

function refreshBadgeProvider(ep) {
  if (!ep) return;
  const b = $("ep-badge");
  b.textContent = "backend: " + ep;
  b.className = "badge badge-accent";
}

// ----------------------------------------------------------------------------
// Benchmark
// ----------------------------------------------------------------------------
async function onBenchmark() {
  clearError();
  setBusy(true);
  const orig = $("bench-btn").textContent;
  $("bench-btn").textContent = "Running…";
  try {
    const body = reqBody();
    body.n_iter = parseInt($("niter").value, 10);
    body.warmup = parseInt($("warmup").value, 10);
    const res = await postJSON("/api/benchmark", body);
    renderBenchmark(res);
    refreshBadgeProvider(res.execution_provider);
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
    $("bench-btn").textContent = orig;
  }
}

function renderBenchmark(res) {
  $("bench-empty").classList.add("hidden");
  $("bench-result").classList.remove("hidden");
  $("b-n").textContent = res.n;
  $("b-mean").textContent = res.latency_s.mean;
  $("b-p50").textContent = res.latency_s.p50;
  $("b-p95").textContent = res.latency_s.p95;
  $("b-rtf").textContent = res.rtf.mean;
  $("b-xrt").textContent = res.aggregate_speedup_xrt + "×";
  const c = res.config;
  $("bench-config").textContent =
    `cfg: ${c.voice} · ${c.lang} · ${c.chars} chars · steps=${c.total_step} · speed=${c.speed} · warmup=${res.warmup} · EP=${res.execution_provider}`;
  drawChart(res.runs.map((r) => r.inference_time_s), res.latency_s);
}

// Minimal bar chart of per-run latency (no chart lib).
function drawChart(values, stats) {
  const cv = $("bench-chart");
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = 120;
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  if (!values.length) return;
  const pad = 24;
  const maxV = Math.max(...values, stats.p95) * 1.1;
  const bw = (w - pad * 2) / values.length;
  // p95 line
  const yP95 = h - pad - ((stats.p95 / maxV) * (h - pad * 2));
  ctx.strokeStyle = "#f87171"; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(pad, yP95); ctx.lineTo(w - pad, yP95); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#8b93a1"; ctx.font = "10px monospace";
  ctx.fillText("p95 " + stats.p95.toFixed(3) + "s", pad, yP95 - 4);
  // bars
  values.forEach((v, i) => {
    const bh = (v / maxV) * (h - pad * 2);
    const x = pad + i * bw + bw * 0.15;
    const y = h - pad - bh;
    ctx.fillStyle = v <= stats.p50 ? "#34d399" : "#f5d90a";
    ctx.fillRect(x, y, bw * 0.7, bh);
  });
  ctx.fillStyle = "#8b93a1";
  ctx.fillText("run latency (s)", pad, 12);
}

// ----------------------------------------------------------------------------
// History
// ----------------------------------------------------------------------------
function addHistory(body, m) {
  state.runCount++;
  state.history.unshift({ n: state.runCount, ...body, ...m });
  renderHistory();
}

function renderHistory() {
  const tb = document.querySelector("#history tbody");
  tb.innerHTML = "";
  state.history.forEach((h) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${h.n}</td><td>${h.voice}</td><td>${h.lang}</td><td>${h.total_step}</td><td>${h.speed}</td><td>${h.chars}</td><td>${h.inference_time_s}</td><td>${h.audio_duration_s}</td><td style="color:${h.rtf < 1 ? "var(--good)" : "var(--bad)"}">${h.rtf}</td><td>${h.speedup_xrt}×</td>`;
    tb.appendChild(tr);
  });
}

init();
