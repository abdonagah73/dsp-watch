"use strict";

const $ = (id) => document.getElementById(id);

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 40; // r = 40
const MINI_GAUGE_CIRCUMFERENCE = 2 * Math.PI * 16; // r = 16
const MAX_WAVE_SAMPLES = 128;

let pollTimer = null;
let hardwareConnected = false;
let lastSamplesReceived = -1;
let wasFallAlertActive = false;
let audioEnabled = true;
let audioCtx = null;

let waveMode = "accel"; // "accel" | "gyro" | "mag"
let waveBuffer = [];
let waveRenderScheduled = false;

let allHistoryItems = [];
let historyFilter = "all"; // "all" | "falls"
let lastDrawerTrigger = null;

const fmtTime = (iso) => {
  if (!iso) return "Waiting for ESP32...";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString();
};

const escapeHtml = (str) =>
  String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

/* ==========================================================================
   Dynamic Activity SVG Icons (Clinical Line Style, currentColor)
   ========================================================================== */
function getActivityIconSvg(activityName, isFall = false) {
  const name = String(activityName || "").toLowerCase();

  if (isFall || name.includes("fall")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;
  }
  if (name.includes("run") || name.includes("jog")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="15" cy="4" r="2"/><path d="M10 17l-2 4"/><path d="M14 14l3 3-1 4"/><path d="M7 11l3-3 4 2 3-2"/><path d="M11 10l-1 5 4 1"/></svg>`;
  }
  if (name.includes("walk")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="13" cy="4" r="2"/><path d="M13 8l-2 5 4 3 1 5"/><path d="M11 13l-3 4-1 4"/><path d="M9 10l4-2 3 3"/></svg>`;
  }
  if (name.includes("stair") || name.includes("up") || name.includes("down")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h4v-4h4v-4h4V8h4"/></svg>`;
  }
  if (name.includes("sit")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="10" cy="5" r="2"/><path d="M10 9v5h5l2 5"/><path d="M6 12v5h7"/></svg>`;
  }
  if (name.includes("stand")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="4" r="2"/><path d="M12 8v7"/><path d="M9 10h6"/><path d="M10 21l2-6 2 6"/></svg>`;
  }
  if (name.includes("lay") || name.includes("lie") || name.includes("rest") || name.includes("sleep")) {
    return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17h18"/><path d="M5 17v-3a2 2 0 0 1 2-2h10a3 3 0 0 1 3 3v2"/><circle cx="8" cy="10" r="2"/></svg>`;
  }
  return `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>`;
}

/* ==========================================================================
   Web Audio API Fall Alert Chime (Zero external audio files)
   ========================================================================== */
function playFallAlertChime() {
  if (!audioEnabled) return;
  try {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return;
    if (!audioCtx) audioCtx = new AudioContextClass();
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }

    const now = audioCtx.currentTime;
    const notes = [880, 660, 880];
    notes.forEach((freq, idx) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + idx * 0.19);
      gain.gain.setValueAtTime(0.001, now + idx * 0.19);
      gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.19 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.19 + 0.16);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now + idx * 0.19);
      osc.stop(now + idx * 0.19 + 0.17);
    });
  } catch (_) {}
}

function toggleAudio() {
  audioEnabled = !audioEnabled;
  const btn = $("audio-toggle-btn");
  if (!btn) return;
  btn.setAttribute("aria-pressed", String(audioEnabled));
  btn.setAttribute("aria-label", audioEnabled ? "Mute fall alert sound" : "Enable fall alert sound");
  btn.classList.toggle("is-muted", !audioEnabled);
  $("audio-icon-on").classList.toggle("hidden", !audioEnabled);
  $("audio-icon-off").classList.toggle("hidden", audioEnabled);
  $("audio-toggle-label").textContent = audioEnabled ? "Sound On" : "Muted";
}

/* ==========================================================================
   Radial Gauge & Mini Axis Bar Helpers
   ========================================================================== */
function setRadialGauge(arcId, pct, circumference) {
  const el = $(arcId);
  if (!el) return;
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  const offset = circumference * (1 - clamped / 100);
  el.style.strokeDashoffset = offset.toFixed(2);
}

function updateBufferVisual(fill, windowSize) {
  const f = Number(fill) || 0;
  const w = Number(windowSize) || 128;
  const pct = w > 0 ? Math.min(100, Math.round((f / w) * 100)) : 0;
  $("val-buffer-count").textContent = `${f} / ${w}`;
  const pctEl = $("buffer-pct-label");
  if (pctEl) pctEl.textContent = `${pct}%`;
  setRadialGauge("buffer-arc", pct, MINI_GAUGE_CIRCUMFERENCE);
}

function updateAxisBar(id, value, maxAbs) {
  const el = $(id);
  if (!el) return;
  const clamped = Math.max(-1, Math.min(1, (Number(value) || 0) / maxAbs));
  const widthPct = Math.abs(clamped) * 50;
  el.style.width = `${widthPct.toFixed(1)}%`;
  el.style.left = clamped >= 0 ? "50%" : `${(50 - widthPct).toFixed(1)}%`;
}

function setBackendStreamState(label, pillText, pillClass) {
  $("sys-backend").textContent = label;
  const footerBackend = $("footer-backend");
  if (footerBackend) footerBackend.textContent = label;

  const pill = $("sys-backend-pill");
  if (pill) {
    pill.textContent = pillText;
    pill.className = `badge-stream ${pillClass}`;
  }
}

/* ==========================================================================
   Live Hardware Waveform Renderer (Canvas, Real ESP32 Data Only)
   ========================================================================== */
function updateWaveformLegend() {
  const legend = $("waveform-legend");
  if (!legend) return;
  if (waveMode === "mag") {
    legend.innerHTML = `
      <span class="legend-item"><span class="legend-dot dot-x"></span>Total Accel (g)</span>
      <span class="legend-item"><span class="legend-dot dot-y"></span>Total Gyro (rad/s)</span>
    `;
  } else {
    const unit = waveMode === "accel" ? "g" : "rad/s";
    legend.innerHTML = `
      <span class="legend-item"><span class="legend-dot dot-x"></span>X (${unit})</span>
      <span class="legend-item"><span class="legend-dot dot-y"></span>Y (${unit})</span>
      <span class="legend-item"><span class="legend-dot dot-z"></span>Z (${unit})</span>
    `;
  }
}

function scheduleWaveformRender() {
  if (waveRenderScheduled) return;
  waveRenderScheduled = true;
  requestAnimationFrame(() => {
    waveRenderScheduled = false;
    drawWaveform();
  });
}

function drawWaveform() {
  const canvas = $("sensor-waveform");
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width);
  const h = Math.round(rect.height);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const emptyOverlay = $("waveform-empty");
  const hasData = waveBuffer.length > 0;
  if (emptyOverlay) emptyOverlay.classList.toggle("hidden", hasData);

  const padTop = 14;
  const padBottom = 16;
  const padLeft = 42;
  const padRight = 12;
  const plotW = Math.max(10, w - padLeft - padRight);
  const plotH = Math.max(10, h - padTop - padBottom);

  // Determine vertical scale dynamically from real data
  let minVal = waveMode === "mag" ? 0 : (waveMode === "accel" ? -2.0 : -5.0);
  let maxVal = waveMode === "mag" ? 3.0 : (waveMode === "accel" ? 2.0 : 5.0);

  if (hasData) {
    let observedMax = 0;
    for (let i = 0; i < waveBuffer.length; i++) {
      const pt = waveBuffer[i];
      if (waveMode === "accel") {
        observedMax = Math.max(observedMax, Math.abs(pt.ax), Math.abs(pt.ay), Math.abs(pt.az));
      } else if (waveMode === "gyro") {
        observedMax = Math.max(observedMax, Math.abs(pt.gx), Math.abs(pt.gy), Math.abs(pt.gz));
      } else {
        observedMax = Math.max(observedMax, pt.acc_mag, pt.gyro_mag);
      }
    }
    if (waveMode === "mag") {
      maxVal = Math.max(3.0, Math.ceil((observedMax + 0.5) * 2) / 2);
      minVal = 0;
    } else {
      const floorMax = waveMode === "accel" ? 2.0 : 5.0;
      const bound = Math.max(floorMax, Math.ceil((observedMax + 0.4) * 2) / 2);
      minVal = -bound;
      maxVal = bound;
    }
  }

  // Update range readout
  const rangeLabel = $("waveform-range-label");
  if (rangeLabel) {
    const unit = waveMode === "accel" ? "g" : waveMode === "gyro" ? "rad/s" : "mag";
    rangeLabel.textContent = hasData
      ? `${waveBuffer.length}/${MAX_WAVE_SAMPLES} pts · [${minVal.toFixed(1)}, ${maxVal.toFixed(1)}] ${unit}`
      : `Window: ${MAX_WAVE_SAMPLES} live samples`;
  }

  // Horizontal clinical gridlines & Y ticks
  const gridSteps = 4;
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let i = 0; i <= gridSteps; i++) {
    const ratio = i / gridSteps;
    const y = padTop + ratio * plotH;
    const val = maxVal - ratio * (maxVal - minVal);
    const isZero = Math.abs(val) < 0.001;

    ctx.beginPath();
    ctx.strokeStyle = isZero ? "#CBD5E1" : "#E2E8F0";
    ctx.lineWidth = isZero ? 1.2 : 1;
    ctx.setLineDash(isZero ? [] : [3, 4]);
    ctx.moveTo(padLeft, Math.round(y) + 0.5);
    ctx.lineTo(w - padRight, Math.round(y) + 0.5);
    ctx.stroke();

    ctx.fillStyle = "#64748B";
    ctx.fillText(val.toFixed(1), padLeft - 6, y);
  }
  ctx.setLineDash([]);

  if (!hasData) return;

  const series =
    waveMode === "accel"
      ? [
          { key: "ax", color: "#0D9488" },
          { key: "ay", color: "#4F46E5" },
          { key: "az", color: "#D97706" },
        ]
      : waveMode === "gyro"
      ? [
          { key: "gx", color: "#0D9488" },
          { key: "gy", color: "#4F46E5" },
          { key: "gz", color: "#D97706" },
        ]
      : [
          { key: "acc_mag", color: "#0D9488" },
          { key: "gyro_mag", color: "#4F46E5" },
        ];

  const span = maxVal - minVal || 1;
  const xStep = plotW / Math.max(1, MAX_WAVE_SAMPLES - 1);
  const startOffset = MAX_WAVE_SAMPLES - waveBuffer.length;

  series.forEach(({ key, color }) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.85;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    for (let i = 0; i < waveBuffer.length; i++) {
      const val = waveBuffer[i][key];
      const norm = (val - minVal) / span;
      const x = padLeft + (startOffset + i) * xStep;
      const y = padTop + (1 - Math.max(0, Math.min(1, norm))) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
}

function pushWaveformReading(r) {
  const samples = Number(r.samples_received || 0);
  const hasNonZero =
    Math.abs(Number(r.ax || 0)) > 0.0001 ||
    Math.abs(Number(r.ay || 0)) > 0.0001 ||
    Math.abs(Number(r.az || 0)) > 0.0001 ||
    Math.abs(Number(r.gx || 0)) > 0.0001 ||
    Math.abs(Number(r.gy || 0)) > 0.0001 ||
    Math.abs(Number(r.gz || 0)) > 0.0001;

  // Record point only for genuine new ESP32 samples (no fake zero traces)
  if (!hardwareConnected && !hasNonZero && samples === 0) return;
  if (samples > 0 && samples === lastSamplesReceived) return;

  lastSamplesReceived = samples;
  waveBuffer.push({
    ax: Number(r.ax || 0),
    ay: Number(r.ay || 0),
    az: Number(r.az || 0),
    gx: Number(r.gx || 0),
    gy: Number(r.gy || 0),
    gz: Number(r.gz || 0),
    acc_mag: Number(r.acc_mag || 0),
    gyro_mag: Number(r.gyro_mag || 0),
  });
  if (waveBuffer.length > MAX_WAVE_SAMPLES) {
    waveBuffer.shift();
  }
  scheduleWaveformRender();
}

/* ==========================================================================
   Core Telemetry Updaters (100% Backend Contract Compatible)
   ========================================================================== */
function updateCounters(r) {
  if (!r) return;
  ["ax", "ay", "az", "gx", "gy", "gz"].forEach((k) => {
    const val = Number(r[k] || 0);
    $(`val-${k}`).textContent = val.toFixed(3);
    updateAxisBar(`bar-${k}`, val, k.startsWith("a") ? 2.5 : 6.0);
  });
  $("val-acc-mag").innerHTML = `${Number(r.acc_mag || 0).toFixed(3)} <small>g</small>`;
  $("val-gyro-mag").innerHTML = `${Number(r.gyro_mag || 0).toFixed(3)} <small>rad/s</small>`;
  $("val-samples-count").textContent = String(r.samples_received || 0);

  pushWaveformReading(r);
}

function updatePrediction(p) {
  if (!p) return;
  const pct = Math.round((Number(p.confidence) || 0) * 100);
  const activityName = p.activity || "Waiting for ESP32";
  const isAlert = p.fall_status === "Possible Fall Detected";
  const riskPct = (Number(p.fall_probability) || 0) * 100;

  $("current-activity").textContent = activityName;
  $("activity-confidence").textContent = p.timestamp ? `${pct}%` : "--%";
  $("confidence-fill").style.width = `${p.timestamp ? pct : 0}%`;
  $("confidence-track").setAttribute("aria-valuenow", String(p.timestamp ? pct : 0));
  $("activity-timestamp").textContent = p.timestamp
    ? `Updated ${fmtTime(p.timestamp)}`
    : "Connect ESP32 to begin classification.";

  // Dynamic Activity Icon & Confidence Radial Gauge
  const iconFrame = $("activity-icon-frame");
  if (iconFrame) {
    iconFrame.innerHTML = getActivityIconSvg(activityName, isAlert);
    iconFrame.classList.toggle("is-fall-activity", isAlert || activityName.toLowerCase().includes("fall"));
  }
  setRadialGauge("confidence-arc", p.timestamp ? pct : 0, GAUGE_CIRCUMFERENCE);

  const tierLabel = $("confidence-tier-label");
  if (tierLabel) {
    tierLabel.textContent = !p.timestamp
      ? "Awaiting stream"
      : pct >= 85
      ? "High certainty"
      : pct >= 60
      ? "Moderate certainty"
      : "Low certainty";
  }

  // Buffer Gauge
  updateBufferVisual(p.buffer_fill || 0, p.window_size || 128);

  // Fall Risk Pill & Radial Gauge
  const riskPill = $("fall-prob-pill");
  riskPill.textContent = `Risk: ${riskPct.toFixed(1)}%`;
  riskPill.classList.toggle("is-risk-warn", !isAlert && riskPct >= 30 && riskPct < 70);
  riskPill.classList.toggle("is-risk-danger", isAlert || riskPct >= 70);

  const riskValEl = $("risk-gauge-value");
  if (riskValEl) riskValEl.textContent = `${riskPct.toFixed(1)}%`;
  setRadialGauge("risk-arc", riskPct, GAUGE_CIRCUMFERENCE);

  const riskArc = $("risk-arc");
  if (riskArc) {
    riskArc.classList.remove("gauge-arc-safe", "gauge-arc-warn", "gauge-arc-danger");
    if (isAlert || riskPct >= 70) riskArc.classList.add("gauge-arc-danger");
    else if (riskPct >= 30) riskArc.classList.add("gauge-arc-warn");
    else riskArc.classList.add("gauge-arc-safe");
  }

  // Fall Status Card & Emergency Banner
  $("fall-card").classList.toggle("is-fall-alert", isAlert);
  $("fall-icon-wrap").className = isAlert ? "fall-icon-wrap status-danger" : "fall-icon-wrap status-normal";
  $("fall-icon-safe").classList.toggle("hidden", isAlert);
  $("fall-icon-alert").classList.toggle("hidden", !isAlert);
  $("fall-status-label").textContent = isAlert ? "Possible Fall Detected" : "Normal";
  $("fall-status-label").classList.toggle("danger-text", isAlert);
  $("fall-status-desc").textContent = isAlert
    ? "High-impact fall signature detected from ESP32. Click Acknowledge to clear."
    : "No fall signature detected in the current motion window.";
  $("acknowledge-btn").classList.toggle("hidden", !isAlert);
  $("fall-alert-region").setAttribute("role", isAlert ? "alert" : "status");

  const banner = $("fall-emergency-banner");
  if (banner) {
    banner.classList.toggle("hidden", !isAlert);
    const bannerMeta = $("emergency-banner-meta");
    if (bannerMeta && isAlert) {
      bannerMeta.textContent = `Risk ${riskPct.toFixed(1)}% · Activity: ${activityName} · ${fmtTime(p.timestamp)}`;
    }
  }

  if (isAlert && !wasFallAlertActive) {
    playFallAlertChime();
  }
  wasFallAlertActive = isAlert;
}

function updateStatus(s) {
  if (!s) return;
  const connected = Boolean(s.hardware_connected);
  hardwareConnected = connected;

  $("hw-dot").className = connected ? "status-dot dot-success" : "status-dot dot-danger";
  $("hw-indicator").classList.toggle("is-connected", connected);
  $("hw-status-text").textContent = connected
    ? `ESP32 Connected (${s.port || "USB"})`
    : "ESP32 Disconnected";

  const activityModelText = s.activity_model_loaded
    ? `${s.activity_model_name} (Loaded)`
    : "Not Loaded";
  const fallModelText = `${s.fall_model_name} (${s.fall_model_loaded ? "ML" : "Biomechanical"})`;

  $("sys-activity-model").textContent = activityModelText;
  $("sys-fall-model").textContent = fallModelText;
  $("sys-hardware").textContent = connected
    ? `Connected on ${s.port}`
    : (s.last_error || "Disconnected");

  const footerAct = $("footer-activity-model");
  const footerFall = $("footer-fall-model");
  if (footerAct) footerAct.textContent = activityModelText;
  if (footerFall) footerFall.textContent = fallModelText;

  $("val-samples-count").textContent = String(s.samples_received || 0);
  updateBufferVisual(s.buffer_fill || 0, s.window_size || 128);
}

/* ==========================================================================
   Activity History Rendering, Client-Side Filtering & CSV Export
   ========================================================================== */
function getVisibleHistoryItems() {
  if (historyFilter === "falls") {
    return allHistoryItems.filter((it) => Boolean(it.fall_detected || it.is_alert_event));
  }
  return allHistoryItems;
}

function renderHistory(items) {
  allHistoryItems = Array.isArray(items) ? items : [];
  const fallCount = allHistoryItems.filter((it) => Boolean(it.fall_detected || it.is_alert_event)).length;
  const visible = getVisibleHistoryItems();

  $("history-count").textContent = `${allHistoryItems.length} events`;
  const fallsBadge = $("falls-filter-count");
  if (fallsBadge) fallsBadge.textContent = String(fallCount);

  const exportBtn = $("export-csv-btn");
  if (exportBtn) exportBtn.disabled = visible.length === 0;

  if (!visible.length) {
    const emptyMsg =
      historyFilter === "falls"
        ? "No fall alerts recorded in recent history."
        : "No ESP32 predictions recorded yet.";
    $("history-list").innerHTML = `<li class="history-empty">${emptyMsg}</li>`;
    return;
  }

  $("history-list").innerHTML = visible
    .map((it) => {
      const isFall = Boolean(it.fall_detected || it.is_alert_event);
      const pct = Math.round((Number(it.confidence) || 0) * 100);
      return `
        <li class="history-item ${isFall ? "is-fall" : ""}">
          <div class="history-left">
            <span class="history-icon" aria-hidden="true">${getActivityIconSvg(it.activity, isFall)}</span>
            <div class="history-meta-stack">
              <span class="history-activity">${escapeHtml(it.activity)}</span>
              <span class="history-time tabular-value">${fmtTime(it.timestamp)}</span>
            </div>
          </div>
          <div class="history-right">
            <span class="history-conf tabular-value">${pct}%</span>
            <span class="mode-tag ${isFall ? "fall-tag" : "live"}">${isFall ? "FALL" : "LIVE"}</span>
          </div>
        </li>`;
    })
    .join("");
}

function exportHistoryCsv() {
  const visible = getVisibleHistoryItems();
  if (!visible.length) return;

  const csvCell = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
  const headers = ["Timestamp", "Activity", "Confidence (%)", "Fall Detected", "Source"];
  const rows = visible.map((it) => [
    it.timestamp || "",
    it.activity || "",
    Math.round((Number(it.confidence) || 0) * 100),
    Boolean(it.fall_detected || it.is_alert_event) ? "Yes" : "No",
    "ESP32 Live",
  ]);

  const csvContent = [headers, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const dateStamp = new Date().toISOString().slice(0, 10);
  link.href = url;
  link.download = `guardian-activity-history-${dateStamp}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* ==========================================================================
   Slide-Over Hardware & Models Drawer Controls
   ========================================================================== */
function openDrawer(triggerEl) {
  const drawer = $("hardware-drawer");
  const backdrop = $("drawer-backdrop");
  if (!drawer || !backdrop) return;

  lastDrawerTrigger = triggerEl || document.activeElement;
  backdrop.classList.remove("hidden");
  requestAnimationFrame(() => {
    backdrop.classList.add("is-open");
    drawer.classList.add("is-open");
  });
  drawer.setAttribute("aria-hidden", "false");
  $("drawer-toggle-btn").setAttribute("aria-expanded", "true");
  document.body.style.overflow = "hidden";
  $("drawer-close-btn").focus();
}

function closeDrawer() {
  const drawer = $("hardware-drawer");
  const backdrop = $("drawer-backdrop");
  if (!drawer || !backdrop) return;

  drawer.classList.remove("is-open");
  backdrop.classList.remove("is-open");
  drawer.setAttribute("aria-hidden", "true");
  $("drawer-toggle-btn").setAttribute("aria-expanded", "false");
  document.body.style.overflow = "";

  setTimeout(() => {
    if (!drawer.classList.contains("is-open")) {
      backdrop.classList.add("hidden");
    }
  }, 260);

  if (lastDrawerTrigger && typeof lastDrawerTrigger.focus === "function") {
    lastDrawerTrigger.focus();
  }
}

/* ==========================================================================
   Backend API & WebSocket Communication (Original Endpoints Preserved)
   ========================================================================== */
async function refreshHistory() {
  if (document.hidden) return;
  try {
    const res = await fetch("/api/history?limit=25");
    if (res.ok) renderHistory((await res.json()).items || []);
  } catch (_) {}
}

async function refreshPorts() {
  try {
    const res = await fetch("/api/ports");
    if (!res.ok) return;
    const select = $("port-select");
    const prev = select.value;
    select.innerHTML = '<option value="">Auto-detect ESP32 port</option>';
    ((await res.json()).ports || []).forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.device;
      opt.textContent = `${p.device} — ${p.description || "USB Serial"}`;
      select.appendChild(opt);
    });
    if (prev) select.value = prev;
  } catch (_) {}
}

async function connectEsp32() {
  const port = $("port-select").value || null;
  $("control-feedback").textContent = "Connecting to ESP32...";
  try {
    const res = await fetch("/api/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port }),
    });
    const data = await res.json();
    if (!res.ok) {
      $("control-feedback").textContent = data.detail || "Could not connect to ESP32.";
      return;
    }
    updateStatus(data);
    $("control-feedback").textContent = data.hardware_connected
      ? `Connected to ESP32 on ${data.port}. Reading 50 Hz stream...`
      : (data.last_error || "Waiting for ESP32...");
  } catch (_) {
    $("control-feedback").textContent = "Backend request failed.";
  }
}

async function disconnectEsp32() {
  try {
    const res = await fetch("/api/disconnect", { method: "POST" });
    if (res.ok) {
      hardwareConnected = false;
      waveBuffer = [];
      lastSamplesReceived = -1;
      scheduleWaveformRender();
      updateStatus(await res.json());
      updateCounters({ ax: 0, ay: 0, az: 0, gx: 0, gy: 0, gz: 0, acc_mag: 0, gyro_mag: 0, samples_received: 0 });
      $("control-feedback").textContent = "ESP32 disconnected.";
    }
  } catch (_) {}
}

async function acknowledgeFall() {
  try {
    const res = await fetch("/api/fall/acknowledge", { method: "POST" });
    if (res.ok) updatePrediction(await res.json());
  } catch (_) {}
}

function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    if (document.hidden) return;
    try {
      const [s, r, p] = await Promise.all([
        fetch("/api/status"),
        fetch("/api/current-reading"),
        fetch("/api/prediction"),
      ]);
      if (s.ok) updateStatus(await s.json());
      if (r.ok) updateCounters(await r.json());
      if (p.ok) updatePrediction(await p.json());
      refreshHistory();
    } catch (_) {
      setBackendStreamState("Disconnected", "Offline", "is-offline");
    }
  }, 1000);
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  try {
    const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws.onopen = () => {
      setBackendStreamState("Connected (WebSocket Live)", "Live", "is-live");
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    };
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "telemetry") {
          if (msg.status) updateStatus(msg.status);
          if (msg.reading) updateCounters(msg.reading);
          if (msg.prediction) updatePrediction(msg.prediction);
          if (msg.history_updated) refreshHistory();
        }
      } catch (_) {}
    };
    ws.onclose = () => {
      setBackendStreamState("Reconnecting (HTTP Polling)", "Polling", "is-polling");
      startPolling();
      setTimeout(connectWebSocket, 3000);
    };
  } catch (_) {
    setBackendStreamState("Reconnecting (HTTP Polling)", "Polling", "is-polling");
    startPolling();
  }
}

/* ==========================================================================
   Initialization & Event Wiring
   ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
  updateWaveformLegend();
  scheduleWaveformRender();

  window.addEventListener("resize", scheduleWaveformRender);

  // Waveform channel tabs
  document.querySelectorAll("[data-wave-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      waveMode = btn.dataset.waveMode || "accel";
      document.querySelectorAll("[data-wave-mode]").forEach((el) => {
        const active = el === btn;
        el.classList.toggle("is-active", active);
        el.setAttribute("aria-selected", String(active));
      });
      updateWaveformLegend();
      scheduleWaveformRender();
    });
  });

  // History filter tabs
  document.querySelectorAll("[data-history-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      historyFilter = btn.dataset.historyFilter || "all";
      document.querySelectorAll("[data-history-filter]").forEach((el) => {
        const active = el === btn;
        el.classList.toggle("is-active", active);
        el.setAttribute("aria-selected", String(active));
      });
      renderHistory(allHistoryItems);
    });
  });

  $("export-csv-btn").addEventListener("click", exportHistoryCsv);
  $("audio-toggle-btn").addEventListener("click", toggleAudio);

  // Drawer interactions
  $("drawer-toggle-btn").addEventListener("click", (e) => openDrawer(e.currentTarget));
  $("footer-open-drawer-btn").addEventListener("click", (e) => openDrawer(e.currentTarget));
  $("drawer-close-btn").addEventListener("click", closeDrawer);
  $("drawer-backdrop").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("hardware-drawer").classList.contains("is-open")) {
      closeDrawer();
    }
  });

  // Backend & ESP32 actions
  refreshPorts();
  refreshHistory();
  connectWebSocket();

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshHistory();
  });
  $("refresh-ports-btn").addEventListener("click", refreshPorts);
  $("btn-connect").addEventListener("click", connectEsp32);
  $("btn-disconnect").addEventListener("click", disconnectEsp32);
  $("acknowledge-btn").addEventListener("click", acknowledgeFall);
  $("banner-acknowledge-btn").addEventListener("click", acknowledgeFall);
});
