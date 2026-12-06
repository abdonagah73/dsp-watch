"use strict";

/* ==================== 1. Helpers ==================== */
const MAX_POINTS = 90;
let activeSeries = "accel";
let sensorChart = null;
let pollTimer = null;
const chartBuf = { labels: [], ax: [], ay: [], az: [], gx: [], gy: [], gz: [] };

const $ = (id) => document.getElementById(id);
const fmtTime = (iso) => {
  if (!iso) return "--:--:--";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString();
};
const escapeHtml = (str) =>
  String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/* ==================== 2. Live Chart ==================== */
function initChart() {
  const canvas = $("sensor-chart");
  if (!canvas || typeof window.Chart === "undefined") {
    $("chart-fallback").classList.remove("hidden");
    return;
  }
  sensorChart = new window.Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        { label: "X", data: [], borderColor: "#527A78", borderWidth: 1.8, pointRadius: 0, tension: 0.2 },
        { label: "Y", data: [], borderColor: "#D9A441", borderWidth: 1.8, pointRadius: 0, tension: 0.2 },
        { label: "Z", data: [], borderColor: "#5A9B78", borderWidth: 1.8, pointRadius: 0, tension: 0.2 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { position: "top", align: "end", labels: { boxWidth: 12, color: "#263238" } } },
      scales: { x: { display: false }, y: { grid: { color: "#EEF2F6" }, ticks: { color: "#5A6670", font: { size: 11 } } } },
    },
  });
}

function syncChart() {
  if (!sensorChart) return;
  const ds = sensorChart.data.datasets;
  const isAcc = activeSeries === "accel";
  sensorChart.data.labels = chartBuf.labels;
  ds[0].label = isAcc ? "Accel X (g)" : "Gyro X (rad/s)";
  ds[1].label = isAcc ? "Accel Y (g)" : "Gyro Y (rad/s)";
  ds[2].label = isAcc ? "Accel Z (g)" : "Gyro Z (rad/s)";
  ds[0].data = isAcc ? chartBuf.ax : chartBuf.gx;
  ds[1].data = isAcc ? chartBuf.ay : chartBuf.gy;
  ds[2].data = isAcc ? chartBuf.az : chartBuf.gz;
  sensorChart.update("none");
}

/* ==================== 3. Render Dashboard UI ==================== */
function updateReading(r) {
  if (!r) return;
  ["ax", "ay", "az", "gx", "gy", "gz"].forEach((k) => {
    $(`val-${k}`).textContent = Number(r[k]).toFixed(3);
  });
  chartBuf.labels.push(fmtTime(r.timestamp));
  ["ax", "ay", "az", "gx", "gy", "gz"].forEach((k) => chartBuf[k].push(r[k]));
  if (chartBuf.labels.length > MAX_POINTS) Object.values(chartBuf).forEach((a) => a.shift());
  if (!document.hidden) syncChart();
}

function updatePrediction(p) {
  if (!p) return;
  const pct = Math.round((Number(p.confidence) || 0) * 100);
  $("current-activity").textContent = p.activity || "Initializing...";
  $("activity-confidence").textContent = `${pct}%`;
  $("confidence-fill").style.width = `${pct}%`;
  $("confidence-track").setAttribute("aria-valuenow", String(pct));
  $("activity-timestamp").textContent = `Updated ${fmtTime(p.timestamp)}`;
  $("activity-mode-note").textContent = p.simulated ? "Simulated (DEMO)" : "Live Sensor";
  $("fall-prob-pill").textContent = `Risk: ${((Number(p.fall_probability) || 0) * 100).toFixed(1)}%`;

  const isAlert = p.fall_status === "Possible Fall Detected";
  $("fall-card").classList.toggle("is-fall-alert", isAlert);
  $("fall-icon-wrap").className = isAlert ? "fall-icon-wrap status-danger" : "fall-icon-wrap status-normal";
  $("fall-status-label").textContent = isAlert ? "Possible Fall Detected" : "Normal";
  $("fall-status-label").classList.toggle("danger-text", isAlert);
  $("fall-status-desc").textContent = isAlert
    ? (p.simulated ? "Simulated fall detected. Click Acknowledge to clear." : "High-impact fall signature detected. Check user immediately.")
    : "No fall signature detected in the current motion window.";
  $("acknowledge-btn").classList.toggle("hidden", !isAlert);
  $("fall-alert-region").setAttribute("role", isAlert ? "alert" : "status");
}

function updateStatus(s) {
  if (!s) return;
  const isDemo = Boolean(s.simulated || s.mode === "DEMO");
  $("mode-pill").textContent = isDemo ? "DEMO MODE (Simulated)" : "LIVE HARDWARE";
  $("mode-pill").className = isDemo ? "pill pill-demo" : "pill pill-live";

  $("hw-dot").className = isDemo ? "status-dot dot-warning" : (s.hardware_connected ? "status-dot dot-success" : "status-dot dot-danger");
  $("hw-status-text").textContent = isDemo ? "Simulated Input" : (s.hardware_connected ? `ESP32 (${s.port || "USB"})` : "Hardware Disconnected");

  $("buffer-pill").textContent = `Window: ${s.buffer_fill || 0}/${s.window_size || 128}`;
  $("sys-activity-model").textContent = s.activity_model_loaded ? `${s.activity_model_name} (Loaded)` : "Not Loaded";
  $("sys-fall-model").textContent = `${s.fall_model_name} (${s.fall_model_loaded ? "ML" : "Biomechanical"})`;
  $("sys-hardware").textContent = isDemo ? "Not Active (DEMO Mode)" : (s.hardware_connected ? `Connected on ${s.port}` : (s.last_error || "Disconnected"));
  $("sys-mode").textContent = isDemo ? "DEMO (Simulated)" : "LIVE (USB Serial)";

  $("demo-controls").classList.toggle("hidden", !isDemo);
  $("btn-mode-demo").className = isDemo ? "btn btn-primary" : "btn btn-secondary";
  $("btn-mode-live").className = !isDemo ? "btn btn-primary" : "btn btn-secondary";

  if (s.demo_scenario) {
    document.querySelectorAll("[data-scenario]").forEach((b) => b.classList.toggle("active", b.dataset.scenario === s.demo_scenario));
  }
}

function renderHistory(items) {
  $("history-count").textContent = `${items.length} events`;
  $("history-list").innerHTML = items.length
    ? items.map((it) => {
        const isFall = Boolean(it.fall_detected || it.is_alert_event);
        return `
          <li class="history-item ${isFall ? "is-fall" : ""}">
            <div class="history-left">
              <span class="history-activity">${escapeHtml(it.activity)}</span>
              <span class="history-time tabular-value">${fmtTime(it.timestamp)}</span>
            </div>
            <div class="history-right">
              <span class="tabular-value label-sm">${Math.round((Number(it.confidence) || 0) * 100)}%</span>
              <span class="mode-tag ${it.mode === "LIVE" ? "live" : "demo"}">${escapeHtml(it.mode)}</span>
            </div>
          </li>`;
      }).join("")
    : '<li class="history-empty">Waiting for first prediction...</li>';
}

/* ==================== 4. API Controls ==================== */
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
    select.innerHTML = '<option value="">Auto-detect serial port</option>';
    ((await res.json()).ports || []).forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.device;
      opt.textContent = `${p.device} — ${p.description || "USB Serial"}`;
      select.appendChild(opt);
    });
    if (prev) select.value = prev;
  } catch (_) {}
}

async function switchMode(mode) {
  const port = $("port-select").value || null;
  $("control-feedback").textContent = `Switching to ${mode}...`;
  try {
    const res = await fetch("/api/mode", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode, port }),
    });
    const data = await res.json();
    if (!res.ok) { $("control-feedback").textContent = data.detail || "Mode switch failed."; return; }
    updateStatus(data);
    $("control-feedback").textContent = mode === "DEMO" ? "Running in DEMO MODE (simulated)." : (data.hardware_connected ? `Connected on ${data.port}.` : (data.last_error || "Waiting for ESP32..."));
  } catch (_) { $("control-feedback").textContent = "Backend request failed."; }
}

async function setScenario(scenario) {
  try {
    const res = await fetch("/api/demo/scenario", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scenario }),
    });
    if (res.ok) {
      $("control-feedback").textContent = `Demo scenario: ${scenario} (buffering 128 samples...)`;
      document.querySelectorAll("[data-scenario]").forEach((b) => b.classList.toggle("active", b.dataset.scenario === scenario));
    }
  } catch (_) {}
}

/* ==================== 5. WebSocket & Polling ==================== */
function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    if (document.hidden) return;
    try {
      const [s, r, p] = await Promise.all([fetch("/api/status"), fetch("/api/current-reading"), fetch("/api/prediction")]);
      if (s.ok) updateStatus(await s.json());
      if (r.ok) updateReading(await r.json());
      if (p.ok) updatePrediction(await p.json());
      refreshHistory();
    } catch (_) { $("sys-backend").textContent = "Disconnected"; }
  }, 1000);
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  try {
    const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws.onopen = () => {
      $("sys-backend").textContent = "Connected (WebSocket Live)";
      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "telemetry") {
        updateReading(msg.reading);
        updatePrediction(msg.prediction);
        updateStatus(msg.status);
        if (msg.history_updated) refreshHistory();
      }
    };
    ws.onclose = () => {
      $("sys-backend").textContent = "Reconnecting (HTTP Polling)";
      startPolling();
      setTimeout(connectWebSocket, 3000);
    };
  } catch (_) { startPolling(); }
}

document.addEventListener("DOMContentLoaded", () => {
  initChart();
  refreshPorts();
  refreshHistory();
  connectWebSocket();

  document.addEventListener("visibilitychange", () => { if (!document.hidden) { syncChart(); refreshHistory(); } });
  document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => {
    activeSeries = btn.dataset.series;
    document.querySelectorAll(".tab-btn").forEach((b) => { b.classList.toggle("active", b === btn); b.setAttribute("aria-selected", String(b === btn)); });
    syncChart();
  }));
  $("refresh-ports-btn").addEventListener("click", refreshPorts);
  $("btn-mode-demo").addEventListener("click", () => switchMode("DEMO"));
  $("btn-mode-live").addEventListener("click", () => switchMode("LIVE"));
  $("acknowledge-btn").addEventListener("click", async () => {
    const res = await fetch("/api/fall/acknowledge", { method: "POST" });
    if (res.ok) updatePrediction(await res.json());
  });
  document.querySelectorAll("[data-scenario]").forEach((btn) => btn.addEventListener("click", () => setScenario(btn.dataset.scenario)));
});
