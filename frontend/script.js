"use strict";

const MAX_POINTS = 90;
let activeSeries = "accel";
let sensorChart = null;
let ws = null;
let pollTimer = null;
let lastHistoryRefresh = 0;

const chartBuffer = {
  labels: [],
  ax: [], ay: [], az: [],
  gx: [], gy: [], gz: [],
};

function fmtTime(isoStr) {
  if (!isoStr) return "--:--:--";
  const d = new Date(isoStr);
  return Number.isNaN(d.getTime()) ? isoStr : d.toLocaleTimeString();
}

function initChart() {
  const canvas = document.getElementById("sensor-chart");
  const fallback = document.getElementById("chart-fallback");
  if (!canvas || typeof window.Chart === "undefined") {
    if (fallback) fallback.classList.remove("hidden");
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
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "top", align: "end", labels: { boxWidth: 12, color: "#263238" } },
      },
      scales: {
        x: { display: false },
        y: {
          grid: { color: "#EEF2F6" },
          ticks: { color: "#5A6670", font: { size: 11 } },
        },
      },
    },
  });
}

function pushChartSample(reading) {
  chartBuffer.labels.push(fmtTime(reading.timestamp));
  chartBuffer.ax.push(reading.ax);
  chartBuffer.ay.push(reading.ay);
  chartBuffer.az.push(reading.az);
  chartBuffer.gx.push(reading.gx);
  chartBuffer.gy.push(reading.gy);
  chartBuffer.gz.push(reading.gz);

  if (chartBuffer.labels.length > MAX_POINTS) {
    Object.values(chartBuffer).forEach((arr) => arr.shift());
  }
  syncChartDatasets();
}

function syncChartDatasets() {
  if (!sensorChart) return;
  sensorChart.data.labels = chartBuffer.labels;
  if (activeSeries === "accel") {
    sensorChart.data.datasets[0].label = "Accel X (g)";
    sensorChart.data.datasets[1].label = "Accel Y (g)";
    sensorChart.data.datasets[2].label = "Accel Z (g)";
    sensorChart.data.datasets[0].data = chartBuffer.ax;
    sensorChart.data.datasets[1].data = chartBuffer.ay;
    sensorChart.data.datasets[2].data = chartBuffer.az;
  } else {
    sensorChart.data.datasets[0].label = "Gyro X (rad/s)";
    sensorChart.data.datasets[1].label = "Gyro Y (rad/s)";
    sensorChart.data.datasets[2].label = "Gyro Z (rad/s)";
    sensorChart.data.datasets[0].data = chartBuffer.gx;
    sensorChart.data.datasets[1].data = chartBuffer.gy;
    sensorChart.data.datasets[2].data = chartBuffer.gz;
  }
  sensorChart.update("none");
}

function updateReadingUI(reading) {
  if (!reading) return;
  document.getElementById("val-ax").textContent = Number(reading.ax).toFixed(3);
  document.getElementById("val-ay").textContent = Number(reading.ay).toFixed(3);
  document.getElementById("val-az").textContent = Number(reading.az).toFixed(3);
  document.getElementById("val-gx").textContent = Number(reading.gx).toFixed(3);
  document.getElementById("val-gy").textContent = Number(reading.gy).toFixed(3);
  document.getElementById("val-gz").textContent = Number(reading.gz).toFixed(3);
  pushChartSample(reading);
}

function updatePredictionUI(pred) {
  if (!pred) return;
  const actEl = document.getElementById("current-activity");
  const confEl = document.getElementById("activity-confidence");
  const fillEl = document.getElementById("confidence-fill");
  const trackEl = document.getElementById("confidence-track");
  const tsEl = document.getElementById("activity-timestamp");
  const noteEl = document.getElementById("activity-mode-note");

  actEl.textContent = pred.activity || "Initializing...";
  const pct = Math.round((Number(pred.confidence) || 0) * 100);
  confEl.textContent = `${pct}%`;
  fillEl.style.width = `${pct}%`;
  trackEl.setAttribute("aria-valuenow", String(pct));
  tsEl.textContent = `Updated ${fmtTime(pred.timestamp)}`;
  noteEl.textContent = pred.simulated ? "Simulated (DEMO)" : "Live Sensor";

  const fallCard = document.getElementById("fall-card");
  const iconWrap = document.getElementById("fall-icon-wrap");
  const fallLabel = document.getElementById("fall-status-label");
  const fallDesc = document.getElementById("fall-status-desc");
  const fallProbPill = document.getElementById("fall-prob-pill");
  const ackBtn = document.getElementById("acknowledge-btn");
  const alertRegion = document.getElementById("fall-alert-region");

  const probPct = ((Number(pred.fall_probability) || 0) * 100).toFixed(1);
  fallProbPill.textContent = `Risk: ${probPct}%`;

  const isAlert = Boolean(pred.fall_detected || pred.active_fall_alert);
  if (isAlert) {
    fallCard.classList.add("is-fall-alert");
    iconWrap.className = "fall-icon-wrap status-danger";
    fallLabel.textContent = "Possible Fall Detected";
    fallLabel.classList.add("danger-text");
    fallDesc.textContent = pred.simulated
      ? "Simulated fall event detected. Review and acknowledge to clear banner."
      : "High-impact fall signature detected. Check user immediately.";
    ackBtn.classList.remove("hidden");
    alertRegion.setAttribute("role", "alert");
  } else {
    fallCard.classList.remove("is-fall-alert");
    iconWrap.className = "fall-icon-wrap status-normal";
    fallLabel.textContent = "Normal";
    fallLabel.classList.remove("danger-text");
    fallDesc.textContent = "No fall signature detected in the current motion window.";
    ackBtn.classList.add("hidden");
    alertRegion.setAttribute("role", "status");
  }
}

function updateStatusUI(status) {
  if (!status) return;
  const isDemo = Boolean(status.simulated || status.mode === "DEMO");

  const pill = document.getElementById("mode-pill");
  pill.textContent = isDemo ? "DEMO MODE (Simulated)" : "LIVE HARDWARE";
  pill.className = isDemo ? "pill pill-demo" : "pill pill-live";

  const hwDot = document.getElementById("hw-dot");
  const hwText = document.getElementById("hw-status-text");
  if (isDemo) {
    hwDot.className = "status-dot dot-warning";
    hwText.textContent = "Simulated Input";
  } else if (status.hardware_connected) {
    hwDot.className = "status-dot dot-success";
    hwText.textContent = `ESP32 Connected (${status.port || "USB"})`;
  } else {
    hwDot.className = "status-dot dot-danger";
    hwText.textContent = "Hardware Disconnected";
  }

  document.getElementById("buffer-pill").textContent =
    `Window: ${status.buffer_fill || 0}/${status.window_size || 128}`;
  document.getElementById("sys-activity-model").textContent =
    status.activity_model_loaded
      ? `${status.activity_model_name} (Loaded)`
      : "Not Loaded";
  document.getElementById("sys-fall-model").textContent =
    `${status.fall_model_name} (${status.fall_model_loaded ? "ML" : "Biomechanical"})`;
  document.getElementById("sys-hardware").textContent = isDemo
    ? "Not Active (DEMO Mode)"
    : status.hardware_connected
      ? `Connected on ${status.port}`
      : status.last_error || "Disconnected";
  document.getElementById("sys-mode").textContent = isDemo
    ? "DEMO (Simulated)"
    : "LIVE (USB Serial)";

  const demoPanel = document.getElementById("demo-controls");
  demoPanel.classList.toggle("hidden", !isDemo);

  const btnDemo = document.getElementById("btn-mode-demo");
  const btnLive = document.getElementById("btn-mode-live");
  btnDemo.className = isDemo ? "btn btn-primary" : "btn btn-secondary";
  btnLive.className = !isDemo ? "btn btn-primary" : "btn btn-secondary";

  if (status.demo_scenario) {
    document.querySelectorAll("[data-scenario]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.scenario === status.demo_scenario);
    });
  }
}

function renderHistory(items) {
  const list = document.getElementById("history-list");
  const countEl = document.getElementById("history-count");
  countEl.textContent = `${items.length} events`;

  if (!items.length) {
    list.innerHTML = '<li class="history-empty">Waiting for first prediction...</li>';
    return;
  }

  list.innerHTML = items
    .map((item) => {
      const pct = Math.round((Number(item.confidence) || 0) * 100);
      const isFall = Boolean(item.fall_detected || item.is_alert_event);
      const modeCls = item.mode === "LIVE" ? "live" : "demo";
      return `
        <li class="history-item ${isFall ? "is-fall" : ""}">
          <div class="history-left">
            <span class="history-activity">${escapeHtml(item.activity)}</span>
            <span class="history-time tabular-value">${fmtTime(item.timestamp)}</span>
          </div>
          <div class="history-right">
            <span class="tabular-value label-sm">${pct}%</span>
            <span class="mode-tag ${modeCls}">${escapeHtml(item.mode)}</span>
          </div>
        </li>
      `;
    })
    .join("");
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function fetchHistory() {
  try {
    const res = await fetch("/api/history?limit=25");
    if (!res.ok) return;
    const data = await res.json();
    renderHistory(data.items || []);
  } catch (_) {
    // Ignore transient network errors
  }
}

async function refreshPorts() {
  const select = document.getElementById("port-select");
  try {
    const res = await fetch("/api/ports");
    if (!res.ok) return;
    const data = await res.json();
    const ports = data.ports || [];
    const currentVal = select.value;
    select.innerHTML = '<option value="">Auto-detect serial port</option>';
    ports.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.device;
      opt.textContent = `${p.device} — ${p.description || "USB Serial"}`;
      select.appendChild(opt);
    });
    if (currentVal) select.value = currentVal;
  } catch (_) {
    // Ignore
  }
}

async function switchMode(mode) {
  const feedback = document.getElementById("control-feedback");
  const port = document.getElementById("port-select").value || null;
  feedback.textContent = `Switching to ${mode} mode...`;
  try {
    const res = await fetch("/api/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, port }),
    });
    const data = await res.json();
    if (!res.ok) {
      feedback.textContent = data.detail || "Could not switch mode.";
      return;
    }
    updateStatusUI(data);
    feedback.textContent =
      mode === "DEMO"
        ? "Running in DEMO MODE (simulated data)."
        : data.hardware_connected
          ? `Connected to ESP32 on ${data.port}.`
          : data.last_error || "Waiting for ESP32 serial frames...";
  } catch (_) {
    feedback.textContent = "Backend request failed.";
  }
}

async function setDemoScenario(scenario) {
  const feedback = document.getElementById("control-feedback");
  try {
    const res = await fetch("/api/demo/scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario }),
    });
    if (res.ok) {
      feedback.textContent = `Demo scenario set to: ${scenario} (collecting 128-sample window...)`;
      document.querySelectorAll("[data-scenario]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.scenario === scenario);
      });
    }
  } catch (_) {
    feedback.textContent = "Failed to change demo scenario.";
  }
}

async function acknowledgeFall() {
  try {
    const res = await fetch("/api/fall/acknowledge", { method: "POST" });
    if (res.ok) {
      const pred = await res.json();
      updatePredictionUI(pred);
    }
  } catch (_) {
    // Ignore
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}/ws`;
  const backendEl = document.getElementById("sys-backend");

  try {
    ws = new WebSocket(url);
  } catch (_) {
    startPollingFallback();
    return;
  }

  ws.onopen = () => {
    backendEl.textContent = "Connected (WebSocket Live)";
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  };

  ws.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.type === "telemetry") {
        updateReadingUI(msg.reading);
        updatePredictionUI(msg.prediction);
        updateStatusUI(msg.status);
        const now = Date.now();
        if (msg.history_updated || now - lastHistoryRefresh > 3000) {
          lastHistoryRefresh = now;
          fetchHistory();
        }
      }
    } catch (_) {
      // Ignore malformed frame
    }
  };

  ws.onclose = () => {
    backendEl.textContent = "Reconnecting (HTTP Polling)";
    startPollingFallback();
    setTimeout(connectWebSocket, 3000);
  };
}

function startPollingFallback() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const [sRes, rRes, pRes] = await Promise.all([
        fetch("/api/status"),
        fetch("/api/current-reading"),
        fetch("/api/prediction"),
      ]);
      if (sRes.ok) updateStatusUI(await sRes.json());
      if (rRes.ok) updateReadingUI(await rRes.json());
      if (pRes.ok) updatePredictionUI(await pRes.json());
      fetchHistory();
    } catch (_) {
      document.getElementById("sys-backend").textContent = "Disconnected";
    }
  }, 1000);
}

document.addEventListener("DOMContentLoaded", () => {
  initChart();
  refreshPorts();
  fetchHistory();
  connectWebSocket();

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSeries = btn.dataset.series;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const isSel = b === btn;
        b.classList.toggle("active", isSel);
        b.setAttribute("aria-selected", String(isSel));
      });
      syncChartDatasets();
    });
  });

  document.getElementById("refresh-ports-btn").addEventListener("click", refreshPorts);
  document.getElementById("btn-mode-demo").addEventListener("click", () => switchMode("DEMO"));
  document.getElementById("btn-mode-live").addEventListener("click", () => switchMode("LIVE"));
  document.getElementById("acknowledge-btn").addEventListener("click", acknowledgeFall);

  document.querySelectorAll("[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => setDemoScenario(btn.dataset.scenario));
  });
});
