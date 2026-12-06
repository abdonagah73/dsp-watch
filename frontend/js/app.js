/** Main bootstrap controller for the Guardian single-page dashboard. */

import {
  createTelemetrySocket,
  fetchHistory,
  fetchPorts,
  fetchTelemetrySnapshot,
  postAcknowledgeFall,
  postDemoScenario,
  postMode,
} from "./api.js";
import { SensorChart } from "./chart.js";
import {
  fmtTime,
  populatePortsSelect,
  renderHistory,
  updatePredictionUI,
  updateReadingValues,
  updateStatusUI,
} from "./ui.js";

const chart = new SensorChart("sensor-chart", "chart-fallback");
let pollTimer = null;

async function refreshHistory() {
  if (document.hidden) return;
  try {
    const items = await fetchHistory(25);
    if (items) renderHistory(items);
  } catch (_) {
    // Ignore transient network errors
  }
}

async function refreshPorts() {
  try {
    const ports = await fetchPorts();
    populatePortsSelect(ports);
  } catch (_) {
    // Ignore
  }
}

function handleTelemetry(msg) {
  if (msg.reading) {
    updateReadingValues(msg.reading);
    chart.pushSample(msg.reading, fmtTime(msg.reading.timestamp));
  }
  updatePredictionUI(msg.prediction);
  updateStatusUI(msg.status);
  if (msg.history_updated) {
    refreshHistory();
  }
}

function startPollingFallback() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    if (document.hidden) return;
    try {
      const snap = await fetchTelemetrySnapshot();
      if (snap.status) updateStatusUI(snap.status);
      if (snap.reading) {
        updateReadingValues(snap.reading);
        chart.pushSample(snap.reading, fmtTime(snap.reading.timestamp));
      }
      if (snap.prediction) updatePredictionUI(snap.prediction);
      refreshHistory();
    } catch (_) {
      document.getElementById("sys-backend").textContent = "Disconnected";
    }
  }, 1000);
}

function connectSocket() {
  const backendEl = document.getElementById("sys-backend");
  try {
    createTelemetrySocket({
      onOpen: () => {
        backendEl.textContent = "Connected (WebSocket Live)";
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      },
      onTelemetry: handleTelemetry,
      onClose: () => {
        backendEl.textContent = "Reconnecting (HTTP Polling)";
        startPollingFallback();
        setTimeout(connectSocket, 3000);
      },
    });
  } catch (_) {
    startPollingFallback();
  }
}

async function handleModeSwitch(mode) {
  const feedback = document.getElementById("control-feedback");
  const port = document.getElementById("port-select").value || null;
  feedback.textContent = `Switching to ${mode} mode...`;
  try {
    const { ok, data } = await postMode(mode, port);
    if (!ok) {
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

async function handleDemoScenario(scenario) {
  const feedback = document.getElementById("control-feedback");
  try {
    if (await postDemoScenario(scenario)) {
      feedback.textContent = `Demo scenario set to: ${scenario} (collecting 128-sample window...)`;
      document.querySelectorAll("[data-scenario]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.scenario === scenario);
      });
    }
  } catch (_) {
    feedback.textContent = "Failed to change demo scenario.";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  chart.init();
  refreshPorts();
  refreshHistory();
  connectSocket();

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      chart.sync();
      refreshHistory();
    }
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const isSel = b === btn;
        b.classList.toggle("active", isSel);
        b.setAttribute("aria-selected", String(isSel));
      });
      chart.setSeries(btn.dataset.series);
    });
  });

  document.getElementById("refresh-ports-btn").addEventListener("click", refreshPorts);
  document.getElementById("btn-mode-demo").addEventListener("click", () => handleModeSwitch("DEMO"));
  document.getElementById("btn-mode-live").addEventListener("click", () => handleModeSwitch("LIVE"));
  document.getElementById("acknowledge-btn").addEventListener("click", async () => {
    const pred = await postAcknowledgeFall();
    if (pred) updatePredictionUI(pred);
  });

  document.querySelectorAll("[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => handleDemoScenario(btn.dataset.scenario));
  });
});
