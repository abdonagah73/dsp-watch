"use strict";

const $ = (id) => document.getElementById(id);
let pollTimer = null;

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

function updateCounters(r) {
  if (!r) return;
  ["ax", "ay", "az", "gx", "gy", "gz"].forEach((k) => {
    $(`val-${k}`).textContent = Number(r[k] || 0).toFixed(3);
  });
  $("val-acc-mag").innerHTML = `${Number(r.acc_mag || 0).toFixed(3)} <small>g</small>`;
  $("val-gyro-mag").innerHTML = `${Number(r.gyro_mag || 0).toFixed(3)} <small>rad/s</small>`;
  $("val-samples-count").textContent = String(r.samples_received || 0);
}

function updatePrediction(p) {
  if (!p) return;
  const pct = Math.round((Number(p.confidence) || 0) * 100);
  $("current-activity").textContent = p.activity || "Waiting for ESP32";
  $("activity-confidence").textContent = p.timestamp ? `${pct}%` : "--%";
  $("confidence-fill").style.width = `${pct}%`;
  $("confidence-track").setAttribute("aria-valuenow", String(pct));
  $("activity-timestamp").textContent = p.timestamp
    ? `Updated ${fmtTime(p.timestamp)}`
    : "Connect ESP32 to begin classification.";

  $("val-buffer-count").textContent = `${p.buffer_fill || 0} / ${p.window_size || 128}`;
  $("fall-prob-pill").textContent = `Risk: ${((Number(p.fall_probability) || 0) * 100).toFixed(1)}%`;

  const isAlert = p.fall_status === "Possible Fall Detected";
  $("fall-card").classList.toggle("is-fall-alert", isAlert);
  $("fall-icon-wrap").className = isAlert ? "fall-icon-wrap status-danger" : "fall-icon-wrap status-normal";
  $("fall-status-label").textContent = isAlert ? "Possible Fall Detected" : "Normal";
  $("fall-status-label").classList.toggle("danger-text", isAlert);
  $("fall-status-desc").textContent = isAlert
    ? "High-impact fall signature detected from ESP32. Click Acknowledge to clear."
    : "No fall signature detected in the current motion window.";
  $("acknowledge-btn").classList.toggle("hidden", !isAlert);
  $("fall-alert-region").setAttribute("role", isAlert ? "alert" : "status");
}

function updateStatus(s) {
  if (!s) return;
  const connected = Boolean(s.hardware_connected);
  $("hw-dot").className = connected ? "status-dot dot-success" : "status-dot dot-danger";
  $("hw-status-text").textContent = connected
    ? `ESP32 Connected (${s.port || "USB"})`
    : "ESP32 Disconnected";

  $("sys-activity-model").textContent = s.activity_model_loaded
    ? `${s.activity_model_name} (Loaded)`
    : "Not Loaded";
  $("sys-fall-model").textContent = `${s.fall_model_name} (${s.fall_model_loaded ? "ML" : "Biomechanical"})`;
  $("sys-hardware").textContent = connected
    ? `Connected on ${s.port}`
    : (s.last_error || "Disconnected");
  $("val-samples-count").textContent = String(s.samples_received || 0);
  $("val-buffer-count").textContent = `${s.buffer_fill || 0} / ${s.window_size || 128}`;
}

function renderHistory(items) {
  $("history-count").textContent = `${items.length} events`;
  $("history-list").innerHTML = items.length
    ? items
        .map((it) => {
          const isFall = Boolean(it.fall_detected || it.is_alert_event);
          return `
            <li class="history-item ${isFall ? "is-fall" : ""}">
              <div class="history-left">
                <span class="history-activity">${escapeHtml(it.activity)}</span>
                <span class="history-time tabular-value">${fmtTime(it.timestamp)}</span>
              </div>
              <div class="history-right">
                <span class="tabular-value label-sm">${Math.round((Number(it.confidence) || 0) * 100)}%</span>
                <span class="mode-tag live">LIVE</span>
              </div>
            </li>`;
        })
        .join("")
    : '<li class="history-empty">No ESP32 predictions recorded yet.</li>';
}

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
      updateStatus(await res.json());
      updateCounters({ ax: 0, ay: 0, az: 0, gx: 0, gy: 0, gz: 0, acc_mag: 0, gyro_mag: 0, samples_received: 0 });
      $("control-feedback").textContent = "ESP32 disconnected.";
    }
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
      $("sys-backend").textContent = "Disconnected";
      $("sys-backend-pill").textContent = "Offline";
    }
  }, 1000);
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  try {
    const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws.onopen = () => {
      $("sys-backend").textContent = "Connected (WebSocket Live)";
      $("sys-backend-pill").textContent = "Live";
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "telemetry") {
        updateCounters(msg.reading);
        updatePrediction(msg.prediction);
        updateStatus(msg.status);
        if (msg.history_updated) refreshHistory();
      }
    };
    ws.onclose = () => {
      $("sys-backend").textContent = "Reconnecting (HTTP Polling)";
      $("sys-backend-pill").textContent = "Polling";
      startPolling();
      setTimeout(connectWebSocket, 3000);
    };
  } catch (_) {
    startPolling();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  refreshPorts();
  refreshHistory();
  connectWebSocket();

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshHistory();
  });
  $("refresh-ports-btn").addEventListener("click", refreshPorts);
  $("btn-connect").addEventListener("click", connectEsp32);
  $("btn-disconnect").addEventListener("click", disconnectEsp32);
  $("acknowledge-btn").addEventListener("click", async () => {
    const res = await fetch("/api/fall/acknowledge", { method: "POST" });
    if (res.ok) updatePrediction(await res.json());
  });
});
