/** DOM rendering helpers for Guardian dashboard cards and history. */

export function fmtTime(isoStr) {
  if (!isoStr) return "--:--:--";
  const d = new Date(isoStr);
  return Number.isNaN(d.getTime()) ? isoStr : d.toLocaleTimeString();
}

export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function updateReadingValues(reading) {
  if (!reading) return;
  document.getElementById("val-ax").textContent = Number(reading.ax).toFixed(3);
  document.getElementById("val-ay").textContent = Number(reading.ay).toFixed(3);
  document.getElementById("val-az").textContent = Number(reading.az).toFixed(3);
  document.getElementById("val-gx").textContent = Number(reading.gx).toFixed(3);
  document.getElementById("val-gy").textContent = Number(reading.gy).toFixed(3);
  document.getElementById("val-gz").textContent = Number(reading.gz).toFixed(3);
}

export function updatePredictionUI(pred) {
  if (!pred) return;
  document.getElementById("current-activity").textContent = pred.activity || "Initializing...";
  const pct = Math.round((Number(pred.confidence) || 0) * 100);
  document.getElementById("activity-confidence").textContent = `${pct}%`;
  document.getElementById("confidence-fill").style.width = `${pct}%`;
  document.getElementById("confidence-track").setAttribute("aria-valuenow", String(pct));
  document.getElementById("activity-timestamp").textContent = `Updated ${fmtTime(pred.timestamp)}`;
  document.getElementById("activity-mode-note").textContent = pred.simulated
    ? "Simulated (DEMO)"
    : "Live Sensor";

  const fallCard = document.getElementById("fall-card");
  const iconWrap = document.getElementById("fall-icon-wrap");
  const fallLabel = document.getElementById("fall-status-label");
  const fallDesc = document.getElementById("fall-status-desc");
  const ackBtn = document.getElementById("acknowledge-btn");
  const alertRegion = document.getElementById("fall-alert-region");

  const probPct = ((Number(pred.fall_probability) || 0) * 100).toFixed(1);
  document.getElementById("fall-prob-pill").textContent = `Risk: ${probPct}%`;

  const isAlert = pred.fall_status === "Possible Fall Detected";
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

export function updateStatusUI(status) {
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
  document.getElementById("sys-activity-model").textContent = status.activity_model_loaded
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

  document.getElementById("demo-controls").classList.toggle("hidden", !isDemo);
  document.getElementById("btn-mode-demo").className = isDemo ? "btn btn-primary" : "btn btn-secondary";
  document.getElementById("btn-mode-live").className = !isDemo ? "btn btn-primary" : "btn btn-secondary";

  if (status.demo_scenario) {
    document.querySelectorAll("[data-scenario]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.scenario === status.demo_scenario);
    });
  }
}

export function renderHistory(items) {
  const list = document.getElementById("history-list");
  document.getElementById("history-count").textContent = `${items.length} events`;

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

export function populatePortsSelect(ports) {
  const select = document.getElementById("port-select");
  const currentVal = select.value;
  select.innerHTML = '<option value="">Auto-detect serial port</option>';
  ports.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.device;
    opt.textContent = `${p.device} — ${p.description || "USB Serial"}`;
    select.appendChild(opt);
  });
  if (currentVal) select.value = currentVal;
}
