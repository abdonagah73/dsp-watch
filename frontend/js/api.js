/** API and WebSocket client helpers for Guardian dashboard. */

export async function fetchHistory(limit = 25) {
  const res = await fetch(`/api/history?limit=${encodeURIComponent(limit)}`);
  if (!res.ok) return null;
  const data = await res.json();
  return data.items || [];
}

export async function fetchPorts() {
  const res = await fetch("/api/ports");
  if (!res.ok) return [];
  const data = await res.json();
  return data.ports || [];
}

export async function fetchTelemetrySnapshot() {
  const [sRes, rRes, pRes] = await Promise.all([
    fetch("/api/status"),
    fetch("/api/current-reading"),
    fetch("/api/prediction"),
  ]);
  return {
    status: sRes.ok ? await sRes.json() : null,
    reading: rRes.ok ? await rRes.json() : null,
    prediction: pRes.ok ? await pRes.json() : null,
  };
}

export async function postMode(mode, port) {
  const res = await fetch("/api/mode", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, port }),
  });
  const data = await res.json();
  return { ok: res.ok, data };
}

export async function postDemoScenario(scenario) {
  const res = await fetch("/api/demo/scenario", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario }),
  });
  return res.ok;
}

export async function postAcknowledgeFall() {
  const res = await fetch("/api/fall/acknowledge", { method: "POST" });
  return res.ok ? await res.json() : null;
}

export function createTelemetrySocket({ onOpen, onTelemetry, onClose }) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
  ws.onopen = onOpen;
  ws.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.type === "telemetry") {
        onTelemetry(msg);
      }
    } catch (_) {
      // Ignore malformed frames
    }
  };
  ws.onclose = onClose;
  return ws;
}
