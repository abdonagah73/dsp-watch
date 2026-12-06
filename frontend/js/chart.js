/** Live 6-axis Chart.js waveform controller with hidden-tab pause. */

const MAX_POINTS = 90;

export class SensorChart {
  constructor(canvasId, fallbackId) {
    this.canvas = document.getElementById(canvasId);
    this.fallback = document.getElementById(fallbackId);
    this.activeSeries = "accel";
    this.chart = null;
    this.buffer = {
      labels: [],
      ax: [], ay: [], az: [],
      gx: [], gy: [], gz: [],
    };
  }

  init() {
    if (!this.canvas || typeof window.Chart === "undefined") {
      if (this.fallback) this.fallback.classList.remove("hidden");
      return;
    }

    this.chart = new window.Chart(this.canvas.getContext("2d"), {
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

  setSeries(series) {
    this.activeSeries = series;
    this.sync();
  }

  pushSample(reading, label) {
    this.buffer.labels.push(label);
    this.buffer.ax.push(reading.ax);
    this.buffer.ay.push(reading.ay);
    this.buffer.az.push(reading.az);
    this.buffer.gx.push(reading.gx);
    this.buffer.gy.push(reading.gy);
    this.buffer.gz.push(reading.gz);

    if (this.buffer.labels.length > MAX_POINTS) {
      Object.values(this.buffer).forEach((arr) => arr.shift());
    }
    if (!document.hidden) {
      this.sync();
    }
  }

  sync() {
    if (!this.chart) return;
    this.chart.data.labels = this.buffer.labels;
    const ds = this.chart.data.datasets;
    if (this.activeSeries === "accel") {
      ds[0].label = "Accel X (g)";
      ds[1].label = "Accel Y (g)";
      ds[2].label = "Accel Z (g)";
      ds[0].data = this.buffer.ax;
      ds[1].data = this.buffer.ay;
      ds[2].data = this.buffer.az;
    } else {
      ds[0].label = "Gyro X (rad/s)";
      ds[1].label = "Gyro Y (rad/s)";
      ds[2].label = "Gyro Z (rad/s)";
      ds[0].data = this.buffer.gx;
      ds[1].data = this.buffer.gy;
      ds[2].data = this.buffer.gz;
    }
    this.chart.update("none");
  }
}
