/* Grafik halaman Model Comparison (data dari hasil evaluasi asli). */
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("chart-data").textContent);
  const colors = { custom_cnn: "#a8834a", densenet121: "#1f3d2f" };
  Chart.defaults.font.family = "Figtree, system-ui, sans-serif";
  Chart.defaults.color = "#46524a";

  const bar = document.getElementById("metric-chart");
  if (bar) {
    new Chart(bar, {
      type: "bar",
      data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
        datasets: Object.entries(data).map(([key, m]) => ({
          label: m.name, data: m.metrics.map((v) => +(v * 100).toFixed(2)), backgroundColor: colors[key],
        })),
      },
      options: { maintainAspectRatio: false, scales: { y: { min: 0, max: 100, title: { display: true, text: "%" } } } },
    });
  }

  document.querySelectorAll("canvas[data-history]").forEach((canvas) => {
    const history = data[canvas.dataset.history].history;
    const metric = canvas.dataset.metric;
    const title = metric === "accuracy" ? "Accuracy" : "Loss";
    new Chart(canvas, {
      type: "line",
      data: {
        labels: history[metric].map((_, i) => i + 1),
        datasets: [
          { label: `Training ${title}`, data: history[metric], borderColor: "#1f3d2f", backgroundColor: "#1f3d2f" },
          { label: `Validation ${title}`, data: history[`val_${metric}`], borderColor: "#a8834a", backgroundColor: "#a8834a", borderDash: [6, 4] },
        ],
      },
      options: {
        maintainAspectRatio: false,
        plugins: { subtitle: { display: !!history.fine_tune_start, text: `Fine-tuning mulai epoch ${history.fine_tune_start}` } },
        scales: { x: { title: { display: true, text: "Epoch" } } },
      },
    });
  });
})();
