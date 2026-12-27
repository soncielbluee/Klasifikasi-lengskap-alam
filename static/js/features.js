/* Image Quality Check, perbandingan dua model, dan status scanning. */
(function () {
  "use strict";
  const { $, send, showError, busy } = window.NatureLens;
  const panel = $("#quality");
  const ack = $('[data-field="ack"] input', panel);
  const steps = $("#scan-steps");          // hanya ada di halaman klasifikasi
  const compareButton = $("#compare");
  const compareBox = $("#compare-result");
  const zone = $("#dropzone");
  let file = null;
  let report = null;
  let running = false;
  let version = 0;
  const onCamera = !!$("#not-landscape");  // penyaring hanya untuk halaman Camera
  let rejected = false;

  const ready = () => !!file && !!report && !running && !rejected && (report.level !== "poor" || ack.checked);

  function refresh() {
    for (const button of [$("#predict"), compareButton]) if (button) button.disabled = !ready();
  }

  // done: jumlah langkah selesai; state: status langkah berikutnya.
  function progress(done, state) {
    if (!steps) return;
    steps.hidden = !file;
    [...steps.children].forEach((item, i) => {
      item.dataset.state = i < done ? "done" : i === done && state ? state : "";
    });
  }

  function clearOutput() {
    if (compareBox) compareBox.hidden = true;
    zone?.classList.remove("is-scanning");
  }

  function showReport(data) {
    panel.dataset.level = data.level;
    $('[data-field="title"]', panel).textContent = data.title;
    $('[data-field="checks"]', panel).replaceChildren(...data.checks.map((check) => {
      const li = document.createElement("li");
      li.textContent = `${check.name}: ${check.message} (${check.value})`;
      if (check.advice) {
        const tip = document.createElement("small");
        tip.textContent = check.advice;
        li.append(tip);
      }
      return li;
    }));
    $('[data-field="ack"]', panel).hidden = data.level !== "poor";
  }

  async function onFile(next) {
    const mine = ++version;
    file = next;
    report = null;
    ack.checked = false;
    rejected = false;
    if (onCamera) {
      $("#not-landscape").hidden = true;
      $("#filter-missing").hidden = true;
      busy(false);
    }
    panel.hidden = true;
    clearOutput();
    progress(1, "active");
    refresh();
    if (!file) return;
    try {
      if (onCamera) busy(true);
      const [data, scene] = await Promise.all([
        send("/quality-check", file, file.name),
        onCamera ? send("/landscape-check", file, file.name) : null,
      ]);
      if (mine !== version) return;
      report = data;
      showReport(data);
      if (scene) {
        busy(false);
        rejected = scene.available && !scene.is_landscape;
        $("#not-landscape").hidden = !rejected;
        $("#filter-missing").hidden = scene.available;
        if (rejected) $('[data-field="ack"]', panel).hidden = true;
      }
      panel.hidden = false;
      progress(2);
    } catch (err) {
      if (mine !== version) return;
      if (onCamera) busy(false);
      progress(1, "failed");
      showError(err.message);
    }
    refresh();
  }

  async function prepare(models) {
    const body = new FormData();
    body.append("models", models.join(","));
    const response = await fetch("/prepare-models", { method: "POST", body })
      .catch(() => { throw new Error("Server tidak bisa dihubungi. Pastikan python app.py masih berjalan."); });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || "Model gagal disiapkan.");
  }

  // Menjalankan prediksi sambil menampilkan status sesuai tahap yang benar-benar berjalan.
  async function run(task, models) {
    clearOutput();
    running = true;
    refresh();
    const mine = version;
    let stage = 2;
    try {
      if (!steps) return await task();
      zone.classList.add("is-scanning");
      progress(2, "active");
      await prepare(models);
      stage = 3;
      if (mine === version) progress(3, "active");
      // Jeda minimum agar animasi terlihat; status selesai tetap menunggu hasil asli.
      const [data] = await Promise.all([task(), new Promise((resolve) => setTimeout(resolve, 900))]);
      if (mine === version) progress(5);
      return data;
    } catch (err) {
      if (mine === version) progress(stage, "failed");
      throw err;
    } finally {
      running = false;
      zone?.classList.remove("is-scanning");
      refresh();
    }
  }

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function column(result) {
    const card = element("section", "", "metric-card");
    const list = element("ol", "", "bars");
    for (const item of result.top) {
      const li = element("li");
      const bar = element("i");
      bar.style.setProperty("--w", `${item.confidence}%`);
      li.append(element("span", item.label), element("span", `${item.confidence.toFixed(2)}%`), bar);
      list.append(li);
    }
    card.append(element("h3", result.model_name), element("p", result.label, "big"),
      element("p", `Confidence: ${result.confidence.toFixed(2)}%`, "confidence"), list);
    if (result.limited_training) card.append(element("p", "Model dari training uji terbatas.", "notice"));
    return card;
  }

  compareButton?.addEventListener("click", async () => {
    if (!ready()) return;
    const mine = version;
    const image = file;
    $("#result").hidden = true;
    showError("");
    busy(true);
    try {
      const data = await run(() => send("/predict-compare", image, image.name), ["custom_cnn", "densenet121"]);
      if (mine !== version) return;
      const [a, b] = data.results;
      $('[data-field="columns"]', compareBox).replaceChildren(...data.results.map(column));
      $('[data-field="verdict"]', compareBox).textContent = data.agree
        ? `Kedua model sepakat: gambar ini termasuk kategori ${a.label}.`
        : `Hasil kedua model berbeda: ${a.model_name} memprediksi ${a.label}, ${b.model_name} memprediksi ${b.label}. Belum bisa dipastikan mana yang benar.`;
      compareBox.hidden = false;
      compareBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      if (mine === version) showError(err.message);
    } finally {
      busy(false);
    }
  });

  ack.addEventListener("change", refresh);
  document.querySelectorAll("input[name=model]").forEach((input) => input.addEventListener("change", () => {
    clearOutput();
    if (report) progress(2);
  }));

  window.NatureLensPlus = { onFile, allowPredict: ready, run };
})();
