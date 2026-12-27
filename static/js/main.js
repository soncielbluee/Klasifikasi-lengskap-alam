/* Navigasi, unggah gambar, hasil prediksi, dan Grad-CAM. */
(function () {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);

  const toggle = $(".nav-toggle");
  toggle.addEventListener("click", () => {
    const open = toggle.getAttribute("aria-expanded") !== "true";
    toggle.setAttribute("aria-expanded", String(open));
    $("#nav").classList.toggle("open", open);
  });

  function showError(message) {
    const box = $("#error");
    box.textContent = message || "";
    box.hidden = !message;
  }

  function validate(file, maxMb) {
    if (!/\.(jpe?g|png)$/i.test(file.name)) return "Format tidak didukung. Gunakan JPG, JPEG, atau PNG.";
    if (file.size > maxMb * 1024 * 1024) return `Ukuran berkas melebihi ${maxMb} MB.`;
    return null;
  }

  async function send(url, blob, filename, model) {
    const body = new FormData();
    body.append("image", blob, filename);
    if (model) body.append("model", model);
    let response;
    try {
      response = await fetch(url, { method: "POST", body });
    } catch (err) {
      throw new Error("Server tidak bisa dihubungi. Pastikan python app.py masih berjalan.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Permintaan gagal.");
    return data;
  }

  const percent = (value) => `${value.toFixed(2)}%`;

  function renderResult(data) {
    const panel = $("#result");
    const field = (name) => $(`[data-field="${name}"]`, panel);
    field("model").textContent = `Hasil ${data.model_name}`;
    field("label").textContent = data.label;
    field("confidence").textContent = percent(data.confidence);
    field("description").textContent = data.description;
    field("limited").hidden = !data.limited_training;
    field("top").replaceChildren(...data.top.map((item) => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      const value = document.createElement("span");
      const bar = document.createElement("i");
      name.textContent = item.label;
      value.textContent = percent(item.confidence);
      bar.style.setProperty("--w", `${item.confidence}%`);
      li.append(name, value, bar);
      return li;
    }));
    panel.hidden = false;
    if (window.matchMedia("(max-width: 800px)").matches) panel.scrollIntoView({ behavior: "smooth" });
  }

  function setupDropzone(zone, input, onFiles) {
    ["dragenter", "dragover"].forEach((type) => zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add("over");
    }));
    ["dragleave", "drop"].forEach((type) => zone.addEventListener(type, () => zone.classList.remove("over")));
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      onFiles([...event.dataTransfer.files]);
    });
    input.addEventListener("change", () => {
      onFiles([...input.files]);
      input.value = "";
    });
    // Cegah browser membuka berkas yang dijatuhkan di luar area.
    ["dragover", "drop"].forEach((type) => window.addEventListener(type, (event) => event.preventDefault()));
  }

  const busy = (on) => { $("#loading").hidden = !on; };

  const classifyForm = $("#classify-form");
  if (classifyForm) {
    const preview = $("#preview");
    const button = $("#predict");
    let selected = null;
    let version = 0;
    const reset = () => { version++; $("#result").hidden = true; showError(""); };
    setupDropzone($("#dropzone"), $("#file"), ([file]) => {
      if (!file) return;
      reset();
      const problem = validate(file, Number(classifyForm.dataset.maxMb));
      selected = problem ? null : file;
      button.disabled = !selected;
      if (preview.src) URL.revokeObjectURL(preview.src);
      preview.hidden = !selected;
      $(".dropzone-text").hidden = !!selected;
      if (selected) preview.src = URL.createObjectURL(file);
      showError(problem);
      window.NatureLensPlus?.onFile(selected);
    });
    classifyForm.addEventListener("change", (event) => { if (event.target.name === "model") reset(); });
    classifyForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const plus = window.NatureLensPlus;
      if (!selected || (plus && !plus.allowPredict())) return;
      reset();
      const mine = version;
      button.disabled = true;
      busy(true);
      try {
        const model = $("input[name=model]:checked").value;
        const task = () => send("/predict", selected, selected.name, model);
        const data = await (plus ? plus.run(task, [model]) : task());
        if (mine === version) renderResult(data);
      } catch (err) {
        if (mine === version) showError(err.message);
      } finally {
        busy(false);
        button.disabled = !selected;
      }
    });
  }

  const camForm = $("#gradcam-form");
  if (camForm) {
    const tray = $("#tray");
    const button = $("#analyze");
    let selected = null;
    let version = 0;
    const reset = () => { version++; $("#cam-result").hidden = true; showError(""); };
    function choose(file, item) {
      reset();
      selected = file;
      tray.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b === item)));
      button.disabled = false;
    }
    setupDropzone($("#dropzone"), $("#file"), (files) => {
      showError("");
      let first = true;
      for (const file of files) {
        const problem = validate(file, Number(camForm.dataset.maxMb));
        if (problem) { showError(`${file.name}: ${problem}`); continue; }
        const item = document.createElement("button");
        item.type = "button";
        item.setAttribute("role", "option");
        item.title = file.name;
        const img = document.createElement("img");
        img.src = URL.createObjectURL(file);
        img.alt = file.name;
        item.append(img);
        item.addEventListener("click", () => choose(file, item));
        tray.append(item);
        if (first) {
          const message = $("#error").textContent;
          choose(file, item);
          showError(message);
          first = false;
        }
      }
    });
    camForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (!selected) return;
      reset();
      const mine = version;
      button.disabled = true;
      busy(true);
      try {
        const data = await send("/gradcam/analyze", selected, selected.name);
        if (mine !== version) return;
        const panel = $("#cam-result");
        const field = (name) => $(`[data-field="${name}"]`, panel);
        field("label").textContent = data.label;
        field("confidence").textContent = `${percent(data.confidence)} confidence`;
        field("explanation").textContent = data.explanation;
        for (const key of ["original", "heatmap", "overlay"]) field(key).src = data.images[key];
        panel.hidden = false;
        panel.scrollIntoView({ behavior: "smooth" });
      } catch (err) {
        if (mine === version) showError(err.message);
      } finally {
        busy(false);
        button.disabled = !selected;
      }
    });
  }

  window.NatureLens = { $, send, renderResult, showError, busy };
})();
