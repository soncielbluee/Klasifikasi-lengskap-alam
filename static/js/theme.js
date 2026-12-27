/* Interaksi tampilan: panel lima lanskap, warna kabut, dan diagram Custom CNN. */
(function () {
  "use strict";
  const all = (selector, root = document) => [...root.querySelectorAll(selector)];
  const TONES = { coast: "#a9c3c2", desert: "#dcc39c", forest: "#b4c1a9", glacier: "#b3cbd6", mountain: "#b9bfb6" };
  const tint = (key) => document.documentElement.style.setProperty("--mist-tone", TONES[key]);

  // Home: pilihan warna kabut.
  all("[data-atmosphere]").forEach((button) => button.addEventListener("click", () => {
    tint(button.dataset.atmosphere);
    all("[data-atmosphere]").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  }));

  // Home: detail lanskap mengikuti kursor atau fokus.
  const stations = all(".station[data-key]");
  const showDetail = (station) => {
    stations.forEach((s) => s.classList.toggle("on", s === station));
    all("[data-detail]").forEach((panel) => { panel.hidden = panel.dataset.detail !== station.dataset.key; });
  };
  stations.forEach((s) => ["pointerenter", "focus"].forEach((type) => s.addEventListener(type, () => showDetail(s))));

  // Explorer: warna kabut dan label mengikuti kartu yang sedang dibaca.
  const entries = all(".explorer-list .entry");
  if (entries.length) {
    let current = "";
    const update = () => {
      const middle = window.innerHeight * 0.55;
      let active = entries[0];
      entries.forEach((entry) => { if (entry.getBoundingClientRect().top < middle) active = entry; });
      if (active.id === current) return;
      current = active.id;
      tint(current);
      all(".biomes a").forEach((a) => a.setAttribute("aria-current", String(a.hash === `#${current}`)));
      document.querySelector("#biome-now").textContent = active.dataset.name;
    };
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  // Diagram Custom CNN.
  all(".cnn").forEach((root) => {
    const layers = all(".layer", root);
    const chips = all(".cnn-steps button", root);
    const panels = all("[data-stage]", root);
    const slider = root.querySelector("input[type=range]");
    const explode = root.querySelector("[data-explode]");
    const tour = root.querySelector("[data-tour]");
    let step = 0;
    let timer = null;

    function go(next) {
      step = (next + panels.length) % panels.length;
      [layers, chips].forEach((list) => list.forEach((el, i) => {
        if (i === step) el.setAttribute("aria-current", "step");
        else el.removeAttribute("aria-current");
      }));
      panels.forEach((panel, i) => { panel.hidden = i !== step; });
    }
    function stopTour() {
      clearInterval(timer);
      timer = null;
      tour.setAttribute("aria-pressed", "false");
      tour.textContent = "Tur Otomatis";
    }
    const spread = (value) => {
      root.style.setProperty("--gap", `${value}px`);
      const open = Number(value) > 8;
      explode.textContent = open ? "Rapatkan" : "Renggangkan";
      explode.setAttribute("aria-pressed", String(open));
    };

    [...layers, ...chips].forEach((el) => el.addEventListener("click", () => { stopTour(); go(Number(el.dataset.go)); }));
    root.querySelector("[data-prev]").addEventListener("click", () => { stopTour(); go(step - 1); });
    root.querySelector("[data-next]").addEventListener("click", () => { stopTour(); go(step + 1); });
    slider.addEventListener("input", () => spread(slider.value));
    explode.addEventListener("click", () => {
      slider.value = Number(slider.value) > 8 ? 2 : 26;
      spread(slider.value);
    });
    tour.addEventListener("click", () => {
      if (timer) { stopTour(); return; }
      tour.setAttribute("aria-pressed", "true");
      tour.textContent = "Hentikan Tur";
      timer = setInterval(() => go(step + 1), 3000);
    });
  });
})();
