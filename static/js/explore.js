/* Foto miring mengikuti posisi kursor. */
(function () {
  "use strict";
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.querySelectorAll(".entry figure").forEach((figure) => {
    figure.addEventListener("pointermove", (event) => {
      const box = figure.getBoundingClientRect();
      const x = (event.clientX - box.left) / box.width - 0.5;
      const y = (event.clientY - box.top) / box.height - 0.5;
      figure.style.setProperty("--ry", `${x * 18}deg`);
      figure.style.setProperty("--rx", `${-y * 14}deg`);
    });
    figure.addEventListener("pointerleave", () => {
      figure.style.removeProperty("--rx");
      figure.style.removeProperty("--ry");
    });
  });
})();
