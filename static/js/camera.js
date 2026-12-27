/* Kamera browser: start, capture, retake, predict, stop. */
(function () {
  "use strict";
  const { $, send, renderResult, showError, busy } = window.NatureLens;
  const video = $("#video");
  const shot = $("#shot");
  const canvas = $("#canvas");
  const empty = $("#viewfinder-empty");
  const buttons = { start: $("#start"), capture: $("#capture"), retake: $("#retake"), predict: $("#predict"), stop: $("#stop") };
  let stream = null;
  let photo = null;
  let version = 0;

  // idle | live | captured | stopped-with-photo
  function setState(state) {
    const live = state === "live";
    const still = state === "captured" || state === "kept";
    video.hidden = !live;
    shot.hidden = !still;
    empty.hidden = live || still;
    buttons.start.hidden = live || state === "captured";
    buttons.capture.hidden = !live;
    buttons.retake.hidden = state !== "captured";
    buttons.predict.hidden = !still;
    buttons.stop.hidden = !(live || state === "captured");
  }

  function clearResult() {
    version++;
    $("#result").hidden = true;
    showError("");
  }

  function release() {
    if (stream) stream.getTracks().forEach((track) => track.stop());
    stream = null;
    video.srcObject = null;
  }

  function explain(err) {
    const messages = {
      NotAllowedError: "Izin kamera ditolak. Klik ikon kamera di bilah alamat, pilih Izinkan, lalu coba lagi.",
      NotFoundError: "Kamera tidak ditemukan di perangkat ini.",
      NotReadableError: "Kamera sedang dipakai aplikasi lain. Tutup aplikasi tersebut lalu coba lagi.",
    };
    return messages[err.name] || `Kamera tidak bisa diaktifkan (${err.name}).`;
  }

  buttons.start.addEventListener("click", async () => {
    clearResult();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Browser ini tidak mendukung kamera. Buka http://127.0.0.1:5000 di Chrome, Edge, atau Firefox terbaru.");
      return;
    }
    buttons.start.disabled = true;
    try {
      release();
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
      photo = null;
      window.NatureLensPlus?.onFile(null);
      setState("live");
    } catch (err) {
      release();
      setState("idle");
      showError(explain(err));
    } finally {
      buttons.start.disabled = false;
    }
  });

  buttons.capture.addEventListener("click", () => {
    if (!video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      photo = blob;
      shot.src = canvas.toDataURL("image/jpeg", 0.92);
      video.pause();
      setState("captured");
      window.NatureLensPlus?.onFile(new File([blob], "camera.jpg", { type: "image/jpeg" }));
    }, "image/jpeg", 0.92);
  });

  buttons.retake.addEventListener("click", async () => {
    clearResult();
    photo = null;
    window.NatureLensPlus?.onFile(null);
    await video.play();
    setState("live");
  });

  buttons.stop.addEventListener("click", () => {
    release();
    setState(photo ? "kept" : "idle");
  });

  buttons.predict.addEventListener("click", async () => {
    if (!photo || window.NatureLensPlus?.allowPredict() === false) return;
    clearResult();
    const mine = version;
    buttons.predict.disabled = true;
    busy(true);
    try {
      const data = await send("/predict-camera", photo, "camera.jpg", $("input[name=model]:checked").value);
      if (mine === version) renderResult(data);
    } catch (err) {
      if (mine === version) showError(err.message);
    } finally {
      busy(false);
      buttons.predict.disabled = false;
    }
  });

  document.querySelectorAll("input[name=model]").forEach((input) => input.addEventListener("change", clearResult));
  window.addEventListener("pagehide", () => { release(); photo = null; window.NatureLensPlus?.onFile(null); setState("idle"); });
  setState("idle");
})();
