"""NatureLens AI - aplikasi web Flask. Jalankan: python app.py"""
import logging
import os
import uuid

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from flask import Flask, jsonify, render_template, request

import config
from utils import gradcam, landscape_filter, model_loader, prediction, preprocessing, quality, site_data
from utils.content import LANDSCAPES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
log = logging.getLogger("naturelens")

KEEP_GRADCAM_SETS = 20


class BadUpload(ValueError):
    pass


@app.context_processor
def shared():
    return {"classes": config.CLASS_NAMES, "landscapes": LANDSCAPES, "image_url": site_data.image_url,
            "max_mb": config.MAX_UPLOAD_MB}


# Halaman ----------------------------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html", report=site_data.dataset_report(), models=site_data.model_status(),
                           targets=config.SPLIT_TARGETS)


@app.route("/classification")
def classification():
    return render_template("classification.html", models=site_data.model_status())


@app.route("/camera")
def camera():
    return render_template("camera.html", models=site_data.model_status())


@app.route("/comparison")
def comparison():
    results = {key: site_data.evaluation(key) for key in config.MODELS}
    best, comparable = None, False
    if all(results.values()):
        a, b = results.values()
        comparable = a["test_fingerprint"] == b["test_fingerprint"] and a["test_images"] == b["test_images"]
        if comparable:
            score = {k: (round(r["f1"], 6), round(r["accuracy"], 6)) for k, r in results.items()}
            top = max(score.values())
            winners = [k for k, v in score.items() if v == top]
            best = winners[0] if len(winners) == 1 else "tie"
    return render_template("comparison.html", results=results, models=site_data.model_status(),
                           best=best, comparable=comparable)


@app.route("/gradcam")
def gradcam_page():
    return render_template("gradcam.html", models=site_data.model_status())


@app.route("/explorer")
def explorer():
    return render_template("explorer.html")


@app.route("/about")
def about():
    return render_template("about.html", report=site_data.dataset_report(), targets=config.SPLIT_TARGETS)


# API --------------------------------------------------------------------------

def read_upload():
    """Validasi berkas di memori. Nama berkas asli tidak pernah dipakai untuk menyimpan."""
    file = request.files.get("image")
    if file is None or not file.filename:
        raise BadUpload("Belum ada gambar yang dipilih.")
    extension = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if extension not in config.ALLOWED_EXTENSIONS:
        raise BadUpload("Format tidak didukung. Gunakan JPG, JPEG, atau PNG.")
    data = file.read()
    if not data:
        raise BadUpload("Berkas kosong.")
    return preprocessing.open_image(data, allowed_formats={"JPEG", "PNG", "MPO"})


@app.post("/predict")
@app.post("/predict-camera")
def predict():
    img = read_upload()
    return jsonify(prediction.predict(img, request.form.get("model", "densenet121")))


def cleanup_results():
    originals = sorted(config.STATIC_RESULTS_DIR.glob("*_original.jpg"), key=lambda p: p.stat().st_mtime)
    for old in originals[:-KEEP_GRADCAM_SETS]:
        prefix = old.name.split("_")[0]
        for path in config.STATIC_RESULTS_DIR.glob(f"{prefix}_*.jpg"):
            path.unlink(missing_ok=True)


@app.post("/gradcam/analyze")
def gradcam_analyze():
    img = read_upload()
    img.thumbnail((1024, 1024))
    result = prediction.predict(img, "densenet121")
    model, metadata = model_loader.load("densenet121")
    batch = preprocessing.to_model_input(img, "densenet121", metadata["image_size"])
    cam, _ = gradcam.compute_heatmap(model, batch, result["class_index"])
    heatmap, overlay = gradcam.render(img, cam)

    config.STATIC_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    images = {}
    for name, picture in (("original", img), ("heatmap", heatmap), ("overlay", overlay)):
        picture.save(config.STATIC_RESULTS_DIR / f"{token}_{name}.jpg", quality=90)
        images[name] = f"/static/results/{token}_{name}.jpg"
    cleanup_results()
    return jsonify({**result, "images": images, "explanation": gradcam.describe(cam, result["label"])})


# Fitur tambahan ----------------------------------------------------------------

@app.post("/quality-check")
def quality_check():
    return jsonify(quality.assess(read_upload()))


@app.post("/landscape-check")
def landscape_check():
    return jsonify(landscape_filter.check(read_upload()))


@app.post("/prepare-models")
def prepare_models():
    """Muat model ke memori sebelum analisis (status "Preparing AI Models")."""
    keys = [k for k in request.form.get("models", "").split(",") if k] or list(config.MODELS)
    for key in keys:
        model_loader.load(key)
    return jsonify(ready=keys)


@app.post("/predict-compare")
def predict_compare():
    img = read_upload()
    results = [prediction.predict(img, key) for key in config.MODELS]
    return jsonify(results=results, agree=len({r["label"] for r in results}) == 1)


# Error ------------------------------------------------------------------------

def wants_json():
    return request.method == "POST"


@app.errorhandler(BadUpload)
@app.errorhandler(preprocessing.InvalidImageError)
def bad_upload(exc):
    return jsonify(error=str(exc)), 400


@app.errorhandler(model_loader.ModelNotAvailable)
def no_model(exc):
    return jsonify(error=str(exc)), 503


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Ukuran berkas melebihi {config.MAX_UPLOAD_MB} MB."), 413


@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", title="Halaman tidak ditemukan",
                           message="Alamat yang Anda buka tidak ada."), 404


@app.errorhandler(500)
def server_error(exc):
    log.error("Kesalahan server: %s", getattr(exc, "original_exception", exc))
    message = "Terjadi kesalahan di server. Lihat terminal untuk detailnya."
    if wants_json():
        return jsonify(error=message), 500
    return render_template("error.html", title="Terjadi kesalahan", message=message), 500


if __name__ == "__main__":
    print(f"NatureLens AI berjalan di http://{config.HOST}:{config.PORT}")
    app.run(host=config.HOST, port=config.PORT, debug=False)
