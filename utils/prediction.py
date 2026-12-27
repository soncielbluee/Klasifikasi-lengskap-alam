"""Prediksi satu gambar."""
from utils import model_loader, preprocessing
from utils.content import LANDSCAPES


def predict(img, model_key, top_k=3):
    """Kembalikan hasil prediksi asli dari model terlatih."""
    model, metadata = model_loader.load(model_key)
    batch = preprocessing.to_model_input(img, model_key, metadata["image_size"])
    probabilities = model(batch, training=False).numpy()[0]
    classes = metadata["class_names"]
    order = probabilities.argsort()[::-1][:top_k]
    top = [
        {"label": classes[i], "confidence": float(probabilities[i]) * 100,
         "description": LANDSCAPES[classes[i]]["short"]}
        for i in order
    ]
    return {
        "model": model_key,
        "model_name": metadata["display_name"],
        "label": top[0]["label"],
        "class_index": int(order[0]),
        "confidence": top[0]["confidence"],
        "description": top[0]["description"],
        "top": top,
        "limited_training": bool(metadata.get("limited")),
    }
