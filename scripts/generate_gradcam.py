"""Buat Grad-CAM dari terminal.

  python scripts/generate_gradcam.py foto.jpg --out hasil_gradcam
"""
import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from utils import gradcam, model_loader, prediction, preprocessing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--out", default="hasil_gradcam")
    args = parser.parse_args()
    try:
        img = preprocessing.open_image(args.image)
        result = prediction.predict(img, "densenet121")
        model, metadata = model_loader.load("densenet121")
        batch = preprocessing.to_model_input(img, "densenet121", metadata["image_size"])
        cam, _ = gradcam.compute_heatmap(model, batch, result["class_index"])
    except (preprocessing.InvalidImageError, model_loader.ModelNotAvailable) as exc:
        sys.exit(f"GAGAL: {exc}")
    heatmap, overlay = gradcam.render(img, cam)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img.save(out / "original.jpg")
    heatmap.save(out / "heatmap.jpg")
    overlay.save(out / "overlay.jpg")
    print(f"{result['label']} ({result['confidence']:.2f}%)")
    print(gradcam.describe(cam, result["label"]))
    print(f"Disimpan di {out.resolve()}")


if __name__ == "__main__":
    main()
