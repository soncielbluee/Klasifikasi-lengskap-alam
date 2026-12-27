"""Evaluasi model pada data testing.

  python scripts/evaluate.py              (semua model yang sudah dilatih)
  python scripts/evaluate.py --model densenet121
"""
import argparse
import json
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

import _bootstrap  # noqa: F401
import config
from utils import data_loader, model_loader, site_data


def save_confusion_png(matrix, title, path):
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(matrix, cmap="Greens")
    ticks = range(len(config.CLASS_NAMES))
    ax.set_xticks(ticks, config.CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(ticks, config.CLASS_NAMES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    ax.set_title(title)
    for i in ticks:
        for j in ticks:
            ax.text(j, i, matrix[i][j], ha="center", va="center",
                    color="white" if matrix[i][j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(key):
    model, metadata = model_loader.load(key)
    dataset, truth = data_loader.make_dataset("test", key, config.BATCH_SIZE)
    predicted = np.argmax(model.predict(dataset, verbose=0), axis=1)
    labels = list(range(len(config.CLASS_NAMES)))
    matrix = confusion_matrix(truth, predicted, labels=labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=labels, average="macro", zero_division=0)
    options = dict(labels=labels, target_names=config.CLASS_NAMES, zero_division=0)
    text = classification_report(truth, predicted, digits=4, **options)
    report = site_data.dataset_report() or {}
    name = metadata["display_name"]
    result = {
        "model": key,
        "run_id": metadata["run_id"],
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "test_images": int(len(truth)),
        "test_fingerprint": report.get("test_fingerprint"),
        "limited_training": bool(metadata.get("limited")),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "report": classification_report(truth, predicted, output_dict=True, **options),
        "report_text": text,
    }
    for folder in (config.METRICS_DIR, config.CONFUSION_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / f"{key}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (config.METRICS_DIR / f"{key}_classification_report.txt").write_text(text, encoding="utf-8")
    save_confusion_png(matrix, name, config.CONFUSION_DIR / f"{key}.png")
    print(f"\n{name} pada {len(truth)} gambar testing\n{text}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*config.MODELS, "all"], default="all")
    args = parser.parse_args()
    keys = list(config.MODELS) if args.model == "all" else [args.model]
    done = 0
    for key in keys:
        try:
            evaluate(key)
            done += 1
        except (model_loader.ModelNotAvailable, data_loader.DatasetError) as exc:
            print(f"Lewati {key}: {exc}")
    if not done:
        sys.exit(1)


if __name__ == "__main__":
    main()
