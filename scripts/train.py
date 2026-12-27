"""Latih Custom CNN dan/atau DenseNet121.

  python scripts/train.py --model custom_cnn
  python scripts/train.py --model densenet121 --fine-tune
  python scripts/train.py --model all --fine-tune

Uji cepat alur (hasilnya BUKAN untuk laporan):
  python scripts/train.py --model all --epochs 1 --limit-per-class 20
"""
import argparse
import json
import os
import sys
import uuid
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401
import config
from evaluate import evaluate
from utils import data_loader, model_loader


def plot_history(history, key, name):
    for metric, label in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig, ax = plt.subplots(figsize=(7, 4))
        epochs = range(1, len(history[metric]) + 1)
        ax.plot(epochs, history[metric], label=f"Training {label}", color="#1f3d2f")
        ax.plot(epochs, history[f"val_{metric}"], label=f"Validation {label}", color="#b08a45")
        if history.get("fine_tune_start"):
            ax.axvline(history["fine_tune_start"] - 0.5, color="#888", linestyle=":", label="Mulai fine-tuning")
        ax.set_title(f"{name}: {label}")
        ax.set_xlabel("Epoch")
        ax.legend()
        fig.tight_layout()
        fig.savefig(config.HISTORY_DIR / f"{key}_{metric}.png", dpi=150)
        plt.close(fig)


def train_model(key, args):
    import tensorflow as tf

    from utils import models

    tf.keras.utils.set_random_seed(args.seed)
    cfg = config.MODELS[key]
    size, name = cfg["image_size"], cfg["display_name"]
    epochs = args.epochs or cfg["epochs"]
    print(f"\n=== {name} ({size}x{size}) ===")
    train_ds, train_labels = data_loader.make_dataset(
        "train", key, args.batch_size, training=True, limit_per_class=args.limit_per_class, seed=args.seed)
    val_ds, val_labels = data_loader.make_dataset(
        "val", key, args.batch_size, limit_per_class=args.limit_per_class)
    print(f"Train {len(train_labels)} gambar, validation {len(val_labels)} gambar")

    if key == "custom_cnn":
        model = models.build_custom_cnn(size)
    else:
        try:
            model = models.build_densenet121(size, weights=None if args.weights == "none" else "imagenet")
        except Exception as exc:
            raise SystemExit(f"Gagal memuat bobot ImageNet ({exc}). Pastikan internet aktif saat pertama kali.")

    folder = config.MODELS_DIR / key
    folder.mkdir(parents=True, exist_ok=True)
    config.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    temp_model = folder / "model_training.keras"
    temp_model.unlink(missing_ok=True)  # sisa training yang terputus
    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": [], "learning_rate": []}

    def fit(learning_rate, start, end, best=None):
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(temp_model), monitor="val_loss", save_best_only=True,
                                               initial_value_threshold=best, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
        ]
        result = model.fit(train_ds, validation_data=val_ds, initial_epoch=start, epochs=end,
                           callbacks=callbacks, shuffle=False, verbose=1)
        for metric in ("accuracy", "val_accuracy", "loss", "val_loss", "learning_rate"):
            history[metric] += [float(v) for v in result.history.get(metric, [])]

    fit(cfg["learning_rate"], 0, epochs)

    fine_tuned = False
    if key == "densenet121" and args.fine_tune:
        print(f"\n--- Fine-tuning {args.fine_tune_layers} lapisan terakhir ---")
        # Mulai dari bobot terbaik tahap pertama.
        model = tf.keras.models.load_model(temp_model, compile=False)
        for layer in model.layers[: [l.name for l in model.layers].index("gap")]:
            layer.trainable = False
        models.unfreeze_last_layers(model, args.fine_tune_layers)
        start = len(history["loss"])
        history["fine_tune_start"] = start + 1
        extra = args.fine_tune_epochs or cfg["fine_tune_epochs"]
        fit(cfg["fine_tune_learning_rate"], start, start + extra, best=min(history["val_loss"]))
        fine_tuned = True

    if not temp_model.is_file():
        raise SystemExit("Training tidak menghasilkan model (loss bukan angka). Model lama tidak diubah.")
    os.replace(temp_model, model_loader.model_path(key))

    run_id = uuid.uuid4().hex
    best_epoch = min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)
    history["run_id"] = run_id
    metadata = {
        "run_id": run_id,
        "display_name": name,
        "class_names": config.CLASS_NAMES,
        "image_size": size,
        "trained": datetime.now().isoformat(timespec="seconds"),
        "epochs_run": len(history["loss"]),
        "best_epoch": best_epoch + 1,
        "best_val_loss": history["val_loss"][best_epoch],
        "best_val_accuracy": history["val_accuracy"][best_epoch],
        "fine_tuned": fine_tuned,
        "pretrained": "ImageNet" if key == "densenet121" and args.weights == "imagenet" else None,
        "limited": bool(args.limit_per_class) or (key == "densenet121" and args.weights == "none"),
        "train_images": len(train_labels),
        "val_images": len(val_labels),
        "tensorflow": tf.__version__,
    }
    model_loader.metadata_path(key).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (config.HISTORY_DIR / f"{key}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, key, name)
    evaluate(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*config.MODELS, "all"], default="all")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--fine-tune", action="store_true", help="fine-tuning DenseNet121")
    parser.add_argument("--fine-tune-epochs", type=int)
    parser.add_argument("--fine-tune-layers", type=int,
                        default=config.MODELS["densenet121"]["fine_tune_layers"])
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                        help="'none' hanya untuk uji tanpa internet")
    parser.add_argument("--limit-per-class", type=int, help="uji cepat dengan sebagian data")
    args = parser.parse_args()
    try:
        for key in (list(config.MODELS) if args.model == "all" else [args.model]):
            train_model(key, args)
    except data_loader.DatasetError as exc:
        sys.exit(f"GAGAL: {exc}")
    print("\nSelesai. Jalankan website dengan: python app.py")


if __name__ == "__main__":
    main()
