"""Periksa struktur dataset asli sebelum diproses.

Contoh: python scripts/inspect_dataset.py --source "D:\\Data\\Landscape Classification"
"""
import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import config
from utils import data_loader


def print_tree(root, depth=0, max_depth=4):
    entries = sorted(root.iterdir())
    folders = [e for e in entries if e.is_dir()]
    files = [e for e in entries if e.is_file() and e.name != ".gitkeep"]
    if files:
        kinds = Counter(f.suffix.lower() or "(tanpa ekstensi)" for f in files)
        print("  " * depth + "- berkas: " + ", ".join(f"{n} {k}" for k, n in kinds.items()))
    for folder in folders:
        print("  " * depth + f"[{folder.name}]")
        if depth + 1 < max_depth:
            print_tree(folder, depth + 1, max_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(config.DATASET_ORIGINAL_DIR))
    parser.add_argument("--records", type=int, default=3, help="jumlah contoh record TFRecords")
    args = parser.parse_args()
    root = Path(args.source)
    if not root.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {root}")

    print(f"Struktur folder: {root}")
    print_tree(root)
    images, tfrecords = data_loader.discover(root)
    print("\nGambar yang dikenali:")
    for split, classes in images.items():
        print(f"  {split:5s} " + ", ".join(f"{c}={len(v)}" for c, v in classes.items()))
    print("\nBerkas TFRecords yang dikenali:")
    for split, files in tfrecords.items():
        print(f"  {split:5s} {len(files)} berkas")
        if files and args.records:
            print(f"        contoh {files[0].name}:")
            for index, features in enumerate(data_loader.iter_tfrecord(files[0])):
                if index >= args.records:
                    break
                summary = {}
                for name, feature in features.items():
                    kind = feature.WhichOneof("kind")
                    values = getattr(feature, kind).value
                    if kind == "bytes_list":
                        summary[name] = f"bytes[{len(values[0]) if values else 0}]"
                    else:
                        summary[name] = list(values)[:8]
                print(f"        {summary}")


if __name__ == "__main__":
    main()
