"""Buat penyaring "bukan pemandangan" dari dataset terpilih (sekali saja, tanpa training).

  python scripts/build_landscape_filter.py

Uji foto Anda sendiri setelahnya:
  python scripts/build_landscape_filter.py --test foto1.jpg foto2.jpg
"""
import argparse
import sys

import numpy as np

import _bootstrap  # noqa: F401
import config
from utils import data_loader, landscape_filter, preprocessing


def split_features(split):
    paths, _ = data_loader.list_processed(split)
    vectors = []
    for start in range(0, len(paths), 16):
        images = [preprocessing.open_image(p) for p in paths[start:start + 16]]
        vectors.append(landscape_filter.features(images))
        print(f"\r  {split}: {min(start + 16, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", nargs="+", help="periksa foto dengan penyaring yang sudah dibuat")
    args = parser.parse_args()
    if args.test:
        for path in args.test:
            result = landscape_filter.check(preprocessing.open_image(path))
            if not result["available"]:
                sys.exit("Penyaring belum dibuat. Jalankan tanpa --test lebih dulu.")
            label = "pemandangan" if result["is_landscape"] else "BUKAN pemandangan"
            print(f"{path}: {label} (skor {result['score']}, ambang {result['threshold']})")
        return
    try:
        train = split_features("train")
        validation = landscape_filter.similarity(split_features("val"), train)
        test = landscape_filter.similarity(split_features("test"), train)
    except data_loader.DatasetError as exc:
        sys.exit(f"GAGAL: {exc}")
    threshold = float(np.percentile(validation, landscape_filter.REJECT_PERCENTILE))
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(landscape_filter.reference_path(), features=train.astype("float16"), threshold=threshold)
    print(f"Ambang {threshold:.3f}. Foto pemandangan data test yang lolos: "
          f"{int((test >= threshold).sum())}/{len(test)}")
    print("Selesai. Jalankan website: python app.py")


if __name__ == "__main__":
    main()
