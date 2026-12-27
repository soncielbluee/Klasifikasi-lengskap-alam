"""Ringkasan Image Quality Check pada satu folder gambar (untuk menilai ambang).

  python scripts/check_quality.py dataset/processed/test
"""
import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from utils import preprocessing, quality
from utils.data_loader import IMAGE_EXTENSIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    args = parser.parse_args()
    overall, reasons = Counter(), Counter()
    for path in Path(args.folder).rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        report = quality.assess(preprocessing.open_image(path))
        overall[report["title"]] += 1
        reasons.update(c["message"] for c in report["checks"] if c["level"] == "poor")
    total = sum(overall.values())
    if not total:
        raise SystemExit("Tidak ada gambar di folder tersebut.")
    for title in quality.TITLES.values():
        print(f"{title:20s}{overall[title]:5d}  ({overall[title] / total:.0%})")
    for message, count in reasons.most_common():
        print(f"  Poor karena: {message} {count}")


if __name__ == "__main__":
    main()
