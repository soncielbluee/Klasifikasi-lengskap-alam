"""Pilih 6.000 gambar seimbang tanpa memindahkan data antar-split.

  python scripts/prepare_dataset.py
  python scripts/prepare_dataset.py --source "D:\\Data\\Landscape Classification"
  python scripts/prepare_dataset.py --verify     (periksa ulang hasilnya)
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from PIL import Image

import _bootstrap  # noqa: F401
import config
from utils import data_loader, preprocessing
from utils.data_loader import DatasetError

# Test dan validation dipilih lebih dulu: bila ada gambar kembar antar-split,
# salinan di train yang dibuang.
SELECTION_ORDER = ["test", "val", "train"]


def fingerprints(path):
    """(sidik jari piksel, sidik jari visual 256-bit) sebuah gambar."""
    img = preprocessing.open_image(path)
    exact = hashlib.sha256(f"{img.size}".encode() + img.tobytes()).hexdigest()
    small = img.convert("L").resize((17, 16), Image.LANCZOS).tobytes()
    bits = 0
    for row in range(16):
        for col in range(16):
            bits = (bits << 1) | (small[row * 17 + col] > small[row * 17 + col + 1])
    # Gambar hampir polos tidak punya pola yang bisa dibandingkan.
    visual = f"{bits:064x}" if max(small) - min(small) > 16 else exact
    return exact, visual


def select(images, seed):
    """Pilih gambar per split dan kelas. Mengembalikan (terpilih, statistik)."""
    seen_exact, seen_visual = set(), set()
    chosen, shortages = [], []
    stats = {"duplicates_skipped": 0, "corrupt_skipped": 0}
    for split in SELECTION_ORDER:
        for cls in config.CLASS_NAMES:
            need = config.SPLIT_TARGETS[split]
            candidates = sorted(images[split][cls], key=lambda p: p.as_posix())
            random.Random(f"{seed}:{split}:{cls}").shuffle(candidates)
            taken = 0
            for path in candidates:
                if taken == need:
                    break
                try:
                    exact, visual = fingerprints(path)
                except preprocessing.InvalidImageError:
                    stats["corrupt_skipped"] += 1
                    continue
                if exact in seen_exact or visual in seen_visual:
                    stats["duplicates_skipped"] += 1
                    continue
                seen_exact.add(exact)
                seen_visual.add(visual)
                chosen.append((split, cls, path, exact))
                taken += 1
            print(f"  {split:5s} {cls:9s} {taken}/{need} (tersedia {len(candidates)})", flush=True)
            if taken < need:
                shortages.append(f"- {split}/{cls}: butuh {need}, hanya {taken} gambar unik dan valid "
                                 f"dari {len(candidates)} berkas")
    if shortages:
        raise DatasetError("Jumlah gambar tidak mencukupi:\n" + "\n".join(shortages))
    return chosen, stats


def _check_target(source, target):
    """Cegah folder yang salah terhapus."""
    source, target = source.resolve(), target.resolve()
    if source == target or target in source.parents or source in target.parents:
        raise DatasetError("Folder sumber dan folder hasil tidak boleh saling berada di dalamnya.")
    if target.exists():
        entries = [p.name for p in target.iterdir() if p.name != ".gitkeep"]
        if entries and "report.json" not in entries:
            raise DatasetError(f"{target} berisi berkas lain. Kosongkan dulu atau ganti lokasinya.")


def site_images(processed):
    """Salin satu foto train per kelas untuk tampilan website."""
    folder = config.STATIC_DIR / "images" / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    for cls in config.CLASS_NAMES:
        files = sorted((processed / "train" / cls).glob("*"))[:120]

        def score(path):
            with Image.open(path) as img:
                ratio = img.width / img.height
                return (1.2 <= ratio <= 1.9, img.width * img.height)

        best = preprocessing.open_image(max(files, key=score))
        best.thumbnail((1600, 1600))
        best.save(folder / f"{cls.lower()}.jpg", quality=90)
        if cls == "Mountain":
            best.save(folder / "hero.jpg", quality=90)


def prepare(source, target, seed=config.RANDOM_SEED):
    source, target = Path(source), Path(target)
    images, tfrecords = data_loader.discover(source)
    _check_target(source, target)
    with tempfile.TemporaryDirectory() as temp:
        if data_loader.has_all_images(images):
            source_format = "folder gambar"
        elif any(tfrecords.values()):
            source_format = "TFRecords"
            print("Folder gambar tidak lengkap, membaca TFRecords ...")
            images = data_loader.extract_tfrecords(tfrecords, temp)
        else:
            raise DatasetError(
                f"Tidak menemukan dataset di {source}.\nHarus ada folder training, validation, dan testing "
                f"yang berisi folder {', '.join(config.CLASS_NAMES)}, atau berkas TFRecords.\n"
                "Cek dengan: python scripts/inspect_dataset.py")
        print(f"Sumber: {source_format}. Memilih gambar (seed {seed}) ...")
        chosen, stats = select(images, seed)

        staging = target.parent / (target.name + "_tmp")
        shutil.rmtree(staging, ignore_errors=True)
        counters, rows = {}, []
        for split, cls, path, digest in chosen:
            counters[(split, cls)] = number = counters.get((split, cls), 0) + 1
            relative = Path(split) / cls / f"{cls.lower()}_{number:04d}{path.suffix.lower()}"
            (staging / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, staging / relative)
            origin = path.relative_to(source).as_posix() if source_format == "folder gambar" else path.name
            rows.append((relative.as_posix(), split, cls, origin, digest))

    counts = {s: {c: counters[(s, c)] for c in config.CLASS_NAMES} for s in config.SPLIT_TARGETS}
    test_hashes = "".join(sorted(r[4] for r in rows if r[1] == "test"))
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "source_format": source_format,
        "counts": counts,
        "total": len(rows),
        "test_fingerprint": hashlib.sha256(test_hashes.encode()).hexdigest()[:16],
        **stats,
    }
    with open(staging / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "split", "class", "source", "sha256_pixels"])
        writer.writerows(rows)
    (staging / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (staging / ".gitkeep").touch()
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
    return report


def print_report(counts):
    print(f"\n{'Kelas':10s}{'Train':>8s}{'Val':>8s}{'Test':>8s}{'Total':>8s}")
    for cls in config.CLASS_NAMES:
        row = [counts[s][cls] for s in ("train", "val", "test")]
        print(f"{cls:10s}{row[0]:8d}{row[1]:8d}{row[2]:8d}{sum(row):8d}")
    totals = [sum(counts[s].values()) for s in ("train", "val", "test")]
    print(f"{'TOTAL':10s}{totals[0]:8d}{totals[1]:8d}{totals[2]:8d}{sum(totals):8d}")


def verify(target):
    """Hitung ulang dari berkas di disk dan pastikan tidak ada gambar kembar."""
    counts = {s: {} for s in config.SPLIT_TARGETS}
    seen, problems = {}, []
    for split in SELECTION_ORDER:
        for cls in config.CLASS_NAMES:
            files = [p for p in sorted((Path(target) / split / cls).glob("*"))
                     if p.suffix.lower() in data_loader.IMAGE_EXTENSIONS]
            counts[split][cls] = len(files)
            if len(files) != config.SPLIT_TARGETS[split]:
                problems.append(f"{split}/{cls}: {len(files)} gambar, seharusnya {config.SPLIT_TARGETS[split]}")
            for path in files:
                exact, visual = fingerprints(path)
                for key in {exact, visual}:
                    if key in seen:
                        problems.append(f"Gambar kembar: {path} dan {seen[key]}")
                    seen[key] = path
    print_report(counts)
    if problems:
        raise DatasetError("Verifikasi gagal:\n" + "\n".join(problems[:30]))
    print("\nVerifikasi berhasil: jumlah sesuai dan tidak ada gambar kembar antar-split.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(config.DATASET_ORIGINAL_DIR))
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--verify", action="store_true", help="hanya periksa dataset/processed")
    args = parser.parse_args()
    try:
        if args.verify:
            verify(config.DATASET_PROCESSED_DIR)
            return
        report = prepare(args.source, config.DATASET_PROCESSED_DIR, args.seed)
        print_report(report["counts"])
        print(f"\nDuplikat dilewati: {report['duplicates_skipped']}, berkas rusak dilewati: "
              f"{report['corrupt_skipped']}")
        print(f"Selesai. Hasil di {config.DATASET_PROCESSED_DIR}")
        site_images(config.DATASET_PROCESSED_DIR)
    except DatasetError as exc:
        sys.exit(f"\nGAGAL: {exc}")


if __name__ == "__main__":
    main()
