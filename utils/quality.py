"""Image Quality Check: resolusi, ketajaman, dan pencahayaan.

Hanya membaca gambar; preprocessing untuk model tidak diubah. Ambang di bawah
adalah heuristik, silakan sesuaikan (lihat scripts/check_quality.py).
"""
import cv2
import numpy as np

# Sisi terpendek (piksel). 224 = ukuran masukan DenseNet121.
RESOLUTION_POOR, RESOLUTION_GOOD = 150, 224
# Variance of Laplacian; makin kecil makin buram.
SHARPNESS_POOR, SHARPNESS_GOOD = 60.0, 150.0
# Rata-rata kecerahan 0-255.
DARK_POOR, DARK_GOOD, BRIGHT_GOOD, BRIGHT_POOR = 40, 70, 190, 220

LEVELS = ["good", "acceptable", "poor"]
TITLES = {"good": "Good Quality", "acceptable": "Acceptable Quality", "poor": "Poor Quality"}


def sharpness(gray):
    """Ketajaman bagian paling berdetail (persentil 85 dari 16 petak).

    Dipakai per petak agar langit atau pasir polos tidak dianggap buram.
    """
    scale = 512 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    tiles = [tile.var() for row in np.array_split(laplacian, 4, axis=0)
             for tile in np.array_split(row, 4, axis=1) if tile.size]
    return float(np.percentile(tiles, 85))


def _check(name, level, value, message, advice=None):
    return {"name": name, "level": level, "value": value, "message": message, "advice": advice}


def assess(img):
    """Nilai gambar PIL RGB yang sudah berhasil dibuka (berarti berkasnya valid)."""
    width, height = img.size
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    checks = [_check("Validitas berkas", "good", "Terbaca", "Berkas adalah gambar yang valid.")]

    short = min(width, height)
    level = "poor" if short < RESOLUTION_POOR else "acceptable" if short < RESOLUTION_GOOD else "good"
    message = {"poor": "Resolusi terlalu kecil.", "acceptable": "Resolusi agak kecil.",
               "good": "Resolusi memadai."}[level]
    checks.append(_check("Resolusi", level, f"{width} x {height}", message,
                         None if level == "good" else "Pilih foto dengan resolusi lebih besar."))

    value = sharpness(gray)
    level = "poor" if value < SHARPNESS_POOR else "acceptable" if value < SHARPNESS_GOOD else "good"
    message = {"poor": "Gambar terlihat buram.", "acceptable": "Ketajaman cukup.",
               "good": "Gambar tajam."}[level]
    checks.append(_check("Ketajaman", level, f"{value:.0f}", message,
                         "Ambil ulang dengan kamera stabil dan fokus yang jelas." if level == "poor" else None))

    mean = float(gray.mean())
    advice = None
    if mean < DARK_POOR or (gray < 15).mean() > 0.6:
        level, message, advice = "poor", "Gambar terlalu gelap.", "Gunakan pencahayaan yang lebih baik."
    elif mean > BRIGHT_POOR or (gray > 245).mean() > 0.6:
        level, message, advice = "poor", "Gambar terlalu terang.", "Kurangi cahaya langsung atau ambil ulang."
    elif mean < DARK_GOOD or mean > BRIGHT_GOOD:
        level, message = "acceptable", "Pencahayaan agak " + ("gelap." if mean < DARK_GOOD else "terang.")
    else:
        level, message = "good", "Pencahayaan baik."
    checks.append(_check("Kecerahan", level, f"{mean:.0f} / 255", message, advice))

    overall = max((c["level"] for c in checks), key=LEVELS.index)
    return {"level": overall, "title": TITLES[overall], "checks": checks}
