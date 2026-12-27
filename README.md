# NatureLens AI

**Discover Nature Through Artificial Intelligence.**

Klasifikasi Lanskap Alam Menggunakan Custom CNN dan DenseNet121 Berbasis Web dengan Grad-CAM.
Lima kelas: Coast, Desert, Forest, Glacier, Mountain.

Paket ini **tidak berisi dataset maupun model terlatih**. Urutan kerjanya:
instalasi → dataset → pilih 6.000 gambar → training → jalankan website.
Sebelum training, semua halaman tetap bisa dibuka, tetapi prediksi dan metrik belum tersedia.

## 1. Persiapan Python dan VS Code

1. Pasang **Python 3.12 64-bit** dari https://www.python.org/downloads/ dan centang **Add python.exe to PATH**. Versi 3.10–3.13 juga bisa. TensorFlow belum tentu mendukung versi yang lebih baru.
2. Pasang **VS Code** dan ekstensi **Python** (Microsoft).

## 2. Membuka project

Ekstrak `NatureLens_AI.zip`. Disarankan ke lokasi pendek seperti `C:\Projects\`. Di VS Code pilih **File > Open Folder** lalu buka folder `NatureLens-AI`. Buka terminal dengan **Terminal > New Terminal**.

## 3–5. Virtual environment dan instalasi

Cara cepat (klik dua kali atau dari terminal):

```bat
.\setup.bat
.venv\Scripts\activate
```

Cara manual:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika berhasil aktif, baris terminal diawali `(.venv)`. Bila PowerShell menolak aktivasi, jalankan sekali:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, atau pakai terminal **Command Prompt**.
Semua perintah di bawah dijalankan dengan `(.venv)` aktif dari folder `NatureLens-AI`.

## 6. Menyiapkan dataset

Unduh dari [Kaggle](https://www.kaggle.com/datasets/utkarshsaxenadn/landscape-recognition-image-dataset-12k-images)
(atau folder Google Drive Anda), ekstrak, lalu salin isinya ke `dataset\original\`.

Menurut deskripsi di Kaggle, dataset berisi folder gambar training, validation, dan testing, serta folder TFRecords. Contoh susunan yang dikenali:

```text
dataset/original/Landscape Classification/
├── Training Data/     Coast/ Desert/ Forest/ Glacier/ Mountain/
├── Validation Data/   Coast/ ...
├── Testing Data/      Coast/ ...
└── TFRecords ...
```

**Periksa dulu struktur yang sebenarnya** (penulis kode ini tidak bisa mengunduh dataset tersebut, jadi susunannya belum diverifikasi langsung):

```bat
python scripts\inspect_dataset.py
```

Bagian "Gambar yang dikenali" harus menunjukkan jumlah di semua kelas, paling sedikit train 1000, val 150, test 50.

Dataset boleh tetap di folder lain:

```bat
python scripts\inspect_dataset.py --source "D:\Data\Landscape Classification"
python scripts\prepare_dataset.py --source "D:\Data\Landscape Classification"
```

**TFRecords.** Folder gambar dipakai lebih dulu. TFRecords hanya dibaca bila folder gambar tidak lengkap. Jika labelnya hanya angka, program berhenti dan meminta Anda mengisi `TFRECORD_LABEL_MAP` di `config.py`. Jangan menebak urutannya: cocokkan dulu dengan isi gambarnya.

## 7. Memilih 6.000 gambar

```bat
python scripts\prepare_dataset.py
```

- Train 1.000, validation 150, test 50 gambar **per kelas** (total 5.000 / 750 / 250).
- Gambar tidak dipindahkan antar-split. Seed tetap (42), sehingga hasilnya sama setiap kali.
- Gambar kembar (piksel identik atau sidik visual sama) dan berkas rusak dilewati. Gambar yang sekadar mirip (misalnya hasil potong) tidak terdeteksi.
- Test dan validation dipilih lebih dulu; kembarannya di train yang dibuang.
- Bila jumlah kurang, program berhenti dengan pesan jelas. Tidak ada penggandaan gambar.
- Satu foto train per kelas disalin ke `static\images\dataset\` untuk mempercantik website.

## 8. Memeriksa hasil

```bat
python scripts\prepare_dataset.py --verify
```

Lihat juga `dataset\processed\report.json` dan `manifest.csv` (asal tiap gambar).

## 9–10. Training

```bat
python scripts\train.py --model custom_cnn
python scripts\train.py --model densenet121 --fine-tune
```

- Keduanya sekaligus: `python scripts\train.py --model all --fine-tune`.
- Unduhan bobot ImageNet DenseNet121 membutuhkan internet saat pertama kali.
- TensorFlow di Windows asli berjalan di CPU. Custom CNN diperkirakan sekitar 5–7 menit per epoch pada mesin 2 core, maksimal 30 epoch (berhenti lebih awal bila tidak membaik). Komputer Anda bisa berbeda.
- RAM kurang: tambahkan `--batch-size 16`.
- Uji cepat alur saja: `python scripts\train.py --model all --epochs 1 --limit-per-class 20`. Hasilnya ditandai "uji terbatas" di website dan **tidak boleh** dipakai di laporan.

Hasil: `models\<model>\model.keras` dan `metadata.json`; grafik dan riwayat di `results\training_history\`.
Model terbaik dipilih berdasarkan validation loss. Data test tidak dipakai selama training.

## 11. Evaluasi

Evaluasi otomatis berjalan setelah training. Untuk mengulang:

```bat
python scripts\evaluate.py
```

Keluaran: `results\metrics\` (accuracy, precision, recall, F1 makro, classification report) dan `results\confusion_matrix\`.
Untuk laporan, hindari mengubah pengaturan berkali-kali berdasarkan skor test; gunakan validation untuk itu.

## 12–13. Menjalankan website

```bat
python app.py
```

atau klik dua kali `run.bat`. Buka **http://127.0.0.1:5000**.

## 14. Upload gambar

Menu **Classification** → tarik gambar atau klik kotaknya → pilih model → **Predict**. JPG/JPEG/PNG, maksimal 8 MB.

## 15. Kamera

Menu **Camera** → **Start Camera** → izinkan akses → **Capture Photo** → **Retake Photo** bila perlu → **Predict Image** → **Stop Camera**.
Gunakan alamat `127.0.0.1` atau `localhost`; browser memblokir kamera pada alamat jaringan tanpa HTTPS.

## 16. Grad-CAM

Menu **Grad-CAM** → unggah satu atau beberapa gambar → pilih → **Jalankan Grad-CAM**. Dari terminal:

```bat
python scripts\generate_gradcam.py foto.jpg --out hasil_gradcam
```

## Foto untuk tampilan website

Sebelum dataset disiapkan, website memakai ilustrasi. Untuk foto pilihan sendiri, taruh di `static\images\custom\` dengan nama `hero.jpg`, `coast.jpg`, `desert.jpg`, `forest.jpg`, `glacier.jpg`, `mountain.jpg`. Pastikan Anda berhak memakainya.

## Pengujian otomatis

```bat
pip install pytest
python -m pytest tests -q
```

Uji memakai gambar acak sementara dan tidak memerlukan dataset asli.

## Struktur

```text
app.py, config.py        aplikasi Flask dan konfigurasi
scripts/                 inspect_dataset, prepare_dataset, train, evaluate, generate_gradcam
utils/                   loader dataset, preprocessing, arsitektur, prediksi, Grad-CAM
templates/, static/      tampilan web
dataset/ models/ results/  data, model, dan hasil (diisi saat dijalankan)
uploads/                 kosong: gambar unggahan diproses di memori
```

Gambar hasil Grad-CAM disimpan di `static\results\` (20 set terakhir).

## Masalah umum

| Gejala | Solusi |
|---|---|
| `No matching distribution found for tensorflow` | Versi Python salah atau 32-bit. Pakai 3.12 64-bit, hapus folder `.venv`, jalankan `setup.bat` lagi. |
| `DLL load failed` saat import TensorFlow | Pasang Microsoft Visual C++ Redistributable x64 terbaru. |
| Instalasi gagal karena path terlalu panjang | Pindahkan project ke `C:\Projects\`. |
| "Model ... belum dilatih" | Jalankan perintah training yang ditampilkan. |
| Port 5000 terpakai | Ubah `PORT` di `config.py`. |

## Batasan

- Model hanya mengenal lima kelas. Foto apa pun akan dimasukkan ke salah satunya.
- Grad-CAM menunjukkan wilayah perhatian secara kasar, bukan bukti model "memahami" objek.
- Server ini untuk penggunaan lokal, bukan untuk dipublikasikan ke internet.

## Lisensi aset

Chart.js (MIT), font Figtree dan Source Serif 4 (SIL OFL); berkas lisensinya ada di `static/`.

## Fitur tambahan

**Image Quality Check** (halaman Classification dan Camera). Setelah gambar dipilih atau difoto, sistem memeriksa validitas berkas, resolusi, ketajaman, dan kecerahan, lalu memberi nilai Good, Acceptable, atau Poor. Gambar Poor hanya bisa diproses setelah Anda mencentang persetujuan. Ambangnya heuristik (`utils/quality.py`): pemandangan yang sangat halus, seperti kabut atau salju rata, bisa dinilai buram. Untuk melihat penilaiannya pada data Anda: `python scripts\check_quality.py dataset\processed\test`.

**AI Model Comparison Prediction.** Di halaman Classification, klik **Compare Both Models**. Kedua model harus sudah dilatih.

**3D AI Scanning Experience.** Di halaman Classification: gambar tampil sebagai kartu 3D, ada garis pemindai, dan lima status mengikuti proses asli (analisis ditampilkan minimal 0,9 detik agar terlihat). Bila Windows disetel mengurangi animasi, gerakannya otomatis diminimalkan.

## Penyaring "bukan pemandangan" (Camera)

Buat sekali setelah `prepare_dataset.py` (tanpa training ulang, memakai bobot ImageNet DenseNet121):

```bat
python scripts\build_landscape_filter.py
```

Hasilnya `models\landscape_filter.npz`. Foto kamera yang tidak mirip pemandangan mana pun di data train ditolak dengan pesan "Bukan menunjukkan gambar pemandangan". Penyaring ini bisa salah; uji foto Anda dengan `--test foto.jpg`, dan ubah `REJECT_PERCENTILE` di `utils/landscape_filter.py` lalu buat ulang bila perlu (lebih besar = lebih ketat).
