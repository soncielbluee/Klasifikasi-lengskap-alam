# NatureLens AI

**Discover Nature Through Artificial Intelligence.**

Klasifikasi Lanskap Alam Menggunakan Custom CNN dan DenseNet121 Berbasis Web dengan Grad-CAM.

## Live Demo

https://klasifikasi-lengskap-alam-production.up.railway.app

## 1. Deskripsi Proyek

### Latar Belakang
Mengenali jenis lanskap dari sebuah foto mudah bagi manusia, tetapi bagi komputer perlu mempelajari pola warna, tekstur, dan bentuk. Beberapa lanskap juga memiliki ciri yang mirip, misalnya pegunungan bersalju dan gletser. Proyek ini memakai deep learning untuk mengklasifikasikan lima jenis lanskap dan menampilkan bagian gambar yang memengaruhi prediksi, sehingga keputusan model bisa diperiksa.

### Tujuan
1. Mengklasifikasikan gambar ke dalam kelas Coast, Desert, Forest, Glacier, dan Mountain.
2. Membandingkan model yang dilatih dari nol (Custom CNN) dengan model transfer learning (DenseNet121).
3. Menyediakan aplikasi web interaktif untuk unggah gambar dan kamera.
4. Menjelaskan prediksi DenseNet121 secara visual dengan Grad-CAM (Explainable AI).

## 2. Dataset

Sumber: [Landscape Recognition Image Dataset (Kaggle)](https://www.kaggle.com/datasets/utkarshsaxenadn/landscape-recognition-image-dataset-12k-images), berisi sekitar 12.000 gambar. Proyek ini memakai 6.000 gambar yang seimbang (seed 42). Gambar kembar dan berkas rusak dilewati, dan gambar tidak dipindahkan antar-split.

| Kelas | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Coast | 1000 | 150 | 50 | 1200 |
| Desert | 1000 | 150 | 50 | 1200 |
| Forest | 1000 | 150 | 50 | 1200 |
| Glacier | 1000 | 150 | 50 | 1200 |
| Mountain | 1000 | 150 | 50 | 1200 |
| **Total** | **5000** | **750** | **250** | **6000** |

Augmentasi dilakukan saat training saja: flip horizontal, rotasi kecil, zoom, dan kontras.

## 3. Deskripsi Model

| | Custom CNN | DenseNet121 |
|---|---|---|
| Pendekatan | Dilatih dari nol | Transfer learning (ImageNet) |
| Ukuran input | 160 x 160 | 224 x 224 |
| Arsitektur | 4 blok konvolusi (32, 64, 128, 256 filter), Global Average Pooling, Dense 256, Softmax | Backbone DenseNet121, Global Average Pooling, Dropout, Softmax |
| Training | Maksimal 30 epoch, learning rate 0,001 | Maksimal 15 epoch, lalu fine-tuning 60 lapisan terakhir maksimal 10 epoch (learning rate 0,00001) |

Keduanya memakai optimizer Adam, loss categorical crossentropy, batch size 32, early stopping, dan penurunan learning rate otomatis. Model terbaik dipilih berdasarkan validation loss.

## 4. Hasil dan Analisis

Evaluasi pada 250 gambar testing (50 per kelas). Precision, recall, dan F1-score adalah rata-rata makro.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 80,40% | 80,78% | 80,40% | 79,68% |
| **DenseNet121** | **90,40%** | **90,32%** | **90,40%** | **90,22%** |

### Hasil per kelas

| Kelas | CNN Precision | CNN Recall | CNN F1 | DenseNet Precision | DenseNet Recall | DenseNet F1 |
|---|---:|---:|---:|---:|---:|---:|
| Coast | 87,18% | 68,00% | 76,40% | 92,45% | 98,00% | 95,15% |
| Desert | 80,00% | 96,00% | 87,27% | 88,89% | 96,00% | 92,31% |
| Forest | 87,27% | 96,00% | 91,43% | 97,96% | 96,00% | 96,97% |
| Glacier | 71,67% | 86,00% | 78,18% | 86,27% | 88,00% | 87,13% |
| Mountain | 77,78% | 56,00% | 65,12% | 86,05% | 74,00% | 79,57% |

### Analisis
- **DenseNet121 lebih unggul**, dengan accuracy 10 poin lebih tinggi (226 gambar benar dari 250, dibanding 201). Bobot ImageNet membuatnya sudah mengenal banyak pola visual sebelum dilatih, sedangkan Custom CNN harus belajar dari nol dengan 5.000 gambar.
- **Mountain paling sulit** bagi kedua model. Recall Custom CNN hanya 56% (28 dari 50) dan DenseNet121 74% (37 dari 50). Kemungkinan penyebabnya, foto pegunungan sering memuat salju, hutan, atau air yang juga menjadi ciri kelas lain.
- **Forest paling mudah** (F1 91,43% dan 96,97%), kemungkinan karena warna hijau dan tekstur pepohonannya khas.
- **Coast** meningkat paling besar pada recall, dari 68% menjadi 98%.
- **Keterbatasan:** data testing hanya 50 gambar per kelas, sehingga satu gambar bernilai 2 poin recall.

### Confusion Matrix

| Custom CNN | DenseNet121 |
|---|---|
| ![Confusion matrix Custom CNN](results/confusion_matrix/custom_cnn.png) | ![Confusion matrix DenseNet121](results/confusion_matrix/densenet121.png) |

### Grafik Training

| | Custom CNN | DenseNet121 |
|---|---|---|
| Accuracy | ![Accuracy Custom CNN](results/training_history/custom_cnn_accuracy.png) | ![Accuracy DenseNet121](results/training_history/densenet121_accuracy.png) |
| Loss | ![Loss Custom CNN](results/training_history/custom_cnn_loss.png) | ![Loss DenseNet121](results/training_history/densenet121_loss.png) |

## 5. Fitur Aplikasi

- Klasifikasi dari unggahan gambar atau kamera
- Perbandingan prediksi kedua model
- Visualisasi Grad-CAM
- Pengecekan kualitas gambar (resolusi, ketajaman, kecerahan)
- Penyaring foto bukan pemandangan pada kamera
- Halaman perbandingan metrik, Nature Explorer, dan diagram interaktif Custom CNN

## 6. Instalasi dan Menjalankan

Butuh Python 3.10 sampai 3.13 (64-bit).

```bat
git clone https://github.com/soncielbluee/Klasifikasi-lengskap-alam.git
cd Klasifikasi-lengskap-alam
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Dataset dan model tidak disertakan di repositori. Unduh dataset dari Kaggle, ekstrak ke `dataset\original\`, lalu jalankan:

```bat
python scripts\prepare_dataset.py
python scripts\train.py --model custom_cnn
python scripts\train.py --model densenet121 --fine-tune
python scripts\evaluate.py
python scripts\build_landscape_filter.py
python app.py
```

Buka http://127.0.0.1:5000.

## 7. Struktur Proyek

```text
app.py, config.py   aplikasi Flask dan konfigurasi
scripts/            persiapan data, training, evaluasi
utils/              preprocessing, arsitektur, prediksi, Grad-CAM
templates/, static/ tampilan web
results/            grafik dan metrik evaluasi
tests/              pengujian otomatis
```

## Batasan

- Model hanya mengenal lima kelas.
- Grad-CAM menunjukkan wilayah perhatian secara kasar.

## Lisensi Aset

Chart.js (MIT), font Figtree dan Source Serif 4 (SIL OFL).
