# Klasifikasi Jenis Buah Segar (Apel, Jeruk, Pisang) dengan CNN dan Transfer Learning MobileNetV2

Proyek UAS **IS794 Deep Learning** (Semester Ganjil 2026/2027), Program Studi Sistem Informasi, Universitas Multimedia Nusantara. Fokus: pembagian data per grup (anti-*data leakage*), uji ketahanan, dan Grad-CAM.

---

## 📋 Overview

Pengenalan jenis buah otomatis dibutuhkan untuk sortasi pangan, kasir tanpa barcode, dan aplikasi informasi gizi. Pada UTS, CNN sederhana dengan pembagian data acak mencapai akurasi tinggi, tetapi dua hal belum terjawab: (1) foto berurutan/berulang bisa masuk ke *train* dan *test* sekaligus (*data leakage*), dan (2) belum diketahui apakah model benar-benar mengenali buah atau hanya memanfaatkan latar dan pencahayaan (*shortcut learning*).

**Tujuan:** membangun pengklasifikasi tiga kelas buah segar dengan evaluasi yang lebih jujur dan dapat dipakai langsung.

- **Data:** 1.000 foto primer (apel, jeruk, pisang) hasil pemotretan tim; 901 gambar setelah pembersihan.
- **Metode:** pembersihan data, deteksi *near-duplicate* (pHash), split 70/15/15 per grup (`StratifiedGroupKFold`), perbandingan 4 model, evaluasi (akurasi, macro-F1, uji ketahanan, Grad-CAM).
- **Hasil utama:** MobileNetV2 fine-tune terbaik (test acc 100%, macro-F1 100%) dan jauh lebih tahan *noise*/*blur* daripada CNN dari nol.

### Key Features

- **Audit kebocoran data:** pHash + pengelompokan foto mirip; test dengan near-duplicate di train turun dari 2,2% (split acak) menjadi 0,0% (split per grup).
- **Perbandingan 4 model:** CNN UTS, CNN + augmentasi, MobileNetV2 *frozen*, MobileNetV2 *fine-tune*.
- **Uji ketahanan:** gelap, terang, noise Gaussian, dan blur.
- **Explainability:** Grad-CAM untuk memeriksa area citra yang dipakai model.
- **Deployment:** aplikasi web Gradio (unggah foto, tampil probabilitas tiga kelas).

---

## 🎯 Key Contributions

- Audit kebocoran berbasis pHash dan pembagian data per grup pada dataset primer buatan sendiri.
- Evaluasi yang tidak hanya bergantung pada akurasi: *validation loss* sebagai pemilih model dan uji ketahanan sebagai pembeda model (akurasi test mengalami *ceiling effect*).
- Analisis Grad-CAM untuk menilai risiko *shortcut learning*.
- Aplikasi web yang dapat dipakai langsung untuk prediksi jenis buah.

---

## Project Architecture / Research Workflow

<p align="center">
  <img src="assets/framework.png" alt="Kerangka penelitian">
</p>

| Tahap | Proses | Tools |
|-------|--------|-------|
| 1 | Akuisisi 1.000 foto (apel/jeruk/pisang) | Kamera ponsel |
| 2 | Cleaning: koreksi EXIF, resize 768 px, hapus duplikat identik (SHA-256) | Python, Pillow |
| 3 | Grup near-duplicate (pHash + nomor berkas), 843 grup | imagehash |
| 4 | Split 70/15/15 per grup | scikit-learn `StratifiedGroupKFold` |
| 5 | Pipeline data: `resize_with_pad` 224×224 + augmentasi | TensorFlow/Keras |
| 6 | Pelatihan 4 model | TensorFlow/Keras, Google Colab |
| 7 | Evaluasi: val loss, test acc/F1, ketahanan, Grad-CAM | scikit-learn, matplotlib |
| 8 | Deployment aplikasi web | Gradio, Hugging Face Spaces |

---

## 🚀 Installation

### Requirements

- Python 3.10+
- TensorFlow 2.21 (eksperimen dijalankan di Google Colab tanpa GPU)
- Gradio
- Pillow, NumPy, scikit-learn, matplotlib, imagehash

### Setup

1. Clone repository:
```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
```

2. Buat environment:
```bash
conda create -n fruit-cls python=3.10
conda activate fruit-cls
```

3. Install dependensi:
```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Preparation

### Dataset Foto Buah Segar (Primer)

Dataset dikumpulkan sendiri oleh tim menggunakan kamera ponsel (nama berkas `IMG_xxxx`, format JPG/PNG/HEIC/HEIF). Bukan dataset sekunder dari repository lain.

| Kelas | Mentah | Setelah cleaning | Train | Validation | Test |
|-------|--------|------------------|-------|------------|------|
| Apel | 353 | 306 | 220 | 44 | 42 |
| Jeruk | 310 | 279 | 198 | 42 | 39 |
| Pisang | 337 | 316 | 228 | 42 | 46 |
| **Total** | **1.000** | **901** | **646** | **128** | **127** |

- Orientasi gambar: 760 gambar 576×768, 87 gambar 768×576, 53 gambar 768×768, 1 gambar 594×768.
- Format setelah cleaning: JPEG kualitas 92, sisi terpanjang 768 px.

<p align="center">
  <img src="assets/class_samples.png" alt="Contoh gambar per kelas" width="70%">
</p>

### Download

**Dataset:** [GANTI DENGAN LINK DATASET (Google Drive / Kaggle / Mendeley)]

Susunan folder setelah diunduh:
```
dataset/
├── apel/
├── jeruk/
└── pisang/
```
Pembagian train/validation/test dilakukan di dalam notebook (per grup, seed 42), bukan dengan folder terpisah.

---

## 🏋️ Training

Seluruh pelatihan dijalankan lewat notebook `IS794_Group5_UAS_project.ipynb` (Google Colab, TensorFlow 2.21, tanpa GPU, seed 42).

| Model | Arsitektur | Parameter | Epoch maks / LR |
|-------|-----------|-----------|-----------------|
| A. CNN UTS | 3 blok Conv(32/64/128)+MaxPool, Dense 128, Dropout 0,3, tanpa augmentasi | 11.169.347 | 25 / 1e-3 |
| B. CNN + augmentasi | Blok Conv sama, GAP, Dense 128, Dropout 0,4 | 110.147 | 25 / 1e-3 |
| C. MobileNetV2 frozen | ImageNet dibekukan, head: GAP, Dropout 0,3, Dense 3 | 2.261.827 | 15 / 1e-3 |
| D. MobileNetV2 fine-tune | Lanjutan C, 30 layer terakhir dibuka (BatchNorm tetap beku) | 2.261.827 | 15 / 1e-5 |

Konfigurasi umum: optimizer Adam, loss sparse categorical cross-entropy, batch size 32, `EarlyStopping` pada `val_loss` (patience 5, bobot terbaik dipulihkan). Augmentasi (hanya saat training): flip horizontal, rotasi 0,08, zoom 0,15, kecerahan 0,25, kontras 0,25. Model terbaik dipilih berdasarkan *validation loss*, bukan akurasi test.

Cara menjalankan: buka notebook di Google Colab, arahkan path dataset, lalu jalankan semua sel (Runtime → Run all).

---

## 📊 Results

### Perbandingan model

| Model | Val loss | Val acc | Test acc | Test macro-F1 |
|-------|----------|---------|----------|---------------|
| A. CNN UTS | 0,0101 | 1,0000 | 1,0000 | 1,0000 |
| B. CNN + augmentasi | 0,0778 | 0,9609 | 0,9685 | 0,9674 |
| C. MobileNetV2 frozen | 0,0067 | 1,0000 | 1,0000 | 1,0000 |
| **D. MobileNetV2 fine-tune** | **0,0003** | **1,0000** | **1,0000** | **1,0000** |

<p align="center">
  <img src="assets/training_curves.png" alt="Kurva akurasi dan loss" width="80%">
</p>

### Audit kebocoran data

| Skema split | Test dengan near-duplicate di train |
|-------------|-------------------------------------|
| Acak (cara UTS) | 2,2% |
| Per grup (UAS) | 0,0% |

### Uji ketahanan (akurasi test)

| Model | Normal | Gelap | Terang | Noise | Blur |
|-------|--------|-------|--------|-------|------|
| A. CNN UTS | 1,0000 | 0,9764 | 0,9843 | 0,6614 | 0,6929 |
| D. MobileNetV2 fine-tune | 1,0000 | 0,9921 | 1,0000 | 0,9291 | 0,9213 |

### Confusion matrix dan Grad-CAM

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix" width="70%">
</p>
<p align="center">
  <img src="assets/gradcam.png" alt="Grad-CAM model D" width="80%">
</p>

### Catatan penting

- Tiga model mencapai 100% pada test set (*ceiling effect*), sehingga pembeda model adalah validation loss dan uji ketahanan.
- Dengan 127 gambar test dan 0 kesalahan, batas atas tingkat kesalahan sekitar 2,4% (aturan tiga, 95%).
- Test set kecil dan berasal dari sumber yang sama dengan data latih; uji eksternal dengan latar/pencahayaan berbeda belum dilakukan.
- Grad-CAM menunjukkan aktivasi dominan pada buah, namun sebagian kecil jatuh pada bayangan/tepi latar; ketergantungan pada konteks belum dapat dikesampingkan.

### Deployment

Aplikasi web Gradio (`app.py`): pengguna mengunggah foto buah, aplikasi menerapkan koreksi EXIF dan `resize_with_pad` 224×224 seperti saat pelatihan, lalu menampilkan probabilitas apel, jeruk, dan pisang.

```bash
python app.py
```

Demo: [GANTI DENGAN LINK HUGGING FACE SPACES]

---

## 🏗️ Project Structure

```
<nama-repo>/
├── IS794_Group5_UAS_project.ipynb   # Notebook utama (cleaning, split, training, evaluasi, Grad-CAM)
├── app.py                           # Aplikasi web Gradio
├── fruit_classifier.keras           # Model terbaik (MobileNetV2 fine-tune, 21,78 MB)
├── class_names.json                 # Label kelas
├── requirements.txt                 # Dependensi Python
├── assets/                          # Gambar untuk README
└── README.md
```

---

## 📝 Citation

Proyek ini tidak terkait publikasi. Jika dipakai sebagai referensi:

```
Group 5 IS794 (2026). Klasifikasi Jenis Buah Segar (Apel, Jeruk, Pisang) Menggunakan
CNN dan Transfer Learning MobileNetV2. Universitas Multimedia Nusantara.
```

---

## 🙏 Acknowledgments

- Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN).
- Dosen pengampu: Monika Evelin Johan S.Kom., M.M.SI..

---

## 📧 Contact

Untuk pertanyaan atau masalah:
- Buka *issue* di GitHub
- Email ketua kelompok: amandaaeu30@gmail.com

Anggota: Ajeng Purnama Putri Melani, Alexander Garren, Tasya Amanda, Kesya Nanda Khairina, Febrian Wiguna.

---

## 📜 License

Dirilis di bawah MIT License. Lihat berkas [LICENSE](LICENSE). *(Ganti jika kelompok memilih lisensi lain.)*
