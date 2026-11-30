# AIDERv2 Disaster Image Classification Using Transfer Learning

> **Analisis Komparatif Arsitektur CNN Modern dan Vision Transformer untuk Klasifikasi Citra Udara Bencana Menggunakan Transfer Learning**

[![Python](https://img.shields.io/badge/Python-3.13.16-blue.svg)](requirements-kaggle.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c.svg)](requirements-kaggle.txt)
[![timm](https://img.shields.io/badge/timm-1.0.30-orange.svg)](requirements-kaggle.txt)
[![Dataset](https://img.shields.io/badge/Dataset-AIDERv2%20(Zenodo)-1b9e77.svg)](https://zenodo.org/records/10891054)

---

## Daftar Isi
1. [Gambaran Umum Proyek](#1-gambaran-umum-proyek)
2. [Tujuan Penelitian](#2-tujuan-penelitian)
3. [Dataset](#3-dataset)
4. [Audit Kualitas Data & Cleaning](#4-audit-kualitas-data--cleaning)
5. [Metodologi](#5-metodologi)
6. [Arsitektur Model](#6-arsitektur-model)
7. [Desain Eksperimen](#7-desain-eksperimen)
8. [Hasil Eksperimen](#8-hasil-eksperimen)
9. [Temuan Utama](#9-temuan-utama)
10. [Keterbatasan Penelitian](#10-keterbatasan-penelitian)
11. [Lingkungan & Cara Menjalankan](#11-lingkungan--cara-menjalankan)
12. [Struktur Repository](#12-struktur-repository)
13. [Sitasi Dataset & Referensi](#13-sitasi-dataset--referensi)
14. [Status Proyek](#14-status-proyek)

---

## 1. Gambaran Umum Proyek

Proyek ini melakukan studi komparatif klasifikasi citra udara (*aerial disaster image classification*) pada dataset **AIDERv2** dengan empat kategori kondisi:
- **Earthquake** (kerusakan akibat gempa bumi)
- **Flood** (banjir)
- **Fire** (kebakaran/asap)
- **Normal** (kondisi normal tanpa bencana)

Penelitian ini membandingkan dua keluarga arsitektur visi komputer — **Convolutional Neural Networks (CNN)** modern (**ResNet-50** dan **EfficientNet-B0**) serta **Vision Transformer** (**ViT-B/16**) — menggunakan pendekatan *transfer learning* berbasis bobot *pretrained* ImageNet. Selain akurasi klasifikasi, proyek ini menekankan integritas evaluasi melalui audit kebocoran data berbasis SHA-256, penanganan ketidakseimbangan kelas, isolasi ketat *Test set*, serta analisis efisiensi komputasi.

---

## 2. Tujuan Penelitian

1. Membandingkan performa **ResNet-50**, **EfficientNet-B0**, dan **ViT-B/16** pada klasifikasi citra udara bencana AIDERv2.
2. Membandingkan strategi **Feature Extraction** dan **Fine-Tuning** secara terkontrol pada setiap arsitektur.
3. Mengevaluasi kinerja model menggunakan **Accuracy**, **Precision Macro**, **Recall Macro**, dan **Macro F1** sebagai metrik utama.
4. Menganalisis *trade-off* antara performa klasifikasi dan efisiensi komputasi (waktu pelatihan, latensi inferensi per gambar, jumlah parameter, serta ukuran *checkpoint*).

---

## 3. Dataset

- **Nama Dataset:** AIDERv2 (*Aerial Image Dataset for Emergency Response Applications v2*)
- **Sumber Resmi Dataset:** [Zenodo Record 10891054](https://zenodo.org/records/10891054) (dieksekusi di Kaggle melalui dataset `kopalyazid/aiderv2-disaster-classification`)
- **Total Data Awal:** `16,723` citra (`Train`: `13,399`, `Val`: `1,670`, `Test`: `1,654`)
- **Spesifikasi Citra:** Resolusi seragam `224 × 224` piksel, format `PNG`, mode warna `RGB`
- **Catatan Distribusi Ulang:** Repository ini **tidak** mengunggah atau mendistribusikan ulang seluruh dataset mentah; hanya 8 sampel representatif kecil (2 per kelas) yang disertakan di [`assets/representative_dataset_samples/`](assets/representative_dataset_samples/).

### Distribusi Kelas Aktual (Sebelum vs. Sesudah Cleaning)

| Split | Kelas | Awal | Dihapus | Bersih (`After`) | Persentase dalam Split |
|---|---|---:|---:|---:|---:|
| **Train** | Earthquake | 1,927 | 0 | 1,927 | 14.42% |
| **Train** | Fire | 3,509 | 0 | 3,509 | 26.25% |
| **Train** | Flood | 4,063 | 32 | 4,031 | 30.16% |
| **Train** | Normal | 3,900 | 0 | 3,900 | 29.18% |
| **Val** | Earthquake | 239 | 0 | 239 | 14.32% |
| **Val** | Fire | 439 | 0 | 439 | 26.30% |
| **Val** | Flood | 505 | 1 | 504 | 30.20% |
| **Val** | Normal | 487 | 0 | 487 | 29.18% |
| **Test** | Earthquake | 239 | 0 | 239 | 14.45% |
| **Test** | Fire | 436 | 0 | 436 | 26.36% |
| **Test** | Flood | 502 | 0 | 502 | 30.35% |
| **Test** | Normal | 477 | 0 | 477 | 28.84% |

Kelas `Earthquake` hanya menyumbang **14.41%** (`2,405` dari `16,690` citra bersih), kurang dari setengah kelas `Flood` (**30.18%**, `5,037` citra). Oleh karena itu, **Macro F1** digunakan sebagai metrik seleksi dan evaluasi utama agar setiap kelas memperoleh bobot evaluasi yang setara (`25%`).

![Distribusi Dataset AIDERv2](docs/figures/dataset_distribution.png)

---

## 4. Audit Kualitas Data & Cleaning

Audit kriptografis **SHA-256** pada seluruh `16,723` citra asli mengungkap adanya duplikat identik baik antar-split (*data leakage*) maupun di dalam split yang sama:

- **Unique SHA-256 Hashes:** `16,690`
- **Total Grup Duplikat:** `32` grup (`65` berkas terdampak; `100%` berada pada kelas `Flood`)
  - **`12` grup *cross-split*:** `6` grup `Val–Train`, `5` grup `Test–Train`, dan `1` grup `Test–Val`
  - **`20` grup *within-split*:** seluruhnya di dalam `Train` (19 pasangan berukuran 2 dan 1 grup berukuran 3)
- **Konflik Label Kelas:** `0` grup
- **Total Berkas Redundan Dihapus:** `33` (`32` dari `Train/Flood`, `1` dari `Val/Flood`, `0` dari `Test`)

Pembersihan dilakukan secara *leakage-aware* ke direktori terpisah (`/kaggle/working/aiderv2_cleaned/`) dengan prioritas deterministik **`Test > Val > Train`** dan urutan leksikografis nama file untuk duplikat dalam split yang sama. Verifikasi pasca-cleaning memastikan:
- **Train:** `13,367` | **Validation:** `1,669` | **Test:** `1,654` | **Total:** `16,690`
- **0** duplikat *cross-split* maupun *within-split* tersisa, **0** konflik label, dan seluruh `16,690` gambar terbuka bersih sebagai `224 × 224 RGB PNG`.

![Audit Duplikat SHA-256 Sebelum dan Sesudah Cleaning](docs/figures/duplicate_audit.png)

Rincian lengkap tersedia pada [`results/duplicate_audit_summary.csv`](results/duplicate_audit_summary.csv), [`results/cleaning_summary.csv`](results/cleaning_summary.csv), dan [`docs/data_cleaning.md`](docs/data_cleaning.md).

---

## 5. Metodologi

Alur kerja eksperimen dijalankan dalam tujuh fase berurutan pada [`AIDERv2_Disaster_Classification.ipynb`](AIDERv2_Disaster_Classification.ipynb):

1. **Dataset Loading:** Pemindaian deterministik split resmi tanpa memodifikasi data sumber.
2. **Data Integrity Audit:** Perhitungan ulang SHA-256 seluruh `16,723` berkas dan pemeriksaan konflik label.
3. **Leakage-Aware Cleaning:** Deduplikasi deterministik (`Test > Val > Train`) serta verifikasi ulang hash dan keterbacaan RGB.
4. **Exploratory Data Analysis:** Analisis sebaran kelas, proporsi split, dimensi, serta identifikasi ketidakseimbangan kelas.
5. **Preprocessing & Augmentation:** Normalisasi dan interpolasi sesuai konfigurasi checkpoint (`timm.data.resolve_model_data_config`); augmentasi hanya pada `Train` (`RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation ±15°`, `ColorJitter`); *class weights* seimbang dihitung hanya dari `Train` bersih (`Earthquake: 1.734172`, `Fire: 0.952337`, `Flood: 0.829013`, `Normal: 0.856859`).
6. **Transfer Learning (Feature Extraction):** Membekukan seluruh parameter *backbone* (`requires_grad=False`) dan memaksa modul beku ke mode `eval()` melalui `set_training_mode()` agar statistik *BatchNorm* serta *Dropout* tidak berubah; hanya *classification head* yang dilatih.
7. **Transfer Learning (Fine-Tuning):** Membuka tahap akhir *backbone* bersama *classification head* dengan *learning rate* *backbone* `10×` lebih kecil dibanding *head*, sementara tahap awal *backbone* tetap pada mode `eval()`.
8. **Validation-Based Checkpoint Selection:** Seleksi *checkpoint* terbaik (`_best.pt`) dan *early stopping* (`patience = 4`) hanya berdasarkan **Validation Macro F1**.
9. **Held-Out Test Evaluation:** Evaluasi tunggal seluruh enam *checkpoint* terbaik pada `Test` bersih (`n = 1,654`), termasuk pengukuran latensi forward GPU murni dengan `torch.cuda.synchronize()`.

![Alur Kerja Penelitian](docs/figures/research_workflow.png)

---

## 6. Arsitektur Model

1. **ResNet-50 (`resnet50`)**: Jaringan konvolusional residual 50-layer dengan *bottleneck blocks* dan *skip connections* (`23.52M` total parameter; checkpoint `90.02 MB`).
2. **EfficientNet-B0 (`efficientnet_b0`)**: Arsitektur CNN ringan berbasis *Mobile Inverted Bottleneck (MBConv)*, *Squeeze-and-Excitation*, dan *compound scaling* (`4.01M` total parameter; checkpoint `15.60 MB`).
3. **Vision Transformer ViT-B/16 (`vit_base_patch16_224`)**: *Transformer encoder* 12-blok berbasis token *patch* `16 × 16` dengan *global self-attention* (`85.80M` total parameter; checkpoint `327.37 MB`).

---

## 7. Desain Eksperimen

Enam konfigurasi dievaluasi dengan `SEED = 42`, `AdamW` (`weight_decay = 1e-4`), `batch_size = 64`, `max_epochs = 15`, *early stopping* `patience = 4`, *mixed precision* (`AMP`), dan pemulihan penuh 5-komponen RNG (*Python, NumPy, PyTorch CPU/CUDA, DataLoader generators*):

| Experiment ID | Arsitektur | Strategi | Bagian Trainable | Backbone LR | Head LR | Trainable Params |
|---|---|---|---|---:|---:|---:|
| `resnet50_feature_extraction` | ResNet-50 | Feature Extraction | `fc` | — | `1e-3` | 8,196 |
| `resnet50_fine_tuning` | ResNet-50 | Fine-Tuning | `layer4`, `fc` | `1e-5` | `1e-4` | 14,972,932 |
| `efficientnet_b0_feature_extraction` | EfficientNet-B0 | Feature Extraction | `classifier` | — | `1e-3` | 5,124 |
| `efficientnet_b0_fine_tuning` | EfficientNet-B0 | Fine-Tuning | `blocks[-2:]`, `conv_head`, `bn2`, `classifier` | `1e-5` | `1e-4` | 3,160,864 |
| `vit_b16_feature_extraction` | ViT-B/16 | Feature Extraction | `head` | — | `1e-3` | 3,076 |
| `vit_b16_fine_tuning` | ViT-B/16 | Fine-Tuning | `blocks[-2:]`, `norm`, `head` | `1e-5` | `1e-4` | 14,180,356 |

Detail lengkap tersedia pada [`docs/experiment_configuration.md`](docs/experiment_configuration.md).

---

## 8. Hasil Eksperimen

Seluruh nilai berikut diambil langsung dari [`results/experiment_summary.csv`](results/experiment_summary.csv) pada evaluasi *held-out Test set* (`n = 1,654`, seluruhnya berjalan pada `batch_size = 64` tanpa *CUDA OOM*):

| Konfigurasi | Best Ep | Val Macro F1 | Test Accuracy | Test Precision Macro | Test Recall Macro | Test Macro F1 | Train Time (s) | Infer (ms/img) | Ckpt Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet50_feature_extraction` | 15 | 0.942069 | 0.948609 | 0.948014 | 0.942760 | 0.945196 | 677.08 | 1.2767 | 90.02 |
| `resnet50_fine_tuning` | 15 | 0.930706 | 0.937727 | 0.943144 | 0.931218 | 0.935755 | 714.36 | 1.2853 | 90.02 |
| `efficientnet_b0_feature_extraction` | 14 | 0.920734 | 0.927449 | 0.922040 | 0.924680 | 0.923303 | 657.42 | 0.8377 | 15.60 |
| `efficientnet_b0_fine_tuning` | 15 | 0.950243 | 0.952237 | 0.952726 | 0.947021 | 0.949716 | 671.68 | 0.8000 | 15.60 |
| `vit_b16_feature_extraction` | 4 *(stop 8)* | 0.971078 | 0.975816 | 0.973317 | 0.972964 | 0.973107 | 414.42 | 2.8681 | 327.37 |
| **`vit_b16_fine_tuning`** | **11** | **0.985010** | **0.988513** | **0.989871** | **0.985452** | **0.987543** | **858.24** | **2.8701** | **327.37** |

> **Catatan Protokol Inferensi:** `Infer (ms/img)` mengukur waktu *forward pass* GPU murni (`model(images)`) dengan sinkronisasi CUDA sebelum dan sesudah inferensi pada `batch_size = 64` (tidak termasuk I/O disk DataLoader maupun transformasi CPU).

| Perbandingan Feature Extraction vs. Fine-Tuning | Kurva Validasi Loss & Macro F1 |
|---|---|
| ![Perbandingan Eksperimen](docs/figures/experiment_comparison.png) | ![Kurva Training dan Validasi](docs/figures/training_curves.png) |

| Confusion Matrix Model Terbaik (`ViT-B/16 Fine-Tuning`) | Perbandingan Efisiensi Komputasi |
|---|---|
| ![Confusion Matrix ViT-B/16 Fine-Tuning](docs/figures/confusion_matrix_best_model.png) | ![Perbandingan Efisiensi](docs/figures/efficiency_comparison.png) |

---

## 9. Temuan Utama

1. **ViT-B/16 Fine-Tuning Mencapai Performa Tertinggi:** Meraih Validation Macro F1 **`0.985010`** (epoch `11`), Test Macro F1 **`0.987543`**, dan Test Accuracy **`0.988513`** (`1,635 / 1,654` citra benar; hanya `19` kesalahan). Pada kelas minoritas `Earthquake`, model ini mencapai Precision **`1.0000`**, Recall **`0.9623`**, dan F1 **`0.9808`**.
2. **ViT-B/16 Feature Extraction Tetap Sangat Kompetitif:** Bahkan tanpa membuka *backbone* (`3,076` parameter dilatih, berhenti dini di epoch `8`), ViT-B/16 FE mencatat Test Macro F1 **`0.973107`**, melampaui seluruh konfigurasi CNN.
3. **Fine-Tuning Tidak Selalu Meningkatkan Semua Arsitektur:** *Fine-Tuning* meningkatkan performa secara nyata pada **EfficientNet-B0** (`+0.026413` Test Macro F1) dan **ViT-B/16** (`+0.014436`), tetapi sedikit menurunkan **ResNet-50** (`0.945196` → `0.935755`, Δ = `-0.009441`) akibat naiknya salah klasifikasi `Flood` menjadi `Normal` (`40` vs. `16` gambar).
4. **Keunggulan Efisiensi EfficientNet-B0:** `EfficientNet-B0 Fine-Tuning` mencapai Test Macro F1 **`0.949716`** dengan ukuran *checkpoint* **`15.60 MB`** (**21× lebih kecil** daripada ViT-B/16) dan latensi forward GPU **`0.8000 ms/img`** (**3.59× lebih cepat** daripada ViT-B/16).
5. **Trade-off Akurasi vs. Efisiensi:** Pemilihan model bergantung pada konteks implementasi — **ViT-B/16 Fine-Tuning** ideal untuk pemrosesan server/cloud berakurasi tinggi, sedangkan **EfficientNet-B0 Fine-Tuning** lebih sesuai untuk perangkat UAV/*edge* yang terbatas memori dan latensi.

---

## 10. Keterbatasan Penelitian

1. **Single Random Seed (`SEED = 42`):** Eksperimen dijalankan pada satu *seed*, sehingga simpangan baku antar-inisialisasi tidak diukur.
2. **Deduplikasi Berbasis SHA-256 Eksak:** Pembersihan menghilangkan berkas identik secara byte (`33` berkas), tetapi belum menguji *near-duplicate* perseptual (misalnya via *perceptual hashing* / pHash) pada *frame* berdekatan dari rekaman udara yang sama.
3. **Resolusi Input Tetap (`224 × 224`):** Pengubahan ukuran ke `224 × 224` dapat mengaburkan detail retakan struktur halus pada kelas `Earthquake`.
4. **Belum Ada Validasi Lintas-Wilayah/Event Eksternal:** Dataset tidak menyediakan metadata geografis atau ID kejadian bencana untuk menguji generalisasi ke wilayah di luar AIDERv2.
5. **Cakupan Hasil Terbatas pada Protokol Ini:** Seluruh kesimpulan merepresentasikan hasil pada AIDERv2 bersih di bawah konfigurasi *hyperparameter* tetap ini, bukan jaminan performa universal untuk seluruh data bencana dunia nyata.

---

## 11. Lingkungan & Cara Menjalankan

### Lingkungan Kaggle Terverifikasi
- **GPU:** NVIDIA Tesla T4 (`14.56 GB` VRAM), CUDA `13.0`, AMP `True`
- **Software:** Python `3.13.16`, PyTorch `2.11.0+cu130`, Torchvision `0.26.0+cu130`, `timm 1.0.30` (lihat [`requirements-kaggle.txt`](requirements-kaggle.txt))

### Langkah Menjalankan di Kaggle
1. Impor [`AIDERv2_Disaster_Classification.ipynb`](AIDERv2_Disaster_Classification.ipynb) ke Kaggle Notebooks.
2. Tambahkan (*attach*) dataset input `kopalyazid/aiderv2-disaster-classification` (`/kaggle/input/datasets/kopalyazid/aiderv2-disaster-classification`).
3. Aktifkan akselerator **GPU T4** dan aktifkan opsi **Internet** (untuk mengunduh bobot *pretrained* `timm`).
4. Verifikasi ketersediaan dependensi melalui *cell* pertama (notebook tidak menginstal ulang/menurunkan versi paket bawaan Kaggle).
5. Jalankan seluruh *cell* secara berurutan dari atas hingga selesai (mendukung *resume* otomatis dari `_last.pt` jika sesi terputus).
6. Unduh seluruh artefak hasil dari `/kaggle/working/aiderv2_experiment_outputs/` atau arsip `/kaggle/working/aiderv2_experiment_outputs.zip`.

---

## 12. Struktur Repository

```text
aiderv2-disaster-classification/
├── README.md                              # Dokumentasi utama repository (Bahasa Indonesia)
├── AIDERv2_Disaster_Classification.ipynb  # Notebook lengkap Phase A–G (41 cell)
├── requirements-kaggle.txt                # Daftar versi library terverifikasi di Kaggle
├── .gitignore                             # Aturan eksklusi checkpoint, raw dataset, secret, & cache
├── docs/                                  # Dokumentasi teknis mendalam & 7 figur ringkasan
│   ├── project_overview.md
│   ├── research_methodology.md
│   ├── dataset_documentation.md
│   ├── data_cleaning.md
│   ├── experiment_configuration.md
│   ├── results_and_discussion.md
│   ├── limitations.md
│   ├── references.md
│   └── figures/                           # Grafik siap baca & siap pakai untuk Canva
├── results/                               # CSV hasil eksperimen, audit, dan inventaris checkpoint
│   ├── experiment_summary.csv
│   ├── classification_reports.csv
│   ├── training_history.csv
│   ├── dataset_distribution.csv
│   ├── duplicate_audit_summary.csv
│   ├── cleaning_summary.csv
│   └── checkpoint_inventory.csv
├── src/
│   └── README.md                          # Penjelasan jujur lokasi kode implementasi (di notebook)
└── assets/
    └── representative_dataset_samples/    # 8 sampel citra representatif (2 per kelas) + manifest
```

---

## 13. Sitasi Dataset & Referensi

- **Dataset AIDERv2:** [Zenodo Record 10891054](https://zenodo.org/records/10891054) (Kaggle mirror: `kopalyazid/aiderv2-disaster-classification`).
- **ResNet-50:** He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- **EfficientNet-B0:** Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- **Vision Transformer (ViT-B/16):** Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR.
- **Frameworks:** PyTorch (`2.11.0+cu130`), Torchvision (`0.26.0+cu130`), PyTorch Image Models / `timm` (`1.0.30`).

Daftar sitasi dan tautan lengkap tersedia pada [`docs/references.md`](docs/references.md).

---

## 14. Status Proyek

**Status:** **SELESAI (6/6 Eksperimen Tervalidasi).**  
Keenam eksperimen telah dijalankan hingga tuntas pada GPU Tesla T4 Kaggle, seluruh metrik dievaluasi pada *held-out Test set* bersih, dan hasil CSV serta visualisasi terdokumentasi di repository ini. Bobot *checkpoint* (`.pt`, total `~1.9 GB`) tidak disimpan langsung di Git demi kebersihan repository; metadata lengkapnya tercatat di [`results/checkpoint_inventory.csv`](results/checkpoint_inventory.csv).
