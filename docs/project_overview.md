# Project Overview

## Judul Penelitian
*Comparative Analysis of Modern CNN Architectures and Vision Transformers for Aerial Disaster Image Classification Using Transfer Learning*

## Latar Belakang & Rumusan Masalah
Klasifikasi citra udara bencana membutuhkan sistem yang mampu membedakan kondisi darurat (`Earthquake`, `Fire`, `Flood`, `Normal`) secara akurat di tengah tantangan ketimpangan jumlah data antar kelas serta potensi kebocoran data (*data leakage*) akibat duplikasi gambar antar split.

## Ringkasan Kontribusi Teknis
1. **Audit Kebocoran Kriptografis:** Pemindaian SHA-256 terhadap seluruh `16,723` citra asli sebelum pemodelan.
2. **Leakage-Aware Cleaning:** Deduplikasi deterministik dengan prioritas `Test > Val > Train` yang memastikan `0` duplikat tersisa tanpa mengubah distribusi `Test` resmi.
3. **Evaluasi Adil pada Ketidakseimbangan Kelas:** Pembobotan *loss* berbasis `Train` bersih dan pemilihan model berdasarkan **Validation Macro F1**.
4. **Kontrol Training Mode Ketat:** Penerapan `set_training_mode()` untuk mempertahankan `BatchNorm` dan `Dropout` pada lapisan *backbone* beku dalam mode `eval()`.
5. **Analisis Komparatif & Efisiensi:** Evaluasi menyeluruh akurasi, latensi forward GPU murni, parameter dilatih, dan ukuran *checkpoint* antara CNN dan Vision Transformer.
