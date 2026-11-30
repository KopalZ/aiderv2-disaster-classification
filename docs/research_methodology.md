# Research Methodology

## Pipeline 7 Fase
1. **Phase A — Duplicate Audit:** Menghitung SHA-256 seluruh berkas di `Train`, `Val`, dan `Test`; mengklasifikasikan grup menjadi `cross_split` vs. `within_split`; memeriksa konflik label kelas.
2. **Phase B — Leakage-Aware Cleaning:** Menyalin satu salinan deterministik per hash ke `/kaggle/working/aiderv2_cleaned/` dengan prioritas `Test > Val > Train` dan urutan alfabetis untuk duplikat dalam split yang sama; memverifikasi ulang keterbacaan RGB dan `0` duplikat tersisa.
3. **Phase C — Exploratory Data Analysis:** Mengukur dimensi/format seragam (`224 × 224 PNG RGB`) serta ketidakseimbangan kelas (`Earthquake` 14.41% vs. `Flood` 30.18%).
4. **Phase D — Preprocessing & Class Weighting:** Menyamakan interpolasi dan normalisasi terhadap `timm.data.resolve_model_data_config(model)`; menerapkan augmentasi hanya pada `Train`; menghitung *class weights* seimbang khusus dari `Train` bersih (`n = 13,367`).
5. **Phase E — Model Experiments:** Melatih 6 konfigurasi (`ResNet-50`, `EfficientNet-B0`, `ViT-B/16` × Feature Extraction & Fine-Tuning) dengan `AdamW`, *mixed precision* AMP, *early stopping* (`patience = 4`), penyimpanan *checkpoint* atomik, dan pemulihan penuh 5-komponen RNG.
6. **Phase F — Held-Out Test Evaluation:** Mengevaluasi 6 `_best.pt` pada `Test` bersih (`n = 1,654`) dan mengukur latensi *forward pass* GPU murni dengan `torch.cuda.synchronize()`.
7. **Phase G — Documentation & Packaging:** Menghasilkan laporan terstruktur, grafik analisis, dan arsip output terverifikasi.
