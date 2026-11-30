# Results and Discussion

## 1. Ringkasan Hasil Kuantitatif (`results/experiment_summary.csv`)
- **Model Terbaik:** `vit_b16_fine_tuning` (Epoch `11`, Val Macro F1 `0.985010`, Test Macro F1 `0.987543`, Test Accuracy `0.988513`).
- **Performa Per Kelas Model Terbaik (`results/classification_reports.csv`):**
  - `Earthquake` (`n=239`): Precision `1.0000`, Recall `0.9623`, F1 `0.9808` (230 benar, 2→Fire, 2→Flood, 5→Normal)
  - `Fire` (`n=436`): Precision `0.9842`, Recall `0.9977`, F1 `0.9909` (435 benar, 1→Normal)
  - `Flood` (`n=502`): Precision `0.9960`, Recall `0.9880`, F1 `0.9920` (496 benar, 2→Fire, 4→Normal)
  - `Normal` (`n=477`): Precision `0.9793`, Recall `0.9937`, F1 `0.9865` (474 benar, 3→Fire)

## 2. Pembahasan Feature Extraction vs. Fine-Tuning
- **EfficientNet-B0:** Fine-Tuning memberi kenaikan terbesar (`0.923303` → `0.949716`, Δ = `+0.026413`).
- **ViT-B/16:** Fine-Tuning meningkatkan Macro F1 dari `0.973107` menjadi `0.987543` (Δ = `+0.014436`), khususnya menaikkan recall dan precision kelas minoritas `Earthquake`.
- **ResNet-50:** Fine-Tuning sedikit turun dibanding Feature Extraction (`0.945196` → `0.935755`, Δ = `-0.009441`) karena naiknya kekeliruan `Flood` → `Normal` (`40` vs. `16` gambar), mengindikasikan `layer4` (`14.97M` parameter) lebih rentan *overfitting* pada batas `Flood`/`Normal` tanpa penjadwalan LR.

## 3. Pembahasan Efisiensi Komputasi
- **ViT-B/16 FT** unggul mutlak dalam akurasi, tetapi memerlukan ukuran checkpoint `327.37 MB` dan waktu forward GPU `2.8701 ms/img`.
- **EfficientNet-B0 FT** mencapai `0.949716` Macro F1 dengan ukuran checkpoint `15.60 MB` (`21×` lebih kecil) dan latensi `0.8000 ms/img` (`3.59×` lebih cepat), menjadikannya kandidat kuat untuk perangkat UAV atau *edge computing*.
