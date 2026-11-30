# Research Limitations

1. **Single Random Seed (`42`):** Tidak tersedia pengukuran rata-rata dan deviasi standar lintas *seed*.
2. **Exact SHA-256 Only:** Pembersihan hanya mendeteksi berkas identik secara byte; kesamaan visual tinggi (*near-duplicate* antar *frame* video berurutan) belum diaudit menggunakan *perceptual hashing* (pHash) atau kemiripan embedding.
3. **Resolusi Tetap `224 × 224`:** Fitur kerusakan struktur halus pada kelas `Earthquake` berpotensi terkompresi pada resolusi ini.
4. **Generalisasi Lintas Wilayah/Event:** Dataset AIDERv2 tidak menyertakan metadata wilayah/kejadian sehingga validasi *out-of-distribution* belum diuji.
5. **Ketiadaan Tuning Hyperparameter Lanjutan:** Seluruh model memakai laju belajar awal standar tanpa *grid search* atau *cosine scheduler* (mis. untuk mengoptimalkan `ResNet-50 Fine-Tuning`).
