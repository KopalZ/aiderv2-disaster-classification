# Source Code Organization

Seluruh implementasi kode eksperimen — meliputi audit duplikat SHA-256, *leakage-aware data cleaning*, *exploratory data analysis*, *dataset & augmentation pipeline*, definisi model `timm`, fungsi `set_training_mode()`, pelatihan dengan *AMP*, *RNG checkpointing*, *OOM batch-size fallback*, evaluasi *Test set*, serta ekspor laporan — berada langsung di dalam notebook utama:

- [`../AIDERv2_Disaster_Classification.ipynb`](../AIDERv2_Disaster_Classification.ipynb) (`41` cell: `22` Markdown dan `19` Code cell)

Direktori `src/` ini sengaja tidak diisi duplikasi skrip `.py` yang tidak dipakai saat eksekusi Kaggle guna menjaga kesesuaian 100% antara kode yang terdokumentasi dan kode yang benar-benar dijalankan pada GPU Tesla T4.
