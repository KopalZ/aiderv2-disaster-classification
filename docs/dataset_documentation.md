# Dataset Documentation

- **Dataset:** AIDERv2 (*Aerial Image Dataset for Emergency Response Applications v2*)
- **Sumber:** https://zenodo.org/records/10891054 (Kaggle mirror: `kopalyazid/aiderv2-disaster-classification`)
- **Format & Dimensi:** Seluruh `16,690` citra pasca-cleaning terverifikasi berukuran `224 × 224`, format `PNG`, mode warna `RGB`.
- **Canonical Mapping:** `{"Earthquake": 0, "Fire": 1, "Flood": 2, "Normal": 3}`

## Distribusi Dataset (`results/dataset_distribution.csv`)
| Split | Earthquake | Fire | Flood | Normal | Total Sebelum | Dihapus | Total Bersih |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1,927 | 3,509 | 4,031 | 3,900 | 13,399 | 32 | 13,367 |
| Val | 239 | 439 | 504 | 487 | 1,670 | 1 | 1,669 |
| Test | 239 | 436 | 502 | 477 | 1,654 | 0 | 1,654 |
| **Total** | **2,405** | **4,384** | **5,037** | **4,864** | **16,723** | **33** | **16,690** |
