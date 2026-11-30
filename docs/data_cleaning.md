# Data Quality Audit & Cleaning

## Temuan Audit SHA-256 (`results/duplicate_audit_summary.csv`)
- Total berkas awal: `16,723` | Unique SHA-256 hashes: `16,690` | Total duplikat redundan: `33`.
- Total grup duplikat: **`32` grup** (`65` berkas terdampak; `100%` kelas `Flood`, `0` konflik label):
  - **`12` grup *cross-split*:** `6` `Val–Train`, `5` `Test–Train`, `1` `Test–Val`.
  - **`20` grup *within-split*:** seluruhnya pada `Train/Flood` (termasuk `DUP_0010` berukuran 3).

> *Catatan Rekonsiliasi:* Catatan awal proyek memperkirakan 7 Train–Val, 4 Train–Test, dan 1 Val–Test. Rekomputasi SHA-256 penuh dari sumber data memastikan komposisi eksak adalah **6 Val–Train, 5 Test–Train, dan 1 Test–Val**.

## Ringkasan Hasil Cleaning (`results/cleaning_summary.csv`)
- Berkas dipertahankan: `16,690` (`Train`: `13,367`, `Val`: `1,669`, `Test`: `1,654`).
- Berkas dihapus: `33` (`32` dari `Train/Flood`, `1` dari `Val/Flood`, `0` dari `Test`).
- Verifikasi ulang SHA-256 setelah *cleaning*: **0 duplikat *cross-split*** dan **0 duplikat *within-split***.
