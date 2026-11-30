# Experiment Configuration

## Hyperparameter Umum
- **Seed Global:** `42` (Python, NumPy, PyTorch CPU/CUDA, DataLoader `worker_init_fn` & `torch.Generator`)
- **Optimizer:** `AdamW` (`weight_decay = 1e-4`), `clip_grad_norm_(max_norm = 1.0)`
- **Loss:** `nn.CrossEntropyLoss(weight=CLASS_WEIGHTS_TENSOR)`
  - Bobot kelas (`Train` bersih): `Earthquake = 1.734172`, `Fire = 0.952337`, `Flood = 0.829013`, `Normal = 0.856859`
- **Batch Size:** `64` (seluruh 6 run berjalan pada `batch_size = 64` tanpa *CUDA OOM*)
- **Schedule:** Maksimum `15` epoch, *Early Stopping* `patience = 4` pada `val_macro_f1`
- **Mixed Precision:** `torch.amp.autocast('cuda')` + `GradScaler` aktif pada Tesla T4

## Konfigurasi Layer & Learning Rate per Model
| Model | `timm` ID | Normalisasi `(mean, std)` & Interp | FE Trainable (`lr=1e-3`) | FT Trainable (`backbone=1e-5`, `head=1e-4`) |
|---|---|---|---|---|
| **ResNet-50** | `resnet50` | `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`, `bilinear` | `fc` (8,196) | `layer4`, `fc` (14,972,932) |
| **EfficientNet-B0** | `efficientnet_b0` | `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`, `bicubic` | `classifier` (5,124) | `blocks[-2:]`, `conv_head`, `bn2`, `classifier` (3,160,864) |
| **ViT-B/16** | `vit_base_patch16_224` | `(0.5, 0.5, 0.5)` / `(0.5, 0.5, 0.5)`, `bicubic` | `head` (3,076) | `blocks[-2:]`, `norm`, `head` (14,180,356) |
