# Validation Evidence

This document records local validation evidence for `pixal3d-mlx`: commands, hardware, timings, and artifact inspection.

Commands and paths keep the names that they had then.

## M2 Pro Tahoe Run

Full native-DINO shoe run on Apple Silicon:

| Field | Value |
|---|---|
| Machine | M2 Pro, 16 GB unified memory |
| OS | macOS 26.5.1 / Tahoe |
| Input | `assets/shoe_input.png` |
| Command | `PYTHONPATH=. python generate.py --image assets/shoe_input.png --output /tmp/trellis2mlx-tahoe-shoe-full-native.glb` |
| Output GLB | `/tmp/trellis2mlx-tahoe-shoe-full-native.glb` |
| SHA256 | `608f1c3487a02b3545c8d54b4f02fedaa7deb5dd736c0020129e1a86a1033882` |
| Wall time | `1265.04s` |
| Reported total stage time | `1264.4s` |
| Peak RSS | `6.75 GB` |
| Visual inspection | Coherent red shoe form with white upper/swoosh structure and expected single-image reconstruction fragments |

Recorded stage evidence:

| Stage | Time | Observed output |
|---|---:|---|
| Native DINOv3 | load recorded `412` arrays | features `(1, 1029, 1024)` |
| Sparse structure | `116.9s` | `2,977` sparse voxels |
| LR SLat | `80.0s` | `2,977` tokens |
| Upsample to HR coords | `15.6s` | `761,916` voxels, `12,043` HR tokens |
| HR SLat | `518.0s` | `12,043` tokens |
| Shape decode | `63.2s` | `3,040,506` voxels |
| Mesh extraction and simplify | `6.0s` | `6,016,550` raw faces to `199,999` faces |
| Texture SLat | `290.6s` | `12,043` tokens |
| Texture decode | `60.1s` | 6-channel PBR attributes |
| UV unwrap and texture bake | `97.9s` | unwrap, raster, voxel sample, seam inpaint |

Recorded GLB structure:

| Field | Value |
|---|---|
| Vertices | `264,350` |
| Faces | `199,999` |
| Visual type | `TextureVisuals` |
| Material type | `PBRMaterial` |
| Base color texture | Present |

## M4 Max Reference Run

Reference full pipeline run on Apple Silicon:

| Field | Value |
|---|---|
| Machine | M4 Max, 128 GB unified memory |
| Result | Full textured shoe pipeline |
| Wall time | Approximately `8.6 min` |
| Peak memory | Approximately `3 GB` for SLat flow, approximately `5 GB` during decode |

Recorded stage evidence:

| Stage | Time | Observed output |
|---|---:|---|
| Sparse structure, 12 steps | approximately `34s` | 1.29B parameter DiT on 16^3 grid |
| LR SLat, 1.7K tokens, 12 steps | approximately `14s` | low-resolution sparse latent |
| Upsample to HR coords | approximately `6s` | `463K` voxels |
| HR SLat, 7.2K tokens, 12 steps | approximately `2 min` | 1024 cascade model |
| Shape decode, 1.9M voxels | approximately `73s` | 474M parameter sparse UNet |
| Mesh extraction and simplify | approximately `3s` | `3.7M` raw faces to `200K` faces |
| Texture SLat, 7.2K tokens, 12 steps | approximately `1.3 min` | no CFG, single pass |
| Texture decode, 1.9M voxels | approximately `29s` | 6-channel PBR attributes |
| UV unwrap and texture bake | approximately `2.2 min` | xatlas and trilinear sample |
