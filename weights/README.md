# Chart2data Paper Model Weights

The three models used in the paper are hosted in the GitHub Release **`v1.0.0`** of [`shenzoutian/c2d`](https://github.com/shenzoutian/c2d/releases/tag/v1.0.0):

| Model | File | Size | SHA-256 | License |
| --- | --- | ---: | --- | --- |
| **ISeg (0.21B Pure-Vision, CumEp 18)** | `iseg_pure_vision_cumep18.pt` | 788 MiB | `06398307201500d89336cde96d292e2e8aa07c52cafcd3655566cca6237bfd7a` | Apache-2.0 |
| **Host VLM 7-Task LoRA Adapter** (`r=32, alpha=64`) | `host_vlm_2b_v2_lora.pt` | 71 MiB | `86bad7e0df41f728b2aee95bc022e4c4cc18ea7dd08bf5dd4d4d78a22dd17f7a` | Apache-2.0 |
| **Multipanel Detector (YOLOv12)** | `yolo12_unique_multimat.pt` | 39 MiB | `7a92fbc6571ef025575db6613b78b968c7e340f98a044341bb8581cd11f2605f` | CC-BY-NC-4.0 |

## Download and Prepare Weights

```bash
# 1. Download all three release assets and verify SHA-256 digests
python scripts/download_weights.py

# 2. Merge the 71 MiB LoRA adapter onto Qwen/Qwen3-VL-2B-Instruct (produces weights/host_vlm_2b_v2_merged/, 3.96 GiB BF16)
python scripts/merge_host_vlm_lora.py \
  --base-model Qwen/Qwen3-VL-2B-Instruct \
  --lora weights/host_vlm_2b_v2_lora.pt \
  --out weights/host_vlm_2b_v2_merged
```
