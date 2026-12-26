# Chart2data (`c2d`)

Official code and model release for **"Chart2data: Decoupling Instance Segmentation and Vision-Language Reading for Scientific Chart Data Extraction"**.

## Overview

**Chart2data** is a multifamily scientific chart data extraction framework grounded in **mask-mediated perception--reading decoupling** (`2.34B` total parameters: `0.21B` pure-vision **ISeg** + `2.13B` local Host VLM, plus a `39 MiB` YOLOv12 multipanel detector):

1. **Layout Decomposition**: A local host VLM classifies figure layouts (`single`, `inset`, `subplot`) and routes composite figures through a YOLOv12 multipanel detector with orthogonal-spine verification.
2. **Pure-Vision Instance Segmentation (`ISeg`, 0.21B)**: A DINOv3-ConvNeXt-Large FPN paired with a stride-2 RGB detail stream, three-layer legend-agnostic prototype decoder ($K=48$), two-layer visual instance binding (Layer-1 stop-gradient InfoNCE primitive ownership + Layer-2 hybrid chroma-plus-neural legend binding), and parallel high-resolution decoding heads outputs pixel-accurate primitive masks and labeled-major-tick masks.
3. **Local Reading, Geometric Inversion, and Reliability Gating**: The local host VLM (`Qwen3-VL-2B-Instruct` with 7-task LoRA) performs only schema-constrained local text reading, while deterministic geometric inversion recovers numerical coordinates (second-order slope-continuity Viterbi DP for curves, marker centroids for scatter plots, dual end-cap displacement for bars) with zero autoregressive truncation, followed by ground-truth-free quality-stratified reliability gating (`Held` / `Partial` / `Complete` and continuous $U_{\mathrm{chart}}(I)$).

## Main Results

| Benchmark | Model / Operating Point | ICPR-6b (%) | $\mathrm{pt}@2\%$ (%) | MedErr (%) ↓ | Trunc. (%) ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| **UB-PMC 2022 (UB699)** | Qwen4-35B-A3B (35B, 16k) | **51.81** | 45.55 | -- | -- |
| **UB-PMC 2022 (UB699)** | **Chart2data** (0.21B + 2.13B) | 49.88 | **61.43** | -- | **0.0** |
| **UB-PMC 2022 (UB699)** | ↳ Complete (43.1% coverage) | 65.90 | 75.88 | -- | 0.0 |
| **CHART-Info 2024 (CI2320)** | Qwen4-35B-A3B (35B, 16k) | **54.05** | 40.63 | -- | -- |
| **CHART-Info 2024 (CI2320)** | **Chart2data** (0.21B + 2.13B) | 51.71 | **52.78** | -- | **0.0** |
| **CHART-Info 2024 (CI2320)** | ↳ Complete (44.2% coverage) | 68.52 | 71.76 | -- | 0.0 |
| **Sci-TE-2000** | PP-Chart2Table (0.56B) | 40.62 | 30.62 | 2.33 | 13.8 |
| **Sci-TE-2000** | Qwen4-35B-A3B (35B, 16k) | 60.04 | 51.97 | 1.27 | 2.6 |
| **Sci-TE-2000** | **Chart2data** (0.21B + 2.13B) | **62.13** | **63.53** | **0.46** | **0.0** |
| **Sci-TE-2000** | ↳ Complete (40.1% coverage) | 77.28 | 79.34 | **0.33** | 0.0 |

## Repository Structure

```text
c2d/
├── run.py                          # Unified CLI entry point (extract, batch, crop, serve, report, doctor, validate)
├── workflower/                     # Main Chart2data pipeline
│   ├── configs/default.json        # Authoritative runtime config pinned to the three paper models
│   ├── scr/cv_crop/                # YOLOv12 multipanel detection and content-aware box refinement
│   ├── scr/cv_measure/             # Axis calibration and deterministic geometric inversion
│   ├── scr/vlm/                    # 7-task local VLM client, prompts, schemas, and content-addressed manifest
│   ├── scr/route/                  # Model assembly, pipeline orchestration, reliability gating, HTML reporting
│   ├── scr/metric/                 # End-to-end evaluator and ICPR metric6b reference
│   └── test/                       # CPU unit test suite
├── ISeg/                           # 0.21B pure-vision instance segmentation model
│   ├── configs/iseg.json           # Pure-vision ISeg training configuration
│   ├── ISeg_f2d/                   # Checkpoint loader, predictor, mask export, and post-refinement
│   ├── scr/iseg/                   # Backbone, prototype decoder, heads, procedural co-renderer, training & eval
│   └── tests/                      # ISeg unit tests
├── scripts/
│   ├── download_weights.py         # Download & SHA-256-verify the three paper weights from Release v1.0.0
│   ├── merge_host_vlm_lora.py      # Merge 7-task LoRA onto Qwen/Qwen3-VL-2B-Instruct
│   └── train_host_vlm_2b_lora.py   # 4-GPU DDP LoRA trainer for the local Host VLM
├── evaluation/                     # Paper benchmark evaluation scripts (UB699, CI2320, Sci-TE-2000, Direct-SI)
├── manifests/                      # Copyright-free benchmark split IDs, Sci-TE-2000 DOI manifest, weight provenance
└── weights/                        # SHA256SUMS and weight download/merge guide
```

## Quick Start

### 1. Installation

```bash
git clone https://github.com/shenzoutian/c2d.git
cd c2d
pip install -r requirements.txt
pip install --no-deps -e ./ISeg -e ./workflower
# For local Host VLM serving (recommended on GPU):
pip install "vllm>=0.7" "xgrammar>=0.1"
```

### 2. Download Model Weights and Merge the Host VLM LoRA

All three paper checkpoints are hosted in [GitHub Release `v1.0.0`](https://github.com/shenzoutian/c2d/releases/tag/v1.0.0):

```bash
# Downloads iseg_pure_vision_cumep18.pt (788 MiB), host_vlm_2b_v2_lora.pt (71 MiB),
# and yolo12_unique_multimat.pt (39 MiB) into weights/ and verifies SHA-256
python scripts/download_weights.py

# Merges the 71 MiB LoRA adapter onto Qwen/Qwen3-VL-2B-Instruct -> weights/host_vlm_2b_v2_merged/
python scripts/merge_host_vlm_lora.py \
  --base-model Qwen/Qwen3-VL-2B-Instruct \
  --lora weights/host_vlm_2b_v2_lora.pt \
  --out weights/host_vlm_2b_v2_merged

# Verify local contracts and checkpoint hashes
python run.py doctor
```

### 3. Serve Local Host VLM and Run Extraction

```bash
# Terminal 1: Start local vLLM server for the merged 2.13B Host VLM on GPU 0
CUDA_VISIBLE_DEVICES=0 python run.py serve --port 8000 --tensor-parallel-size 1

# Terminal 2: Extract structured numerical series from a scientific chart image
python run.py extract path/to/chart.png --output output/demo_run

# Or run batch extraction over an image dataset directory
python run.py batch --dataset path/to/images --workers 2 --output output/batch_run
```

Each extraction run writes structured numerical series, pixel masks, publication gate tiers (`Complete` / `Partial` / `Held`), structural reliability score $c(I) = 1 - U_{\mathrm{chart}}(I)$, and an interactive `report.html`.

## Training and Evaluation

- **ISeg (0.21B pure-vision)**: See [`ISeg/README.md`](ISeg/README.md) and [`ISeg/configs/iseg.json`](ISeg/configs/iseg.json).
- **Host VLM (7-task LoRA on Qwen3-VL-2B-Instruct)**:
  ```bash
  torchrun --nproc_per_node=4 scripts/train_host_vlm_2b_lora.py \
    --base-model Qwen/Qwen3-VL-2B-Instruct \
    --train-jsonl path/to/train.jsonl \
    --val-jsonl path/to/val.jsonl \
    --work-dir runs/host_vlm_lora \
    --merged-out weights/host_vlm_2b_v2_merged
  ```
- **Benchmark Evaluation**: Scripts in [`evaluation/`](evaluation/) and copyright-free split/DOI manifests in [`manifests/`](manifests/) reproduce UB699, CI2320, Sci-TE-2000 (discrete SI & locked Direct-SI), and legend-free placeholder normalization diagnostics.

## Unit Tests

```bash
pytest ISeg/tests
pytest workflower/test
```

## License

Code and newly trained weights (`iseg_pure_vision_cumep18.pt`, `host_vlm_2b_v2_lora.pt`) are released under the **Apache-2.0 License** (see [`LICENSE`](LICENSE)). Third-party model weights (`yolo12_unique_multimat.pt` under CC-BY-NC-4.0, `Qwen/Qwen3-VL-2B-Instruct`, and `facebook/dinov3-convnext-large-pretrain-lvd1689m`) remain governed by their upstream licenses.

## Citation

```bibtex
@article{shen2026chart2data,
  title   = {Chart2data: Decoupling Instance Segmentation and Vision-Language Reading for Scientific Chart Data Extraction},
  author  = {Shen, Baokun and Huang, Qi and Zhu, Lei and Yu, Wenjie},
  journal = {IEEE Transactions on Multimedia (submitted)},
  year    = {2026}
}
```
