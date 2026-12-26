# ISeg (0.21B Pure-Vision Single-Stage Instance Segmentation)

ISeg is the pure-vision chart instance segmentation model inside **Chart2data**. It combines:

- **Pure-Vision Encoder**: DINOv3-pretrained ConvNeXt-Large ($C_1$--$C_4$), top-down FPN ($P_4$--$P_1$), and a parallel stride-2 RGB detail stream ($\mathbf{F}_{\mathrm{s2}}$).
- **Legend-Agnostic Prototype Decoder**: Anchor-free legend locator (up to $L=24$ symbol boxes detached via stop-gradient) and a three-layer transformer decoder emitting $K=48$ series prototypes ($\mathbf{P} \in \mathbb{R}^{48 \times 256}$).
- **Two-Layer Visual Instance Binding**: Layer-1 stop-gradient InfoNCE primitive-to-series ownership and Layer-2 dual-cue hybrid (chroma Hungarian + neural) legend-to-prototype binding.
- **High-Resolution Decoding Heads**: Plot area, two-channel axis spines, labeled-major-tick-only masks, stride-2 narrow-bar boxes with dual end caps, appearance-aware scatter heatmaps, and full-resolution curve masks with stride-2 repulsion embeddings.

## Inference

The released checkpoint `weights/iseg_pure_vision_cumep18.pt` (0.77 GiB FP32) is completely self-contained and does **not** require downloading the DINOv3 pretraining weights separately.

## Training from Scratch

To retrain ISeg from scratch using `ISeg/configs/iseg.json`, place the DINOv3 ConvNeXt-Large weights in `ISeg/backbone-weight/dinov3-convnext-large-pretrain-lvd1689m/model.safetensors` (see `ISeg/backbone-weight/README.md`) and run:

```bash
torchrun --nproc_per_node=4 -m ISeg.scr.iseg.training.route_c --config ISeg/configs/iseg.json --out runs/iseg_train
```
