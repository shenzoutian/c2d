# Optional Pretraining Backbone Weights (Training Only)

For **inference** with the released `weights/iseg_pure_vision_cumep18.pt` checkpoint, no additional files are required in this directory (all ConvNeXt-Large backbone weights are already stored inside `iseg_pure_vision_cumep18.pt`).

For **training ISeg from scratch**, download `model.safetensors` from `facebook/dinov3-convnext-large-pretrain-lvd1689m` into:

```text
ISeg/backbone-weight/dinov3-convnext-large-pretrain-lvd1689m/model.safetensors
```

Expected SHA-256: `8bab82eaa133954d0557bebf70416e0b667fa417a19ea47b697683b34190633d`.
