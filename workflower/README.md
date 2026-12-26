# Chart2data Core Pipeline (`workflower`)

This package implements the end-to-end Chart2data extraction, calibration, geometric inversion, reliability gating, and reporting pipeline:

- `run.py`: Unified CLI entry point (`doctor`, `serve`, `extract`, `batch`, `crop`, `measure`, `report`, `validate`, `export-schemas`).
- `configs/default.json`: Authoritative runtime configuration pinned to the three paper models (`iseg_pure_vision_cumep18.pt`, `host_vlm_2b_v2_merged`, and `yolo12_unique_multimat.pt`).
- `scr/cv_crop/`: YOLOv12 multipanel detection, orthogonal-spine verification, content-aware box refinement, and nested-inset masking.
- `scr/vlm/`: Schema-constrained 7-task local Host VLM client, prompts, processor profile, and content-addressed `manifest.json`.
- `scr/cv_measure/`: Pixel-mask-only axis calibration and deterministic geometric inversion (second-order slope-continuity Viterbi DP curve tracer, scatter centroids, and bar dual end-cap displacement).
- `scr/route/`: Single model assembly (`assembly.py`), pipeline orchestration (`pipeline.py`), ground-truth-free quality-stratified reliability gating (`publication.py`), contracts/schemas, and HTML reporting (`reporting.py`).
- `scr/metric/`: End-to-end evaluator and ICPR `metric6b` reference implementation.

## Verification

```bash
python ../run.py doctor
pytest test
```
