"""Native-canvas conversion, Route-C checkpoint boundary and artifact publication."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from ISeg.ISeg_f2d import ISegPredictor, load_checkpoint, prepare_image
from ISeg.ISeg_f2d import predictor
from ISeg.ISeg_f2d.route_c_export import ROUTE_C_WEIGHT_FORMAT


def test_native_canvas_and_explicit_transparency(tmp_path):
    rgba = np.zeros((33, 59, 4), np.uint8)
    rgba[-1, -1] = [16, 32, 48, 255]
    path = tmp_path / "odd.png"
    Image.fromarray(rgba).save(path)
    image, transform = prepare_image(path)
    assert image.shape == (3, 33, 59)
    assert transform["model_size_hw"] == transform["view_size_hw"] == [33, 59]
    assert transform["padding_ltrb"] == [0, 0, 0, 0]
    assert torch.equal(image[:, 0, 0], torch.ones(3))
    assert torch.equal(image[:, -1, -1] * 255, torch.tensor([16.0, 32.0, 48.0]))
    Image.new("RGB", (31, 50)).save(path)
    with pytest.raises(ValueError, match="32 pixels"):
        prepare_image(path)


def test_pinned_route_c_checkpoint_rejects_hash_mismatch_and_legacy_formats(tmp_path):
    path = tmp_path / "checkpoint.pt"
    payload = dict(
        format=ROUTE_C_WEIGHT_FORMAT,
        step=5604,
        config={"vlm_variant": "none", "entries": 12},
        model={"weight": torch.tensor([0.2])},
    )
    torch.save(payload, path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_checkpoint(path, expected_sha256="0" * 64)
    loaded = load_checkpoint(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert loaded["step"] == 5604 and torch.equal(loaded["model"]["weight"], payload["model"]["weight"])

    legacy_path = tmp_path / "legacy.pt"
    torch.save(dict(format="iseg-v2-inference", updates=22566, model={}), legacy_path)
    legacy_sha = hashlib.sha256(legacy_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Route-C checkpoint"):
        load_checkpoint(legacy_path, expected_sha256=legacy_sha)


def test_failed_export_can_retry_without_stale_evidence(tmp_path, monkeypatch):
    from ISeg.ISeg_f2d import export

    cfg = SimpleNamespace(entry_threshold=0.5, type_threshold=0.5)

    class Model:
        config = cfg

        def __call__(self, image):
            assert torch.is_inference_mode_enabled()
            return {"size": tuple(image.shape[-2:])}

    monkeypatch.setattr(predictor, "_load_model", lambda *args: (Model(), {"checkpoint_step": 5604}))
    model = ISegPredictor("unused", expected_sha256="0" * 64)
    image = tmp_path / "chart.png"
    Image.new("RGB", (37, 41)).save(image)
    out = tmp_path / "masks"
    out.mkdir()

    def interrupted(_pred, folder, _id, **thresholds):
        (folder / "partial").touch()
        raise ValueError("export interrupted")

    monkeypatch.setattr(export, "export_prediction", interrupted)
    with pytest.raises(ValueError, match="export interrupted"):
        model.predict(image, out)
    assert list(out.iterdir()) == []

    monkeypatch.setattr(export, "export_prediction", lambda pred, *args, **kwargs: {"shape": list(pred["size"])})
    index = model.predict(image, out)
    assert json.loads((out / "inference.json").read_text()) == index
    assert index["mask_root"] == str(out) and index["provenance"]["checkpoint_step"] == 5604
    assert index["provenance"]["image_sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        model.predict(image, out)


def test_default_pipeline_pins_the_selected_local_checkpoint():
    from scr.route.config import PROJECT, load_config, resolve

    repo_root = PROJECT.parent
    prov = json.loads((repo_root / "manifests/paper_weight_provenance.json").read_text())["models"]["iseg"]
    config = load_config().iseg
    checkpoint = resolve(config.checkpoint)
    assert checkpoint == (repo_root / prov["file"]).resolve()
    assert config.sha256 == prov["sha256"]
    if checkpoint.is_file():
        assert checkpoint.stat().st_size == prov["size_bytes"]
