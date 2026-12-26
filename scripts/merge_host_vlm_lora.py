#!/usr/bin/env python3
"""Merge Chart2data's 7-task LoRA adapter (r=32, alpha=64, 204 linears) onto Qwen3-VL-2B-Instruct."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import shutil

import torch
import torch.nn as nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

EXPECTED_LORA_SHA256 = "86bad7e0df41f728b2aee95bc022e4c4cc18ea7dd08bf5dd4d4d78a22dd17f7a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_target_linear(name: str) -> bool:
    if "language_model.layers." in name:
        return name.endswith((
            ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
            ".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj",
        ))
    if "visual.merger." in name or "visual.deepstack_merger_list." in name:
        return name.endswith((".linear_fc1", ".linear_fc2"))
    return False


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        w_dtype = self.base.weight.dtype
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data.copy_((self.base.weight.float() + delta).to(w_dtype))
        return self.base


def inject_lora(model: nn.Module, *, r: int = 32, alpha: float = 64.0) -> list[str]:
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and is_target_linear(n)]
    for full_name in targets:
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(getattr(parent, parts[-1]), r=r, alpha=alpha))
    return targets


@torch.no_grad()
def merge_and_unwrap_lora(model: nn.Module) -> int:
    targets = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for full_name in targets:
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], getattr(parent, parts[-1]).merged_linear())
    return len(targets)


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Host-VLM 2B 7-task LoRA onto Qwen3-VL-2B-Instruct.")
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-2B-Instruct", help="HF repo ID or local path to Qwen3-VL-2B-Instruct")
    ap.add_argument("--lora", type=Path, default=Path("weights/host_vlm_2b_v2_lora.pt"), help="Path to host_vlm_2b_v2_lora.pt")
    ap.add_argument("--out", type=Path, default=Path("weights/host_vlm_2b_v2_merged"), help="Output directory for merged vLLM-ready checkpoint")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--skip-hash-check", action="store_true", help="Skip SHA-256 verification for custom LoRA weights")
    args = ap.parse_args()

    if not args.lora.is_file():
        raise FileNotFoundError(f"LoRA file not found: {args.lora}")
    if not args.skip_hash_check:
        actual = sha256_file(args.lora)
        if actual != EXPECTED_LORA_SHA256:
            raise ValueError(f"LoRA SHA-256 mismatch: expected {EXPECTED_LORA_SHA256}, got {actual}")

    print(f"Loading base model: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, min_pixels=65536, max_pixels=786432)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, dtype=torch.bfloat16)

    replaced = inject_lora(model, r=args.rank, alpha=args.alpha)
    raw = torch.load(args.lora, map_location="cpu", weights_only=True)
    state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_unexpected = [k for k in unexpected if ".lora_" in k]
    bad_missing = [k for k in missing if ".lora_" in k]
    if bad_unexpected or bad_missing:
        raise RuntimeError(f"LoRA key mismatch: missing={bad_missing[:5]}, unexpected={bad_unexpected[:5]}")

    n_merged = merge_and_unwrap_lora(model)
    assert n_merged == len(replaced) == 204, f"Expected 204 merged layers, got {n_merged}"

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(str(args.out), safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(str(args.out))

    base_path = Path(args.base_model)
    if base_path.is_dir():
        for fname in ("chat_template.json", "generation_config.json", "video_preprocessor_config.json", "preprocessor_config.json"):
            src_f = base_path / fname
            if src_f.is_file() and not (args.out / fname).exists():
                shutil.copy2(src_f, args.out / fname)

    print(f"Successfully merged {n_merged} LoRA layers into {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
