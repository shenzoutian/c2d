#!/usr/bin/env python3
"""4-GPU DDP LoRA trainer for Chart2data's 7-task local Host VLM (Qwen3-VL-2B-Instruct).

Trains LoRA adapters (r=32, alpha=64, 204 adapted LLM and visual-merger linears)
across the seven schema-constrained local text-reading tasks described in Section III-D
and Supplementary Section S-I of the paper.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time

from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DistributedSampler
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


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
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        w_dtype = self.base.weight.dtype
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data.copy_((self.base.weight.float() + delta).to(w_dtype))
        return self.base


def inject_lora(model: nn.Module, *, r: int = 32, alpha: float = 64.0, dropout: float = 0.05) -> list[str]:
    for p in model.parameters():
        p.requires_grad_(False)
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and is_target_linear(n)]
    for full_name in targets:
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(getattr(parent, parts[-1]), r=r, alpha=alpha, dropout=dropout))
    return targets


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    _, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in unexpected if ".lora_" in k]
    if bad:
        raise RuntimeError(f"Unexpected LoRA keys: {bad[:5]}")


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


class SparseCausalLMWrapper(nn.Module):
    def __init__(self, model: Qwen3VLForConditionalGeneration):
        super().__init__()
        self.model = model

    def forward(self, *, labels=None, prompt_len: int = 1, **model_kwargs):
        out = self.model.model(use_cache=False, **model_kwargs)
        start = max(0, int(prompt_len) - 1)
        shift_hidden = out.last_hidden_state[:, start:-1, :]
        shift_labels = labels[:, start + 1 :]
        logits = self.model.lm_head(shift_hidden)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), shift_labels.reshape(-1), ignore_index=-100)


class HostVLMDataset(Dataset):
    def __init__(self, jsonl_path: Path, max_samples: int | None = None):
        rows = [json.loads(line) for line in Path(jsonl_path).open(encoding="utf-8") if line.strip()]
        if max_samples is not None and max_samples > 0:
            rows = rows[:max_samples]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def prepare_batch(rec: dict, processor, *, max_image_side: int = 1024):
    pil_images = []
    cap = 672 if len(rec["images"]) >= 3 else max_image_side
    for p in rec["images"]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if max(w, h) > cap:
                s = float(cap) / float(max(w, h))
                rgb = rgb.resize((max(28, int(round(w * s))), max(28, int(round(h * s)))), Image.Resampling.LANCZOS)
            pil_images.append(rgb)

    user_content = []
    roles = rec.get("image_roles")
    groups = rec.get("image_canvas_groups") or [0] * len(pil_images)
    if roles is not None:
        for i, (img, role, grp) in enumerate(zip(pil_images, roles, groups)):
            user_content.append({"type": "text", "text": f"Image {i + 1}: {role} (aligned canvas group {grp})."})
            user_content.append({"type": "image", "image": img})
    else:
        for img in pil_images:
            user_content.append({"type": "image", "image": img})
    user_content.append({"type": "text", "text": rec["user"]})

    prompt_msgs = [{"role": "system", "content": rec["system"]}, {"role": "user", "content": user_content}]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": rec["assistant"]}]
    prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_inputs = processor(text=[prompt_text], images=pil_images, return_tensors="pt")
    full_inputs = processor(text=[full_text], images=pil_images, return_tensors="pt")
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    full_len = int(full_inputs["input_ids"].shape[1])
    if full_len <= prompt_len:
        raise ValueError(f"Empty assistant span: full_len={full_len}, prompt_len={prompt_len}")
    if not torch.equal(prompt_inputs["input_ids"][0], full_inputs["input_ids"][0, :prompt_len]):
        diff = torch.nonzero(prompt_inputs["input_ids"][0] != full_inputs["input_ids"][0, :prompt_len])
        prompt_len = int(diff[0].item()) if len(diff) else prompt_len

    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels
    return full_inputs, prompt_len


@torch.no_grad()
def evaluate_val(wrapper, val_ds: HostVLMDataset, processor, device, rank: int, world_size: int, max_eval: int | None = None):
    wrapper.eval()
    n = len(val_ds) if max_eval is None else min(len(val_ds), max_eval)
    loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
    count = torch.zeros(1, device=device, dtype=torch.float64)
    for idx in range(rank, n, world_size):
        try:
            batch, prompt_len = prepare_batch(val_ds[idx], processor)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = wrapper(**batch, prompt_len=prompt_len)
            if torch.isfinite(loss):
                loss_sum += float(loss.item())
                count += 1.0
        except Exception:
            continue
    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    wrapper.train()
    return float(loss_sum.item() / max(1.0, count.item())), int(count.item())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 7-task Host-VLM LoRA on Qwen3-VL-2B-Instruct.")
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--merged-out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-every-steps", type=int, default=350)
    ap.add_argument("--save-every-steps", type=int, default=700)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=device)

    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{datetime.now(timezone.utc).isoformat()}] Host-2B 7-Task LoRA DDP: world={world_size}, epochs={args.epochs}, lr={args.lr}", flush=True)

    processor = AutoProcessor.from_pretrained(args.base_model, min_pixels=65536, max_pixels=786432)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    replaced = inject_lora(model, r=args.rank, alpha=args.alpha, dropout=0.05)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    train_ds = HostVLMDataset(args.train_jsonl)
    val_ds = HostVLMDataset(args.val_jsonl)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)

    wrapper = SparseCausalLMWrapper(model)
    ddp_model = DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else wrapper

    steps_per_epoch = max(1, len(sampler) // args.grad_accum)
    total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = max(30, int(0.05 * total_steps))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    resume_path = args.work_dir / "resume_host_2b.pt"
    opt_step = 0
    best_val = float("inf")
    best_state = None
    history: list[dict] = []
    val_loss_0 = 0.0

    if args.resume and resume_path.is_file():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_lora_state_dict(model, ck["lora"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        opt_step = int(ck["opt_step"])
        best_val = float(ck["best_val"])
        history = list(ck["history"])
        val_loss_0 = float(ck["val_loss_0"])
        if rank == 0 and (args.work_dir / "lora_best.pt").is_file():
            best_state = torch.load(args.work_dir / "lora_best.pt", map_location="cpu", weights_only=True)
    else:
        val_loss_0, val_n = evaluate_val(ddp_model, val_ds, processor, device, rank, world_size, max_eval=min(320, len(val_ds)))
        best_val = val_loss_0
        best_state = lora_state_dict(model) if rank == 0 else None
        history = [dict(step=0, val_loss=round(val_loss_0, 5), val_n=val_n)]
        if rank == 0:
            print(f"  [step 0 / {total_steps}] baseline 7-task val_loss = {val_loss_0:.5f} (n={val_n})", flush=True)

    ddp_model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_loss = 0.0
    t_start = time.monotonic()
    skip_micros = opt_step * args.grad_accum
    seen_micros = 0
    epoch_idx = 0

    while opt_step < total_steps:
        sampler.set_epoch(epoch_idx)
        epoch_idx += 1
        for sample_idx in list(sampler):
            if seen_micros < skip_micros:
                seen_micros += 1
                continue
            if opt_step >= total_steps:
                break
            batch = None
            prompt_len = 1
            for retry_off in range(8):
                cand_idx = (sample_idx + retry_off) % len(train_ds)
                try:
                    batch, prompt_len = prepare_batch(train_ds[cand_idx], processor)
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    break
                except Exception as exc:
                    if rank == 0:
                        print(f"  [warn] skipped sample {cand_idx}: {exc}", flush=True)
            if batch is None:
                raise RuntimeError("Too many consecutive corrupt samples")

            is_sync = ((micro_step + 1) % args.grad_accum == 0)
            ctx = ddp_model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw_loss = ddp_model(**batch, prompt_len=prompt_len)
                    loss = raw_loss / float(args.grad_accum)
                loss.backward()
            accum_loss += float(raw_loss.item())
            micro_step += 1
            seen_micros += 1

            if is_sync:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum_loss = 0.0

                if opt_step % args.eval_every_steps == 0 or opt_step == total_steps:
                    v_loss, v_n = evaluate_val(ddp_model, val_ds, processor, device, rank, world_size)
                    if rank == 0:
                        history.append(dict(step=opt_step, val_loss=round(v_loss, 5), val_n=v_n))
                        if v_loss < best_val:
                            best_val = v_loss
                            best_state = lora_state_dict(model)
                            torch.save(best_state, args.work_dir / "lora_best.pt")
                        (args.work_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
                    if world_size > 1:
                        dist.barrier()

                if opt_step % args.save_every_steps == 0 and opt_step < total_steps:
                    if rank == 0:
                        torch.save(
                            {
                                "lora": lora_state_dict(model), "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict(), "opt_step": opt_step,
                                "best_val": best_val, "val_loss_0": val_loss_0, "history": history,
                            },
                            resume_path,
                        )
                    if world_size > 1:
                        dist.barrier()

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        if best_state is not None:
            load_lora_state_dict(model, best_state)
        n_merged = merge_and_unwrap_lora(model)
        if args.merged_out.exists():
            shutil.rmtree(args.merged_out)
        args.merged_out.mkdir(parents=True, exist_ok=True)
        model.config.use_cache = True
        model.save_pretrained(str(args.merged_out), safe_serialization=True, max_shard_size="5GB")
        processor.save_pretrained(str(args.merged_out))
        receipt = dict(
            format="chart2data-host2b-v2-receipt.v1",
            base_model=str(args.base_model),
            lora_rank=args.rank, lora_alpha=args.alpha, epochs=args.epochs, lr=args.lr,
            merged_layers=n_merged, trainable_params=n_trainable, total_steps=opt_step,
            baseline_val_loss=round(val_loss_0, 5), best_val_loss=round(best_val, 5),
            history=history, finished_at=datetime.now(timezone.utc).isoformat(),
            elapsed_minutes=round((time.monotonic() - t_start) / 60.0, 2),
        )
        (args.work_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        (args.merged_out / "f2d_lora_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        resume_path.unlink(missing_ok=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
