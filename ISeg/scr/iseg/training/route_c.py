"""4-GPU DDP trainer for declarative ISeg Route-C (50k strong + 35% real PMC mixed training)."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from ..assets import PACKAGE_ROOT
from ..data.iseg_v3 import V3EpochOrder, V3TrainDataset
from ..data.pmc_real_train import PMCRealDataset
from ..data.route_c_augment import augment_strong_sample
from ..data.strong_hbar_stacked_gen import ExtraStrongDataset
from ..model.iseg_route_c import ISegRouteC, ROUTE_C_ARCHITECTURE, RouteCConfig
from ..model.route_c_objective import resolve_route_c_weights, route_c_objective
from ..utils import atomic_json, sha

ROUTE_C_WEIGHT_FORMAT = "iseg-route-c-weights.v1"
NEW_V5_HEAD_PREFIXES = ("scatter_head.patch_", "legend_matcher.")


class ConcatStrongDataset:
    """Deterministic concatenation of authoritative 50k strong train + optional extra synthetic strong datasets."""

    def __init__(self, datasets: list):
        if not datasets:
            raise ValueError("Expected at least one strong dataset")
        self.datasets = datasets
        self.offsets: list[int] = []
        total = 0
        for ds in datasets:
            self.offsets.append(total)
            total += len(ds)
        self.total = total
        self.contract = {
            "total_images": total,
            "sources": [ds.contract for ds in datasets],
        }

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int):
        if index < 0 or index >= self.total:
            raise IndexError(index)
        for ds_i in range(len(self.datasets) - 1, -1, -1):
            if index >= self.offsets[ds_i]:
                return self.datasets[ds_i][index - self.offsets[ds_i]]
        raise IndexError(index)


def load_route_c_init_weights(model: ISegRouteC, state_dict: dict, *, allow_new_head_init: bool = False) -> dict:
    """Load warm-start weights, allowing ONLY declared V5 new-head prefixes to initialize randomly when enabled."""
    if not allow_new_head_init:
        model.load_state_dict(state_dict, strict=True)
        return {"strict": True, "new_head_tensors": 0}
    res = model.load_state_dict(state_dict, strict=False)
    if res.unexpected_keys:
        raise ValueError(f"Unexpected warm-start keys ({len(res.unexpected_keys)}): {res.unexpected_keys[:8]}")
    bad_missing = [k for k in res.missing_keys if not k.startswith(NEW_V5_HEAD_PREFIXES)]
    if bad_missing:
        raise ValueError(f"Missing non-new-head keys in warm-start ({len(bad_missing)}): {bad_missing[:8]}")
    return {"strict": False, "new_head_tensors": len(res.missing_keys)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def gather(value, world: int):
    if world == 1:
        return [value]
    items = [None] * world
    dist.all_gather_object(items, value)
    return items


class RouteCTrainModule(nn.Module):
    def __init__(self, model: ISegRouteC, *, loss_weights: dict | None = None, use_bf16: bool = True):
        super().__init__()
        self.model = model
        self.loss_weights = resolve_route_c_weights(loss_weights)
        self.use_bf16 = use_bf16

    def forward(self, rgb: torch.Tensor, target: dict):
        dev_type = rgb.device.type
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=self.use_bf16 and dev_type == "cuda"):
            out = self.model(rgb)
        loss, metrics = route_c_objective(out, target, rgb, loss_weights=self.loss_weights)
        return loss, {k: (v.detach() if torch.is_tensor(v) else v) for k, v in metrics.items()}


def configure_trainability(model: ISegRouteC, cfg: dict) -> dict[str, int]:
    """Freeze early DINOv3 stages (stem + stages[:-1]) and frozen VLM base; train last visual stage + all Route-C heads."""
    model.requires_grad_(True)
    if hasattr(model.visual, "network"):
        model.visual.requires_grad_(False)
        model.visual.network.stages[-1].requires_grad_(True)
        model.visual.network.head.norm.requires_grad_(True)
    if model.qwen is not None:
        model.qwen.requires_grad_(False)
        # Optional LoRA parameters remain trainable if attached.
        for name, param in model.qwen.named_parameters():
            if name.endswith((".up.weight", ".down.weight")):
                param.requires_grad_(True)
    return {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}


def optimizer_for(model: ISegRouteC, cfg: dict) -> torch.optim.Optimizer:
    grouped = defaultdict(list)
    lrs = cfg["lr"]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("qwen."):
            role = "vlm_lora"
        elif name.startswith("visual."):
            role = "visual"
        elif name.startswith(NEW_V5_HEAD_PREFIXES) and "new_heads" in lrs:
            role = "new_heads"
        else:
            role = "heads"
        if role not in lrs:
            raise ValueError(f"Missing learning rate for parameter group {role!r} ({name})")
        decay = cfg["weight_decay"] if p.ndim > 1 else 0.0
        grouped[(role, decay)].append(p)
    groups = [
        dict(params=params, lr=lrs[role], base_lr=lrs[role], role=role, weight_decay=decay)
        for (role, decay), params in sorted(grouped.items())
    ]
    fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, fused=fused)


def set_rates(optimizer: torch.optim.Optimizer, step: int, total: int, warmup: int) -> dict[str, float]:
    warmup = min(warmup, total)
    progress = max(0.0, (step - warmup) / max(1, total - warmup))
    scale = min(step / max(1, warmup), 1.0) * (0.1 + 0.9 * (1.0 + math.cos(math.pi * progress)) / 2.0)
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * scale
    return {g["role"]: g["lr"] for g in optimizer.param_groups}


def save_route_c_checkpoint(model: ISegRouteC, path: Path, config: dict, provenance: dict, step: int) -> dict:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "format": ROUTE_C_WEIGHT_FORMAT,
        "architecture": ROUTE_C_ARCHITECTURE,
        "step": int(step),
        "config": dict(config),
        "provenance": dict(provenance),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f"tmp_{path.stem}-", suffix=".pt", delete=False) as stream:
        stage = Path(stream.name)
    try:
        torch.save(record, stage)
        with stage.open("rb") as stream:
            os.fsync(stream.fileno())
        receipt = {"path": str(path), "sha256": sha(stage), "step": int(step), "bytes": stage.stat().st_size}
        os.replace(stage, path)
        return receipt
    finally:
        stage.unlink(missing_ok=True)


def build_model_from_config(cfg: dict, *, load_pretrained: bool = True) -> ISegRouteC:
    rc_cfg = RouteCConfig(
        vlm_variant=cfg.get("vlm_variant", "none"),
        entries=int(cfg.get("entries", 48)),
        hidden=int(cfg.get("hidden", 256)),
        heads=int(cfg.get("heads", 8)),
        ffn=int(cfg.get("ffn", 1024)),
        fpn_channels=int(cfg.get("fpn_channels", 192)),
        detail_channels=int(cfg.get("detail_channels", 32)),
        curve_channels=int(cfg.get("curve_channels", 32)),
        bar_slots_per_cell=int(cfg.get("bar_slots_per_cell", 2)),
        bar_stride=int(cfg.get("bar_stride", 4)),
        bar_topk=int(cfg.get("bar_topk", 192)),
        scatter_topk=int(cfg.get("scatter_topk", 256)),
        legend_topk=int(cfg.get("legend_topk", 24)),
        scatter_patch_appear=bool(cfg.get("scatter_patch_appear", False)),
        enable_legend_matcher=bool(cfg.get("enable_legend_matcher", False)),
        disable_detail_s2=bool(cfg.get("disable_detail_s2", False)),
        disable_sg_infonce=bool(cfg.get("disable_sg_infonce", False)),
    )
    model = ISegRouteC(rc_cfg, assets=PACKAGE_ROOT, load_pretrained=load_pretrained)
    if rc_cfg.vlm_variant in ("2b", "8b") and cfg.get("attach_vlm_lora", False):
        from ..model.lora import attach_route_c_vlm_lora
        attach_route_c_vlm_lora(model.qwen.language_model.layers, rc_cfg.vlm_variant)
    return model


def _build_pmc_index_pool(pmc_ds: PMCRealDataset, multipliers: dict | None) -> list[int]:
    """Deterministic oversampling pool strictly within the PMC train split."""
    if not multipliers:
        return list(range(len(pmc_ds)))
    pool: list[int] = []
    for idx, row in enumerate(pmc_ds.rows):
        rep = int(multipliers.get(row["gt_class"], 1))
        if rep < 1:
            raise ValueError(f"Invalid PMC class multiplier {rep} for {row['gt_class']!r}")
        pool.extend([idx] * rep)
    return pool


def _build_mixed_schedule(n_strong: int, n_pmc: int, real_pmc_ratio: float, epochs: int) -> list[tuple[bool, int]]:
    """Deterministic interleaved schedule mixing strong (is_pmc=False) and real PMC (is_pmc=True) indices."""
    total_strong = n_strong * epochs
    if real_pmc_ratio <= 0.0 or n_pmc == 0:
        return [(False, i) for i in range(total_strong)]
    if real_pmc_ratio >= 1.0:
        return [(True, i) for i in range(n_pmc * epochs)]
    total_pmc = round(total_strong * real_pmc_ratio / (1.0 - real_pmc_ratio))
    total = total_strong + total_pmc
    schedule: list[tuple[bool, int]] = []
    s_idx = p_idx = 0
    for step_i in range(total):
        want_pmc = round((step_i + 1) * total_pmc / total) > p_idx
        if want_pmc and p_idx < total_pmc:
            schedule.append((True, p_idx))
            p_idx += 1
        else:
            schedule.append((False, s_idx))
            s_idx += 1
    return schedule


def run_training(args, rank: int, world: int, device: torch.device) -> None:
    run = args.run.resolve()
    cfg = json.loads(args.config.read_text())
    if cfg.get("format") != "iseg-route-c-training.v1":
        raise ValueError(f"Expected iseg-route-c-training.v1 config, got {cfg.get('format')!r}")

    torch.set_num_threads(int(cfg.get("cpu_threads_per_rank", 2)))
    seed_all(int(cfg["seed"]), device)

    base_strong_ds = V3TrainDataset((PACKAGE_ROOT / cfg["strong_dataset"]).resolve())
    extra_specs = cfg.get("extra_strong_datasets") or []
    if extra_specs:
        extra_list = [ExtraStrongDataset((PACKAGE_ROOT / spec).resolve()) for spec in extra_specs]
        strong_ds = ConcatStrongDataset([base_strong_ds, *extra_list])
    else:
        strong_ds = base_strong_ds
    strong_aug_cfg = cfg.get("strong_augment") or None
    pmc_ratio = float(cfg.get("real_pmc_ratio", 0.35))
    pmc_ds = PMCRealDataset(
        (PACKAGE_ROOT / cfg["real_pmc_dataset"]).resolve(),
        split="train",
        val_size=int(cfg.get("real_pmc_val_size", 1000)),
        seed=str(cfg.get("real_pmc_split_seed", "iseg-route-c-pmc-val-v1")),
    )
    pmc_pool = _build_pmc_index_pool(pmc_ds, cfg.get("pmc_class_multipliers"))
    strong_order = V3EpochOrder(strong_ds, int(cfg["seed"]))
    pmc_order = V3EpochOrder(range(len(pmc_pool)), int(cfg["seed"]) + 100003)

    batch = int(cfg["global_batch"])
    epochs = int(cfg["epochs"])
    if batch < world or batch % world != 0:
        raise ValueError(f"global_batch ({batch}) must be a positive multiple of world_size ({world})")

    schedule = _build_mixed_schedule(len(strong_ds), len(pmc_pool), pmc_ratio, epochs)
    # Every DDP step must provide at least one sample per rank; drop any tiny tail < world.
    usable = (len(schedule) // batch) * batch + (len(schedule) % batch if (len(schedule) % batch) >= world else 0)
    schedule = schedule[:usable]
    steps_total = math.ceil(len(schedule) / batch)
    if args.max_updates is not None:
        steps_total = min(steps_total, int(args.max_updates))

    contract = {
        "training": cfg,
        "strong_data": strong_ds.contract,
        "pmc_data": pmc_ds.contract,
        "total_exposures": len(schedule),
        "steps_total": steps_total,
    }

    init_weights_spec = cfg.get("init_weights")
    init_weights_info = None
    load_pretrained_base = (not args.resume) and (not init_weights_spec)
    model = build_model_from_config(cfg, load_pretrained=load_pretrained_base)
    if init_weights_spec and not args.resume:
        init_path = (PACKAGE_ROOT / init_weights_spec).resolve(strict=True)
        init_sha = sha(init_path)
        expected_sha = cfg.get("init_weights_sha256")
        if expected_sha and init_sha != expected_sha:
            raise ValueError(f"init_weights SHA-256 mismatch: expected {expected_sha}, got {init_sha}")
        saved_init = torch.load(init_path, map_location="cpu", mmap=True, weights_only=True)
        if saved_init.get("format") != ROUTE_C_WEIGHT_FORMAT:
            raise ValueError(f"Expected {ROUTE_C_WEIGHT_FORMAT} for init_weights, got {saved_init.get('format')!r}")
        load_info = load_route_c_init_weights(
            model, saved_init["model"], allow_new_head_init=bool(cfg.get("allow_new_head_init", False))
        )
        init_weights_info = {
            "path": str(init_path),
            "sha256": init_sha,
            "source_step": int(saved_init.get("step", 0)),
            **load_info,
        }
        del saved_init
    contract["init_weights"] = init_weights_info
    trainable = configure_trainability(model, cfg)
    model.to(device)
    model.train()
    if hasattr(model.visual, "network"):
        model.visual.network.stem.eval()
        for stage in model.visual.network.stages[:-1]:
            stage.eval()

    graph: nn.Module = RouteCTrainModule(model, loss_weights=cfg.get("loss_weights"), use_bf16=(device.type == "cuda"))
    if world > 1:
        graph = DistributedDataParallel(
            graph,
            device_ids=[device.index],
            find_unused_parameters=True,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    optimizer = optimizer_for(model, cfg)
    params = [p for g in optimizer.param_groups for p in g["params"]]

    step = 0
    cursor = 0
    resume_path = run / "resume.pt"
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        step = int(saved["step"])
        cursor = int(saved["cursor"])

    devices = gather(
        {
            "rank": rank,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "uuid": str(torch.cuda.get_device_properties(device).uuid) if device.type == "cuda" else "cpu",
            "pid": os.getpid(),
        },
        world,
    )
    if rank == 0:
        atomic_json(run / "devices.json", {"time": utc_now(), "ranks": devices})
        if not (run / "run.json").exists():
            atomic_json(
                run / "run.json",
                {
                    "contract": contract,
                    "trainable_tensors": len(trainable),
                    "trainable_params": sum(trainable.values()),
                    "started": utc_now(),
                },
            )
        atomic_json(
            run / "status.json",
            {
                "state": "training",
                "time": utc_now(),
                "step": step,
                "cursor": cursor,
                "total_updates": steps_total,
                "total_exposures": len(schedule),
            },
        )

    log_file = (run / "train.jsonl").open("ab") if rank == 0 else nullcontext()
    with log_file as log:
        while step < steps_total and cursor < len(schedule):
            chunk = schedule[cursor : min(cursor + batch, len(schedule))]
            local_items = chunk[rank::world]
            if not local_items:
                break
            step += 1
            rates = set_rates(optimizer, step, steps_total, int(cfg.get("warmup_updates", 100)))
            optimizer.zero_grad(set_to_none=True)
            started = time.monotonic()
            sums = defaultdict(float)
            counts = defaultdict(int)
            strong_seen = pmc_seen = 0

            for micro_idx, (is_pmc, pos) in enumerate(local_items):
                seed_all(int(cfg["seed"]) + step * 31 + rank * 7 + micro_idx, device)
                if is_pmc:
                    rgb, target = pmc_ds[pmc_pool[pmc_order[pos]]]
                    pmc_seen += 1
                else:
                    rgb, target = strong_ds[strong_order[pos]]
                    if strong_aug_cfg:
                        aug_rng = np.random.default_rng(int(cfg["seed"]) + step * 1009 + rank * 131 + micro_idx)
                        rgb, target = augment_strong_sample(rgb, target, aug_rng, strong_aug_cfg)
                    strong_seen += 1
                rgb = rgb.to(device, non_blocking=True)
                sync = graph.no_sync() if world > 1 and micro_idx + 1 < len(local_items) else nullcontext()
                with sync:
                    loss, metrics = graph(rgb, target)
                    if not torch.isfinite(loss.detach()).item():
                        raise FloatingPointError(f"Nonfinite Route-C loss at step {step} sample {target.get('id')}")
                    (loss / len(local_items)).backward()
                for key, val in metrics.items():
                    number = float(val)
                    if math.isfinite(number):
                        sums[key] += number
                        counts[key] += 1
                del loss, metrics, rgb, target

            grad_norm = float(nn.utils.clip_grad_norm_(params, float(cfg["max_grad_norm"]), error_if_nonfinite=True))
            optimizer.step()
            cursor += len(chunk)

            peak_mib = torch.cuda.max_memory_allocated(device) / (2**20) if device.type == "cuda" else 0.0
            gathered = gather(
                {"sums": dict(sums), "counts": dict(counts), "strong": strong_seen, "pmc": pmc_seen, "peak_mib": peak_mib},
                world,
            )
            if rank == 0:
                all_keys = set().union(*(row["counts"] for row in gathered))
                avg = {
                    k: sum(r["sums"].get(k, 0.0) for r in gathered) / max(1, sum(r["counts"].get(k, 0) for r in gathered))
                    for k in sorted(all_keys)
                }
                event = {
                    "step": step,
                    "cursor": cursor,
                    "total_updates": steps_total,
                    "time": utc_now(),
                    "loss": avg.pop("loss", 0.0),
                    "losses": avg,
                    "strong_batch": sum(r["strong"] for r in gathered),
                    "pmc_batch": sum(r["pmc"] for r in gathered),
                    "rates": rates,
                    "grad_norm": grad_norm,
                    "grad_clipped": bool(grad_norm > float(cfg["max_grad_norm"])),
                    "duration_seconds": time.monotonic() - started,
                    "peak_allocated_mib": [round(r["peak_mib"], 1) for r in gathered],
                }
                log.write((json.dumps(event, allow_nan=False) + "\n").encode())
                log.flush()
                atomic_json(run / "status.json", {"state": "training", "total_exposures": len(schedule), **event})
                if step == 1 or step % 20 == 0 or step == steps_total:
                    print(
                        f"Route-C step {step}/{steps_total} · loss {event['loss']:.4f} "
                        f"(bar={avg.get('bar_geometry',0):.3f} curve={avg.get('curve_geometry',0):.3f} "
                        f"scat={avg.get('scatter_geometry',0):.3f} leg={avg.get('legend_anchor',0):.3f} "
                        f"lmatch={avg.get('legend_match',0):.3f}) "
                        f"grad={grad_norm:.2f} {event['duration_seconds']:.2f}s",
                        flush=True,
                    )

            save_every = int(cfg.get("save_every", 200))
            if step == 1 or step % save_every == 0 or step == steps_total:
                if rank == 0:
                    os.fsync(log.fileno())
                    with NamedTemporaryFile(dir=run, prefix="tmp_resume-", suffix=".pt", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    try:
                        torch.save(
                            {
                                "format": "iseg-route-c-resume.v1",
                                "step": step,
                                "cursor": cursor,
                                "config": cfg,
                                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                "optimizer": optimizer.state_dict(),
                            },
                            tmp_path,
                        )
                        os.replace(tmp_path, resume_path)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                if world > 1:
                    dist.barrier()

    if rank == 0:
        final = save_route_c_checkpoint(
            model,
            run / "model-final.pt",
            cfg,
            {"contract": contract, "trainable_params": sum(trainable.values())},
            step,
        )
        atomic_json(
            run / "status.json",
            {"state": "completed", "step": step, "cursor": cursor, "final": final, "time": utc_now()},
        )
    if world > 1:
        dist.barrier()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", "--run", dest="run", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-updates", type=int, default=None, help="Optional cap on optimizer steps (e.g. smoke test)")
    args = parser.parse_args(argv)

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / ".trainer.lock").open("a") if rank == 0 else nullcontext()
    with lock as handle:
        if rank == 0:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not args.resume and (args.run / "model-final.pt").exists():
                raise FileExistsError("Completed Route-C run exists; use a new --run-dir or --resume")
        try:
            if world > 1:
                backend = "nccl" if device.type == "cuda" else "gloo"
                dist.init_process_group(backend, timeout=timedelta(minutes=45))
            run_training(args, rank, world, device)
        except BaseException as exc:
            atomic_json(
                args.run / f"failure-rank-{rank}.json",
                {"state": "failed", "time": utc_now(), "rank": rank, "error": f"{type(exc).__name__}: {exc}"},
            )
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
