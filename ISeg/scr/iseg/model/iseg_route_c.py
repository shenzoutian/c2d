"""Declarative Route-C ISeg architecture: Legend-Anchored Semantic Prototyping + Bottom-Up High-Res Primitives."""
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..assets import asset_root
from ..data.iseg_v1 import KINDS
from .iseg_fields import PlotLocator, grid_xy

ROUTE_C_ARCHITECTURE = "iseg_route_c_v1"


@dataclass(frozen=True)
class RouteCConfig:
    architecture: str = ROUTE_C_ARCHITECTURE
    vlm_variant: str = "2b"  # 'none' | 'vit_only' | '2b' | '8b'
    entries: int = 48
    hidden: int = 256
    heads: int = 8
    ffn: int = 1024
    fpn_channels: int = 192
    detail_channels: int = 32
    curve_channels: int = 32
    bar_slots_per_cell: int = 2
    bar_stride: int = 4  # 4 (P1) or 2 (detail_s2 high-res for narrow bars)
    bar_topk: int = 192
    scatter_topk: int = 256
    legend_topk: int = 24
    entry_threshold: float = 0.5
    type_threshold: float = 0.5
    qwen_longest_edge: int = 768 * 32 * 32
    backbone_channels: tuple[int, int, int, int] = (192, 384, 768, 1536)
    scatter_patch_appear: bool = False
    enable_legend_matcher: bool = False
    disable_detail_s2: bool = False
    disable_sg_infonce: bool = False

    def __post_init__(self):
        if self.vlm_variant not in ("none", "vit_only", "2b", "8b"):
            raise ValueError(f"Unsupported vlm_variant: {self.vlm_variant!r}")
        if self.entries < 1 or self.bar_slots_per_cell < 1:
            raise ValueError("entries and bar_slots_per_cell must be positive")
        if self.bar_stride not in (2, 4):
            raise ValueError(f"bar_stride must be 2 or 4, got {self.bar_stride!r}")


def _sample_feature_map(fmap: torch.Tensor, xy: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly sample [1, C, Hf, Wf] at detached pixel coordinates xy [M, 2] in [0, W] x [0, H]."""
    if xy.numel() == 0:
        return fmap.new_zeros((0, fmap.shape[1]))
    h, w = size
    coords = xy.detach().float()
    grid_x = 2.0 * (coords[:, 0] + 0.5) / max(1, w) - 1.0
    grid_y = 2.0 * (coords[:, 1] + 0.5) / max(1, h) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)[None, :, None, :]
    sampled = F.grid_sample(fmap.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled[0, :, :, 0].T.to(fmap.dtype)


def _sample_patch_grid(
    fmap: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    grid_hw: tuple[int, int],
    size: tuple[int, int],
) -> torch.Tensor:
    """Bilinearly sample [M, C, gh, gw] crops from [1, C, Hf, Wf] at detached boxes [M, 4] without expanding fmap."""
    gh, gw = grid_hw
    m = int(boxes_xyxy.shape[0])
    if m == 0:
        return fmap.new_zeros((0, fmap.shape[1], gh, gw))
    h, w = size
    b = boxes_xyxy.detach().float()
    u = torch.linspace(0.0, 1.0, gw, device=fmap.device, dtype=torch.float32)
    v = torch.linspace(0.0, 1.0, gh, device=fmap.device, dtype=torch.float32)
    xs = b[:, 0:1] + u[None, :] * (b[:, 2:3] - b[:, 0:1]).clamp_min(1.0)  # [M, gw]
    ys = b[:, 1:2] + v[None, :] * (b[:, 3:4] - b[:, 1:2]).clamp_min(1.0)  # [M, gh]
    gx = 2.0 * (xs + 0.5) / max(1, w) - 1.0
    gy = 2.0 * (ys + 0.5) / max(1, h) - 1.0
    grid_x = gx[:, None, :].expand(m, gh, gw)
    grid_y = gy[:, :, None].expand(m, gh, gw)
    grid = torch.stack((grid_x, grid_y), dim=-1).reshape(1, m * gh, gw, 2)
    sampled = F.grid_sample(fmap.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled[0].view(fmap.shape[1], m, gh, gw).permute(1, 0, 2, 3).contiguous()


def _image_bg_contrast(image: torch.Tensor) -> torch.Tensor:
    """Build [1, 6, H, W] raw RGB + background-subtracted silhouette contrast tensor."""
    img = image.detach().float()
    sub = img[:, ::4, ::4].reshape(3, -1)
    bg = sub.median(dim=1).values[:, None, None]
    return torch.cat((img, img - bg), dim=0)[None]


class RouteCVisualFPN(nn.Module):
    """Shared multi-scale FPN (stride 4..32) plus stride-2 high-res detail fusion."""

    def __init__(self, in_channels: tuple[int, int, int, int], fpn_channels: int, detail_channels: int):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_channels, 1) for c in in_channels])
        self.outputs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1, bias=False),
                nn.GroupNorm(8, fpn_channels),
                nn.GELU(),
            )
            for _ in in_channels
        ])
        self.rgb_s2 = nn.Sequential(
            nn.Conv2d(3, detail_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, detail_channels),
            nn.GELU(),
            nn.Conv2d(detail_channels, detail_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, detail_channels),
            nn.GELU(),
        )
        self.p1_to_detail = nn.Conv2d(fpn_channels, detail_channels, 1)
        self.detail_fuse = nn.Sequential(
            nn.Conv2d(detail_channels * 2, detail_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, detail_channels),
            nn.GELU(),
        )

    def forward(
        self,
        features: list[torch.Tensor],
        padded_rgb: torch.Tensor,
        *,
        disable_detail_s2: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        lats = [conv(f) for conv, f in zip(self.laterals, features)]
        for i in range(len(lats) - 2, -1, -1):
            lats[i] = lats[i] + F.interpolate(lats[i + 1], size=lats[i].shape[-2:], mode="bilinear", align_corners=False)
        pyramid = [out(x) for out, x in zip(self.outputs, lats)]
        s2_rgb = self.rgb_s2(padded_rgb)
        if disable_detail_s2:
            s2_rgb = torch.zeros_like(s2_rgb)
        p1_s2 = F.interpolate(self.p1_to_detail(pyramid[0]), size=s2_rgb.shape[-2:], mode="bilinear", align_corners=False)
        detail_s2 = self.detail_fuse(torch.cat((s2_rgb, p1_s2), dim=1))
        return {"pyramid": pyramid, "detail_s2": detail_s2}


class SimpleAxisHead(nn.Module):
    """Lightweight declarative axis + dense tick head predicting spine, ticks, and union."""

    def __init__(self, fpn_channels: int, detail_channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_channels + detail_channels + 3, 48, 3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.spine = nn.Conv2d(48, 2, 1)  # [x-spine, y-spine]
        self.ticks = nn.Conv2d(48 + 2, 3, 1)  # [h-tick, v-tick, stroke]

    def forward(
        self,
        p1: torch.Tensor,
        detail_s2: torch.Tensor,
        image: torch.Tensor,
        padded: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        h, w = image.shape[-2:]
        if padded is None:
            padded = (((h + 31) // 32) * 32, ((w + 31) // 32) * 32)
        ph, pw = padded
        p1_up = F.interpolate(p1, size=(ph, pw), mode="bilinear", align_corners=False)[..., :h, :w]
        d_up = F.interpolate(detail_s2, size=(ph, pw), mode="bilinear", align_corners=False)[..., :h, :w]
        feat = self.fuse(torch.cat((p1_up, d_up, image[None]), dim=1))
        spine_xy = self.spine(feat)  # [1, 2, H, W]
        spine_combined = spine_xy.amax(dim=1, keepdim=True)
        # Continuous spine feature keeps tick gradients open even when spines are broken/absent.
        tick_fields = self.ticks(torch.cat((feat, 2.0 * spine_xy.sigmoid() - 1.0), dim=1))
        union = torch.maximum(spine_combined, tick_fields[:, 2:3])
        return {
            "spine_xy": spine_xy,
            "spine": spine_combined[0, 0],
            "tick_fields": tick_fields[0],
            "union": union[0, 0],
        }


class LegendAnchorHead(nn.Module):
    """Predict legend symbol locations (supervised by Task 5 legend_pairs.bb) and extract stride-4 ROI tokens."""

    def __init__(self, fpn_channels: int, hidden: int, topk: int = 24):
        super().__init__()
        self.topk = topk
        self.head = nn.Sequential(
            nn.Conv2d(fpn_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 5, 1),  # [center_logit, l, t, r, b]
        )
        self.roi_proj = nn.Sequential(nn.Linear(fpn_channels + 4, hidden), nn.LayerNorm(hidden))

    def forward(self, p1: torch.Tensor, size: tuple[int, int], padded: tuple[int, int]) -> dict[str, torch.Tensor]:
        raw = self.head(p1)[0].float()  # [5, Hf, Wf]
        heatmap = raw[0]
        extents = F.softplus(raw[1:]) * 4.0 + 2.0  # positive pixel half-extents [4, Hf, Wf]
        hf, wf = heatmap.shape
        h, w = size
        stride_x, stride_y = padded[1] / wf, padded[0] / hf

        peaks = heatmap == F.max_pool2d(heatmap[None, None], 3, 1, 1)[0, 0]
        flat_scores = heatmap.flatten()
        flat_peaks = peaks.flatten().nonzero().flatten()
        if flat_peaks.numel() == 0:
            flat_peaks = torch.arange(flat_scores.numel(), device=p1.device)
        k = min(self.topk, flat_peaks.numel())
        chosen = flat_peaks[flat_scores[flat_peaks].topk(k).indices]
        iy, ix = chosen // wf, chosen % wf
        cx = (ix.float() + 0.5) * stride_x
        cy = (iy.float() + 0.5) * stride_y
        l, t, r, b = extents[:, iy, ix]
        boxes = torch.stack(
            ((cx - l).clamp(0, w), (cy - t).clamp(0, h), (cx + r).clamp(0, w), (cy + b).clamp(0, h)),
            dim=-1,
        )
        centers = torch.stack((cx.clamp(0, w), cy.clamp(0, h)), dim=-1)
        sampled = _sample_feature_map(p1, centers, padded)
        norm_boxes = boxes.detach() / boxes.new_tensor([w, h, w, h])
        tokens = self.roi_proj(torch.cat((sampled, norm_boxes.to(sampled.dtype)), dim=-1))
        return {
            "heatmap": heatmap,
            "extents": extents,
            "boxes_xyxy": boxes,
            "centers_xy": centers,
            "scores": flat_scores[chosen],
            "tokens": tokens,
        }


class SeriesPrototypeDecoder(nn.Module):
    """Produce up to K=48 series prototypes attending over VLM semantic tokens + high-res legend ROI tokens."""

    def __init__(self, config: RouteCConfig, semantic_dim: int):
        super().__init__()
        d = config.hidden
        self.semantic_proj = nn.Sequential(nn.LayerNorm(semantic_dim), nn.Linear(semantic_dim, d))
        self.pos_enc = nn.Linear(2, d)
        self.queries = nn.Parameter(torch.randn(config.entries, d) * 0.02)
        self.decoder = nn.ModuleList([
            nn.TransformerDecoderLayer(d, config.heads, config.ffn, dropout=0.0, batch_first=True)
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(d)
        self.classes = nn.Linear(d, len(KINDS) + 1)  # [empty, curve, scatter, bar]
        self.has_markers = nn.Linear(d, 1)  # explicit scatter-line compatibility

    def forward(
        self,
        semantic_tokens: torch.Tensor,
        semantic_xy: torch.Tensor,
        legend_tokens: torch.Tensor,
        legend_xy: torch.Tensor,
        size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        h, w = size
        scale = semantic_xy.new_tensor([w, h])
        sem_mem = self.semantic_proj(semantic_tokens.float()) + self.pos_enc(semantic_xy.float() / scale)
        leg_mem = legend_tokens.float() + self.pos_enc(legend_xy.detach().float() / scale)
        memory = torch.cat((sem_mem, leg_mem), dim=0)[None]  # [1, N_sem + L, D]
        q = self.queries[None]
        for layer in self.decoder:
            q = layer(q, memory)
        prototypes = self.norm(q[0])
        classes = self.classes(prototypes).float()
        existence = torch.logsumexp(classes[:, 1:], dim=-1) - classes[:, 0]
        type_logits = classes[:, 1:]
        has_markers_logits = self.has_markers(prototypes).squeeze(-1).float()
        return {
            "class_logits": classes,
            "existence": existence,
            "type_logits": type_logits,
            "has_markers_logits": has_markers_logits,
            "prototypes": prototypes,
        }


class BottomUpBarHead(nn.Module):
    """Single-pass full-image bar proposals with multi-slot sub-cell offsets, axis baseline prior, and dual endpoints."""

    def __init__(
        self,
        fpn_channels: int,
        detail_channels: int,
        hidden: int,
        slots_per_cell: int = 2,
        topk: int = 192,
        bar_stride: int = 4,
    ):
        super().__init__()
        self.slots = slots_per_cell
        self.topk = topk
        self.bar_stride = bar_stride
        # Input: P1 + detail_s2 + 2-ch axis spine baseline prior
        in_ch = fpn_channels + detail_channels + 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 96, 3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 96, 3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        # Per slot: score(1) + dx,dy(2) + w,h(2) + orient(1) + end_frac(2) + end_vis(2) = 10 channels
        self.pred = nn.Conv2d(96, slots_per_cell * 10, 1)
        self.appear = nn.Sequential(nn.Linear(96 + 4, hidden), nn.LayerNorm(hidden))
        with torch.no_grad():
            for s in range(slots_per_cell):
                self.pred.bias[s * 10 + 3 : s * 10 + 5].fill_(1.5)

    def forward(
        self,
        p1: torch.Tensor,
        detail_s2: torch.Tensor,
        spine_xy: torch.Tensor,
        size: tuple[int, int],
        padded: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        if self.bar_stride == 2:
            hf, wf = detail_s2.shape[-2:]
            p1_feat = F.interpolate(p1, size=(hf, wf), mode="bilinear", align_corners=False)
            d_feat = detail_s2
        else:
            hf, wf = p1.shape[-2:]
            p1_feat = p1
            d_feat = F.interpolate(detail_s2, size=(hf, wf), mode="bilinear", align_corners=False)
        h, w = size
        spine_pad = F.pad(spine_xy.sigmoid(), (0, padded[1] - w, 0, padded[0] - h))
        ax_feat = F.interpolate(spine_pad, size=(hf, wf), mode="bilinear", align_corners=False)
        feat = self.stem(torch.cat((p1_feat, d_feat, ax_feat), dim=1))
        raw = self.pred(feat)[0].float().view(self.slots, 10, hf, wf)

        stride_x, stride_y = padded[1] / wf, padded[0] / hf
        ys, xs = torch.meshgrid(
            (torch.arange(hf, device=p1.device, dtype=torch.float32) + 0.5) * stride_y,
            (torch.arange(wf, device=p1.device, dtype=torch.float32) + 0.5) * stride_x,
            indexing="ij",
        )
        scores_map = raw[:, 0]  # [S, Hf, Wf]
        cx_map = xs[None] + raw[:, 1].tanh() * stride_x
        cy_map = ys[None] + raw[:, 2].tanh() * stride_y
        bw_map = F.softplus(raw[:, 3]) * stride_x + 1.0
        bh_map = F.softplus(raw[:, 4]) * stride_y + 1.0
        orient_map = raw[:, 5]
        frac_map = raw[:, 6:8].sigmoid()
        vis_map = raw[:, 8:10]

        # Per-slot 3x3 local maxima prevent duplicate adjacent cell predictions for the same bar.
        peaks = scores_map == F.max_pool2d(scores_map[:, None], 3, 1, 1)[:, 0]
        flat_scores = scores_map.reshape(-1)
        flat_peaks = peaks.reshape(-1).nonzero().flatten()
        if flat_peaks.numel() == 0:
            flat_peaks = torch.arange(flat_scores.numel(), device=p1.device)
        k = min(self.topk, flat_peaks.numel())
        top_vals, rel_idx = flat_scores[flat_peaks].topk(k)
        top_idx = flat_peaks[rel_idx]
        cell_area = hf * wf
        s_idx = top_idx // cell_area
        rem = top_idx % cell_area
        y_idx, x_idx = rem // wf, rem % wf

        cx = cx_map[s_idx, y_idx, x_idx].clamp(0, w)
        cy = cy_map[s_idx, y_idx, x_idx].clamp(0, h)
        bw = bw_map[s_idx, y_idx, x_idx]
        bh = bh_map[s_idx, y_idx, x_idx]
        x0 = (cx - bw * 0.5).clamp(0, w)
        y0 = (cy - bh * 0.5).clamp(0, h)
        x1 = (cx + bw * 0.5).clamp(0, w)
        y1 = (cy + bh * 0.5).clamp(0, h)
        boxes = torch.stack((x0, y0, x1, y1), dim=-1)
        centers = torch.stack((cx, cy), dim=-1)
        orient = orient_map[s_idx, y_idx, x_idx]
        frac = frac_map[s_idx, :, y_idx, x_idx]  # [K, 2]
        vis = vis_map[s_idx, :, y_idx, x_idx]  # [K, 2]

        # Differentiable subpixel endpoints along either horizontal or vertical bar caps.
        horiz_p0 = torch.stack((x0, torch.lerp(y0, y1, frac[:, 0])), dim=-1)
        horiz_p1 = torch.stack((x1, torch.lerp(y0, y1, frac[:, 1])), dim=-1)
        vert_p0 = torch.stack((torch.lerp(x0, x1, frac[:, 0]), y0), dim=-1)
        vert_p1 = torch.stack((torch.lerp(x0, x1, frac[:, 1]), y1), dim=-1)
        horiz_ends = torch.stack((horiz_p0, horiz_p1), dim=1)
        vert_ends = torch.stack((vert_p0, vert_p1), dim=1)
        is_horiz = (orient >= 0)[:, None, None]
        endpoints = torch.where(is_horiz, horiz_ends, vert_ends)

        sampled = _sample_feature_map(feat, centers, padded)
        norm_boxes = boxes.detach() / boxes.new_tensor([w, h, w, h])
        appearance = self.appear(torch.cat((sampled, norm_boxes.to(sampled.dtype)), dim=-1))

        return {
            "scores_map": scores_map,
            "centers_map": torch.stack((cx_map, cy_map), dim=-1),
            "spans_map": torch.stack((bw_map, bh_map), dim=-1),
            "existence": top_vals,
            "boxes_xyxy": boxes,
            "centers_xy": centers,
            "orientation_logits": orient,
            "endpoints_xy": endpoints,
            "endpoint_visibility": vis,
            "appearance": appearance,
        }


class BottomUpScatterHead(nn.Module):
    """Single-pass high-resolution (stride-2) scatter marker center & radius proposals."""

    def __init__(self, detail_channels: int, hidden: int, topk: int = 256, *, patch_appear: bool = False):
        super().__init__()
        self.topk = topk
        self.patch_appear = bool(patch_appear)
        self.stem = nn.Sequential(
            nn.Conv2d(detail_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.pred = nn.Conv2d(64, 4, 1)  # [heatmap, dx, dy, radius]
        self.appear = nn.Sequential(nn.Linear(64 + 1, hidden), nn.LayerNorm(hidden))
        if self.patch_appear:
            self.patch_cnn = nn.Sequential(
                nn.Conv2d(6, 32, 3, padding=1, bias=False),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.patch_proj = nn.Linear(64 * 4, hidden)
            self.patch_radial = nn.Linear(64 * 4, hidden)
            self.patch_fuse = nn.Sequential(
                nn.LayerNorm(hidden * 2),
                nn.GELU(),
                nn.Linear(hidden * 2, hidden),
            )
            nn.init.normal_(self.patch_fuse[-1].weight, std=1e-3)
            nn.init.zeros_(self.patch_fuse[-1].bias)

    def forward(
        self,
        detail_s2: torch.Tensor,
        size: tuple[int, int],
        padded: tuple[int, int],
        *,
        img6: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        feat = self.stem(detail_s2)
        raw = self.pred(feat)[0].float()
        heatmap = raw[0]
        hs, ws = heatmap.shape
        h, w = size
        stride_x, stride_y = padded[1] / ws, padded[0] / hs

        peaks = heatmap == F.max_pool2d(heatmap[None, None], 3, 1, 1)[0, 0]
        flat_scores = heatmap.flatten()
        flat_peaks = peaks.flatten().nonzero().flatten()
        if flat_peaks.numel() == 0:
            flat_peaks = torch.arange(flat_scores.numel(), device=detail_s2.device)
        k = min(self.topk, flat_peaks.numel())
        chosen = flat_peaks[flat_scores[flat_peaks].topk(k).indices]
        iy, ix = chosen // ws, chosen % ws
        cx = ((ix.float() + 0.5 + raw[1, iy, ix].tanh()) * stride_x).clamp(0, w)
        cy = ((iy.float() + 0.5 + raw[2, iy, ix].tanh()) * stride_y).clamp(0, h)
        radii = F.softplus(raw[3, iy, ix]) * 4.0 + 2.0
        centers = torch.stack((cx, cy), dim=-1)

        sampled = _sample_feature_map(feat, centers, padded)
        norm_r = (radii.detach() / max(h, w))[:, None]
        appearance = self.appear(torch.cat((sampled, norm_r.to(sampled.dtype)), dim=-1))

        if self.patch_appear and img6 is not None and centers.shape[0] > 0:
            c_det = centers.detach().float()
            r_det = radii.detach().float().clamp(3.0, 14.0)
            half = r_det * 1.35
            patch_boxes = torch.stack(
                (
                    (c_det[:, 0] - half).clamp(0.0, float(w)),
                    (c_det[:, 1] - half).clamp(0.0, float(h)),
                    (c_det[:, 0] + half).clamp(0.0, float(w)),
                    (c_det[:, 1] + half).clamp(0.0, float(h)),
                ),
                dim=-1,
            )
            patches = _sample_patch_grid(img6, patch_boxes, (7, 7), size)
            p_feat = self.patch_proj(self.patch_cnn(patches.to(feat.dtype)).flatten(1))

            dr = (r_det * 0.6).clamp(1.5, 8.0)
            rad_pts = [
                torch.stack(((c_det[:, 0] - dr).clamp(0.0, float(w)), c_det[:, 1]), dim=-1),
                torch.stack(((c_det[:, 0] + dr).clamp(0.0, float(w)), c_det[:, 1]), dim=-1),
                torch.stack((c_det[:, 0], (c_det[:, 1] - dr).clamp(0.0, float(h))), dim=-1),
                torch.stack((c_det[:, 0], (c_det[:, 1] + dr).clamp(0.0, float(h))), dim=-1),
            ]
            rad_feat = self.patch_radial(
                torch.cat([_sample_feature_map(feat, pts, padded) for pts in rad_pts], dim=-1)
            )
            appearance = appearance + self.patch_fuse(torch.cat((p_feat, rad_feat), dim=-1))

        return {
            "heatmap": heatmap,
            "existence": flat_scores[chosen],
            "centers_xy": centers,
            "radii": radii,
            "appearance": appearance,
        }


class BottomUpCurveHead(nn.Module):
    """High-resolution curve foreground field + pixel embedding matched against series prototypes."""

    def __init__(self, fpn_channels: int, detail_channels: int, hidden: int, curve_channels: int = 32):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_channels + detail_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.foreground = nn.Conv2d(64, 1, 1)
        self.pixel_embed = nn.Conv2d(64, curve_channels, 1)
        self.proto_embed = nn.Linear(hidden, curve_channels)

    def forward(
        self,
        p1: torch.Tensor,
        detail_s2: torch.Tensor,
        prototypes: torch.Tensor,
        size: tuple[int, int],
        padded: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        h, w = size
        if padded is None:
            padded = (((h + 31) // 32) * 32, ((w + 31) // 32) * 32)
        p1_s2 = F.interpolate(p1, size=detail_s2.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat((p1_s2, detail_s2), dim=1))
        fg_s2 = self.foreground(feat)
        fg_full = F.interpolate(fg_s2, size=padded, mode="bilinear", align_corners=False)[0, 0, :h, :w]
        px_emb = self.pixel_embed(feat)[0].float()  # [C, H/2, W/2]
        proto_q = self.proto_embed(prototypes.float())  # [K, C]
        series_logits_s2 = torch.einsum("kc,chw->khw", proto_q, px_emb) / math.sqrt(px_emb.shape[0])
        return {
            "foreground_logits": fg_full,
            "series_logits_s2": series_logits_s2,
            "pixel_embed_s2": px_emb,
        }


class SemanticPrimitiveMatcher(nn.Module):
    """Cross-stream ownership matcher (primitives -> K series prototypes + unknown) with detached coordinates."""

    def __init__(self, hidden: int, heads: int = 8):
        super().__init__()
        self.pos_enc = nn.Linear(2, hidden)
        self.cross = nn.TransformerDecoderLayer(hidden, heads, hidden * 2, dropout=0.0, batch_first=True)
        self.prim_proj = nn.Linear(hidden, 128)
        self.proto_proj = nn.Linear(hidden, 128)
        self.unknown = nn.Linear(hidden, 1)

    def forward(
        self,
        appearance: torch.Tensor,
        xy: torch.Tensor,
        prototypes: torch.Tensor,
        family_prior: torch.Tensor,
        size: tuple[int, int],
        *,
        return_embed: bool = False,
        detach_xy: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if appearance.shape[0] == 0:
            empty = appearance.new_zeros((0, prototypes.shape[0] + 1))
            if return_embed:
                return empty, appearance.new_zeros((0, 128))
            return empty
        h, w = size
        # Detach coordinates so ownership loss cannot cheat by shifting geometry onto another series.
        xy_src = xy.detach() if detach_xy else xy
        xy_unit = xy_src.float() / xy.new_tensor([w, h])
        q = (appearance.float() + self.pos_enc(xy_unit))[None]
        mem = prototypes.float()[None]
        decoded = self.cross(q, mem)[0]
        p_vec = F.normalize(self.prim_proj(decoded), dim=-1, eps=1e-6)
        s_vec = F.normalize(self.proto_proj(prototypes.float()), dim=-1, eps=1e-6)
        content = 8.0 * (p_vec @ s_vec.T) + family_prior[None]
        unk = self.unknown(decoded)
        logits = torch.cat((content, unk), dim=-1)
        if return_embed:
            return logits, p_vec
        return logits


class LegendPrototypeMatcher(nn.Module):
    """End-to-end legend symbol -> K series prototype matcher using high-res glyph patches & cross-attention."""

    def __init__(self, detail_channels: int, hidden: int, heads: int = 8):
        super().__init__()
        self.rgb_cnn = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.rgb_proj = nn.Linear(64 * 8, hidden)
        self.detail_pool = nn.AdaptiveAvgPool2d((1, 3))
        self.detail_proj = nn.Linear(detail_channels * 3, hidden)
        self.box_pos = nn.Linear(4, hidden)
        self.in_norm = nn.LayerNorm(hidden)
        self.cross = nn.TransformerDecoderLayer(hidden, heads, hidden * 2, dropout=0.0, batch_first=True)
        self.leg_proj = nn.Linear(hidden, 128)
        self.proto_proj = nn.Linear(hidden, 128)
        self.no_series = nn.Linear(hidden, 1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(
        self,
        boxes_xyxy: torch.Tensor,
        legend_tokens: torch.Tensor,
        prototypes: torch.Tensor,
        active_prior: torch.Tensor,
        detail_s2: torch.Tensor,
        img6: torch.Tensor,
        size: tuple[int, int],
        padded: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if boxes_xyxy.shape[0] == 0:
            return boxes_xyxy.new_zeros((0, prototypes.shape[0] + 1)), boxes_xyxy.new_zeros((0, 128))
        h, w = size
        # Detach boxes so matching loss cannot perturb legend localization.
        b_det = boxes_xyxy.detach().float()
        exp_boxes = torch.stack(
            (
                (b_det[:, 0] - 1.0).clamp(0.0, float(w)),
                (b_det[:, 1] - 1.0).clamp(0.0, float(h)),
                (b_det[:, 2] + 1.0).clamp(0.0, float(w)),
                (b_det[:, 3] + 1.0).clamp(0.0, float(h)),
            ),
            dim=-1,
        )
        rgb_patches = _sample_patch_grid(img6, exp_boxes, (7, 13), size)
        rgb_emb = self.rgb_proj(self.rgb_cnn(rgb_patches.to(detail_s2.dtype)).flatten(1)).float()
        det_patches = _sample_patch_grid(detail_s2, exp_boxes, (5, 9), padded)
        det_emb = self.detail_proj(self.detail_pool(det_patches.to(detail_s2.dtype)).flatten(1)).float()
        norm_b = b_det / b_det.new_tensor([max(1, w), max(1, h), max(1, w), max(1, h)])
        q = self.in_norm(legend_tokens.float() + rgb_emb + det_emb + self.box_pos(norm_b))[None]
        mem = prototypes.float()[None]
        decoded = self.cross(q, mem)[0]
        leg_vec = F.normalize(self.leg_proj(decoded), dim=-1, eps=1e-6)
        proto_vec = F.normalize(self.proto_proj(prototypes.float()), dim=-1, eps=1e-6)
        scale = self.logit_scale.exp().clamp(1.0, 20.0)
        content = scale * (leg_vec @ proto_vec.T) + active_prior[None]
        no_ser = self.no_series(decoded)
        return torch.cat((content, no_ser), dim=-1), leg_vec


class ISegRouteC(nn.Module):
    """Declarative Route-C model: Legend-Anchored VLM Prototyping + Bottom-Up High-Res Geometry."""

    def __init__(
        self,
        config: RouteCConfig | None = None,
        *,
        assets: Path | None = None,
        load_pretrained: bool = False,
        visual_backbone: nn.Module | None = None,
        semantic_backbone: nn.Module | None = None,
        semantic_dim: int | None = None,
    ):
        super().__init__()
        self.config = config or RouteCConfig()
        assets = asset_root() if assets is None else Path(assets)

        if visual_backbone is not None:
            self.visual = visual_backbone
            channels = tuple(getattr(visual_backbone, "channels", self.config.backbone_channels))
        else:
            from .backbone import LargeBackbone
            self.visual = LargeBackbone(assets=assets, load_pretrained=load_pretrained)
            channels = tuple(self.visual.channels)

        self.fpn = RouteCVisualFPN(channels, self.config.fpn_channels, self.config.detail_channels)
        self.axis = SimpleAxisHead(self.config.fpn_channels, self.config.detail_channels)
        self.plot = PlotLocator(channels[2])

        self.qwen = None
        self.processor = None
        if semantic_backbone is not None:
            self.semantic_backbone = semantic_backbone
            sem_dim = semantic_dim if semantic_dim is not None else channels[-1]
        elif self.config.vlm_variant == "none":
            self.semantic_backbone = None
            sem_dim = channels[-1]
        else:
            self.semantic_backbone = None
            sem_dim = self._init_qwen_backbone(assets, load_pretrained)

        self.legend_head = LegendAnchorHead(self.config.fpn_channels, self.config.hidden, self.config.legend_topk)
        self.prototype_decoder = SeriesPrototypeDecoder(self.config, sem_dim)
        self.bar_head = BottomUpBarHead(
            self.config.fpn_channels, self.config.detail_channels, self.config.hidden,
            self.config.bar_slots_per_cell, self.config.bar_topk, self.config.bar_stride,
        )
        self.scatter_head = BottomUpScatterHead(
            self.config.detail_channels,
            self.config.hidden,
            self.config.scatter_topk,
            patch_appear=self.config.scatter_patch_appear,
        )
        self.curve_head = BottomUpCurveHead(
            self.config.fpn_channels, self.config.detail_channels, self.config.hidden, self.config.curve_channels
        )
        self.matcher = nn.ModuleDict({
            kind: SemanticPrimitiveMatcher(self.config.hidden, self.config.heads)
            for kind in ("bar", "scatter")
        })
        self.legend_matcher = (
            LegendPrototypeMatcher(self.config.detail_channels, self.config.hidden, self.config.heads)
            if self.config.enable_legend_matcher
            else None
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _init_qwen_backbone(self, assets: Path, load_pretrained: bool) -> int:
        folder = "Qwen3-VL-8B-Instruct" if self.config.vlm_variant in ("8b", "vit_only") else "Qwen3-VL-2B-Instruct"
        qwen_path = assets / "backbone-weight" / folder
        from transformers import AutoConfig, AutoModel, AutoProcessor, Qwen3VLForConditionalGeneration
        from transformers.initialization import no_init_weights

        self.processor = AutoProcessor.from_pretrained(qwen_path, local_files_only=True, trust_remote_code=False)
        self.processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": self.config.qwen_longest_edge}
        messages = [{"role": "user", "content": [{"type": "text", "text": "Identify all chart series and legends."}, {"type": "image"}]}]
        self._qwen_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if load_pretrained:
            full = Qwen3VLForConditionalGeneration.from_pretrained(
                qwen_path, local_files_only=True, trust_remote_code=False,
                dtype=torch.bfloat16, attn_implementation="sdpa",
            )
            if self.config.vlm_variant == "vit_only":
                self.qwen = full.model.visual.requires_grad_(False).eval()
                self._qwen_spatial_merge_size = int(self.qwen.spatial_merge_size)
                out_dim = int(full.model.config.vision_config.out_hidden_size)
                del full
                return out_dim
            self.qwen = full.model.requires_grad_(False).eval()
        else:
            cfg = AutoConfig.from_pretrained(qwen_path, local_files_only=True)
            with no_init_weights():
                m = AutoModel.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
            if self.config.vlm_variant == "vit_only":
                self.qwen = m.visual.requires_grad_(False).eval()
                self._qwen_spatial_merge_size = int(self.qwen.spatial_merge_size)
                return int(cfg.vision_config.out_hidden_size)
            self.qwen = m.requires_grad_(False).eval()
        return self.qwen.config.vision_config.out_hidden_size + self.qwen.config.text_config.hidden_size

    def _extract_semantic_tokens(
        self, image: torch.Tensor, features: list[torch.Tensor], size: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.semantic_backbone is not None:
            return self.semantic_backbone(image, features, size)
        if self.qwen is None:
            # Pure-vision fallback (Exp-C0 ablation): use C4 spatial tokens directly.
            c4 = features[-1][0]  # [C4, H4, W4]
            tokens = c4.flatten(1).T
            xy = grid_xy(c4.shape[1], c4.shape[2], c4, size).reshape(-1, 2)
            return tokens, xy
        # Qwen3-VL semantic extraction (frozen base + optional LoRA).
        rgb = image.detach().to(dtype=torch.float32)
        batch = self.processor(text=[self._qwen_prompt], images=[rgb], do_rescale=False, return_tensors="pt").to(rgb.device)
        if self.config.vlm_variant == "vit_only":
            with torch.no_grad():
                vis_out = self.qwen(batch["pixel_values"].to(dtype=torch.bfloat16), grid_thw=batch["image_grid_thw"])
            merged = vis_out.pooler_output
            thw = batch.image_grid_thw[0].tolist()
            merge = getattr(self, "_qwen_spatial_merge_size", self.qwen.spatial_merge_size)
            xy = grid_xy(thw[1] // merge, thw[2] // merge, rgb, size).reshape(-1, 2)
            return merged.to(rgb.device), xy
        merged = []
        handle = self.qwen.visual.merger.register_forward_hook(lambda _m, _a, out: merged.append(out))
        try:
            qwen_grad = any(p.requires_grad for p in self.qwen.parameters())
            with torch.set_grad_enabled(qwen_grad and torch.is_grad_enabled()):
                result = self.qwen(**batch, use_cache=False, return_dict=True)
        finally:
            handle.remove()
        mask = batch.input_ids[0] == self.qwen.config.image_token_id
        contextual = result.last_hidden_state[0, mask]
        thw = batch.image_grid_thw[0].tolist()
        merge = self.qwen.visual.spatial_merge_size
        xy = grid_xy(thw[1] // merge, thw[2] // merge, rgb, size).reshape(-1, 2)
        return torch.cat((merged[0], contextual), dim=-1).to(rgb.device), xy

    def forward(self, image: torch.Tensor) -> dict:
        if image.ndim == 4 and len(image) == 1:
            image = image[0]
        if image.ndim != 3 or image.shape[0] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError("Expected an RGB image [3, H, W] with min side >= 32")
        h, w = size = (int(image.shape[1]), int(image.shape[2]))
        padded_rgb = F.pad((image[None] - self.mean) / self.std, (0, -w % 32, 0, -h % 32))
        padded = (int(padded_rgb.shape[2]), int(padded_rgb.shape[3]))

        features = self.visual(padded_rgb)
        vis = self.fpn(features, padded_rgb, disable_detail_s2=self.config.disable_detail_s2)
        p1 = vis["pyramid"][0]
        detail_s2 = vis["detail_s2"]

        axis = self.axis(p1, detail_s2, image, padded)
        with torch.autocast(image.device.type, enabled=False):
            plot = self.plot(features[2].float(), size, image.float())

        legend = self.legend_head(p1, size, padded)
        sem_tokens, sem_xy = self._extract_semantic_tokens(image, features, size)
        parent = self.prototype_decoder(sem_tokens, sem_xy, legend["tokens"], legend["centers_xy"], size)

        img6 = _image_bg_contrast(image) if (self.config.scatter_patch_appear or self.legend_matcher is not None) else None

        # Bottom-up full-image primitive heads (single pass, no 24-slot duplication).
        bars = self.bar_head(p1, detail_s2, axis["spine_xy"], size, padded)
        scatters = self.scatter_head(detail_s2, size, padded, img6=img6)
        curves = self.curve_head(p1, detail_s2, parent["prototypes"], size, padded)

        present = parent["existence"].sigmoid()
        types = parent["type_logits"].softmax(-1)
        prior = (present[:, None] * types).clamp_min(1e-4).log()
        detach_xy = not self.config.disable_sg_infonce
        bars["membership_logits"], bar_emb = self.matcher["bar"](
            bars["appearance"], bars["centers_xy"], parent["prototypes"], prior[:, KINDS.index("bar")], size,
            return_embed=True, detach_xy=detach_xy,
        )
        bars["match_embed"] = None if self.config.disable_sg_infonce else bar_emb
        scatters["membership_logits"], scat_emb = self.matcher["scatter"](
            scatters["appearance"], scatters["centers_xy"], parent["prototypes"], prior[:, KINDS.index("scatter")], size,
            return_embed=True, detach_xy=detach_xy,
        )
        scatters["match_embed"] = None if self.config.disable_sg_infonce else scat_emb
        if self.legend_matcher is not None:
            active_prior = present.clamp_min(1e-4).log()
            legend["prototype_logits"], legend["match_embed"] = self.legend_matcher(
                legend["boxes_xyxy"],
                legend["tokens"],
                parent["prototypes"],
                active_prior,
                detail_s2,
                img6,
                size,
                padded,
            )

        return {
            "architecture": self.config.architecture,
            "size": size,
            "parent": parent,
            "legend": legend,
            "axis": axis,
            "plot": plot,
            "bars": bars,
            "scatters": scatters,
            "curves": curves,
        }
