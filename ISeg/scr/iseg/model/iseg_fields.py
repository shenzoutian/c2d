"""Plot-area localization and subpixel coordinate-axis enclosure for ISeg Route-C."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss


def grid_xy(height, width, like, size):
    y = ((torch.arange(height, device=like.device, dtype=like.dtype) + 0.5) * size[0] / height)
    x = ((torch.arange(width, device=like.device, dtype=like.dtype) + 0.5) * size[1] / width)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), -1)


class PlotEdges(nn.Module):
    """Estimate opposite native edges using the extent of aligned chart marks."""

    def __init__(self, channels):
        super().__init__()
        self.context = nn.Conv2d(channels, 8, 1)
        self.readers = nn.ModuleList([
            nn.Sequential(nn.Conv1d(14, 32, 5, padding=2), nn.SiLU(),
                          nn.Conv1d(32, 2, 5, padding=2))
            for _ in range(2)
        ])
        for read in self.readers:
            nn.init.zeros_(read[-1].weight)
            nn.init.zeros_(read[-1].bias)

    def forward(self, c3, image, coarse):
        h, w = image.shape[-2:]
        context = self.context(c3[:, :, : math.ceil(h / 16), : math.ceil(w / 16)])
        frame = torch.cat((image[:, 0], image[:, -1], image[:, :, 0], image[:, :, -1]), dim=-1)
        paper = frame.median(-1).values[:, None, None]
        ink = (image - paper).abs().amax(0)
        scores, edges = [], []
        for axis, reader in enumerate(self.readers):
            along = ink if axis == 0 else ink.T
            orth_start, orth_end = coarse[(1 - axis)::2]
            across = torch.arange(along.shape[0], device=along.device, dtype=along.dtype) + .5
            band = ((across - orth_start) / 4).sigmoid() * ((orth_end - across) / 4).sigmoid()
            band = band / band.sum().clamp_min(1e-6)
            delta = F.pad(along[:, 1:] - along[:, :-1], (1, 0))
            line = (along * band[:, None]).sum(0)
            front = (delta.clamp_min(0) * band[:, None]).sum(0)
            back = ((-delta).clamp_min(0) * band[:, None]).sum(0)
            side = coarse[axis::2]
            width = along.shape[1]
            coordinate = torch.arange(width, device=along.device, dtype=along.dtype) + .5
            relative = (coordinate[None] - side[:, None]) / max(width, 1)
            line_context = context.mean(2 if axis == 0 else 3)
            native = F.interpolate(line_context, size=width, mode='linear', align_corners=False)
            profiles = torch.stack((line, front, back, across.new_ones(width) * (side[1]-side[0]) / width,
                                    relative[0], relative[1]), 0)[None]
            score = reader(torch.cat((native, profiles), dim=1))[0]
            score = score + 10 * line[None] - .5 * (relative / .035).square()
            probability = score.softmax(-1)
            edge = (probability * coordinate).sum(-1)
            scores.append(score)
            edges.append(edge)
        corners = torch.stack((edges[0], edges[1]), dim=-1)
        scale = coarse.new_tensor([w, h])
        low = torch.minimum(corners[0], scale - 1).clamp_min(0)
        high = torch.maximum(torch.minimum(corners[1], scale), low + 1)
        return torch.cat((low, high)), scores


class PlotLocator(nn.Module):
    """Locate the plot and align supported edges to native coordinate-axis centerlines."""

    def __init__(self, channels):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(channels, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 9, 1),
        )
        with torch.no_grad():
            self.head[-1].bias[3:5].fill_(1.3)
            self.head[-1].bias[5:].fill_(-1.5)
        with torch.random.fork_rng(devices=[]):
            self.edges = PlotEdges(channels)

    @staticmethod
    @torch.no_grad()
    def axis_enclosure(box, spine_logits):
        """Read thin sustained spines near each learned side in original pixel coordinates."""
        spine = (spine_logits >= 0).float()
        edges, accepted = [], []
        for axis in (0, 1):
            along = spine if axis == 0 else spine.T
            across = torch.arange(along.shape[0], device=box.device) + .5
            ortho = box[1-axis::2]
            fraction = (across - ortho[0]) / (ortho[1]-ortho[0]).clamp_min(1)
            starts = box.new_tensor([.06, .28, .50, .72])
            bands = ((fraction[None] >= starts[:, None]) &
                     (fraction[None] < starts[:, None] + .22)).float()
            coverage = (bands @ along) / bands.sum(-1, keepdim=True).clamp_min(1)
            profile = coverage.mean(0)
            strong = ((coverage >= .38).sum(0) >= 3) & (profile >= .55)
            fragmented = ((coverage >= .12).sum(0) >= 3) & (profile >= .20)
            coord = torch.arange(along.shape[1], device=box.device, dtype=box.dtype)
            end_offset = box.new_tensor([0., 1.])
            predicted = box[axis::2] - end_offset
            radius = min(12., max(4., along.shape[1] * .025))
            distance = (coord[None] - predicted[:, None]).abs()
            candidates = (strong & (distance <= radius)) | (fragmented & (distance <= 3))
            peak = profile.masked_fill(~candidates, -1).amax(-1)
            line = candidates & (profile >= .72 * peak[:, None])
            first = coord.masked_fill(~line, along.shape[1]).amin(-1)
            last = coord.masked_fill(~line, -1).amax(-1)
            resolved = (peak >= .20) & (last-first+1 <= 5) & ((last-first+1) == line.sum(-1))
            edges.append(torch.where(resolved, (first+last)*.5 + end_offset, box[axis::2]))
            accepted.append(resolved)
        corrected = torch.stack(edges, -1).flatten()
        accepted = torch.stack(accepted, -1).flatten()
        valid = (corrected[2:] > corrected[:2]).repeat(2)
        return torch.where(valid, corrected, box), accepted & valid

    def forward(self, feature, size, image, spine_logits=None):
        h, w = size
        raw = self.head(feature)[0, :, : math.ceil(h / 16), : math.ceil(w / 16)]
        score = raw[0]
        cells = grid_xy(*score.shape, raw, (16 * score.shape[0], 16 * score.shape[1])) - 8
        scale = raw.new_tensor([w, h])
        center = cells + raw[1:3].permute(1, 2, 0).sigmoid() * 16
        span = 1 + raw[3:5].permute(1, 2, 0).sigmoid() * (scale - 1)
        weight = score.flatten().softmax(0).reshape_as(score)
        xy = (center * weight[..., None]).sum((0, 1))
        wh = (span * weight[..., None]).sum((0, 1))
        low = torch.minimum((xy - wh / 2).clamp_min(0), scale - 1)
        high = torch.maximum(torch.minimum(xy + wh / 2, scale), low + 1)
        coarse = torch.cat((low, high))
        learned_box, side_logits = self.edges(feature, image, coarse)
        box = learned_box
        if spine_logits is not None:
            supported_box, accepted = self.axis_enclosure(learned_box.detach(), spine_logits.detach())
            box = torch.where(accepted, supported_box, learned_box)
        margin = (raw[5:].sigmoid() * weight[None]).sum((1, 2)) * scale.repeat(2) * .15
        coordinate = torch.cat(((box[:2] - margin[:2]).clamp_min(0),
                                torch.minimum(box[2:] + margin[2:], scale)))
        prediction = dict(logits=score, coarse_box=coarse, box=box, edge_x=side_logits[0], edge_y=side_logits[1],
                          confidence=weight.max(), coordinate_box=coordinate)
        if spine_logits is not None:
            prediction.update(unanchored_box=learned_box, axis_enclosed_sides=accepted)
        return prediction


def plot_loss(pred, target_box, size):
    z = pred['logits']
    t = torch.as_tensor(target_box, device=z.device, dtype=z.dtype)
    h, w = z.shape
    scale = z.new_tensor([size[1], size[0]]).repeat(2)
    cell = grid_xy(h, w, z, (16*h, 16*w))
    center = .5 * (t[:2]+t[2:])
    target = (-.5 * ((cell - center) / 12).square().sum(-1)).flatten().softmax(0)
    center_loss = F.kl_div(z.flatten().log_softmax(0), target, reduction='sum')
    edge_losses = []
    for axis, key in enumerate(('edge_x', 'edge_y')):
        scores = pred[key]
        coords = torch.arange(scores.shape[-1], device=z.device, dtype=z.dtype) + .5
        truth = (-.5 * ((coords[None] - t[axis::2, None]) / 2).square()).softmax(-1)
        edge_losses.append(F.kl_div(scores.log_softmax(-1), truth, reduction='batchmean'))
    def regression(box):
        return generalized_box_iou_loss(box[None], t[None]).mean() + ((box-t)/scale).abs().sum()
    return (.25 * center_loss + .25 * torch.stack(edge_losses).mean()
            + .5 * regression(pred['coarse_box']) + regression(pred.get('unanchored_box', pred['box'])))
