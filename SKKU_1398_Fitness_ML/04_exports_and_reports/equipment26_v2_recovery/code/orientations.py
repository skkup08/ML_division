"""Return YOLO predictions in the unrotated input coordinates before class-wise NMS."""

import torch


def original_coordinates(raw, turns, height, width):
    if not turns:
        return raw
    x, y, w, h = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    if turns == 1:
        xywh = (width - y, x, h, w)
    elif turns == 2:
        xywh = (width - x, height - y, w, h)
    elif turns == 3:
        xywh = (y, height - x, h, w)
    else:
        raise ValueError("Expected 0 to 3 counterclockwise quarter turns")
    return torch.cat((torch.stack(xywh, dim=1), raw[:, 4:]), dim=1)


def four_views(forward, image, first=None):
    results = []
    for turns in range(4):
        pred = (
            first
            if turns == 0 and first is not None
            else forward(torch.rot90(image, turns, (-2, -1)).contiguous())
        )
        raw = pred[0] if isinstance(pred, (tuple, list)) else pred
        results.append(original_coordinates(raw, turns, *image.shape[-2:]))
    return torch.cat(results, dim=2)


def consensus_views(forward, image, first=None):
    """Average aligned class scores and confidence-weighted box coordinates at each detector grid cell."""
    batch, _, height, width = image.shape
    score_sum = box_sum = weight_sum = None
    for turn, prior in enumerate((0.4, 0.2, 0.2, 0.2)):
        pred = (
            first
            if turn == 0 and first is not None
            else forward(torch.rot90(image, turn, (-2, -1)).contiguous())
        )
        raw = pred[0] if isinstance(pred, (tuple, list)) else pred
        coords = original_coordinates(raw, turn, height, width)
        parts = []
        start = 0
        for stride in (8, 16, 32):
            h, w = height // stride, width // stride
            if turn % 2:
                h, w = w, h
            grid = coords[:, :, start : start + h * w].reshape(batch, -1, h, w)
            parts.append(torch.rot90(grid, -turn, (-2, -1)).flatten(2))
            start += h * w
        assert start == raw.shape[-1]
        aligned = torch.cat(parts, dim=2)
        scores = aligned[:, 4:] * prior
        weight = scores.amax(dim=1, keepdim=True)
        boxes = aligned[:, :4] * weight
        if score_sum is None:
            score_sum, box_sum, weight_sum = scores, boxes, weight
        else:
            score_sum, box_sum, weight_sum = (
                score_sum + scores,
                box_sum + boxes,
                weight_sum + weight,
            )
    return torch.cat((box_sum / weight_sum.clamp_min(1e-9), score_sum), dim=1)
