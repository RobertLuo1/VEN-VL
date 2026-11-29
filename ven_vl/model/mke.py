"""Multi-Aspect Knowledge Ensemble (MKE)."""

import math

import torch
from torch.nn import functional as F

from ..image_processing import IMAGE_TOKEN_INDEX, get_anyres_image_grid_shape
from .token_merging import cross_tome, self_tome


def unpad(feature, original_size):
    """Undo the centered padding applied to an AnyRes grid."""
    width, height = original_size
    grid_h, grid_w = feature.shape[1:]
    if width / height > grid_w / grid_h:
        pad = (grid_h - int(height * (grid_w / width))) // 2
        return feature[:, pad : grid_h - pad, :]
    pad = (grid_w - int(width * (grid_h / height))) // 2
    return feature[:, :, pad : grid_w - pad]


def ensemble(model, clip_pixels, radio_pixels, image_size):
    """Project, unpad and merge the two encoders' visual grids."""
    clip, radio = model.vision_tower(clip_pixels, radio_pixels)
    clip, radio = model.mm_projector(clip, radio)
    newline = model.image_newline
    base, tiles = clip[:1].flatten(0, 1), clip[1:]
    if tiles.shape[0]:
        grid_w, grid_h = get_anyres_image_grid_shape(
            image_size, model.config.image_grid_pinpoints, 336
        )
        side = math.isqrt(base.shape[0])
        grid = tiles.reshape(grid_h, grid_w, side, side, -1)
        grid = grid.permute(4, 0, 2, 1, 3).contiguous().flatten(1, 2).flatten(2, 3)
        grid = unpad(grid, image_size)
        _, height, width = grid.shape
        scale = math.sqrt(height * width / (9 * side**2))
        if scale > 1.1:
            grid = F.interpolate(
                grid[None], size=(int(height // scale), int(width // scale)), mode="bilinear"
            )[0]
        row_ends = newline[:, None, None].expand(-1, grid.shape[1], 1)
        clip = torch.cat([base, torch.cat([grid, row_ends], dim=-1).flatten(1).T])
    else:
        clip = torch.cat([base, newline[None]])

    radio = radio[0]
    side = math.isqrt(radio.shape[0])
    radio_grid = radio.reshape(side, side, -1)
    row_ends = newline[None, None, :].expand(side, 1, -1)
    radio = torch.cat([radio_grid, row_ends], dim=1).flatten(0, 1)
    radio = self_tome(radio[None], newline, [0.2, 0.2, 0.1])
    clip, radio = cross_tome(clip[None], radio, newline, 0.4)
    return torch.cat([clip[0], newline[None], radio[0]])


def insert_visual_embeddings(model, input_ids, visual):
    """Insert the images in placeholder order and mark their visual tokens."""
    visual = (visual,) if isinstance(visual, torch.Tensor) else visual
    positions = torch.where(input_ids == IMAGE_TOKEN_INDEX)[0].tolist()
    if len(positions) != len(visual):
        raise ValueError(f"Found {len(positions)} image placeholders for {len(visual)} images.")

    text = model.embed_tokens(input_ids[input_ids != IMAGE_TOKEN_INDEX])
    parts, masks = [], []
    start = 0
    for index, (position, image) in enumerate(zip(positions, visual)):
        stop = position - index
        parts.extend((text[start:stop], image))
        masks.extend((
            torch.zeros(stop - start, device=text.device, dtype=torch.bool),
            torch.ones(image.shape[0], device=text.device, dtype=torch.bool),
        ))
        start = stop
    parts.append(text[start:])
    masks.append(torch.zeros(text.shape[0] - start, device=text.device, dtype=torch.bool))
    limit = model.config.tokenizer_model_max_length
    return torch.cat(parts)[None, :limit], torch.cat(masks)[None, :limit]
