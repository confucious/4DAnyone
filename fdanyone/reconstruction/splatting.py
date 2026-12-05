"""Differentiable 2D Gaussian splatting for devices without gsplat kernels.

The CUDA extension in ``gsplat`` has no Metal implementation, so Apple Silicon
needs an equivalent rasterizer written with plain PyTorch ops. This module
reproduces the reference pipeline (project, build 2D conics, bucket by 16x16
tile, front-to-back alpha compositing) and stays differentiable, so the
training loop keeps the same loss graph it uses on CUDA.

The output matches the CUDA backend numerically up to float ordering. The
differences are performance-only:

* Gaussians are composited per tile in depth order with an exclusive
  cumulative product instead of the fused tile kernel.
* Ordering is one stable sort by tile over an already depth-sorted layout,
  which preserves depth order inside every tile.
* Work is issued in a Python loop over tiles, so a render is roughly one to
  two orders of magnitude slower than the CUDA kernel at equal resolution.
"""

from __future__ import annotations

import math

import torch

TILE_SIZE = 16
# Upper bound on the Gaussians composited against one tile in one shot; a tile
# with more contributions is processed in several transmittance-carrying blocks.
SPLAT_BLOCK = 4096
# The reference conic adds a small diagonal term that keeps thin Gaussians
# visible and the covariance inverse well conditioned.
CONIC_PADDING = 0.3
MAX_ALPHA = 0.999


def _project(means3d, covariances, view, intrinsics, width, height, near, far):
    """Project world-space Gaussians to pixel means, conics, depths and radii."""

    rotation, translation = view[:3, :3], view[:3, 3]
    camera_means = means3d @ rotation.transpose(0, 1) + translation
    depth = camera_means[:, 2]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    safe_depth = torch.where(depth.abs() < 1e-8, torch.full_like(depth, 1e-8), depth)
    pixels = torch.stack(
        (
            fx * camera_means[:, 0] / safe_depth + cx,
            fy * camera_means[:, 1] / safe_depth + cy,
        ),
        dim=-1,
    )

    # J @ Sigma @ J^T with the perspective Jacobian of the pinhole projection.
    x, y = camera_means[:, 0], camera_means[:, 1]
    jacobian = torch.zeros((len(means3d), 2, 3), device=means3d.device, dtype=means3d.dtype)
    jacobian[:, 0, 0] = fx / safe_depth
    jacobian[:, 0, 2] = -fx * x / safe_depth.square()
    jacobian[:, 1, 1] = fy / safe_depth
    jacobian[:, 1, 2] = -fy * y / safe_depth.square()
    covariance2d = jacobian @ covariances @ jacobian.transpose(1, 2)

    a, b = covariance2d[:, 0, 0], covariance2d[:, 0, 1]
    c = covariance2d[:, 1, 1]
    determinant = a * c - b.square() + CONIC_PADDING
    conics = torch.stack((c / determinant, -b / determinant, a / determinant), dim=-1)

    largest = 0.5 * (a + c + torch.sqrt((a - c).square() + 4 * b.square()))
    radii = torch.ceil(3.0 * largest.clamp_min(0).sqrt())

    inside = (
        (depth > near)
        & (depth < far)
        & (pixels[:, 0] + radii > 0)
        & (pixels[:, 0] - radii < width)
        & (pixels[:, 1] + radii > 0)
        & (pixels[:, 1] - radii < height)
        & torch.isfinite(determinant)
        & (radii > 0)
    )
    return pixels, conics, depth, radii, inside


def _tile_pairs(pixels, radii, tile_width, tile_height):
    """Enumerate every (tile, Gaussian) pair inside a Gaussian's tile bbox."""

    device = pixels.device
    left = torch.clamp(((pixels[:, 0] - radii) / TILE_SIZE).floor().long(), 0, tile_width - 1)
    right = torch.clamp(((pixels[:, 0] + radii) / TILE_SIZE).floor().long(), 0, tile_width - 1)
    top = torch.clamp(((pixels[:, 1] - radii) / TILE_SIZE).floor().long(), 0, tile_height - 1)
    bottom = torch.clamp(((pixels[:, 1] + radii) / TILE_SIZE).floor().long(), 0, tile_height - 1)
    columns = right - left + 1
    counts = columns * (bottom - top + 1)
    total = int(counts.sum())
    if total == 0:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)
    splat_ids = torch.repeat_interleave(torch.arange(len(pixels), device=device), counts)
    offsets = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    local = torch.arange(total, device=device) - offsets
    tile_columns = columns[splat_ids]
    tiles = (top[splat_ids] + local // tile_columns) * tile_width + (left[splat_ids] + local % tile_columns)
    return tiles, splat_ids


def _group_by_tile(tiles, num_tiles):
    """Order pair indices tile-major while keeping each tile depth-ordered."""

    order = torch.argsort(tiles, stable=True)
    counts = torch.bincount(tiles, minlength=num_tiles)
    starts = torch.cumsum(counts, 0) - counts
    return order, starts, counts


def _composite(pixels, conics, colors, opacities, indices, xs, ys):
    """Front-to-back composite one tile and return its color and coverage."""

    dtype = pixels.dtype
    transmittance = torch.ones(xs.numel(), device=pixels.device, dtype=dtype)
    color = torch.zeros(xs.numel(), 3, device=pixels.device, dtype=dtype)
    for begin in range(0, len(indices), SPLAT_BLOCK):
        block = indices[begin : begin + SPLAT_BLOCK]
        dx = xs[:, None].to(dtype) - pixels[block, 0][None, :]
        dy = ys[:, None].to(dtype) - pixels[block, 1][None, :]
        conic = conics[block]
        power = -0.5 * (
            conic[:, 0][None, :] * dx.square() + 2 * conic[:, 1][None, :] * dx * dy + conic[:, 2][None, :] * dy.square()
        )
        weight = (opacities[block][None, :] * torch.exp(power)).clamp(0.0, MAX_ALPHA)
        remainder = 1 - weight
        prefix = torch.cumprod(remainder, dim=1)
        # Exclusive prefix product: the transmittance in front of each Gaussian.
        exclusive = torch.cat((torch.ones_like(prefix[:, :1]), prefix[:, :-1]), dim=1)
        # A block continues the tile's transmittance, so the carried value scales
        # its contribution before the block's own prefix product applies.
        color = color + transmittance[:, None] * ((exclusive * weight) @ colors[block])
        transmittance = transmittance * prefix[:, -1]
    return color, 1 - transmittance


def rasterize(means3d, covariances, colors, opacities, view, intrinsics, width, height, near, far):
    """Render one view of packed Gaussians.

    Args:
        means3d: ``[N, 3]`` world-space centers, differentiable.
        covariances: ``[N, 3, 3]`` world-space covariances, differentiable.
        colors: ``[N, 3]`` opacity-independent colors in ``[0, 1]``.
        opacities: ``[N]`` opacities in ``[0, 1]``.
        view: ``[4, 4]`` world-to-camera transform.
        intrinsics: ``[3, 3]`` pinhole intrinsics in pixels.
        width, height: raster size.
        near, far: camera-space depth clipping planes.

    Returns:
        ``(image [3, H, W], alpha [1, H, W], pixels [N, 2], radii [N])``.
        ``pixels`` and ``radii`` cover every input Gaussian so the caller can
        accumulate screen-space statistics against the same index space.
    """

    device, dtype = means3d.device, means3d.dtype
    pixels, conics, depth, radii, inside = _project(
        means3d, covariances, view, intrinsics, width, height, near, far
    )
    image = torch.zeros((3, height * width), device=device, dtype=dtype)
    alpha = torch.zeros((1, height * width), device=device, dtype=dtype)
    # Culled Gaussians contribute nothing, including to the screen-space
    # gradient statistics, so their pixel positions are masked to zero.
    keep = inside.unsqueeze(-1).to(dtype)
    visible_pixels = pixels * keep
    visible_radii = radii * keep.squeeze(-1)
    if pixels.numel() == 0 or not bool(inside.any()):
        return image.reshape(3, height, width), alpha.reshape(1, height, width), visible_pixels, visible_radii

    selection = torch.nonzero(inside, as_tuple=False).squeeze(1)
    # Assign every contribution its depth rank first. The stable per-tile sort
    # below then reproduces the front-to-back traversal of the fused CUDA tile
    # kernel, because pair generation already follows depth order.
    depth_order = torch.argsort(depth[selection])
    # Composite the masked centres so the returned ``pixels`` tensor is the one
    # that carries the screen-space gradient, exactly like the CUDA backend.
    selected_pixels = visible_pixels[selection][depth_order]
    selected_conics = conics[selection][depth_order]
    selected_radii = radii[selection][depth_order]
    selected_colors = colors[selection][depth_order]
    selected_opacities = opacities[selection][depth_order]

    tile_width, tile_height = math.ceil(width / TILE_SIZE), math.ceil(height / TILE_SIZE)
    tiles, splat_ids = _tile_pairs(selected_pixels, selected_radii, tile_width, tile_height)
    if tiles.numel() == 0:
        return image.reshape(3, height, width), alpha.reshape(1, height, width), visible_pixels, visible_radii
    order, starts, counts = _group_by_tile(tiles, tile_width * tile_height)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(TILE_SIZE, device=device),
        torch.arange(TILE_SIZE, device=device),
        indexing="ij",
    )
    pixel_index, rendered, coverage = [], [], []
    for tile_index in torch.nonzero(counts, as_tuple=False).squeeze(1).tolist():
        start, count = int(starts[tile_index]), int(counts[tile_index])
        tile_y, tile_x = divmod(tile_index, tile_width)
        ys = torch.clamp(tile_y * TILE_SIZE + grid_y, 0, height - 1).reshape(-1)
        xs = torch.clamp(tile_x * TILE_SIZE + grid_x, 0, width - 1).reshape(-1)
        color, tile_alpha = _composite(
            selected_pixels,
            selected_conics,
            selected_colors,
            selected_opacities,
            splat_ids[order[start : start + count]],
            xs,
            ys,
        )
        pixel_index.append(ys * width + xs)
        rendered.append(color)
        coverage.append(tile_alpha)

    index = torch.cat(pixel_index)
    channels = torch.arange(3, device=device).unsqueeze(1).expand(3, index.numel())
    image = image.index_put(
        (channels, index.unsqueeze(0).expand(3, -1)),
        torch.cat(rendered).transpose(0, 1),
    )
    alpha = alpha.index_put((torch.zeros_like(index).unsqueeze(0), index.unsqueeze(0)), torch.cat(coverage).unsqueeze(0))
    return image.reshape(3, height, width), alpha.reshape(1, height, width), visible_pixels, visible_radii
