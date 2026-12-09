# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Joint scene-latent stitching adapted from the CVPR demo.

Inputs are already posed RGB images and depth maps in one world coordinate
system. Each chunk uses its own mean-camera frame and pointmap scale. Frozen
TokenGS weights decode jointly optimized scene latents and per-token opacity
multipliers; Gaussian sets are transformed into chunk zero's frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from tokengs.models.input_types import ModelInputDecoder, ModelInputEncoder, ModelSupervision
from tokengs.utils.data import ImageTransform, ray_condition
from tokengs.utils.training import freeze_model_parameters


@dataclass
class StitchingScene:
    chunks: list[ModelInputEncoder]
    rotations: torch.Tensor
    translations: torch.Tensor
    scales: torch.Tensor
    decoder: ModelInputDecoder
    supervision: ModelSupervision
    chunk_indices: torch.Tensor
    anchor_to_world: torch.Tensor
    anchor_scale: float


@dataclass
class StitchingResult:
    gaussians: torch.Tensor
    scene_latents: torch.Tensor
    token_opacity: torch.Tensor
    losses: list[float]


def chunk_frame_indices(num_views: int, chunk_size: int, overlap: int = 1) -> torch.Tensor:
    """Contiguous windows; shift the final window left to cover every frame.

When the sequence length fits the demo's exact sliding-window formula, this
is identical to that partition. A shorter final remainder increases only the
last overlap; it never pads by repeating frames within a chunk.
"""
    if chunk_size < 1 or num_views < chunk_size:
        raise ValueError("num_views must be >= chunk_size > 0")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    starts = list(range(0, num_views - chunk_size + 1, chunk_size - overlap))
    if starts[-1] != num_views - chunk_size:
        starts.append(num_views - chunk_size)
    return torch.tensor([list(range(s, s + chunk_size)) for s in starts], dtype=torch.long)


def mean_camera_transform(c2ws: torch.Tensor) -> torch.Tensor:
    """Return the demo's mean-camera-to-world SE(3) transform."""
    forward = c2ws[:, :3, 2].mean(0)
    down = c2ws[:, :3, 1].mean(0)
    if forward.norm() < 1e-6:
        raise ValueError("Chunk cameras have an undefined mean forward direction")
    forward = F.normalize(forward, dim=0)
    down = down - down.dot(forward) * forward
    if down.norm() < 1e-6:
        raise ValueError("Chunk cameras have an undefined mean down direction")
    down = F.normalize(down, dim=0)
    transform = torch.eye(4, device=c2ws.device, dtype=c2ws.dtype)
    transform[:3, :3] = torch.stack((torch.cross(down, forward, dim=0), down, forward), dim=1)
    transform[:3, 3] = c2ws[:, :3, 3].mean(0)
    return transform


def pointmap_mean_distance(depths: torch.Tensor, c2ws: torch.Tensor,
                           intrinsics: torch.Tensor, trim_lo: float = 0.0,
                           trim_hi: float = 1.0) -> torch.Tensor:
    """Mean distance of valid unprojected depth pixels in the local frame.

Matches the demo's integer-pixel unprojection and default untrimmed mean.
Zero depth is invalid. A chunk without valid depth is rejected explicitly.
"""
    if not 0 <= trim_lo < trim_hi <= 1:
        raise ValueError("Expected 0 <= trim_lo < trim_hi <= 1")
    distances = []
    for depth, camera, intrinsic in zip(depths[:, 0], c2ws, intrinsics):
        valid = torch.isfinite(depth) & (depth > 1e-8)
        if not valid.any():
            continue
        h, w = depth.shape
        v, u = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                              torch.arange(w, device=depth.device, dtype=depth.dtype), indexing="ij")
        fx, fy, cx, cy = intrinsic
        points = torch.stack(((u - cx) / fx * depth, (v - cy) / fy * depth, depth), dim=-1)
        points = points[valid] @ camera[:3, :3].T + camera[:3, 3]
        distances.append(points.norm(dim=-1))
    if not distances:
        raise ValueError("Each chunk needs at least one valid positive depth pixel")
    distances = torch.cat(distances)
    if trim_lo > 0 or trim_hi < 1:
        bounds = torch.quantile(distances, distances.new_tensor([trim_lo, trim_hi]))
        trimmed = distances[(distances >= bounds[0]) & (distances <= bounds[1])]
        if trimmed.numel():
            distances = trimmed
    return distances.mean().clamp_min(1e-6)


def _rotation_quaternion(rotation: torch.Tensor) -> torch.Tensor:
    """wxyz quaternion, selecting the largest component for stable half turns."""
    a, b, c = rotation[..., 0, 0], rotation[..., 1, 1], rotation[..., 2, 2]
    squared = torch.stack((1 + a + b + c, 1 + a - b - c,
                           1 - a + b - c, 1 - a - b + c), dim=-1).clamp_min(0)
    w_x = rotation[..., 2, 1] - rotation[..., 1, 2]
    w_y = rotation[..., 0, 2] - rotation[..., 2, 0]
    w_z = rotation[..., 1, 0] - rotation[..., 0, 1]
    xy = rotation[..., 0, 1] + rotation[..., 1, 0]
    xz = rotation[..., 0, 2] + rotation[..., 2, 0]
    yz = rotation[..., 1, 2] + rotation[..., 2, 1]
    candidates = torch.stack((torch.stack((squared[..., 0], w_x, w_y, w_z), -1),
                              torch.stack((w_x, squared[..., 1], xy, xz), -1),
                              torch.stack((w_y, xy, squared[..., 2], yz), -1),
                              torch.stack((w_z, xz, yz, squared[..., 3]), -1)), -2)
    candidates = candidates / (2 * squared.clamp_min(1e-12).sqrt()).unsqueeze(-1)
    index = squared.argmax(-1)[..., None, None].expand(*squared.shape[:-1], 1, 4)
    return F.normalize(candidates.gather(-2, index).squeeze(-2), dim=-1)


def transform_gaussians(gaussians: torch.Tensor, rotations: torch.Tensor,
                        translations: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Transform [B,N,14] Gaussians by x' = s R x + t; preserve RGB/opacity."""
    if gaussians.ndim != 3 or gaussians.shape[-1] != 14:
        raise ValueError("Expected gaussians with shape [B,N,14]")
    b = gaussians.shape[0]
    if rotations.shape != (b, 3, 3) or translations.shape != (b, 3) or scales.shape != (b,):
        raise ValueError("Expected per-chunk rotations [B,3,3], translations [B,3], scales [B]")
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Similarity scales must be finite and positive")
    xyz = scales[:, None, None] * (gaussians[..., :3] @ rotations.transpose(-1, -2))
    xyz = xyz + translations[:, None]
    widths = scales[:, None, None] * gaussians[..., 4:7]
    q = _rotation_quaternion(rotations)[:, None]
    p = gaussians[..., 7:11]
    w = q[..., :1] * p[..., :1] - (q[..., 1:] * p[..., 1:]).sum(-1, keepdim=True)
    v = q[..., :1] * p[..., 1:] + p[..., :1] * q[..., 1:]
    v = v + torch.cross(q[..., 1:].expand_as(p[..., 1:]), p[..., 1:], dim=-1)
    orientation = F.normalize(torch.cat((w, v), -1), dim=-1)
    return torch.cat((xyz, gaussians[..., 3:4], widths, orientation, gaussians[..., 11:]), -1)


def apply_token_opacity(gaussians: torch.Tensor, opacity: torch.Tensor) -> torch.Tensor:
    """Multiply every token's contiguous P^2 Gaussians by one shared scalar."""
    if opacity.ndim != 2 or opacity.shape[0] != gaussians.shape[0] or opacity.shape[1] == 0:
        raise ValueError("Expected token opacity [num_chunks,num_tokens]")
    if gaussians.shape[1] % opacity.shape[1]:
        raise ValueError("Gaussian count must be divisible by token count")
    per_token = gaussians.shape[1] // opacity.shape[1]
    multiplier = opacity.repeat_interleave(per_token, dim=1).unsqueeze(-1)
    return torch.cat((gaussians[..., :3], gaussians[..., 3:4] * multiplier, gaussians[..., 4:]), -1)


@torch.no_grad()
def prepare_stitching_scene(images_rgb: torch.Tensor, c2ws: torch.Tensor,
                            intrinsics: torch.Tensor, depths: torch.Tensor, opt,
                            chunk_size: int = 16, overlap: int = 1,
                            scene_scale: float = 1.0) -> StitchingScene:
    """Build local encoder inputs and unique-frame supervision in anchor coordinates.

RGB is float [V,3,H,W] in [0,1]. Depth is [V,1,H,W] axial z-depth,
with zero denoting invalid pixels. Intrinsics are [V,4] (fx,fy,cx,cy) at
the raw RGB/depth resolution. Poses are OpenCV camera-to-world [V,4,4].
All tensors must share device and float32 dtype. Poses/depth share units.
"""
    if images_rgb.ndim != 4 or images_rgb.shape[1] != 3:
        raise ValueError("images_rgb must have shape [V,3,H,W]")
    v, _, h, w = images_rgb.shape
    if c2ws.shape != (v, 4, 4) or intrinsics.shape != (v, 4) or depths.shape != (v, 1, h, w):
        raise ValueError("Expected c2ws [V,4,4], intrinsics [V,4], depths [V,1,H,W]")
    for name, tensor in (("images_rgb", images_rgb), ("c2ws", c2ws), ("intrinsics", intrinsics), ("depths", depths)):
        if tensor.dtype != torch.float32 or tensor.device != images_rgb.device:
            raise ValueError(f"{name} must share the images' device and float32 dtype")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains nonfinite values")
    if images_rgb.min() < 0 or images_rgb.max() > 1 or (depths < 0).any():
        raise ValueError("RGB must be in [0,1] and depths must be nonnegative")
    if (intrinsics[:, :2] <= 0).any() or not 0 < scene_scale < float("inf"):
        raise ValueError("Focal lengths and scene_scale must be positive and finite")
    expected_bottom = c2ws.new_tensor([0, 0, 0, 1]).expand(v, -1)
    rotation = c2ws[:, :3, :3]
    identity = torch.eye(3, device=c2ws.device).expand(v, -1, -1)
    if not torch.allclose(c2ws[:, 3], expected_bottom, atol=1e-4):
        raise ValueError("c2ws must be homogeneous camera-to-world matrices")
    if not torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1e-3) or (torch.linalg.det(rotation) < 0).any():
        raise ValueError("Camera rotations must be proper orthonormal matrices")
    indices = chunk_frame_indices(v, chunk_size, overlap).to(images_rgb.device)
    height, width = opt.img_size
    images, shift, scale, flip = ImageTransform(opt.img_size, opt.img_size, True).preprocess_images(images_rgb)
    intr = intrinsics.clone()
    intr[:, 0] *= scale[0]
    intr[:, 1] *= scale[1]
    intr[:, 2] = (intr[:, 2] + shift[0]) * scale[0]
    intr[:, 3] = (intr[:, 3] + shift[1]) * scale[1]
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    normalized = (images - mean) / std
    chunks, transforms, local_scales = [], [], []
    for idx in indices:
        transform = mean_camera_transform(c2ws[idx])
        local_cameras = torch.linalg.inv(transform)[None] @ c2ws[idx]
        local_scale = scene_scale / pointmap_mean_distance(
            depths[idx], local_cameras, intrinsics[idx], opt.pointmap_trim_lo, opt.pointmap_trim_hi)
        local_cameras[:, :3, 3] *= local_scale
        plucker, rays_o, rays_d = ray_condition(intr[idx][None], local_cameras[None], height, width,
                                               device=images.device, flip_flag=flip[idx])
        chunks.append(ModelInputEncoder(images_rgb=normalized[idx][None], plucker=plucker[None],
                                        rays_os=rays_o[None], rays_ds=rays_d[None],
                                        intrinsics_input=intr[idx][None], cam_to_world_input=local_cameras[None],
                                        images_rgb_unnormalized=images[idx][None]))
        transforms.append(transform)
        local_scales.append(local_scale)
    transforms = torch.stack(transforms)
    local_scales = torch.stack(local_scales)
    anchor_inverse = torch.linalg.inv(transforms[0])
    relative = anchor_inverse[None] @ transforms
    anchor_cameras = anchor_inverse[None] @ c2ws
    anchor_cameras[:, :3, 3] *= local_scales[0]
    decoder = ModelInputDecoder(cam_view=torch.linalg.inv(anchor_cameras).transpose(-1, -2)[None],
                                intrinsics=intr[None])
    supervision = ModelSupervision(images_output=images[None], masks_output=torch.ones_like(images[None, :, :1]),
                                   has_mask=torch.zeros(1, device=images.device, dtype=torch.bool))
    return StitchingScene(chunks, relative[:, :3, :3], local_scales[0] * relative[:, :3, 3],
                           local_scales[0] / local_scales, decoder, supervision, indices,
                           transforms[0], float(local_scales[0]))


def stitch_scene(model, scene: StitchingScene, steps: int = 50, scene_lr: float = 0.01,
                 opacity_lr: float = 0.1, progress: Callable[[int, float], None] | None = None) -> StitchingResult:
    """Joint Scene Tuning: optimize scene memory plus bounded opacity multipliers.

The encoder runs once per chunk. All chunks are decoded together on each
step, then all unique input views supervise the stitched scene. The network,
Gaussian queries, cameras and normalizations remain fixed. Zero steps gives
the direct-concatenation baseline. Loss weights come from model.opt.
"""
    if steps < 0 or scene_lr <= 0 or opacity_lr <= 0:
        raise ValueError("steps must be nonnegative and learning rates positive")
    if not model.opt.use_latent_bottleneck or model.opt.time_embedding or model.opt.num_dynamic_gs_tokens:
        raise ValueError("Stitching requires a static latent-bottleneck model")
    if not scene.chunks:
        raise ValueError("The scene must contain at least one chunk")
    was_training = model.training
    model.eval()
    try:
        with freeze_model_parameters(model):
            with torch.no_grad():
                # Sequential encoding is the demo's default and bounds encoder memory.
                latents = torch.cat([model.forward_encoder_to_scene_latents(chunk).detach().float()
                                     for chunk in scene.chunks], dim=0)
                tokens = model.get_gs_tokens(len(scene.chunks)).detach()
            latents.requires_grad_(True)
            opacity = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.float32, requires_grad=True)
            optimizer = torch.optim.Adam([{"params": [latents], "lr": scene_lr},
                                          {"params": [opacity], "lr": opacity_lr}])
            losses = []

            def decode():
                memory = model.encoder_latent_from_scene_latents(latents)
                gaussians = model.forward_decoder(memory, ModelInputDecoder(), gs_tokens=tokens)
                gaussians = apply_token_opacity(gaussians, opacity)
                gaussians = transform_gaussians(gaussians, scene.rotations, scene.translations, scene.scales)
                return gaussians.reshape(1, -1, 14)

            with torch.enable_grad():
                for step in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    gaussians = decode()
                    reconstruction = model._reconstruction_from_gaussians(gaussians)
                    loss = model.compute_loss(reconstruction, scene.decoder, scene.supervision)["loss"]
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite stitching loss at step {step + 1}")
                    loss.backward()
                    optimizer.step()
                    with torch.no_grad():
                        opacity.clamp_(0, 1)
                    losses.append(float(loss.detach()))
                    if progress is not None:
                        progress(step + 1, losses[-1])
            with torch.no_grad():
                gaussians = decode().detach()
            return StitchingResult(gaussians, latents.detach(), opacity.detach(), losses)
    finally:
        model.train(was_training)
