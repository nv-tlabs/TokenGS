# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Reconstruct and jointly tune a posed RGB/depth sequence into one PLY.

Example::

    python -m tokengs.stitch --input scene.npz --resume model.safetensors \
        --preset stitch_tokengspp_8view --output results/scene

Input arrays: images_rgb [V,3,H,W] float in [0,1], c2ws [V,4,4],
intrinsics [V,4] (fx,fy,cx,cy), depths [V,1,H,W]. Cameras use OpenCV
coordinates, camera-to-world poses; axial depths and poses share world units.
The sequence must already have poses/depth, with all views in one world frame.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="NPZ with posed RGB images and depths")
    parser.add_argument("--resume", type=Path, required=True, help="Matching .safetensors model checkpoint")
    parser.add_argument("--preset", default="stitch_tokengspp_8view", help="Named model preset")
    parser.add_argument("--output", type=Path, required=True, help="Directory for stitched.ply, stitched.npz, metadata.json")
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50, help="Joint Adam steps; zero gives direct concatenation")
    parser.add_argument("--scene-lr", type=float, default=0.01)
    parser.add_argument("--opacity-lr", type=float, default=0.1)
    parser.add_argument("--scene-scale", type=float, default=1.0)
    parser.add_argument("--device", default="cuda", help="CUDA device, for example cuda:0")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()

    import numpy as np
    import torch
    from safetensors.torch import load_file
    from tokengs.models.tokengs import TokenGS
    from tokengs.options import config_defaults
    from tokengs.stitching import prepare_stitching_scene, stitch_scene

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Gaussian rendering requires a CUDA device; CPU unit tests exercise the stitching core separately")
    if args.preset not in config_defaults:
        parser.error(f"Unknown preset: {args.preset}")
    if args.resume.suffix != ".safetensors":
        parser.error("--resume must be a .safetensors checkpoint")
    # Culled Gaussians may have undefined projected centers in gsplat.
    # Optimize image reconstruction without the visibility term.
    opt = config_defaults[args.preset].evolve(
        evaluating=True,
        use_input_supervision=False,
        use_ttt_for_eval=False,
        rgb_loss_type="l1",
        lambda_rgb=0.8,
        lambda_ssim=0.2,
        lambda_lpips=0.0,
        lambda_mask=0.0,
        lambda_visibility=0.0,
        lambda_opacity=0.0,
        deferred_bp=False,
        mean_of_grads="none",
    )
    torch.manual_seed(opt.seed)
    with np.load(args.input, allow_pickle=False) as source:
        required = ("images_rgb", "c2ws", "intrinsics", "depths")
        missing = set(required) - set(source.files)
        if missing:
            parser.error(f"Input NPZ is missing arrays: {', '.join(sorted(missing))}")
        if "masks" in source.files:
            parser.error("This entry point accepts unmasked scenes; semantic/static-mask tuning is not ported")
        arrays = {
            name: torch.as_tensor(source[name], device=device, dtype=torch.float32)
            for name in required
        }
    num_views = arrays["images_rgb"].shape[0]
    scene = prepare_stitching_scene(**arrays, opt=opt, chunk_size=args.chunk_size,
                                    overlap=args.overlap, scene_scale=args.scene_scale)
    del arrays
    model = TokenGS(opt).to(device).eval()
    checkpoint = load_file(str(args.resume), device="cpu")
    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    print(f"Stitching {len(scene.chunks)} chunks across {num_views} input views.", flush=True)

    def progress(step: int, loss: float) -> None:
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}: loss={loss:.6f}", flush=True)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
        result = stitch_scene(model, scene, steps=args.steps, scene_lr=args.scene_lr,
                              opacity_lr=args.opacity_lr, progress=progress)
    args.output.mkdir(parents=True, exist_ok=True)
    model.gs.save_ply(result.gaussians.float(), str(args.output / "stitched.ply"))
    np.savez_compressed(args.output / "stitched.npz", gaussians=result.gaussians.float().cpu().numpy(),
                        token_opacity=result.token_opacity.cpu().numpy(),
                        chunk_indices=scene.chunk_indices.cpu().numpy(),
                        chunk_rotations=scene.rotations.cpu().numpy(),
                        chunk_translations=scene.translations.cpu().numpy(),
                        chunk_scales=scene.scales.cpu().numpy(),
                        anchor_to_world=scene.anchor_to_world.cpu().numpy(),
                        anchor_scale=np.float32(scene.anchor_scale))
    metadata = {
        "preset": args.preset,
        "checkpoint": args.resume.name,
        "input_views": num_views,
        "num_chunks": len(scene.chunks),
        "image_size": list(opt.img_size),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "steps": args.steps,
        "scene_lr": args.scene_lr,
        "opacity_lr": args.opacity_lr,
        "scene_scale": args.scene_scale,
        "precision": args.precision,
        "gaussians_before_ply_opacity_filter": int(result.gaussians.shape[1]),
        "loss": f"{opt.lambda_rgb:g} * L1 + {opt.lambda_ssim:g} * (1 - SSIM) / 2",
        "loss_history": result.losses,
        "coordinate_frame": "chunk-zero mean-camera frame scaled by anchor_scale",
        "world_conversion": "x_world = anchor_to_world[:3,:3] @ (x_anchor / anchor_scale) + anchor_to_world[:3,3]",
        "ply_opacity_threshold": 0.005,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output / 'stitched.ply'}", flush=True)


if __name__ == "__main__":
    main()
