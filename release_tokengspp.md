# TokenGS++: TokenGS with Scene Latents

**TokenGS++ summarizes the 3D scene into a set of latent tokens before Gaussian decoding.** Built on top of TokenGS, the model uses a latent bottleneck to summarize the images into a set of scene tokens. A single-layer decoder turns these tokens into Gaussians. At test time, you can tune the scene tokens so the rendered views better match the input images. Scene-latent tuning also lets you stitch multiple chunks into a large 3D scene.

(This note expands on the [June release note](release_2026.6.md) with multi-chunk stitching and more ablation results.)

![Six-view TokenGS++ renders of the DL3DV library before and after scene-latent tuning, followed by stitched camera paths through Sea and NVIDIA HQ](assets/tokengspp-release/teaser.gif)

*On the library scene, scene-latent tuning raised mean PSNR from 29.50 to 31.33 dB over 44 held-out views. The second half shows camera paths from the stitching demo.*

[TokenGS++ project page](https://jiawei-ren.github.io/tokengspp/) · [Download the six released checkpoints](https://huggingface.co/jiaweir/tokengs/tree/main/checkpoints_26.06)

## TokenGS vs. TokenGS++ with four input views

Table 1 compares four-view models on all 140 DL3DV test scenes. Each pair shows the score **before → after** 50 tuning steps. TokenGS tunes Gaussian tokens. TokenGS++ tunes scene tokens. [TokenGS paper, Table 2](https://arxiv.org/html/2604.15239v1#S4.T2) · [TokenGS++ June benchmark](release_2026.6.md#benchmark-results) · [Four-view test scenes](assets/evaluation_idx_dl3dv_depthsplat_4v.json)

| Model | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| TokenGS | 23.02 → 23.57 | 0.747 → 0.766 | 0.326 → 0.314 |
| TokenGS++ (SSIM) | **24.012 → 25.408** | **0.778 → 0.822** | 0.277 → 0.213 |
| TokenGS++ (LPIPS) | 23.089 → 24.089 | 0.754 → 0.789 | **0.215 → 0.157** |

After tuning, TokenGS++ (SSIM) scores **1.84 dB higher** than TokenGS. TokenGS++ (LPIPS) cuts the LPIPS score in half, from **0.314 to 0.157**.

![A diagonal wipe across the DL3DV conservatory shows TokenGS++ on the left and TokenGS on the right](assets/tokengspp-release/conservatory-sweep.gif)

*The June release sweep compares a six-view TokenGS++ reconstruction of the conservatory (left) with the original TokenGS reconstruction (right).*

## Model and scene-latent tuning

The original TokenGS decoder reads image features directly. In TokenGS++, a latent bottleneck first combines features from layers 5, 7, 9, and 11 of the 12-layer image encoder. The Gaussian decoder reads the resulting scene tokens.

![The library input images supply features for latent-token cross-attention. Gaussian tokens query the resulting scene latents. Tuning updates the scene latents from the input-view loss, and the decoder produces a revised reconstruction.](assets/tokengspp-release/scene-memory.gif)

*Figure 1. Latent tokens query image features. Gaussian tokens then query the scene latents. The dashed loop shows how the input images guide updates to the scene latents. The library renders show the same held-out view before and after 50 steps.* [Still image](assets/tokengspp-release/scene-memory.jpg)

## TokenGS++ results across input counts

Tuning improved all three metrics for every checkpoint. With six views, the SSIM variant gained **2.184 dB PSNR** and the LPIPS variant reached **0.121 LPIPS**.

Each pair shows scores **before → after** tuning on the 140-scene benchmark. All runs used 256 × 448 images (height × width), scene scale 0.15, and 50 tuning steps at a learning rate of 0.01.

| Input views | Training variant | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---:|---|---:|---:|---:|
| 2 | SSIM | 20.493 → 20.899 | 0.658 → 0.668 | 0.381 → 0.333 |
| 4 | SSIM | 24.012 → 25.408 | 0.778 → 0.822 | 0.277 → 0.213 |
| 6 | SSIM | 25.120 → 27.304 | 0.806 → 0.866 | 0.257 → 0.185 |
| 2 | LPIPS | 19.772 → 20.093 | 0.620 → 0.634 | 0.317 → 0.287 |
| 4 | LPIPS | 23.089 → 24.089 | 0.754 → 0.789 | 0.215 → 0.157 |
| 6 | LPIPS | 24.077 → 25.505 | 0.783 → 0.829 | 0.194 → 0.121 |

### Six-view visual examples

We gave the public six-view TokenGS checkpoint and both six-view TokenGS++ variants the same six images per scene. Each model used its own camera normalization and a scene scale of 0.15. Figure 2 shows their renders before tuning. [TokenGS checkpoint and evaluation preset](https://github.com/nv-tlabs/TokenGS#evaluation)

![Held-out reference and feed-forward renders from TokenGS and both six-view TokenGS++ variants on three DL3DV scenes](assets/tokengspp-release/six-view-model-comparison.jpg)

*Figure 2. Each row shows held-out frame 26 from the library, bus shelter, or conservatory. The crops enlarge the same region across all four images.*

### Which tokens to tune?

We tuned either the Gaussian queries or the scene latents of the six-view TokenGS++ (SSIM) model. Both runs used the same initial prediction and image loss on the six inputs, with 50 Adam steps at a learning rate of 0.001.

Across 132 held-out images (44 per scene), scene-latent tuning scored best on average. It led on all three metrics for the library and bus shelter. Gaussian-query tuning led on the conservatory.

| Method | Mean PSNR (dB) ↑ | Mean SSIM ↑ | Mean LPIPS ↓ |
|---|---:|---:|---:|
| Feed-forward | 27.019 | 0.839 | 0.205 |
| Gaussian-query tuning | 27.372 | 0.864 | 0.181 |
| Scene-latent tuning | **28.409** | **0.875** | **0.178** |

![Held-out reference, feed-forward renders, Gaussian-query tuning, and scene-latent tuning on the same three scenes](assets/tokengspp-release/six-view-tuning.jpg)

*Figure 3. The two tuning methods render the same held-out frames and crops shown in Figure 2.*

## Training and architecture ablations

We trained each model from scratch on DL3DV with four input views and the SSIM loss on eight views, including the inputs. Figure 4 shows how each variant changed training PSNR at epoch 177 relative to the TokenGS++ baseline of 28.796 dB.

![Changes in training PSNR relative to the TokenGS++ baseline, grouped by input features, decoder architecture, bottleneck depth, and scene-token count](assets/tokengspp-release/training-ablations.png)

*Figure 4. Bypassing the latent bottleneck in the one-layer decoder lowered training PSNR by 1.526 dB. Doubling the number of scene latents from 4,096 to 8,192 raised it by 0.377 dB.*

## Experimental stitching for long captures

Stitching builds one Gaussian scene from overlapping groups of frames, called chunks. The demo uses an experimental checkpoint trained with **8 views at 512 × 896**. At inference, each chunk takes **16 selected frames** by default and shares one frame with the next chunk.

1. **Reconstruct each chunk.** Normalize the inputs using the chunk’s mean camera pose and depth scale. Encode the images once and decode the scene latents into Gaussians.
2. **Align the chunks.** Use the known camera poses to map each chunk’s Gaussians into the first chunk’s coordinate system.
3. **Refine the combined scene.** Render each selected input view once per tuning step. Update the chunk latents and one opacity multiplier per Gaussian token. Each multiplier can fade its 64 Gaussians where chunks overlap. The model weights, Gaussian queries, and alignment stay fixed.

![Two overlapping chunks share an input image. Their local Gaussians are decoded, weighted, and aligned in the first chunk’s coordinate frame. A joint loss updates the per-chunk latents and opacity multipliers.](assets/tokengspp-release/multi-chunk-stitching.gif)

*Figure 5. The first two Sea chunks both encode selected view 16, outlined in violet. That view contributes once to the joint loss. Each tuning step re-decodes the updated latents, applies the opacity multipliers, and maps the Gaussians into chunk 0’s frame. The opening-view render at right comes from the full 15-chunk reconstruction.* [Still image](assets/tokengspp-release/multi-chunk-stitching.jpg)

![Side-by-side animated renders following the captured camera paths through Sea and NVIDIA HQ. Sea starts on the coastal street and reaches the steam train near the end.](assets/tokengspp-release/long-capture-stitching.webp)

*Figure 6. Camera paths through the saved Gaussian reconstructions of Sea (226 selected views, 15 chunks) and NVIDIA HQ (181 views, 12 chunks). Each panel starts at frame 0 and advances through the same fraction of its own path. The timestamps show original capture time, spanning 30.0 seconds for Sea and 11.9 seconds for NVIDIA HQ.* [Still views](assets/tokengspp-release/long-capture-stitching.jpg)

### Run stitching

Follow the [installation instructions](README.md#installation) on a CUDA machine. For a static, unmasked scene, prepare `scene.npz` with `V` selected views in capture order. Use finite `float32` arrays and the same resolution for RGB and depth. Supply at least `--chunk-size` views and valid positive depth in each chunk.

| Array | Shape | Contents |
|---|---|---|
| `images_rgb` | `[V, 3, H, W]` | RGB values in `[0, 1]` |
| `c2ws` | `[V, 4, 4]` | OpenCV camera-to-world matrices in a common world frame |
| `intrinsics` | `[V, 4]` | `fx, fy, cx, cy` in pixels at the supplied resolution |
| `depths` | `[V, 1, H, W]` | Axial z-depth in the units of the camera translations, with zero for invalid pixels |

Save the arrays from your calibrated capture or pose and depth estimator.

```python
import numpy as np

np.savez_compressed(
    "scene.npz",
    images_rgb=images_rgb.astype(np.float32),
    c2ws=camera_to_world.astype(np.float32),
    intrinsics=intrinsics_fx_fy_cx_cy.astype(np.float32),
    depths=axial_depth.astype(np.float32),
)
```

From the repository root, download the [experimental 8-view checkpoint](https://huggingface.co/jiaweir/tokengs/blob/main/checkpoints_tokengspp/tokengspp_8v_512_l2lpips.safetensors) and run the stitching command.

```bash
curl --fail --location --create-dirs \
    --output checkpoints/tokengspp_8v_512_l2lpips.safetensors \
    https://huggingface.co/jiaweir/tokengs/resolve/main/checkpoints_tokengspp/tokengspp_8v_512_l2lpips.safetensors

python -m tokengs.stitch \
    --input scene.npz \
    --resume checkpoints/tokengspp_8v_512_l2lpips.safetensors \
    --preset stitch_tokengspp_8view \
    --output results/scene \
    --chunk-size 16 --overlap 1 --steps 50
```

The checkpoint SHA-256 is `ccbf7b1d18f53ae71184413af4ddc31762dfb8254720d955559b1178c20dd3d8`.

With 31 selected views, this command creates two 16-view chunks that share one frame. For a smaller two-chunk run, use 15 selected views and `--chunk-size 8`. The tuning loss is `0.8 * L1 + 0.2 * (1 - SSIM) / 2`. Set `--steps 0` to export the aligned chunks before joint tuning. The smaller example completed all 50 steps on an 80 GB A100 using 15 views of the DL3DV library scene.

Open `results/scene/stitched.ply` in a Gaussian splat viewer. The PLY uses the first chunk’s normalized coordinate frame and filters Gaussians with opacity below `0.005`. `stitched.npz` contains the unfiltered Gaussians, opacity multipliers, and chunk transforms. `metadata.json` records the configuration and loss history. Use `anchor_to_world` and `anchor_scale` from `stitched.npz` to return points to the input world frame.

```python
x_world = anchor_to_world[:3, :3] @ (x_anchor / anchor_scale) + anchor_to_world[:3, 3]
```

Divide Gaussian axis scales by `anchor_scale` and rotate orientations by `anchor_to_world[:3, :3]` as well.

## Checkpoints and evaluation

Each view count has two training variants. The **SSIM** variant uses `0.8 * L1 + 0.2 * L_SSIM`, where `L_SSIM = (1 - SSIM) / 2`. The **LPIPS** variant uses `L2 + 0.5 * LPIPS`.

Download a checkpoint from `checkpoints_26.06/` and place it in `checkpoints/`. Use the preset from the same row below. All six variants share the same parameter shapes, so a mismatched preset can still load. [Model weights](https://huggingface.co/jiaweir/tokengs/tree/main/checkpoints_26.06) · [Installation](README.md#installation) · [DL3DV data setup](data/DATA.md)

| Input views | Variant | Checkpoint filename | Evaluation preset |
|---:|---|---|---|
| 2 | SSIM | `dl3dv_latent_2v_ssim.safetensors` | `eval_dl3dv_latent_2view_ssim` |
| 4 | SSIM | `dl3dv_latent_4v_ssim.safetensors` | `eval_dl3dv_latent_4view_ssim` |
| 6 | SSIM | `dl3dv_latent_6v_ssim.safetensors` | `eval_dl3dv_latent_6view_ssim` |
| 2 | LPIPS | `dl3dv_latent_2v_lpips.safetensors` | `eval_dl3dv_latent_2view_lpips` |
| 4 | LPIPS | `dl3dv_latent_4v_lpips.safetensors` | `eval_dl3dv_latent_4view_lpips` |
| 6 | LPIPS | `dl3dv_latent_6v_lpips.safetensors` | `eval_dl3dv_latent_6view_lpips` |

Run this example from the repository root to evaluate the six-view LPIPS checkpoint. The `--use_ttt_for_eval` flag enables scene-latent tuning. Omit it for feed-forward evaluation.

```bash
accelerate launch --config_file acc_configs/gpu1.yaml \
    -m tokengs.evaluate eval_dl3dv_latent_6view_lpips \
    --workspace results/dl3dv_latent_eval/6view_lpips \
    --resume checkpoints/dl3dv_latent_6v_lpips.safetensors \
    --use_ttt_for_eval \
    --eval_n_media_dumps 20
```

## Mean-of-gradients training

Mean-of-gradients (MoG) uses less memory during finetuning. The network predicts all Gaussians once. The renderer then processes a few scenes or views at a time. MoG weights each chunk’s gradient by its share of supervised views and passes the combined gradient back through the network. For static reconstruction, this gives the same mean gradient as rendering the full batch.

To enable MoG, disable `deferred_bp` and set `mean_of_grads` to `per-scene` or `per-view`. Use `mean_of_grads_scene_chunk_size` for the number of scenes per chunk and `mean_of_grads_view_chunk_size` for the number of views.

### Dense-view training efficiency

On one 80 GB H100, we compared MoG with deferred backpropagation on DL3DV at 256 × 256 resolution. Each scene had four input views and 84 additional supervision views, for 88 supervised views in total. With a batch of eight and no gradient accumulation, MoG increased throughput from **0.40 to 0.53 samples/s** and reduced peak memory from **67.3 to 62.3 GB**.

| Micro-batch | Effective batch | Deferred (samples/s) | MoG (samples/s) | Throughput gain | Deferred peak (GB) | MoG peak (GB) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 0.37 | 0.49 | +32% | 36.3 | 33.9 |
| 8 | 8 | 0.40 | 0.53 | +33% | 67.3 | 62.3 |
| 8 | 32 | 1.28 | 1.60 | +25% | 67.3 | 62.3 |

The recorded training metrics agreed to `1e-5` across the two methods.
