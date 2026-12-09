# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU geometry/gradient tests; no CUDA rasterizer or checkpoint is exercised."""
import math
from types import SimpleNamespace
import unittest

import torch

from tokengs.models.input_types import EncoderLatent, ModelInputDecoder, ModelInputEncoder, ModelSupervision, Reconstruction
from tokengs.stitching import (
    StitchingScene, apply_token_opacity, chunk_frame_indices, mean_camera_transform,
    pointmap_mean_distance, prepare_stitching_scene, stitch_scene, transform_gaussians,
)


def gaussian_fixture(batch=1, count=2):
    gaussians = torch.zeros(batch, count, 14)
    gaussians[..., :3] = torch.tensor([1., 2., 3.])
    gaussians[..., 3] = 0.8
    gaussians[..., 4:7] = torch.tensor([1., 2., 3.])
    gaussians[..., 7] = 1
    gaussians[..., 11:] = torch.tensor([0.2, 0.4, 0.6])
    return gaussians


class TestStitchingGeometry(unittest.TestCase):
    def test_similarity_roundtrip_preserves_geometry_and_gradient(self):
        gaussians = gaussian_fixture().requires_grad_()
        rotation = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
        translation = torch.tensor([[4., 5., 6.]])
        scale = torch.tensor([2.])
        moved = transform_gaussians(gaussians, rotation, translation, scale)
        torch.testing.assert_close(moved[0, 0, :3], torch.tensor([0., 7., 12.]))
        torch.testing.assert_close(moved[0, 0, 4:7], torch.tensor([2., 4., 6.]))
        torch.testing.assert_close(moved[0, 0, 7:11], torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)]))
        torch.testing.assert_close(moved[..., 3], gaussians[..., 3])
        torch.testing.assert_close(moved[..., 11:], gaussians[..., 11:])
        inverse_translation = -(translation[:, None] @ rotation).squeeze(1) / scale[:, None]
        restored = transform_gaussians(moved, rotation.transpose(-1, -2), inverse_translation, 1 / scale)
        torch.testing.assert_close(restored, gaussians)
        moved[..., :3].sum().backward()
        torch.testing.assert_close(gaussians.grad[0, 0, :3], torch.tensor([2., -2., 2.]))

    def test_mixed_axis_half_turn_has_correct_quaternion(self):
        rotation = torch.tensor([[[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]]])
        moved = transform_gaussians(gaussian_fixture(), rotation, torch.zeros(1, 3), torch.ones(1))
        expected = torch.tensor([0., math.sqrt(.5), -math.sqrt(.5), 0.])
        self.assertAlmostEqual(abs(float(torch.dot(moved[0, 0, 7:11], expected))), 1.0, places=6)

    def test_opacity_is_shared_across_64_gaussians_and_differentiable(self):
        gaussians = gaussian_fixture(count=128)
        opacity = torch.tensor([[0.25, 0.75]], requires_grad=True)
        weighted = apply_token_opacity(gaussians, opacity)
        torch.testing.assert_close(weighted[0, :64, 3], torch.full((64,), .2))
        torch.testing.assert_close(weighted[0, 64:, 3], torch.full((64,), .6))
        torch.testing.assert_close(weighted[..., 4:], gaussians[..., 4:])
        weighted[..., 3].sum().backward()
        torch.testing.assert_close(opacity.grad, torch.full((1, 2), 64 * .8))

    def test_chunking_covers_tail_without_repeated_frames_inside_chunks(self):
        exact = chunk_frame_indices(10, 4, overlap=1)
        self.assertEqual(exact.tolist(), [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]])
        tail = chunk_frame_indices(11, 4, overlap=1)
        self.assertEqual(tail[-1].tolist(), [7, 8, 9, 10])
        self.assertEqual(sorted(set(tail.flatten().tolist())), list(range(11)))
        self.assertTrue(all(len(set(chunk.tolist())) == 4 for chunk in tail))
        with self.assertRaises(ValueError):
            chunk_frame_indices(3, 4)
        with self.assertRaises(ValueError):
            chunk_frame_indices(10, 4, overlap=4)

    def test_pointmap_distance_uses_depth_and_rejects_empty_depth(self):
        camera = torch.eye(4)[None]
        intrinsics = torch.tensor([[1., 1., 0., 0.]])
        depth = torch.ones(1, 1, 1, 2)
        distance = pointmap_mean_distance(depth, camera, intrinsics)
        self.assertAlmostEqual(float(distance), (1 + math.sqrt(2)) / 2, places=6)
        with self.assertRaisesRegex(ValueError, "valid positive depth"):
            pointmap_mean_distance(torch.zeros_like(depth), camera, intrinsics)

    def test_local_cameras_map_to_the_common_anchor(self):
        opt = SimpleNamespace(img_size=(4, 4), pointmap_trim_lo=0., pointmap_trim_hi=1.)
        images = torch.full((5, 3, 4, 4), .5)
        cameras = torch.eye(4).repeat(5, 1, 1)
        cameras[:, 0, 3] = torch.arange(5.)
        intrinsic = torch.tensor([[4., 4., 2., 2.]]).repeat(5, 1)
        scene = prepare_stitching_scene(images, cameras, intrinsic, torch.ones(5, 1, 4, 4),
                                        opt, chunk_size=3, overlap=1)
        anchor_cameras = torch.linalg.inv(scene.decoder.cam_view[0].transpose(-1, -2))
        for i, chunk in enumerate(scene.chunks):
            local = chunk.cam_to_world_input[0]
            xyz = scene.scales[i] * (local[:, :3, 3] @ scene.rotations[i].T) + scene.translations[i]
            torch.testing.assert_close(xyz, anchor_cameras[scene.chunk_indices[i], :3, 3])
            torch.testing.assert_close(scene.rotations[i] @ local[:, :3, :3], anchor_cameras[scene.chunk_indices[i], :3, :3])
        self.assertEqual(scene.supervision.images_output.shape[1], 5)
        torch.testing.assert_close(scene.rotations[0], torch.eye(3))
        self.assertAlmostEqual(float(scene.scales[0]), 1.)

    def test_degenerate_mean_frame_is_rejected(self):
        cameras = torch.eye(4).repeat(2, 1, 1)
        cameras[1, :3, :3] = torch.diag(torch.tensor([-1., 1., -1.]))
        with self.assertRaisesRegex(ValueError, "mean forward"):
            mean_camera_transform(cameras)


class ToySceneModel(torch.nn.Module):
    """A differentiable decoder + scalar image renderer for optimizer contracts."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.))
        self.frozen = torch.nn.Parameter(torch.tensor(1.), requires_grad=False)
        self.opt = SimpleNamespace(use_latent_bottleneck=True, time_embedding=False, num_dynamic_gs_tokens=0)
        self.encoder_calls = 0
        self.projection_calls = 0

    def forward_encoder_to_scene_latents(self, chunk):
        self.encoder_calls += 1
        return chunk.images_rgb.mean().reshape(1, 1, 1)

    def get_gs_tokens(self, count):
        return torch.ones(count, 2, 1) * self.frozen

    def encoder_latent_from_scene_latents(self, latents):
        self.projection_calls += 1
        return EncoderLatent(keys=latents * self.weight, values=-latents)

    def forward_decoder(self, memory, decoder, gs_tokens):
        batch = memory.keys.shape[0]
        base = gaussian_fixture(batch=batch, count=128)
        x = memory.keys.reshape(batch, 1, 1).expand(-1, 128, 1)
        return torch.cat((x, base[..., 1:]), dim=-1)

    def _reconstruction_from_gaussians(self, gaussians):
        return Reconstruction(gaussians=gaussians, background_color=torch.zeros(3))

    def compute_loss(self, reconstruction, decoder, supervision):
        gaussians = reconstruction.gaussians
        # Render the weighted mean of x into every pixel of a toy image.
        image = (gaussians[..., 0] * gaussians[..., 3]).mean()
        return {"loss": (image - supervision.images_output.mean()).square()}


def toy_scene():
    chunks = []
    for _ in range(2):
        chunks.append(ModelInputEncoder(images_rgb=torch.ones(1, 1, 3, 2, 2),
                      plucker=torch.zeros(1, 1, 6, 2, 2), rays_os=torch.zeros(1, 1, 3, 2, 2),
                      rays_ds=torch.zeros(1, 1, 3, 2, 2), intrinsics_input=torch.ones(1, 1, 4),
                      cam_to_world_input=torch.eye(4).reshape(1, 1, 4, 4)))
    supervision = ModelSupervision(torch.zeros(1, 2, 3, 2, 2), torch.ones(1, 2, 1, 2, 2), torch.tensor([False]))
    return StitchingScene(chunks, torch.eye(3).repeat(2, 1, 1), torch.zeros(2, 3), torch.ones(2),
                           ModelInputDecoder(), supervision, torch.tensor([[0], [1]]), torch.eye(4), 1.)


class TestSceneTuning(unittest.TestCase):
    def test_public_model_scene_latent_api_with_cpu_renderer(self):
        from tokengs.models.tokengs import TokenGS
        from tokengs.options import Options

        class Renderer:
            def render(self, gaussians, cam_view, bg_color=None, intrinsics=None):
                b, views = cam_view.shape[:2]
                value = (gaussians[..., 0] * gaussians[..., 3]).mean(1).reshape(b, 1, 1, 1, 1)
                image = value.expand(b, views, 3, 8, 8)
                return {"images_pred": image, "alphas_pred": torch.ones(b, views, 1, 8, 8),
                        "depths_pred": torch.ones(b, views, 1, 8, 8),
                        "means2d_pred": torch.zeros(b, views, gaussians.shape[1], 2)}

        opt = Options(img_size=(8, 8), patch_size=4, enc_depth=1, dec_depth=1,
                      enc_embed_dim=8, enc_num_heads=2, mlp_ratio=1, token_dim=8,
                      num_gs_tokens=2, use_latent_bottleneck=True, num_latents=2,
                      latent_cross_attn_depth=1, lambda_lpips=0, lambda_ssim=0,
                      lambda_visibility=0, lambda_mask=0)
        model = TokenGS(opt)
        model.gs = Renderer()
        scene = prepare_stitching_scene(torch.full((2, 3, 8, 8), .5), torch.eye(4).repeat(2, 1, 1),
                                        torch.tensor([[4., 4., 4., 4.]]).repeat(2, 1),
                                        torch.ones(2, 1, 8, 8), opt, chunk_size=1, overlap=0)
        result = stitch_scene(model, scene, steps=1)
        self.assertEqual(result.gaussians.shape, (1, 64, 14))
        self.assertEqual(len(result.losses), 1)
        self.assertTrue(torch.isfinite(result.gaussians).all())
        self.assertTrue(all(param.grad is None for param in model.parameters()))

    def test_joint_tuning_updates_leaves_freezes_weights_and_encodes_once(self):
        model = ToySceneModel().train()
        original_weight = model.weight.detach().clone()
        result = stitch_scene(model, toy_scene(), steps=12, scene_lr=.02, opacity_lr=.1)
        self.assertEqual(model.encoder_calls, 2)
        self.assertEqual(model.projection_calls, 13)
        self.assertLess(result.losses[-1], result.losses[0])
        self.assertTrue((result.scene_latents < 1).all())
        self.assertTrue((result.token_opacity < 1).all())
        self.assertTrue(((result.token_opacity >= 0) & (result.token_opacity <= 1)).all())
        self.assertEqual(result.gaussians.shape, (1, 256, 14))
        torch.testing.assert_close(model.weight, original_weight)
        self.assertIsNone(model.weight.grad)
        self.assertTrue(model.training)
        self.assertTrue(model.weight.requires_grad)
        self.assertFalse(model.frozen.requires_grad)

    def test_zero_steps_is_direct_concatenation_and_runs_under_no_grad(self):
        model = ToySceneModel().eval()
        with torch.no_grad():
            result = stitch_scene(model, toy_scene(), steps=0)
        self.assertEqual(result.losses, [])
        torch.testing.assert_close(result.token_opacity, torch.ones(2, 2))
        torch.testing.assert_close(result.scene_latents, torch.ones(2, 1, 1))
        torch.testing.assert_close(result.gaussians[..., 3], torch.full((1, 256), .8))
        self.assertFalse(model.training)

    def test_exception_restores_training_and_gradient_flags(self):
        model = ToySceneModel().train()

        def fail(*args):
            raise RuntimeError("test loss failure")

        model.compute_loss = fail
        with self.assertRaisesRegex(RuntimeError, "test loss failure"):
            stitch_scene(model, toy_scene(), steps=1)
        self.assertTrue(model.training)
        self.assertTrue(model.weight.requires_grad)
        self.assertFalse(model.frozen.requires_grad)


if __name__ == "__main__":
    unittest.main()
