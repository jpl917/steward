"""Steward World camera adapter for the fused Ascend renderer."""

import math
import os
from types import SimpleNamespace

import numpy as np
import torch
from steward_npu.renderer_tex.scene_export import camera_from_scene, dynamic_signature
from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

from . import DEFAULT_NEAR_CM
from .view import View


class _Overlay:
    """Override camera arrays without writing into the shared MjModel or MjData."""

    def __init__(self, source, **fields):
        self._source = source
        self.__dict__.update(fields)

    def __getattr__(self, name):
        return getattr(self._source, name)


def benchmark_renderer(port):
    """Factory for pinned benchmark adapters with the module:factory interface."""
    return AscendRenderer


class AscendRenderer(TexNpuRenderer):
    """Reuse World scene updates and the three output modes with one NPU graph."""

    def __init__(self, model, height, width):
        card = os.environ.get("NPU_DEVICE", "")
        if not card.isdecimal():
            raise ValueError("NPU_DEVICE must name one physical NPU card index for ascend_render")
        super().__init__(model, height, width)
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        cards = [s.strip() for s in visible.split(",")] if visible else None
        if cards is not None and card not in cards:
            raise ValueError(f"NPU_DEVICE={card} is outside ASCEND_RT_VISIBLE_DEVICES={visible}")
        self._device = cards.index(card) if cards else int(card)
        self._view = None
        self._segmentation = True

    def enable_segmentation_rendering(self, *, task=False):
        mode = "task" if task else True
        if mode != self._segmentation:
            self._segmentation = mode
            self._buffers = self._key = None
        super().enable_segmentation_rendering()

    @torch.no_grad()
    def _render_all(self):
        m, d = self.model, self._data
        (fx, fy, cx, cy), pose, near, far = camera_from_scene(self.scene, self.width, self.height)
        # MuJoCo's default near plane (1% of scene extent) can cut through a wrist grasp.
        # Apply the batch renderer's cap after recovering the intrinsics from the frustum.
        if math.isclose(near, 0.01 * m.stat.extent, rel_tol=1e-6):
            near = min(near, DEFAULT_NEAR_CM / 100)
        if not np.isclose(fx, fy, rtol=1e-4):
            raise ValueError("ascend_render requires square camera pixels")
        # Pad the sensor to a square tile grid, preserving focal length in pixels.
        radius = max(cx, self.width - cx, cy, self.height - cy)
        size = max(32, 16 * int(np.ceil(radius / 8)))
        x, y = round(size / 2 - cx), round(size / 2 - cy)
        fovy = np.rad2deg(2 * np.arctan(size / (2 * fy)))
        # Convert the OpenCV basis to MuJoCo's right/up/back camera convention.
        axes = pose[:3, :3] * [1, -1, -1]
        data = _Overlay(
            d, cam_xpos=np.vstack((d.cam_xpos, pose[:3, 3])), cam_xmat=np.vstack((d.cam_xmat, axes.ravel()))
        )
        # The common cache signature omits shading-only edits, e.g. domain randomization.
        head = m.vis.headlight
        appearance = tuple(
            a.tobytes()
            for a in (
                m.mat_specular,
                m.mat_shininess,
                m.mat_emission,
                m.mat_reflectance,
                m.mat_roughness,
                m.mat_metallic,
                m.mat_texid,
                m.mat_texrepeat,
                m.mat_texuniform,
                m.light_type if hasattr(m, "light_type") else m.light_directional,
                m.light_mode,
                m.light_bodyid,
                m.light_active,
                m.light_castshadow,
                m.light_diffuse,
                m.light_ambient,
                m.light_specular,
                m.light_pos,
                m.light_dir,
                m.light_cutoff,
                m.light_exponent,
                m.light_attenuation,
                head.ambient,
                head.diffuse,
                head.specular,
            )
        )
        key = dynamic_signature(m, self._option), size, fovy, near, head.active, appearance
        with torch.npu.device(self._device):
            if self._view is None or key != self._key:
                self._release()
                model = _Overlay(
                    m,
                    near_cm=near * 100,
                    cam_fovy=np.append(m.cam_fovy, fovy),
                    geom_group=np.where(self._option.geomgroup[m.geom_group], 0, 5),
                    site_group=np.where(self._option.sitegroup[m.site_group], 0, 5),
                )
                world = SimpleNamespace(model=model, data=data)
                with torch.npu.stream(torch.npu.Stream()):
                    self._view = View(
                        world, [m.ncam], size, 1, self._segmentation, backend="t2", temporal=False, sites=True
                    )
                self._key = key
            view = self._view
            with torch.npu.stream(view.stream):
                view.submit(data)
                view.finish(False)
                rgb, depth, ids = (a[0, y : y + self.height, x : x + self.width] for a in view.output)
                valid = (depth > 0) & (depth < far)
                # Misses have zero depth. Preserve sky RGB without inventing a hit.
                visible = depth < far if view.skybox.faces is not None else valid
                rgb = torch.where(visible[..., None], rgb, 0)
                depth = torch.where(valid, depth, far)
                ids = torch.where(valid if ids.ndim == 2 else valid[..., None], ids, -1)
                return rgb.cpu().numpy(), depth.cpu().numpy(), ids.cpu().numpy()

    def _release(self):
        if self._view is not None:
            self._view.close()
            self._view = None

    def close(self):
        if self._view is not None:
            with torch.npu.device(self._device):
                self._release()
        super().close()
