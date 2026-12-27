"""Check the texture pyramid and optical layers on a real NPU scene."""

from contextlib import closing
from unittest.mock import patch

import numpy as np
import torch

from renderer.texture import Pyramid
from tasks import create
from views import Cameras


@torch.no_grad()
def check():
    # Exact texel centres at native resolution, then a footprint spanning many texels.
    checker = (np.indices((1024, 1024)).sum(0) % 2 * 255).astype(np.uint8)
    pyramid = Pyramid([np.repeat(checker[..., None], 3, axis=-1)])
    line = (torch.arange(64, device="npu", dtype=torch.float32) + 0.5) / 1024
    u = line.view(1, 1, -1).expand(1, 64, 64).contiguous()
    v = u.transpose(1, 2).contiguous()
    page = torch.ones_like(u)
    detail = pyramid.sample(page, u, v)
    assert detail.max() > 0.99 and detail.min() < 0.01
    torch.testing.assert_close(pyramid.sample(page, u + 1, v - 1), detail)
    filtered = pyramid.sample(page, u * 16, v * 16)
    assert (filtered - 0.5).abs().max() < 0.01
    # Non-power-of-two width, two pages and all mip transitions including 1x1.
    dark = np.full((16, 16, 3), 51, np.uint8)
    bright = np.full_like(dark, 204)
    solid = Pyramid([dark, bright], bias=2.0)
    ids = page[:, :48, :48].clone()
    ids[:, :, 24:] = 2
    for level in range(10):
        uv = u[:, :48, :48] * (2.0 ** (level - 2))
        rgb = solid.sample(ids, uv, uv.transpose(1, 2))
        expected = (ids[:, None] * 0.6 - 0.4).expand_as(rgb)
        torch.testing.assert_close(rgb, expected, atol=1e-6, rtol=0)
    del solid, pyramid
    w, _ = create("grasp")
    with closing(Cameras(w, backend="t2", ss=1, temporal=False, segmentation=True)) as cams:
        view = cams.views[0]
        layers = view.layers
        assert layers.glass is not None and layers.mirror is not None
        with torch.npu.stream(view.stream):
            full, depth, seg = view.draw()
            mirror = layers.mirror
            # The receiver crop must preserve the entire reflection filter footprint.
            with patch.object(layers, "_crop", return_value=None):
                reference, _, _ = view.draw()
            torch.testing.assert_close(full, reference, rtol=0, atol=0)
            layers.mirror = None
            try:
                matte, z, ids = view.draw()
            finally:
                layers.mirror = mirror
            torch.testing.assert_close(depth, z, rtol=0, atol=0)
            torch.testing.assert_close(seg, ids, rtol=0, atol=0)
            glass = layers.glass
            layers.glass = None
            try:
                clear, back, behind = view.draw()
            finally:
                layers.glass = glass
            glass_mask = seg[..., 0] != behind[..., 0]
            assert (depth[glass_mask] <= back[glass_mask] + 1e-6).logical_or(back[glass_mask] == 0).all()
            reflection_pixels = int((full != matte).any(-1).sum())
            glass_pixels = int((full != clear).any(-1).sum())
            print("Optics", reflection_pixels, glass_pixels, "pixels")
            assert reflection_pixels > 0 and glass_pixels > 0 and glass_mask.any()
    print("PASS mip, transparency, planar reflection")


if __name__ == "__main__":
    check()
