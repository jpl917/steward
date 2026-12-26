"""Choose a camera backend for one World model without replacing MuJoCo globally."""

from __future__ import annotations

import os

import mujoco

from steward.scene.schema import SceneState


def world_backend() -> str:
    """Choose a mesh renderer unless the caller explicitly requests a different backend."""
    return os.environ.get("STEWARD_RENDER_BACKEND") or ("npu_tex" if os.environ.get("NPU_DEVICE") else "mujoco")


def world_renderer(model: mujoco.MjModel, height: int, width: int, *, scene: SceneState | None):
    """Use one backend for the camera's RGB, depth and instance IDs."""
    backend = world_backend()
    if backend == "mujoco":
        return mujoco.Renderer(model, height, width)
    if backend not in {"ascend_render", "npu_hybrid", "npu_tex", "npu_dynamic"}:
        raise ValueError(f"Unknown STEWARD_RENDER_BACKEND {backend!r}")
    device = os.environ.get("NPU_DEVICE", "")
    if not device.isdecimal():
        raise ValueError(f"NPU_DEVICE must name one physical NPU card index for {backend}")

    try:
        if backend == "ascend_render":
            from ascend_render.renderer.world import AscendRenderer

            return AscendRenderer(model, height, width)
        if backend == "npu_tex":
            from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

            return TexNpuRenderer(model, height, width)
        if backend == "npu_dynamic":
            from steward_npu.renderer.dynamic_renderer import DynamicNpuRenderer

            return DynamicNpuRenderer(model, height, width)
        from steward_npu.renderer_hybrid import HybridNpuRenderer

        return HybridNpuRenderer(model, height, width)
    except ModuleNotFoundError as exc:
        if exc.name == "ascend_render":
            raise RuntimeError(
                "Add the Steward repository root to PYTHONPATH or use ascend_render/run_t2.sh."
            ) from exc
        if exc.name != "steward_npu":
            raise
        raise RuntimeError(
            f"{backend} requires steward-npu. Install the npu package or set STEWARD_RENDER_BACKEND=mujoco."
        ) from exc
