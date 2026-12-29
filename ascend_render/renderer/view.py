"""Per-device graph capture, shading and frame submission."""

import numpy as np
import torch
import torch.nn.functional as F

from .assets import build, task_labels
from .lighting import Skybox, unit
from .materials import Materials, lamp_cam, to_world
from .resolve import History, resolve
from .strip import Renderer, camera, dev, pose


class View:
    """One NPU graph for the cameras assigned to this device."""

    def __init__(self, w, cams, size, ss, segmentation, backend, temporal, sites=False, shadows=True):
        self.m, self.cams, self.ss = w.model, cams, ss
        self.task = None
        if segmentation == "task":
            self.task = dev(np.r_[-1, task_labels(self.m)].astype(np.int32))
            segmentation = "body"
        self.body_ids = segmentation == "body"
        self.fusion = backend == "t2"
        self.skybox = Skybox(self.m)
        self.lamp, share, gain, fills, suns, lights = lamp_cam(self.m, w.data, 256, authored=self.fusion)
        shadows = shadows and (lights is None or lights.key is not None)
        lookup = {} if self.fusion else None
        # Multiple specular lobes alias easily. Keep detail recovery for a single light.
        self.smooth = suns is not None or (lights is not None and len(lights.ids) > 1)
        self.robot, self.room, pages, room, arm, self.casters, fixed = build(
            self.m,
            segmentation,
            self.fusion,
            lookup,
            shadows=shadows,
            authored=lights is not None,
            creases=self.fusion and (suns is not None or lights is not None),
        )
        # Flattened imports often retain textured meshes but no environment.
        unlit = not self.m.nlight and lights is None and self.skybox.faces is None
        flat = self.fusion and unlit and self.m.nbody == 1 and self.m.nmesh > 0 and bool(pages)
        if flat:
            self.skybox.studio(self.m)
            share = 0.45
        bias = 0.0 if lights or flat else -1.30
        self.mat = Materials(pages, room, arm, segmentation, bias if self.fusion else None, lights)
        self.mat.shadow_share, self.mat.light_gain, self.mat.fills, self.mat.suns = share, gain, fills, suns
        self.moving_lights = lights is not None and lights.moving
        if self.fusion:
            from .layers import Layers

            self.layers = Layers(
                self.m,
                w.data,
                self.robot + self.room,
                lookup,
                cams,
                size * ss,
                segmentation,
                studio=self.mat.fills is not None,
                suns=suns,
            )
            self.render = self.layers.main
            if self.render is self.layers.glass:
                shadows = False
                self.casters = fixed = None
            self.robot = self.room = None
        else:
            self.render = Renderer(size * ss)
        shadow_size = 384 if self.fusion and suns is not None else 256
        if shadow_size != 256:
            self.lamp[:, 12] *= shadow_size / 256
        self.light = Renderer(shadow_size) if shadows else None
        self.mat.sky = unit((self.lamp[0, 3:6] * -0.84 - self.lamp[0, 9:12] * 0.54).view(1, 3, 1, 1))
        self.stream = torch.npu.current_stream()
        self.static = None
        if fixed is not None:
            self.static = self.light.draw(fixed, dev(pose(w.data, fixed)), self.lamp, div=3)[
                0, ..., 3
            ].contiguous()
        self.sites = None
        if sites and self.m.nsite:
            from .sites import Sites

            self.sites = Sites(cams, size * ss, self.body_ids, self.fusion)
        inputs = self._inputs(w.data)
        self.host = [torch.empty(x.shape, dtype=torch.float32, pin_memory=True) for x in inputs]
        self.device_inputs = [dev(x) for x in inputs]
        self.history = (
            History(self.device_inputs[1], len(cams), size) if temporal and self.fusion and ss == 1 else None
        )
        self.last_time = None
        self._record()

    def _record(self):
        if self.fusion:
            for render in self.layers.passes:
                render.bind(self.device_inputs[1])
        if self.sites and self.fusion and self.sites.scene:
            self.sites.scene.bind(self.device_inputs[-2][: len(self.sites.scene.ids) + len(self.cams)])
        for _ in range(3):
            self.draw()
        if not self.fusion:
            self.render.rebalance()
        if self.light:
            self.light.rebalance()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=self.stream):
            self.output = self.draw()
        if self.history is not None:
            self.history.reset()
        self.stream.synchronize()

    def _inputs(self, d):
        cam = camera(self.m, d, self.cams, self.render.size)
        extra = (pose(d, self.casters),) if self.casters else ()
        if self.moving_lights:
            extra += (self.mat.lights.poses(d),)
        if self.sites:
            extra += self.sites.inputs(self.m, d)
        if self.fusion:
            return cam, self.render.matrices(d), *extra
        return cam, pose(d, self.robot), pose(d, self.room), *extra

    def draw(self):
        cam = self.device_inputs[0]
        eye, ray = to_world(cam, self.render.size)
        rays = eye, ray, unit(-ray)
        if self.fusion and self.render is self.layers.glass:
            depth = torch.full_like(ray[:, 0], 1.0e8)
            rgb, depth, label = self.layers.overlay(
                torch.zeros_like(ray), depth, [depth] if self.mat.indexed else [], self.device_inputs[1]
            )
            return self._resolve(rgb, depth, label, cam, ray)
        shading_normal = highlights = None
        if self.fusion:
            fg, room, local, shading_normal, reflectivity, highlights = self.render.draw(
                self.device_inputs[1], eye, ray
            )
        else:
            n = len(cam)
            raw = self.render.draw(
                self.robot,
                self.device_inputs[1],
                torch.cat((cam, cam)),
                (self.room, self.device_inputs[2], n),
                max(3, (self.render.size // 16 + 23) // 24),
            )
            fg, room = raw.permute(0, 3, 1, 2).chunk(2, 0)
        shadow = self.static
        if self.casters:
            casters = self.device_inputs[2 if self.fusion else 3]
            moving = self.light.draw(self.casters, casters, self.lamp, div=5)[0, ..., 3]
            shadow = torch.minimum(moving, shadow) if shadow is not None else moving
        poses = self.device_inputs[2 + int(bool(self.casters))] if self.moving_lights else None
        rgb, depth, *label = self.mat.shade(
            fg, room, rays, self.lamp[0], shadow, shading_normal, poses, highlights
        )
        if self.fusion:
            rgb = self.layers.reflect(rgb, depth, self.device_inputs[1], eye, ray, reflectivity)
            # Temporal history follows the opaque surface, even behind moving glass.
            if self.ss == 1:
                rgb = (
                    self.history.resolve(rgb, depth, local, self.device_inputs[1], self.render.intrinsic)
                    if self.history
                    else resolve(rgb, smooth=self.smooth)
                )
            rgb, depth, label = self.layers.overlay(rgb, depth, label, self.device_inputs[1])
        return self._resolve(rgb, depth, label, cam, ray)

    def _resolve(self, rgb, depth, label, cam, ray):
        if self.sites:
            rgb, depth, label = self.sites.overlay(rgb, depth, label, cam, *self.device_inputs[-2:])
        if self.ss > 1:
            rgb = F.avg_pool2d(rgb, self.ss, self.ss)
            if label:
                # Use the same nearest covered sample as depth, never average object IDs.
                z = depth.unfold(1, self.ss, self.ss).unfold(2, self.ss, self.ss).flatten(-2)
                ids = label[0].unfold(1, self.ss, self.ss).unfold(2, self.ss, self.ss).flatten(-2)
                depth, idx = z.min(-1, keepdim=True)
                label = [ids.gather(-1, idx).squeeze(-1)]
                depth = depth.squeeze(-1)
            else:
                depth = -F.max_pool2d(-depth[:, None], self.ss, self.ss)[:, 0]
        return self._outputs(rgb, depth, label, ray)

    def _outputs(self, rgb, depth, label, ray):
        rgb = (rgb.sqrt().permute(0, 2, 3, 1) * 255).round().byte().contiguous()
        valid = depth < 1.0e6
        if self.skybox.faces is not None:
            if self.ss > 1:
                ray = F.avg_pool2d(ray, self.ss, self.ss)
            rgb = self.skybox(ray, rgb, valid)
        result = rgb, torch.where(valid, depth, 0.0).contiguous()
        if not label:
            return result
        geom = torch.where(valid, label[0], -1.0).int()
        if self.body_ids:
            if self.task is not None:
                geom = self.task.index_select(0, geom.flatten() + 1).view_as(geom)
            return (*result, geom)
        kind = torch.where(geom >= 0, 5, -1).int()
        if self.sites:
            site = geom < -1
            kind = torch.where(site, 6, kind)
            geom = torch.where(site, -2 - geom, geom)
        return (*result, torch.stack((geom, kind), -1))

    def submit(self, d):
        inputs = self._inputs(d)
        if self.history is not None:
            if (
                self.last_time == d.time
                and not (self.sites and self.sites.changed)
                and all(np.array_equal(h.numpy(), src) for h, src in zip(self.host, inputs))
            ):
                return
            if self.last_time is None or not 0 < d.time - self.last_time <= 0.1:
                self.history.reset()
            self.last_time = d.time
        for host, target, src in zip(self.host, self.device_inputs, inputs):
            host.numpy()[:] = src
            target.copy_(host, non_blocking=True)
        if self.sites and self.sites.changed:
            self.graph.reset()
            self._record()
        self.graph.replay()

    def finish(self, balance):
        if not self.fusion:
            self.stream.synchronize()
            if balance:
                self.render.rebalance()
            return
        # Capacity checks are valid only after completion. Replay the same inputs on growth.
        passes = self.layers.passes
        if self.sites and self.sites.scene:
            passes = [*passes, self.sites.scene]
        while True:
            # Queue all status reads on the render stream before the single frame fence.
            for renderer in passes:
                renderer.status.copy_(renderer.batch.summary, non_blocking=True)
            self.stream.synchronize()
            if not any(renderer.grow() for renderer in passes):
                return
            self.graph.reset()
            self._record()
            self.graph.replay()

    def close(self):
        self.stream.synchronize()
        self.graph.reset()
        self.graph = None
        if self.fusion:
            for render in self.layers.passes:
                render.close()
            if self.sites and self.sites.scene:
                self.sites.scene.close()
