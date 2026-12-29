"""Scene-defined MuJoCo lights in the renderer's mirrored centimetre frame."""

import mujoco as mj
import numpy as np
import torch

from .strip import dev


def dot(a, b):
    return (a * b).sum(1, True)


def unit(x):
    return x * torch.rsqrt(dot(x, x).clamp_min(1e-14))


def vec(x):
    return dev(np.float32(x))


class Skybox:
    """Sample the six MuJoCo faces only for rays that missed scene geometry."""

    def __init__(self, m):
        from .assets import pixels

        self.faces = None
        for tid in np.flatnonzero(m.tex_type == int(mj.mjtTexture.mjTEXTURE_SKYBOX)):
            sky = pixels(m, tid)
            self.size = sky.shape[1]
            if sky.shape[0] == 6 * self.size:
                # A uniform sky needs no direction lookup or per-pixel gather.
                color = sky[0, 0]
                self.faces = dev(color if np.all(sky == color) else sky.reshape(-1, 3))
            break

    def studio(self, m):
        from .assets import mat, visible

        floor = next((i for i in visible(m) if m.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE.value), None)
        color = mat(m, floor)[:3] if floor is not None else np.full(3, 0.9)
        self.faces = dev(np.uint8(color.clip(0, 1) * 255))

    def __call__(self, ray, rgb, valid):
        if self.faces.ndim == 1:
            return torch.where(valid[..., None], rgb, self.faces)
        # Undo mirrored world X, then rotate Z-up into the Y-up cubemap.
        x, y, z = -ray[:, 0], ray[:, 2], -ray[:, 1]
        ax, ay, az = x.abs(), y.abs(), z.abs()
        side = (ax >= ay) & (ax >= az)
        pole = (~side) & (ay >= az)
        face = torch.where(side, (x < 0).int(), torch.where(pole, 2 + (y < 0).int(), 4 + (z < 0).int()))
        u = torch.where(side, -x.sign() * z, torch.where(pole, x, z.sign() * x))
        v = torch.where(pole, y.sign() * z, -y)
        size = self.size
        scale = (0.5 * size) / torch.maximum(ax, torch.maximum(ay, az))
        col = (u * scale + 0.5 * size).int().clamp(0, size - 1)
        row = (v * scale + 0.5 * size).int().clamp(0, size - 1)
        idx = (face * size + row) * size + col
        background = self.faces.index_select(0, idx.flatten()).view_as(rgb)
        return torch.where(valid[..., None], rgb, background)


def channel(a):
    return vec(a).view(1, 3, 1, 1)


class SceneLights:
    """Bind light colors once. Moving lights follow MjData on graph replay."""

    def __init__(self, m, d):
        types = m.light_type if hasattr(m, "light_type") else m.light_directional
        self.ids = [
            i for i in range(m.nlight) if m.light_active[i] and types[i] != int(mj.mjtLightType.mjLIGHT_IMAGE)
        ]
        self.key = next(
            (i for i in self.ids if m.light_castshadow[i] and not m.light_bodyid[i] and not m.light_mode[i]),
            None,
        )
        self.moving = any(m.light_bodyid[i] or m.light_mode[i] for i in self.ids)
        self.fixed = None if self.moving else vec(self.poses(d))
        h = m.vis.headlight
        self.head = [channel(x * bool(h.active)) for x in (h.ambient, h.diffuse, h.specular)]
        self.lamps = []
        for i in self.ids:
            colors = [channel(x[i]) for x in (m.light_ambient, m.light_diffuse, m.light_specular)]
            cut = float(np.cos(np.deg2rad(m.light_cutoff[i])))
            attenuation = tuple(map(float, m.light_attenuation[i]))
            self.lamps.append((i, int(types[i]), colors, cut, float(m.light_exponent[i]), attenuation))

    def poses(self, d):
        pos = d.light_xpos[self.ids] * [-100, 100, 100]
        axis = d.light_xdir[self.ids] * [1, -1, -1]
        return np.float32(np.stack([pos, axis], axis=1))

    def __call__(self, p, n, rays, base, info, shadow, poses):
        # The headlight is parallel to the optical axis, but specular uses the local view.
        _, ray, view = rays
        head = -0.5 * (ray[:, :, :1, :1] + ray[:, :, -1:, -1:])
        nv = dot(n, head).clamp(0, 1)
        nh = dot(n, unit(view + head)).clamp(0, 1)
        color = base.sqrt()
        specular, power = info[:, :2].split(1, 1)
        emission, base_diffuse = info[:, 8:10].split(1, 1)
        ambient, diffuse, gloss = self.head
        light = color * (ambient + emission + diffuse * nv * base_diffuse)
        light = light + torch.where(nv > 0, specular * gloss * nh.pow(power), 0.0)
        transforms = poses if self.moving else self.fixed
        for k, (i, kind, colors, cut, exponent, attenuation) in enumerate(self.lamps):
            ambient, diffuse, gloss = colors
            pos, axis = transforms[k].view(2, 1, 3, 1, 1).unbind()
            gain = 1.0
            if kind == int(mj.mjtLightType.mjLIGHT_DIRECTIONAL):
                direction = axis
            else:
                delta = pos - p
                direction = unit(delta)
                if attenuation != (1, 0, 0):
                    a, b, c = attenuation
                    dist = dot(delta, delta).sqrt() * 0.01
                    gain = (a + (b + c * dist) * dist).clamp_min(1e-6).reciprocal()
                if kind == int(mj.mjtLightType.mjLIGHT_SPOT):
                    cone = dot(direction, axis)
                    gain = gain * torch.where(cone >= cut, cone.clamp_min(0).pow(exponent), 0.0)
            nl = dot(n, direction)
            nh = dot(n, unit(direction + view)).clamp(0, 1)
            direct = color * diffuse * nl * base_diffuse + specular * gloss * nh.pow(power)
            if i == self.key and shadow is not None:
                direct = direct * shadow
            light = light + gain * (color * ambient + torch.where(nl > 0, direct, 0.0))
        return light.clamp(0, 1).square()
