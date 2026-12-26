"""MuJoCo-style lighting for LIBERO tabletop demonstrations."""

import numpy as np
import torch

from .materials import dot, unit, vec


def tabletop(m):
    """Match the arena and fixed light rig, independent of task and resolution."""
    return (
        m.nlight == 2
        and {m.light(i).name for i in range(2)} == {"light1", "light2"}
        and not m.light_castshadow.any()
        and not m.light_bodyid.any()
        and not m.light_mode.any()
        and not (m.light_type if hasattr(m, "light_type") else m.light_directional).any()
        and not m.light_ambient.any()
        and np.allclose(m.light_attenuation, [1, 0, 0])
        and "canonical_agentview" in {m.camera(i).name for i in range(m.ncam)}
        and {"table_visual", "wall_rear_visual", "gripper0_hand_visual"}
        <= {m.geom(i).name for i in range(m.ngeom)}
    )


def channel(a):
    return vec(a).view(1, 3, 1, 1)


class TableLights:
    def __init__(self, m):
        h = m.vis.headlight
        # LIBERO demos use the legacy headlight even when MuJoCo 4 reports auto (2).
        enabled = bool(h.active)
        self.head = [channel(x * enabled) for x in (h.ambient, h.diffuse, h.specular)]
        # Mirror X and convert metres to centimetres, as in assets.build.
        self.spots = [
            (
                channel(m.light_pos[i] * [-100, 100, 100]),
                channel(m.light_dir[i] * [1, -1, -1]),
                float(np.cos(np.deg2rad(m.light_cutoff[i]))),
                float(m.light_exponent[i]),
                channel(m.light_diffuse[i]),
                channel(m.light_specular[i]),
            )
            for i in range(m.nlight)
            if m.light_active[i]
        ]

    def __call__(self, p, n, ray, base, specular, shininess):
        # Opposite rays average to the optical axis, including on the moving wrist.
        view = -0.5 * (ray[:, :, :1, :1] + ray[:, :, -1:, -1:])
        nv = dot(n, view).clamp(0, 1)
        ambient, diffuse, gloss = self.head
        power = shininess * 128
        light = ambient + diffuse * nv + specular * gloss * nv.pow(power)
        for pos, axis, cut, exponent, diffuse, gloss in self.spots:
            direction = unit(pos - p)
            cone = dot(direction, axis)
            nl = dot(n, direction)
            gain = torch.where((cone >= cut) & (nl > 0), cone.clamp_min(0).pow(exponent), 0.0)
            nh = dot(n, unit(direction + view)).clamp(0, 1)
            light = light + gain * (diffuse * nl + specular * gloss * nh.pow(power))
        # Fixed-function modulation precedes the renderer's square-root output transform.
        return base * light.clamp(0, 1).square()
