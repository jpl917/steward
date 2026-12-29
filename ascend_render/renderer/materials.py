"""Deferred lighting, perspective UVs, bilinear sampling and shadow mapping on Ascend."""

import mujoco as mj
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .lighting import SceneLights, dot, unit, vec
from .strip import dev
from .texture import Pyramid


def to_world(cam, s):
    p = torch.arange(s, device=cam.device, dtype=torch.float32) - (0.5 * s - 0.5)
    c = cam[:, None, None]
    ray = (
        c[..., 9:12]
        + (p[None, None, :, None] * c[..., 3:6] - p[None, :, None, None] * c[..., 6:9]) / c[..., 12:]
    )
    return c[..., :3].permute(0, 3, 1, 2), ray.permute(0, 3, 1, 2).contiguous()


def points(rays, z):
    eye, ray, view = rays
    return eye + ray * z.clamp_max(1600), view


@triton.jit
def _tangent(P, i, D: tl.constexpr, A: tl.constexpr):
    x = tl.load(P + i)
    y = tl.load(P + i + A)
    z = tl.load(P + i + 2 * A)
    ax = tl.load(P + i + D) - x
    ay = tl.load(P + i + A + D) - y
    az = tl.load(P + i + 2 * A + D) - z
    bx = x - tl.load(P + i - D)
    by = y - tl.load(P + i + A - D)
    bz = z - tl.load(P + i + 2 * A - D)
    near = ax * ax + ay * ay + az * az < bx * bx + by * by + bz * bz
    return tl.where(near, ax, bx), tl.where(near, ay, by), tl.where(near, az, bz)


@triton.jit
def _normals(P, FG, ROOM, V, SLOT, N, S: tl.constexpr, B: tl.constexpr):
    # Use the shorter difference at depth discontinuities, then select interpolated robot normals.
    row = tl.program_id(0)
    view = row // S
    a: tl.constexpr = S * S
    w: tl.constexpr = S + 2
    off = tl.arange(0, B)
    x = off
    if B != S:
        x = tl.minimum(off, S - 1)
    i = (view * 3 * w + row % S + 1) * w + 1 + x
    ax, ay, az = _tangent(P, i, 1, w * w)
    bx, by, bz = _tangent(P, i, -w, w * w)
    f = (view * 3 * S + row) * S + x
    n = (view * 2 * S + row) * S + x
    arm = tl.load(FG + f + 3 * a) < tl.load(ROOM + f + 3 * a)
    nx = tl.where(arm, tl.load(FG + f) - 4.0 * tl.load(SLOT + row * S + x), ay * bz - az * by)
    ny = tl.where(arm, tl.load(FG + f + a), az * bx - ax * bz)
    nz = tl.where(arm, tl.load(FG + f + 2 * a), ax * by - ay * bx)
    facing = nx * tl.load(V + n) + ny * tl.load(V + n + a) + nz * tl.load(V + n + 2 * a)
    inv = tl.where(facing < 0.0, -1.0, 1.0) / tl.sqrt(tl.maximum(1.0e-14, nx * nx + ny * ny + nz * nz))
    index = (view * 2 * S + row) * S + off
    tl.store(N + index, nx * inv, off < S)
    tl.store(N + index + a, ny * inv, off < S)
    tl.store(N + index + 2 * a, nz * inv, off < S)


def normal(P, fg, room, V, slot):
    s = P.shape[-1]
    pad = F.pad(P, (1, 1, 1, 1), mode="replicate").contiguous()
    n = torch.empty_like(P, memory_format=torch.contiguous_format)
    _normals[(len(P) * s,)](
        pad,
        fg.contiguous(),
        room.contiguous(),
        V.contiguous(),
        slot.contiguous(),
        n,
        s,
        triton.next_power_of_2(s),
    )
    return n


@triton.jit
def _occlusion(X, Y, S: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    w: tl.constexpr = S + 48
    idx = tl.arange(0, B)
    at = ((row // S) * w + row % S + 24) * w + idx + 24
    z = tl.load(X + at, idx < S, 0.0)
    a = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(3):
        r = 3 if k == 0 else 10 if k == 1 else 24
        for j in tl.static_range(4):
            off = r * (1 if j == 0 else w if j == 1 else w + 1 if j == 2 else w - 1)
            dl = z - tl.load(X + at - off, idx < S, 0.0)
            dr = z - tl.load(X + at + off, idx < S, 0.0)
            u = tl.minimum(1.0, tl.maximum(0.0, (dl + dr - 0.18) * (1.0 / (0.5 + r * 0.15))))
            v = tl.minimum(1.0, tl.maximum(0.0, 1.0 - tl.maximum(tl.abs(dl), tl.abs(dr)) * (1.0 / 35.0)))
            a += u * v
    tl.store(Y + row * S + tl.arange(0, B), a, tl.arange(0, B) < S)


def ambient(z):
    s = z.shape[-1]
    pad = F.pad(z, (24, 24, 24, 24), mode="replicate").contiguous()
    a = torch.empty(z.shape, device=z.device)
    _occlusion[(z.numel() // s,)](pad, a, s, triton.next_power_of_2(s))
    return 1 - F.avg_pool2d(a, 5, 1, 2) * 0.058


def _light_block(size):
    # Keep each vector inside a single camera plane. Tile sizes are multiples of 16.
    return 1024 if size % 32 == 0 else 256


class Materials:
    def __init__(self, pages, room, arm, indexed=False, mip_bias=None, lights=None):
        self.lights = lights
        self.fills = self.suns = None
        self.shadow_share = self.light_gain = 1.0
        self.room_count, self.arm_count = len(room), len(arm)
        self.indexed = indexed
        # Align rows to 64 bytes for the NPU gather, even for repeated material IDs.
        self.params = F.pad(vec(room + arm), (0, 6))
        self.textured = bool(pages)
        if not self.textured:
            return
        self.pyramid = None
        if mip_bias is not None:
            self.pyramid = Pyramid(pages, bias=mip_bias)
            return
        self.size = 512
        s = self.size
        layers = [torch.zeros((s, s, 3), device="npu")]
        for p in pages:
            t = dev(p).permute(2, 0, 1)[None].float() / 255.0
            if t.shape[-1] >= s and t.shape[-2] >= s and t.shape[-1] == t.shape[-2] and t.shape[-1] % s == 0:
                t = F.avg_pool2d(t, t.shape[-1] // s)
            else:
                t = F.interpolate(t, size=(s, s), mode="bilinear", align_corners=False)
            layers.append(t[0].permute(1, 2, 0))
        tex = torch.stack(layers)
        # Store the four bilinear neighbours together, without altering interpolation.
        row = torch.cat((tex, tex.roll(-1, 2)), -1)
        self.table = torch.cat((row, row.roll(-1, 1)), -1).view(-1, 12)

    def sample(self, page, u, v):
        if self.pyramid is not None:
            return self.pyramid.sample(page, u, v)
        s = self.size
        x = (u - u.floor()) * s - 0.5
        y = (v - v.floor()) * s - 0.5
        ix = x.floor()
        iy = y.floor()
        fx = (x - ix)[:, None]
        fy = (y - iy)[:, None]
        base = page.int() * (s * s)

        i = torch.where(ix < 0, ix + s, ix).int()
        j = torch.where(iy < 0, iy + s, iy).int()
        ids = (base + j * s + i).reshape(-1)
        a, b, c, d = (
            self.table.index_select(0, ids)
            .reshape(*page.shape, 12)
            .permute(0, 3, 1, 2)
            .contiguous()
            .chunk(4, 1)
        )
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

    def shade(self, fg, room, rays, cam, shadow, shading_normal=None, poses=None, highlights=None):
        hit = fg[:, 3:] < room[:, 3:]
        z = torch.minimum(fg[:, 3:], room[:, 3:])
        P, V = points(rays, z)
        page = room[:, 2].round().clamp(0, self.room_count - 1)
        slot = (fg[:, 0] * 0.25).round().clamp(0, self.arm_count - 1)
        surface = torch.where(hit[:, 0], slot + self.room_count, page)
        info = (
            self.params.index_select(0, surface.int().flatten())
            .view(*page.shape, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        rough, metal, kind, color = info[:, :6].split((1, 1, 1, 3), 1)
        base = color
        if self.textured:
            page = info[:, 6]
            top = kind[:, 0] == 1
            wall = kind[:, 0] == 2
            u = torch.where(top | wall, P[:, 1] * 0.014, room[:, 0])
            v = torch.where(top, -P[:, 0] * 0.014, room[:, 1])
            v = torch.where(wall, -P[:, 2] * 0.014, v)
            tex = self.sample(page, u, v).square()
            tex = torch.where(page[:, None] > 0, tex, 1.0)
            if self.lights is None:
                base = color * tex

        N = (
            normal(P, fg, room, V, slot)
            if shading_normal is None
            else unit(torch.where(dot(shading_normal, V) < 0, -shading_normal, shading_normal))
        )
        block = _light_block(z.shape[-1])
        if self.lights is not None:
            mask = None
            if shadow is not None:
                mask = torch.empty_like(z, memory_format=torch.contiguous_format)
                _mask[(z.numel() // block,)](
                    N.contiguous(),
                    cam,
                    *visibility(P, cam, shadow, None),
                    mask,
                    z.shape[-1] ** 2,
                    z.numel(),
                    block,
                )
            rgb = self.lights(P, N, rays, color, info, mask, poses)
            if self.textured:
                rgb = rgb * tex
            return (rgb, z[:, 0] * 0.01, info[:, 7]) if self.indexed else (rgb, z[:, 0] * 0.01)
        if self.suns is not None:
            # The MuJoCo headlight follows the optical axis, not each pixel ray.
            ray = rays[1]
            V = (-0.5 * (ray[:, :, :1, :1] + ray[:, :, -1:, -1:])).expand_as(V)
        rough = rough.clamp(0.24, 0.95)
        vis, dist, fx, fy = visibility(P, cam, shadow, self.fills) if shadow is not None else (None,) * 4
        ao = None if self.suns is not None else ambient(z.clamp_max(1600.0)).contiguous()
        rgb = torch.empty_like(P, memory_format=torch.contiguous_format)
        _brdf[(z.numel() // block,)](
            P.contiguous(),
            N.contiguous(),
            V.contiguous(),
            base.contiguous(),
            rough.contiguous(),
            metal.contiguous(),
            vis,
            dist,
            fx,
            fy,
            ao,
            rgb,
            cam,
            self.sky,
            self.fills,
            self.suns,
            highlights,
            z.shape[-1] ** 2,
            z.numel(),
            self.shadow_share,
            self.light_gain,
            block,
        )
        rgb = (rgb + base * info[:, 8:9]).clamp_max(1)
        if self.indexed:
            return rgb, z[:, 0] * 0.01, info[:, 7]
        return rgb, z[:, 0] * 0.01


def directional_rig(m, d):
    """Fixed three-light rigs such as ALOHA have one shadow caster and two fills."""
    if m.nmat or m.nlight != 3 or not m.light_active.all() or m.light_bodyid.any() or m.light_mode.any():
        return None
    directional = (
        m.light_type == mj.mjtLightType.mjLIGHT_DIRECTIONAL.value
        if hasattr(m, "light_type")
        else m.light_directional
    )
    if not directional.all() or m.light_castshadow.sum() != 1:
        return None
    key = int(m.light_castshadow.argmax())
    order = [key, *np.flatnonzero(m.light_castshadow == 0)]
    head = m.vis.headlight
    ambient = m.light_ambient.sum(0) + head.ambient * bool(head.active)
    head_diffuse = head.diffuse * bool(head.active)
    lights = np.c_[d.light_xdir[order] * [1, -1, -1], m.light_diffuse[order]]
    gloss = np.vstack((head.specular * bool(head.active), m.light_specular[order]))
    return vec(np.r_[ambient, head_diffuse, lights.ravel(), gloss.ravel()])


def lamp_cam(m, d, size, *, authored=False):
    # A scene may provide a fixed key light instead of inferring it from a camera pair.
    key = next((i for i in range(m.nlight) if m.light_active[i] and m.light(i).name == "ascend_key"), None)
    share = gain = 1.0
    fills = suns = None
    lights = None
    distant = False
    head = m.vis.headlight
    default_head = (
        head.active
        and np.allclose(head.ambient, 0.1)
        and np.allclose(head.diffuse, 0.4)
        and np.allclose(head.specular, 0.5)
    )
    if key is None:
        suns = directional_rig(m, d)
        if authored and suns is None and (m.nlight or not default_head):
            lights = SceneLights(m, d)
    distance_scale = 48 if suns is not None and authored else 6
    if lights is not None:
        idx = lights.key
        f = d.light_xdir[idx] * [-1, 1, 1] if idx is not None else np.array([0.0, 0.0, -1.0])
        types = m.light_type if hasattr(m, "light_type") else m.light_directional
        distant = idx is not None and types[idx] == int(mj.mjtLightType.mjLIGHT_DIRECTIONAL)
        if distant:
            c = m.stat.center * [-100, 100, 100] - f * max(100, 65 * m.stat.extent) * distance_scale
        elif idx is not None:
            c = d.light_xpos[idx] * [-100, 100, 100]
        else:
            c = np.zeros(3)
    elif key is not None:
        # The ambient part of the authored light is not occluded by the shadow map.
        direct = float(m.light_diffuse[key].sum())
        fill = float(m.light_ambient[key].sum())
        gain = (direct + fill) / 3.0
        share = direct / max(direct + fill, 1e-8)
        # Fixed worktop rig: receiver center/half-size, two positions (cm), then
        # linear RGB ambient, directional and two point-light intensities.
        named = {m.light(i).name: i for i in range(m.nlight) if m.light_active[i]}
        pair = [named.get("ascend_fill_" + s) for s in ("left", "right")]
        table = next((g for g in range(m.ngeom) if m.geom(g).name == "ascend_worktop"), None)
        if None not in pair and table is not None:
            target = d.geom_xpos[table] * [-100, 100, 100]
            target[2] += 100 * m.geom_size[table, 2]
            width = 200 * max(m.geom_size[table, :2]) + 20
            pos = d.light_xpos[pair] * [-100, 100, 100]
            fills = vec(
                np.r_[
                    target,
                    100 * m.geom_size[table, :2],
                    pos.ravel(),
                    m.light_ambient[key],
                    m.light_diffuse[key],
                    m.light_diffuse[pair].ravel(),
                ]
            )
        c = d.light_xpos[key] * [-100, 100, 100]
        f = d.light_xdir[key] * [-1, 1, 1]
    elif suns is None and {"robot0_agentview_left", "robot0_agentview_right"} <= {
        m.camera(i).name for i in range(m.ncam)
    }:
        ids = [m.camera("robot0_agentview_" + side).id for side in ("left", "right")]
        eyes = d.cam_xpos[ids] * [-100, 100, 100]
        side = eyes[1] - eyes[0]
        side /= np.linalg.norm(side)
        front = np.cross(side, [0.0, 0.0, 1.0])
        c = eyes.mean(0) + side * 61 + front * 12
        c[2] = 216
        f = eyes.mean(0) + front * 100 - c
        f[2] = 110 - c[2]
    else:
        # Free World cameras need a stable key even in models with no named cameras.
        target = m.stat.center * [-100, 100, 100]
        idx = int(m.light_castshadow.argmax()) if suns is not None else 0
        f = d.light_xdir[idx] * [-1, 1, 1] if m.nlight else np.array([0.5, 0.4, -1.0])
        c = target - f * max(100, 65 * m.stat.extent) * (distance_scale if suns is not None else 1)
    f /= np.linalg.norm(f)
    up = [0, 0, 1] if abs(f[2]) < 0.99999 else [0, 1, 0]
    r = np.cross(up, f)
    r /= np.linalg.norm(r)
    # Narrow the distant key's field to the worktop plus a 10 cm margin.
    focal = size * np.linalg.norm(c - target) / width if fills is not None else size * 0.50
    if distant or suns is not None:
        focal *= distance_scale  # Keep coverage as the distant light approaches parallel projection.
    return vec(np.r_[c, r, np.cross(f, r), f, focal][None]), share, gain, fills, suns, lights


@triton.jit
def _project_light(P, CAM, FILLS, IDX, DIST, FX, FY, S: tl.constexpr, AREA: tl.constexpr, B: tl.constexpr):
    # Project each camera sample once. Store fractional coordinates in FP32.
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = i + ((tl.program_id(0) * B) // AREA) * (2 * AREA)
    a = tl.load(P + j) - tl.load(CAM)
    b = tl.load(P + j + AREA) - tl.load(CAM + 1)
    c = tl.load(P + j + 2 * AREA) - tl.load(CAM + 2)
    d = a * tl.load(CAM + 9) + b * tl.load(CAM + 10) + c * tl.load(CAM + 11)
    scale = tl.load(CAM + 12) / tl.maximum(1.0, d)
    x = S * 0.5 + scale * (a * tl.load(CAM + 3) + b * tl.load(CAM + 4) + c * tl.load(CAM + 5))
    y = S * 0.5 - scale * (a * tl.load(CAM + 6) + b * tl.load(CAM + 7) + c * tl.load(CAM + 8))
    valid = (x > 2.0) & (x < S - 3.0) & (y > 2.0) & (y < S - 3.0) & (d > 1.0)
    x = tl.minimum(S - 3.0, tl.maximum(2.0, x))
    y = tl.minimum(S - 3.0, tl.maximum(2.0, y))
    ix = x.to(tl.int32)
    iy = y.to(tl.int32)
    index = iy * S + ix
    if FILLS is not None:
        # The second map contains visibility on the horizontal receiver, not depth.
        table = tl.abs(tl.load(P + j + 2 * AREA) - tl.load(FILLS + 2)) < 0.025
        table = table & (tl.abs(tl.load(P + j) - tl.load(FILLS + 0)) <= tl.load(FILLS + 3))
        table = table & (tl.abs(tl.load(P + j + AREA) - tl.load(FILLS + 1)) <= tl.load(FILLS + 4))
        d = tl.where(table, 0.0, d)  # zero marks prefiltered visibility for the BRDF
        index = tl.where(table, index + S * S, index)
    tl.store(IDX + i, index)
    tl.store(DIST + i, tl.where(valid, d, -1.0))
    tl.store(FX + i, x - ix.to(tl.float32))
    tl.store(FY + i, y - iy.to(tl.float32))


def worktop_visibility(cam, z, height):
    """Filter occlusion in light space. Penumbra grows with caster height (cm)."""
    _, ray = to_world(cam[None], z.shape[0])
    gap = (cam[2] - height) + ray[0, 2] * z
    # Blend continuously between contact, middle and distant casters.
    blocked = ((gap - 0.25) / 0.65).clamp(0, 1)
    middle = ((gap - 2) / 8).clamp(0, 1)
    far = ((gap - 10) / 18).clamp(0, 1)

    def tent(mask, size):
        a = F.avg_pool2d(mask[None, None], size, 1, size // 2)
        return F.avg_pool2d(a, size, 1, size // 2)[0, 0]

    occlusion = blocked - middle + tent(middle - far, 3) + tent(far, 5)
    # Counteract highlight compression so the transition stays visible on white.
    return (1 - occlusion.clamp(0, 1)).square()


def visibility(P, cam, z, fills):
    s = z.shape[1]
    count = P.numel() // 3
    idx = torch.empty(count, device=P.device, dtype=torch.int32)
    dist, fx, fy = torch.empty((3, count), device=P.device).unbind()
    block = _light_block(P.shape[-1])
    _project_light[(count // block,)](
        P.contiguous(), cam, fills, idx, dist, fx, fy, s, P.shape[-1] ** 2, block
    )
    # Fetch all nine depths together. Texel centers are at i + 0.5.
    if fills is not None:
        z = torch.cat((z, worktop_visibility(cam, z, fills[2])), 0)
    # The projection margin excludes taps across the seam between maps.
    pad = F.pad(z, (1, 1, 1, 1))
    pcf = torch.stack([pad[y : y + z.shape[0], x : x + s] for y in range(3) for x in range(3)], -1)
    # Pad before the gather. All nine original depth taps are retained.
    aligned = F.pad(pcf.view(-1, 9), (0, 7))
    hits = aligned.index_select(0, idx)[:, :9].T.contiguous()
    return hits, dist, fx, fy


@triton.jit
def _pcf(i, nl, CAM, VIS, DIST, FX, FY, FILLS, NARROW: tl.constexpr, PIX: tl.constexpr):
    dist = tl.load(DIST + i)
    bias = 1.25 + dist * (2.85 / 256.0) * tl.sqrt(tl.maximum(0.0, 1.0 - nl * nl)) / tl.maximum(0.18, nl)
    if FILLS is not None or NARROW:
        bias = 0.38 + dist / tl.load(CAM + 12) * tl.sqrt(tl.maximum(0.0, 1.0 - nl * nl)) / tl.maximum(
            0.18, nl
        )
    v = tl.full(i.shape, 0.0, tl.float32)
    fx = tl.load(FX + i)
    fy = tl.load(FY + i)
    # Separable quadratic B-spline weights give continuous values and first derivatives.
    left = 0.5 * (1.0 - fx) * (1.0 - fx)
    right = 0.5 * fx * fx
    top = 0.5 * (1.0 - fy) * (1.0 - fy)
    bottom = 0.5 * fy * fy
    for tap in tl.static_range(9):
        wx = left if tap % 3 == 0 else right if tap % 3 == 2 else 1.0 - left - right
        wy = top if tap // 3 == 0 else bottom if tap // 3 == 2 else 1.0 - top - bottom
        sample = tl.load(VIS + tap * PIX + i)
        delta = sample - dist + bias
        q = tl.minimum(1.0, tl.maximum(0.0, delta * 0.55 + 0.5))
        weight = q * q * (3.0 - 2.0 * q)
        if FILLS is not None:
            weight = tl.where(dist == 0.0, sample, weight)
        v += weight * wx * wy
    v = tl.where(dist < 0.0, 1.0, v)
    return v


@triton.jit
def _mask(N, CAM, VIS, DIST, FX, FY, OUT, AREA: tl.constexpr, PIX: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = i + ((tl.program_id(0) * B) // AREA) * (2 * AREA)
    nl = tl.full(i.shape, 0.0, tl.float32)
    for ch in tl.static_range(3):
        nl -= tl.load(N + j + ch * AREA) * tl.load(CAM + 9 + ch)
    v = _pcf(i, tl.maximum(0.0, nl), CAM, VIS, DIST, FX, FY, None, True, PIX)
    tl.store(OUT + i, v)


@triton.jit
def _point(pos, P, j, AREA: tl.constexpr, nx, ny, nz):
    dx = tl.load(pos) - tl.load(P + j)
    dy = tl.load(pos + 1) - tl.load(P + j + AREA)
    dz = tl.load(pos + 2) - tl.load(P + j + 2 * AREA)
    d2 = tl.maximum(100.0, dx * dx + dy * dy + dz * dz)
    cosine = tl.maximum(0.0, nx * dx + ny * dy + nz * dz) / tl.sqrt(d2)
    return cosine * (10000.0 / d2)  # inverse square in metres


@triton.jit
def _brdf(
    P,
    N,
    V,
    BASE,
    ROUGH,
    METAL,
    VIS,
    DIST,
    FX,
    FY,
    AO,
    OUT,
    CAM,
    SKY,
    FILLS,
    SUNS,
    HIGHLIGHTS,
    AREA: tl.constexpr,
    PIX: tl.constexpr,
    SHADOW_SHARE: tl.constexpr,
    LIGHT_GAIN: tl.constexpr,
    B: tl.constexpr,
):
    # One contiguous block within a camera. Color planes share geometry and shadow.
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = i + ((tl.program_id(0) * B) // AREA) * (2 * AREA)
    x = tl.load(CAM) - tl.load(P + j)
    y = tl.load(CAM + 1) - tl.load(P + j + AREA)
    z = tl.load(CAM + 2) - tl.load(P + j + 2 * AREA)
    inv = 1.0 / tl.sqrt(x * x + y * y + z * z + 1.0e-10)
    x = x * inv
    y = y * inv
    z = z * inv
    nx = tl.load(N + j)
    ny = tl.load(N + j + AREA)
    nz = tl.load(N + j + 2 * AREA)
    vx = tl.load(V + j)
    vy = tl.load(V + j + AREA)
    vz = tl.load(V + j + 2 * AREA)
    if FILLS is not None or SUNS is not None:
        x = -tl.load(CAM + 9)
        y = -tl.load(CAM + 10)
        z = -tl.load(CAM + 11)
    if FILLS is not None:
        left = _point(FILLS + 5, P, j, AREA, nx, ny, nz)
        right = _point(FILLS + 8, P, j, AREA, nx, ny, nz)
    nv = tl.minimum(1.0, tl.maximum(0.01, nx * vx + ny * vy + nz * vz))
    nl = tl.minimum(1.0, tl.maximum(0.0, nx * x + ny * y + nz * z))
    vh = tl.sqrt(tl.maximum(0.00001, 0.5 + 0.5 * (vx * x + vy * y + vz * z)))
    nh = tl.minimum(1.0, (nv + nl) / (2.0 * vh))
    r = tl.load(ROUGH + i)
    m = tl.load(METAL + i)
    if VIS is None:
        v = 1.0
    else:
        v = _pcf(i, nl, CAM, VIS, DIST, FX, FY, FILLS, SUNS is not None, PIX)
        if SHADOW_SHARE < 1.0 and FILLS is None:
            v = 1.0 - SHADOW_SHARE * (1.0 - v)
    if SUNS is not None:
        # Only the casting light is shadowed. MJCF diffuse colors modulate sRGB.
        # MJCF's default specular strength and shininess for untextured geoms.
        if HIGHLIGHTS is None:
            shine = nv * nv
            for _ in tl.static_range(5):
                shine = shine * shine
        else:
            k = i + (tl.program_id(0) * B // AREA) * (3 * AREA)
            shine = tl.load(HIGHLIGHTS + k)
        for ch in tl.static_range(3):
            source = j + ch * AREA
            light = tl.load(SUNS + ch) + tl.load(SUNS + 3 + ch) * nv
            spec = tl.load(SUNS + 24 + ch) * shine
            for off in tl.static_range(6, 24, 6):
                cosine = (
                    nx * tl.load(SUNS + off) + ny * tl.load(SUNS + off + 1) + nz * tl.load(SUNS + off + 2)
                )
                weight = v if off == 6 else 1.0
                light += weight * tl.maximum(cosine, 0.0) * tl.load(SUNS + off + 3 + ch)
                if HIGHLIGHTS is not None:
                    spec += (
                        weight
                        * tl.load(SUNS + 24 + (off // 6) * 3 + ch)
                        * tl.load(HIGHLIGHTS + k + (off // 6) * AREA)
                    )
            base = tl.load(BASE + source)
            if HIGHLIGHTS is None:
                light += 0.5 * spec
                mapped = base * light * light
            else:
                srgb = tl.sqrt(base) * light + 0.5 * tl.maximum(0.0, spec)
                mapped = srgb * srgb
            tl.store(OUT + source, tl.minimum(1.0, mapped))
        return
    ao = tl.load(AO + i) if AO is not None else 1.0
    k = (r + 1.0) * (r + 1.0) * 0.125
    a2 = r * r * r * r
    d = 1.0 + (a2 - 1.0) * nh * nh
    ggx = a2 / (4.0 * d * d * (nv * (1.0 - k) + k) * (nl * (1.0 - k) + k))
    rx = 2.0 * nv * nx - vx
    ry = 2.0 * nv * ny - vy
    rz = 2.0 * nv * nz - vz
    window = tl.maximum(0.0, rx * tl.load(SKY) + ry * tl.load(SKY + 1) + rz * tl.load(SKY + 2))
    w3 = window * window * window
    reflection = (1.0 - 0.75 * r) * (0.225 + 0.185 * rz + 2.35 * w3 * w3 * w3 * w3)
    h = 1.0 - vh
    grazing = 1.0 - nv
    for ch in tl.static_range(3):
        cool = 0.87 if ch == 0 else 0.94 if ch == 1 else 1.06
        warm = 1.075 if ch == 0 else 1.0 if ch == 1 else 0.915
        b = tl.load(BASE + j + ch * AREA)
        f0 = 0.042 + (b - 0.042) * m
        f = f0 + (1.0 - f0) * h * h * h * h * h
        if FILLS is not None:
            # As in T4 GGX, keep radiance per channel. RoboTwin supplies linear
            # light intensities, without the pi scale of the MuJoCo GL adapter.
            ambient = tl.load(FILLS + 11 + ch)
            key = tl.load(FILLS + 14 + ch) * nl * v
            fill = left * tl.load(FILLS + 17 + ch) + right * tl.load(FILLS + 20 + ch)
            diffuse = b * (1.0 - m)
            light = ao * (diffuse * ambient + (diffuse * (key + fill) + ggx * f * key) / 3.14159265)
            # Soft shoulder preserves detail on white plastic and the tabletop.
            excess = tl.maximum(light - 0.84, 0.0)
            mapped = tl.minimum(light, 0.84) + 0.16 * excess / (excess + 0.085)
        else:
            direct = ((1.0 - m) * (1.0 - f) * b + ggx * f) * nl * v
            env = (f0 + (1.0 - f0) * grazing * grazing * grazing * grazing * grazing) * reflection
            fill = b * (1.0 - m) * (0.232 + 0.14 * nv + 0.115 * tl.maximum(nz, 0.0))
            light = ao * (cool * (fill + env) + 0.94 * warm * direct)
            if LIGHT_GAIN != 1.0:
                light = light * LIGHT_GAIN
            mapped = light / (1.0 + 0.195 * light + 0.105 * light * light)
        tl.store(OUT + j + ch * AREA, tl.minimum(1.0, tl.maximum(0.0, mapped)))
